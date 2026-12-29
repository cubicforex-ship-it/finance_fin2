import { execFile } from 'child_process';
import crypto from 'crypto';
import fs from 'fs';
import path from 'path';
import { promisify } from 'util';
import { config } from '../config';
import type { AppDb } from '../db/app_db';
import {
  MB_HUD_VARIANTS,
  MB_MOOD_THEMES,
  isAssetSemanticallyAllowedForScene,
  matchAssetForScene,
  normalizeBrandMentions,
  normalizeCharacterId,
  sanitizeHighlightWords,
  splitCaptionIntoBeats,
  type MBCropPreset,
  type MBHudVariant,
  type MBNarrationStyleId,
  type MBRenderMode,
  type MBScriptBlueprint,
  type MBVideoAspectRatio,
  type MBVoiceId,
} from '../../shared/mbRahasyaTypes';
import {
  inferHookMode,
  runPostRenderMp4QaGate,
  runPreRenderAutoQaGate,
} from './mb_auto_qa_gate';
import { workerPool } from '../services/worker_pool_service';
import {
  alignCaptionBeatsToWordBoundaries,
  type EdgeWordBoundary,
} from '../../shared/mbVaultQuality';
import {
  buildFastStaticFrameFilter,
  buildSmoothSubpixelKenBurnsFilter,
  buildStaticLoopFilter,
  computeRenderJobProgress,
  computeSceneXfadeSchedule,
  mapToCinemaXfadeTransition,
  resolveRenderDimensions,
} from './mb_render_plan';
import {
  evaluateScriptImageReadiness,
  formatImagePendingRenderError,
} from '../../shared/storyImageReadiness';
import {
  createSilentStereoWav,
  masterVoiceToWav,
  mixFullVideoSoundtrack,
  probeAudioDurationSec,
  synthesizeMbSceneVoice,
} from './mb_audio_engine';
import { verifyCustomTtsReadyForRender } from './maya_tts_client';
import {
  detectImageTextOnLeftPanel,
  getMbFramedPhotoWindow,
  listMbVisualAssets,
  renderMbArtBackdropPng,
  renderMbCaptionBeatPng,
  renderMbChapterCardPng,
  renderMbChromeOverlayPng,
  renderMbCoverThumbnailPng,
  renderMbDataGraphicPng,
  renderMbEmberTilePng,
  renderMbLetterboxOverlayPng,
  renderMbLowerThirdPng,
  renderMbOutroEndCardPng,
  renderMbScrimOverlayPng,
  renderMbTextureOverlayPng,
  resolveMbAssetDiskPath,
  selectOutroVariantMeta,
} from '../services/mb_visual_service';
import { isThumbnailPromptSafeTextFree } from '../../shared/docClassification';
import { pruneSupersededRendersForScript } from '../services/mb_script_cleanup';
import {
  DOC_RENDER_TEMPLATES,
  hashEpisodeSeedString,
  resolveDocRenderTemplate,
  type DocRenderTemplate,
} from '../../shared/docRenderTemplates';
import type { MBCameraMotion } from '../../shared/mbRahasyaTypes';

const execFileAsync = promisify(execFile);
const FFMPEG_EXEC_OPTS = { maxBuffer: 24 * 1024 * 1024, timeout: 900_000 };

async function runFfmpeg(args: string[], label: string): Promise<void> {
  try {
    await execFileAsync('ffmpeg', args, FFMPEG_EXEC_OPTS);
  } catch (err: unknown) {
    const e = err as { stderr?: string; killed?: boolean; signal?: string; code?: number | string; message?: string };
    const stderrTail = (e.stderr || '').trim().split(/\r?\n/).slice(-6).join(' | ');
    const reason = e.killed
      ? `timed out after ${Math.round(FFMPEG_EXEC_OPTS.timeout / 1000)}s`
      : e.signal
        ? `killed by signal ${e.signal}`
        : `exit ${e.code ?? 'error'}`;
    const detail = stderrTail || (e.message || 'unknown ffmpeg error').slice(-300);
    throw new Error(`FFmpeg ${label} failed (${reason}): ${detail}`);
  }
}

const DISTINCT_CROP_CYCLE: MBCropPreset[] = [
  'full',
  'closeup_top',
  'detail_zoom',
  'pan_frame_left',
  'pan_frame_right',
  'closeup_center',
];

const ALT_CAMERA_MOTION: Record<MBCameraMotion, MBCameraMotion> = {
  slow_push: 'pan_right',
  zoom_in_punch: 'pull_out_reveal',
  pull_out_reveal: 'slow_push',
  pan_left: 'zoom_in_punch',
  pan_right: 'drift_up',
  drift_up: 'pan_left',
};

function hasDistinctSpokenVsCaption(spoken: string, caption: string): boolean {
  const norm = (s: string) =>
    s
      .replace(/[^\p{L}\p{M}\p{N}\s]/gu, ' ')
      .replace(/\s+/g, ' ')
      .trim()
      .toLowerCase();
  const a = norm(spoken);
  const b = norm(caption);
  if (!a) return false;
  if (!b) return true;
  return a !== b;
}

function escapeFfMeta(val: string): string {
  return String(val || '').replace(/[\r\n]+/g, ' ').trim().slice(0, 180);
}

function escapeFfMetaValue(val: string): string {
  return String(val || '')
    .replace(/\\/g, '\\\\')
    .replace(/=/g, '\\=')
    .replace(/;/g, '\\;')
    .replace(/#/g, '\\#')
    .replace(/[\r\n]+/g, ' ')
    .trim()
    .slice(0, 180);
}

export interface RenderMbVideoResult {
  renderJobId: string;
  outputPath: string;
  fileName: string;
  durationSec: number;
  sizeBytes: number;
  voiceProviderUsed: string;
  voiceName: string;
  fallbackUsed: boolean;
  warnings: string[];
  musicEnabled: boolean;
  sfxEnabled: boolean;
  sceneCount: number;
}

/**
 * Renders a studio-grade 9:16 MB Rahasya short video MP4:
 * - True dual-plane cosine-eased 2.5D Ken Burns parallax with multi-shot sub-beat pacing (~3–5s per shot)
 * - Global anti-repeat painting selection + Hindi narration key-moment detection
 * - Seam-free double-height dual-layer rising embers & bokeh dust
 * - Volumetric golden god-ray light leak on hook & reveal beats
 * - Locked Reels/Shorts safe-zone chrome + crisp centered rounded readability pill captions (100% audio-caption parity)
 * - Smooth 30fps time-based top-edge golden progress bar
 * - Luminous non-black cinema transitions (no fadeblack dips)
 * - Single-generation broadcast H.264 High@L4.1 BT.709 encode + exact A/V sync + dedicated high-CTR cover thumbnail
 */
export async function renderMbRahasyaVideo(
  db: AppDb,
  params: {
    jobId?: string;
    scriptId: number;
    blueprint: MBScriptBlueprint;
    voiceProvider?: MBVoiceId;
    narrationStyle?: MBNarrationStyleId;
    customStylePrompt?: string;
    customVoicePath?: string | null;
    musicEnabled?: boolean;
    musicVolume?: number; // 0..1
    sfxEnabled?: boolean;
    brandWordmark?: string;
    brandHandle?: string;
    brandGroupId?: number | null;
    aspectRatio?: MBVideoAspectRatio;
    renderMode?: MBRenderMode;
    templateId?: string;
  }
): Promise<RenderMbVideoResult> {
  fs.mkdirSync(config.generatedDir, { recursive: true });
  fs.mkdirSync(config.temporaryDir, { recursive: true });

  const jobId =
    params.jobId && /^[a-zA-Z0-9._-]+$/.test(params.jobId)
      ? params.jobId
      : `arth_vid_${Date.now()}_${crypto.randomBytes(4).toString('hex')}`;
  const workDir = path.join(config.temporaryDir, jobId);
  fs.mkdirSync(workDir, { recursive: true });

  const aspectRatio: MBVideoAspectRatio = params.aspectRatio || params.blueprint.aspectRatio || '16:9';
  const renderMode: MBRenderMode =
    params.renderMode === 'fast'
      ? 'fast'
      : params.renderMode === 'cinema_720'
        ? 'cinema_720'
        : 'cinema';
  const isFastMode = renderMode === 'fast';
  const is720Cinema = renderMode === 'cinema_720';
  const isLandscape = aspectRatio !== '9:16';
  const pipeRes = undefined;
  const { width: outW, height: outH } = resolveRenderDimensions(renderMode, aspectRatio, pipeRes);

  const fps = 30;
  const targetBitrateMbps = isLandscape
    ? renderMode === 'cinema' && !is720Cinema
      ? 6
      : 3
    : renderMode === 'cinema' && !is720Cinema
      ? 5
      : 3;
  const preferredProvider: MBVoiceId = params.voiceProvider || 'edge_neural_madhur';
  const rateDeltaPct = 0;
  const pitchDeltaHz = 0;
  const pauseAfterHookMs: number | undefined = undefined;
  const musicEnabled = params.musicEnabled !== false;
  const musicVolume = typeof params.musicVolume === 'number' ? Math.max(0, Math.min(1, params.musicVolume)) : 0.22;
  const sfxEnabled = params.sfxEnabled !== false;

  const allAssets = await listMbVisualAssets(db);
  const assetKeySet = new Set(allAssets.map((a) => a.assetKey));
  const inputReadiness = evaluateScriptImageReadiness(params.blueprint, assetKeySet, {
    scriptId: params.scriptId,
  });
  if (!inputReadiness.canRenderVideo) {
    throw new Error(formatImagePendingRenderError(inputReadiness, params.blueprint.title));
  }

  // Zero-cost deterministic Pre-Render Auto QA Gate:
  // - Fixes Devanagari typos globally across title, hooks, CTA & scenes
  // - Syncs activeHook <-> Scene 0
  // - Strictly locks DB-verified paintings (zero render-time keyword hijacks!)
  // - Repairs a painting ONLY if missing, character-mismatched, or rejected by semantic/mood/river guards
  // - Rotates cropPreset only on consecutive identical (asset, crop) pairs
  const preQa = runPreRenderAutoQaGate(params.blueprint, allAssets, { scriptId: params.scriptId });
  const blueprint = preQa.blueprint;
  const matchedScenes = preQa.scenes;

  if (matchedScenes.length === 0) {
    throw new Error('Script has no scenes to render.');
  }

  // 30-template & BGM anti-repeat selection: smart DB history auto-rotation
  let recentTemplateIds: string[] = [];
  let recentBgmTracks: string[] = [];
  try {
    const recentRows = await db.all<{ tid: string | null; bgm: string | null }>(
      `SELECT
         validation_report->>'renderTemplateId' AS tid,
         validation_report->>'bgmTrackFile' AS bgm
       FROM render_jobs
       WHERE job_type = 'mb_rahasya_video'
         AND status = 'COMPLETED'
       ORDER BY completed_at DESC NULLS LAST
       LIMIT 30`
    );
    recentTemplateIds = recentRows.map((r) => String(r.tid || '')).filter(Boolean);
    recentBgmTracks = recentRows
      .slice(0, 4)
      .map((r) => String(r.bgm || ''))
      .filter((b) => Boolean(b) && b !== 'synthetic_ambient');
  } catch {
    recentTemplateIds = [];
    recentBgmTracks = [];
  }
  const episodeKey = `${params.scriptId || jobId}:${blueprint.title}`;
  const episodeSeed = hashEpisodeSeedString(episodeKey);
  const sampleNarration = matchedScenes
    .slice(0, 3)
    .map((s) => s.narrationDevanagari || s.narrationLine || s.onScreenCaption || '')
    .join(' ');
  const templatePick = resolveDocRenderTemplate({
    requestedTemplateId: params.templateId,
    recentTemplateIds,
    epic: blueprint.epic,
    pillar: blueprint.pillar,
    hookMood: blueprint.hooks?.[blueprint.selectedHookIndex ?? 0]?.mood,
    yearTag: blueprint.yearTag,
    title: blueprint.title,
    summary: blueprint.conceptBreakdownHi || blueprint.seoDescription?.slice(0, 220),
    sourceRef: blueprint.sourceRef,
    narrationSample: sampleNarration,
    episodeKey,
    randomIndexFn: (maxExclusive) => (maxExclusive > 1 ? crypto.randomInt(0, maxExclusive) : 0),
  });
  const template: DocRenderTemplate = templatePick.template || DOC_RENDER_TEMPLATES[0];

  // Snap xfade duration to an exact integer frame count for zero-drift A/V sync in BOTH 1080p and 720p
  const xfadeFrames = Math.max(4, Math.round(fps * template.rhythm.xfadeDurationSec));
  const xfadeDur = xfadeFrames / fps;

  const hudVariant: MBHudVariant =
    template.headerStyle === 'archival_dossier' ||
    template.headerStyle === 'modern_terminal' ||
    template.headerStyle === 'editorial_minimal'
      ? template.headerStyle
      : template.headerStyle === 'bare_cinema'
        ? 'editorial_minimal'
        : template.headerStyle === 'newsroom_strip'
          ? 'modern_terminal'
          : MB_HUD_VARIANTS[episodeSeed % MB_HUD_VARIANTS.length];
  const epVignetteOpacity = template.colorGrade.vignetteOpacity;
  const epContrastSlope = template.colorGrade.contrastSlope;
  const epEmberFarAlpha = (0.14 + (episodeSeed % 4) * 0.04).toFixed(2);
  const epEmberNearAlpha = (0.08 + (episodeSeed % 3) * 0.04).toFixed(2);
  const ssmlEnabled = true;

  const rawHooks = blueprint.hooks || [];
  const safeHookIdx =
    rawHooks.length > 0
      ? Math.max(0, Math.min(rawHooks.length - 1, blueprint.selectedHookIndex ?? 0))
      : 0;
  const activeHook = rawHooks[safeHookIdx];
  const isHinglish = blueprint.language === 'hinglish';
  const captionTrack: 'hinglish' | 'hi_only' = isHinglish ? 'hinglish' : 'hi_only';
  const captionsUseHinglish = isHinglish;
  const pickSceneNarration = (scene: (typeof matchedScenes)[number], idx: number): string => {
    if (isHinglish) {
      if (idx === 0) {
        return normalizeBrandMentions(
          activeHook?.spokenHinglish ||
            scene.narrationHinglish ||
            activeHook?.spokenLine ||
            scene.narrationLine ||
            activeHook?.spokenDevanagari ||
            scene.narrationDevanagari ||
            scene.onScreenCaptionHinglish ||
            scene.onScreenCaption ||
            ''
        ).trim();
      }
      return normalizeBrandMentions(
        scene.narrationHinglish ||
          scene.narrationLine ||
          scene.narrationDevanagari ||
          scene.onScreenCaptionHinglish ||
          scene.onScreenCaption ||
          ''
      ).trim();
    }
    if (idx === 0) {
      return normalizeBrandMentions(
        activeHook?.spokenDevanagari ||
          scene.narrationDevanagari ||
          activeHook?.spokenLine ||
          scene.narrationLine ||
          scene.onScreenCaption ||
          ''
      ).trim();
    }
    return normalizeBrandMentions(scene.narrationDevanagari || scene.narrationLine || scene.onScreenCaption || '').trim();
  };
  const pickSceneCaption = (scene: (typeof matchedScenes)[number], idx: number): string => {
    if (captionsUseHinglish) {
      if (idx === 0 && (activeHook?.onScreenTextHinglish || activeHook?.onScreenText)) {
        return normalizeBrandMentions(activeHook.onScreenTextHinglish || activeHook.onScreenText || '').trim();
      }
      return normalizeBrandMentions(scene.onScreenCaptionHinglish || scene.onScreenCaption || scene.narrationHinglish || scene.narrationLine || '').trim();
    }
    if (idx === 0 && activeHook?.onScreenText) {
      return normalizeBrandMentions(activeHook.onScreenText).trim();
    }
    return normalizeBrandMentions(scene.onScreenCaption || scene.narrationLine || '').trim();
  };
  const usedAssetKeysForQa = new Set<string>(
    matchedScenes.map((s) => s.imageAssetKey).filter(Boolean)
  );

  const manifestJson = JSON.stringify({
    scriptId: params.scriptId,
    title: blueprint.title,
    epic: blueprint.epic,
    pillar: blueprint.pillar,
    hookMood: blueprint.hookMood,
    voiceProvider: preferredProvider,
    narrationStyle: params.narrationStyle || 'epic_mystery',
    brandGroupId: params.brandGroupId ?? null,
    aspectRatio,
    renderMode,
    width: outW,
    height: outH,
    selectedHookIndex: safeHookIdx,
    requestedTemplateId: params.templateId || 'auto',
    renderTemplateId: template.id,
    renderTemplateName: template.name,
    templateSelectionMode: templatePick.mode,
    customStylePrompt: params.customStylePrompt,
    musicEnabled,
    musicVolume: params.musicVolume,
    sfxEnabled,
    brandWordmark: params.brandWordmark,
    brandHandle: params.brandHandle,
    preRenderQaFixes: preQa.fixes.length,
    estimatedDurationSec: preQa.estimatedDurationSec,
  });

  await db.run(
    `INSERT INTO render_jobs (
       job_id, job_type, status, progress, format, theme, input_manifest,
       brand_group_id, generation_source, generation_reason, started_at
     ) VALUES (?, 'mb_rahasya_video', 'RUNNING', 5, ?, ?, ?::jsonb, ?, 'arth_rahasya_studio', ?, NOW())
     ON CONFLICT (job_id) DO UPDATE SET
       status = 'RUNNING',
       progress = GREATEST(render_jobs.progress, 5),
       format = EXCLUDED.format,
       theme = EXCLUDED.theme,
       input_manifest = EXCLUDED.input_manifest,
       started_at = COALESCE(render_jobs.started_at, NOW()),
       error_message = NULL`,
    jobId,
    isLandscape ? 'landscape' : 'vertical',
    blueprint.themeId,
    manifestJson,
    params.brandGroupId ?? null,
    `Finance ki files: ${blueprint.title}`
  );

  const warnings: string[] = [...preQa.warnings];
  let voiceProviderUsed = preferredProvider as string;
  let voiceName = preferredProvider === 'edge_neural_swara' ? 'hi-IN-SwaraNeural' : 'hi-IN-MadhurNeural';
  let fallbackUsed = false;

  const useCustomVoice = Boolean(params.customVoicePath && fs.existsSync(params.customVoicePath));
  const clipPaths: string[] = [];
  const chromePaths: string[] = [];
  const sceneVoiceDurations: number[] = [];
  const sceneTailPads: number[] = [];
  const sceneWordBoundaries: Array<{ boundaries: EdgeWordBoundary[]; leadingTrimSec: number }> = [];
  const sceneStarts: Array<{
    startSec: number;
    durationSec?: number;
    role: (typeof matchedScenes)[number]['role'];
    hookShift: boolean;
    audioCues?: (typeof matchedScenes)[number]['audioCues'];
  }> = [];
  const secondaryAssetsUsed = new Set<string>(usedAssetKeysForQa);

  try {
    // 1. Prepare continuous narration voice track (custom upload OR free Edge Hindi Neural)
    const continuousVoiceWav = path.join(workDir, 'voice_full.wav');
    let totalVoiceDur = 0;

    if (useCustomVoice && params.customVoicePath) {
      await masterVoiceToWav(params.customVoicePath, continuousVoiceWav);
      totalVoiceDur = (await probeAudioDurationSec(continuousVoiceWav)) || 30;
      voiceProviderUsed = 'custom_upload';
      voiceName = path.basename(params.customVoicePath);

      const weightSum = matchedScenes.reduce((acc, s) => acc + Math.max(3, s.durationSec || 7), 0);
      for (let i = 0; i < matchedScenes.length; i++) {
        const share = Math.max(3, matchedScenes[i].durationSec || 7) / weightSum;
        const baseDur = Math.max(2.2, totalVoiceDur * share);
        sceneVoiceDurations.push(baseDur);
        sceneTailPads.push(i === matchedScenes.length - 1 ? 0.24 : 0);
      }
      await db.run(`UPDATE render_jobs SET progress = 25 WHERE job_id = ?`, jobId);
    } else {
      const preRenderTtsCheck = await verifyCustomTtsReadyForRender(db, preferredProvider);
      if (!preRenderTtsCheck.ok && !preRenderTtsCheck.fallbackAllowed) {
        throw new Error(
          preRenderTtsCheck.error ||
            'Custom Hindi TTS API health check failed. Video render stopped because fallback to default voice is disabled.'
        );
      }

      const voiceSegments: string[] = [];
      let lockedEdgeVoice: 'hi-IN-MadhurNeural' | 'hi-IN-SwaraNeural' =
        preferredProvider === 'edge_neural_swara' ? 'hi-IN-SwaraNeural' : 'hi-IN-MadhurNeural';
      let skipMaya2ForJob = !preRenderTtsCheck.ok && preRenderTtsCheck.fallbackAllowed;
      if (skipMaya2ForJob && preRenderTtsCheck.warning) {
        fallbackUsed = true;
        warnings.push(preRenderTtsCheck.warning);
      }

      const synthBatchSize = isFastMode && preferredProvider !== 'maya2_tts' ? 3 : 1;
      const seenProviders = new Set<string>();
      for (let startIdx = 0; startIdx < matchedScenes.length; startIdx += synthBatchSize) {
        const endIdx = Math.min(matchedScenes.length, startIdx + synthBatchSize);
        const batchIndices = Array.from({ length: endIdx - startIdx }, (_, k) => startIdx + k);

        const batchResults = await Promise.all(
          batchIndices.map(async (i) => {
            const scene = matchedScenes[i];
            const spokenText = pickSceneNarration(scene, i);

            const synth = await synthesizeMbSceneVoice({
              text: spokenText,
              preferredProvider,
              role: scene.role,
              narrationStyle: params.narrationStyle,
              customStylePrompt: params.customStylePrompt,
              rateDeltaPct,
              pitchDeltaHz,
              ssmlEnabled,
              emphasisWords: scene.audioCues?.emphasisWords,
              episodeSeed,
              workDir,
              fileStem: `vox_${i}`,
              lockEdgeVoice: lockedEdgeVoice,
              allowGenderSwitch: false,
              skipMaya2: skipMaya2ForJob,
            });

            const isLastScene = i === matchedScenes.length - 1;
            const nextScene = !isLastScene ? matchedScenes[i + 1] : null;
            const beforeMajorBeat = nextScene?.role === 'twist' || nextScene?.role === 'reveal' || nextScene?.role === 'cta';
            const customHookPauseSec =
              i === 0 && typeof pauseAfterHookMs === 'number' && Number.isFinite(pauseAfterHookMs)
                ? Math.max(0.3, Math.min(2.2, pauseAfterHookMs / 1000))
                : null;
            const tailPadSec = isLastScene
              ? isFastMode
                ? 0.65
                : 1.0
              : Math.max(
                  xfadeDur + 0.16,
                  customHookPauseSec !== null
                    ? customHookPauseSec
                    : i === 0 || scene.role === 'reveal' || scene.role === 'twist' || beforeMajorBeat
                      ? isFastMode
                        ? 0.55
                        : 0.9
                      : Math.max(xfadeDur + 0.32, isFastMode ? 0.48 : 0.68)
                );
            const padWav = path.join(workDir, `pad_${i}.wav`);
            await createSilentStereoWav(padWav, tailPadSec);
            return { i, synth, tailPadSec, padWav };
          })
        );

        for (const { synth, tailPadSec, padWav } of batchResults) {
          if (synth.maya2Unavailable) skipMaya2ForJob = true;
          if (!lockedEdgeVoice && (synth.voiceName === 'hi-IN-MadhurNeural' || synth.voiceName === 'hi-IN-SwaraNeural')) {
            lockedEdgeVoice = synth.voiceName;
          }

          seenProviders.add(synth.providerUsed);
          voiceProviderUsed = synth.providerUsed;
          voiceName = synth.voiceName;
          if (synth.fallbackUsed) fallbackUsed = true;
          const synthWarnings = synth.warnings && synth.warnings.length > 0 ? synth.warnings : synth.warning ? [synth.warning] : [];
          for (const w of synthWarnings) {
            if (w && !warnings.includes(w)) warnings.push(w);
          }

          voiceSegments.push(synth.wavPath, padWav);
          sceneVoiceDurations.push(Math.max(1.5, synth.durationSec));
          sceneTailPads.push(tailPadSec);
          sceneWordBoundaries.push({
            boundaries: synth.wordBoundaries || [],
            leadingTrimSec: synth.leadingTrimSec || 0,
          });
        }

        const prog = computeRenderJobProgress('voice', endIdx, matchedScenes.length);
        await db.run(`UPDATE render_jobs SET progress = ? WHERE job_id = ?`, prog, jobId);
      }
      if (seenProviders.has('google_tts_fallback') && seenProviders.size > 1) {
        voiceProviderUsed = `${voiceProviderUsed}+google_tts_fallback`;
      } else if (seenProviders.has('silent_fallback')) {
        voiceProviderUsed = 'silent_fallback';
      }

      const voxConcatTxt = path.join(workDir, 'vox_concat.txt');
      fs.writeFileSync(
        voxConcatTxt,
        voiceSegments.map((p) => `file '${p.replace(/'/g, "'\\''")}'`).join('\n'),
        'utf-8'
      );
      await runFfmpeg(
        [
          '-y',
          '-v',
          'error',
          '-f',
          'concat',
          '-safe',
          '0',
          '-i',
          voxConcatTxt,
          '-c:a',
          'pcm_s16le',
          continuousVoiceWav,
        ],
        'voice_concat'
      );
      totalVoiceDur =
        (await probeAudioDurationSec(continuousVoiceWav)) ||
        sceneVoiceDurations.reduce((acc, d, idx) => acc + d + (sceneTailPads[idx] || 0), 0);
    }

    const xfadeSchedule = computeSceneXfadeSchedule({
      voiceDurationsSec: sceneVoiceDurations,
      tailPadsSec: sceneTailPads,
      xfadeDur,
      minClipDurSec: 2.2,
      fps,
    });

    // 2. Generate shared template atmospheric/texture/letterbox/scrim overlays for BOTH 1080p & 720p
    const theme = MB_MOOD_THEMES[params.blueprint.themeId] || MB_MOOD_THEMES.wallstreet_obsidian;
    const useEmbers = !isFastMode && template.useEmberParticles;
    const useTexture = template.textureMode !== 'none';
    const useLetterbox = template.frameMode === 'letterbox_239';
    const embersFarPath = path.join(workDir, 'embers_far.png');
    const embersNearPath = path.join(workDir, 'embers_near.png');
    const texturePath = path.join(workDir, 'texture.png');
    const letterboxPath = path.join(workDir, 'letterbox.png');
    const scrimPath = path.join(workDir, 'scrim.png');

    const sharedTasks: Promise<void>[] = [
      renderMbScrimOverlayPng(outW, outH).then((buf) => fs.writeFileSync(scrimPath, buf)),
    ];
    if (useTexture) {
      sharedTasks.push(
        renderMbTextureOverlayPng(outW, outH, template.textureMode, template.colorGrade.highlightColor, episodeSeed).then(
          (buf) => fs.writeFileSync(texturePath, buf)
        )
      );
    }
    if (useLetterbox) {
      sharedTasks.push(
        renderMbLetterboxOverlayPng(outW, outH).then((buf) => fs.writeFileSync(letterboxPath, buf))
      );
    }
    if (useEmbers) {
      sharedTasks.push(
        renderMbEmberTilePng(outW, outH, template.colorGrade.accentColor || theme.particleColor, 11, 'far').then((buf) =>
          fs.writeFileSync(embersFarPath, buf)
        ),
        renderMbEmberTilePng(outW, outH, template.colorGrade.highlightColor || theme.highlightColor, 29, 'near').then(
          (buf) => fs.writeFileSync(embersNearPath, buf)
        )
      );
    }
    await Promise.all(sharedTasks);

    // 3. Pre-resolve primary (Shot A) + secondary (Shot B) visual assets deterministically
    interface PreparedSceneAssets {
      primaryPath: string;
      secondaryPath: string | null;
      secondaryCrop: MBCropPreset;
    }
    const usedPrimaryPaths = new Set<string>();
    const usedShotPaths = new Set<string>();
    const preparedSceneAssets: PreparedSceneAssets[] = [];
    let builtinAssetScenes = 0;
    let customAssetScenes = 0;
    for (let i = 0; i < matchedScenes.length; i++) {
      const scene = matchedScenes[i];
      const sched = xfadeSchedule.items[i];
      const dur = sched.clipDurSec;
      const spokenSpan = Math.max(0.8, sceneVoiceDurations[i] || dur);
      const sceneTheme = scene.moodTheme || params.blueprint.themeId;

      let assetResolved =
        (scene.imageAssetId ? await resolveMbAssetDiskPath(db, scene.imageAssetId) : null) ||
        (scene.imageAssetKey ? await resolveMbAssetDiskPath(db, scene.imageAssetKey) : null);

      if (!assetResolved || assetResolved.record.assetKey.startsWith('fin_builtin_')) {
        throw new Error(
          `No custom/Flux visual image available on disk for scene ${i + 1}. Generate scene images first.`
        );
      }
      const isPrimaryGenerated = Boolean(scene.imageAssetKey?.startsWith('fin_gen_'));
      if (!isPrimaryGenerated && usedPrimaryPaths.has(assetResolved.filePath)) {
        let picked = false;
        const freshCandidates = allAssets.filter(
          (a) => a.assetKey !== scene.imageAssetKey && !secondaryAssetsUsed.has(a.assetKey)
        );
        for (const cand of freshCandidates) {
          const candResolved = await resolveMbAssetDiskPath(db, cand.id);
          if (candResolved && !usedPrimaryPaths.has(candResolved.filePath) && !usedShotPaths.has(candResolved.filePath)) {
            assetResolved = candResolved;
            secondaryAssetsUsed.add(cand.assetKey);
            picked = true;
            break;
          }
        }
        if (!picked) {
          for (const cand of allAssets) {
            if (cand.assetKey === scene.imageAssetKey) continue;
            const candResolved = await resolveMbAssetDiskPath(db, cand.id);
            if (candResolved && !usedPrimaryPaths.has(candResolved.filePath)) {
              assetResolved = candResolved;
              picked = true;
              break;
            }
          }
        }
      }
      usedPrimaryPaths.add(assetResolved.filePath);
      usedShotPaths.add(assetResolved.filePath);
      if (assetResolved.record.assetKey.startsWith('fin_builtin_')) builtinAssetScenes++;
      else customAssetScenes++;

      // Priority 1: Explicit Shot B (secondaryImageAssetId / secondaryImageAssetKey) — skip repeated stock image
      let secondaryAssetPath: string | null = null;
      let secondaryCrop: MBCropPreset =
        scene.secondaryCropPreset ||
        DISTINCT_CROP_CYCLE.find((c) => c !== scene.cropPreset) ||
        'closeup_top';

      const isPrimaryCustom = Boolean(
        assetResolved.record.scriptId || !assetResolved.record.assetKey.startsWith('fin_builtin_')
      );
      const explicitSecondary =
        (scene.secondaryImageAssetId ? await resolveMbAssetDiskPath(db, scene.secondaryImageAssetId) : null) ||
        (scene.secondaryImageAssetKey ? await resolveMbAssetDiskPath(db, scene.secondaryImageAssetKey) : null);
      const isExplicitSecondaryGenerated = Boolean(
        explicitSecondary &&
          (explicitSecondary.record.scriptId ||
            explicitSecondary.record.assetKey.startsWith('fin_gen_') ||
            !explicitSecondary.record.assetKey.startsWith('fin_builtin_'))
      );
      if (
        explicitSecondary &&
        explicitSecondary.filePath !== assetResolved.filePath &&
        (!isPrimaryCustom || isExplicitSecondaryGenerated) &&
        (isExplicitSecondaryGenerated || !usedShotPaths.has(explicitSecondary.filePath))
      ) {
        secondaryAssetPath = explicitSecondary.filePath;
        usedShotPaths.add(explicitSecondary.filePath);
      } else {
        // Priority 2: Auto sub-beat visual split from vault using ONLY unused distinct assets
        const shouldSplitVisual = spokenSpan > 6.0 && dur >= 6.8;
        if (shouldSplitVisual) {
          const spokenLineForScene = pickSceneNarration(scene, i);
          const sceneCombinedText = `${spokenLineForScene} ${scene.onScreenCaption || ''}`.trim();
          const primaryHero = (scene.characters || [])
            .map((c) => normalizeCharacterId(c) || c.trim().toLowerCase())
            .find(Boolean);
          const subPool = allAssets.filter((a) => {
            if (a.assetKey === scene.imageAssetKey) return false;
            if (secondaryAssetsUsed.has(a.assetKey)) return false;
            if (isPrimaryCustom && a.assetKey.startsWith('fin_builtin_')) return false;
            if (assetResolved.record.scriptId && a.scriptId && a.scriptId !== assetResolved.record.scriptId) {
              return false;
            }
            if (!isAssetSemanticallyAllowedForScene(a, primaryHero ? [primaryHero] : [], sceneCombinedText, blueprint.epic)) {
              return false;
            }
            if (!primaryHero) return true;
            const assetChars = a.characters.map((c) => normalizeCharacterId(c) || c.trim().toLowerCase());
            return assetChars.includes(primaryHero);
          });
          const altMatch =
            subPool.length > 0
              ? matchAssetForScene(
                  {
                    characters: primaryHero ? [primaryHero] : [],
                    epic: blueprint.epic,
                    moodTheme: sceneTheme,
                    shotType: scene.shotType,
                    sceneIndex: i + 1,
                    previousAssetKey: scene.imageAssetKey,
                    previousCropPreset: scene.cropPreset,
                    usedAssetKeys: secondaryAssetsUsed,
                    textContext: sceneCombinedText,
                  },
                  subPool
                )
              : null;
          if (altMatch && !altMatch.isFallback && altMatch.score >= 0) {
            const altResolved = await resolveMbAssetDiskPath(db, altMatch.asset.id);
            if (
              altResolved &&
              altResolved.filePath !== assetResolved.filePath &&
              !usedShotPaths.has(altResolved.filePath)
            ) {
              secondaryAssetPath = altResolved.filePath;
              secondaryCrop = altMatch.cropPreset;
              secondaryAssetsUsed.add(altMatch.asset.assetKey);
              usedShotPaths.add(altResolved.filePath);
            }
          }
        }
      }

      preparedSceneAssets.push({
        primaryPath: assetResolved.filePath,
        secondaryPath: dur >= 3.6 ? secondaryAssetPath : null,
        secondaryCrop,
      });
      sceneStarts.push({
        startSec: sched.voiceStartGlobalSec,
        durationSec: sched.clipDurSec,
        role: scene.role,
        hookShift: scene.hookShift,
        audioCues: scene.audioCues,
      });
    }

    const renderSceneClip = async (i: number): Promise<string> => {
      const scene = matchedScenes[i];
      const sched = xfadeSchedule.items[i];
      const prep = preparedSceneAssets[i];
      const spokenLineForScene = pickSceneNarration(scene, i);
      const shortCaption = pickSceneCaption(scene, i);

      const displayCaption = spokenLineForScene || shortCaption;
      const captionDiffers = hasDistinctSpokenVsCaption(spokenLineForScene, shortCaption);
      const useExpandedBeats = captionDiffers || displayCaption.split(/\s+/).filter(Boolean).length > 5;
      const baseHighlights =
        i === 0 && activeHook?.highlightWords?.length
          ? activeHook.highlightWords
          : scene.captionHighlightWords || [];
      const highlightWords = sanitizeHighlightWords([
        ...baseHighlights,
        ...(scene.audioCues?.emphasisWords || []),
      ]);
      // Keep Hindi videos strictly Devanagari (no leaked English sub-captions underneath).
      const bilingualSubLine: string | undefined = captionTrack === 'hi_only' ? undefined : undefined;

      const dur = sched.clipDurSec;
      const isFirstScene = i === 0;
      const isLastScene = i === matchedScenes.length - 1;
      const spokenSpan = Math.max(0.8, sceneVoiceDurations[i] || dur);
      const sceneTheme = scene.moodTheme || blueprint.themeId;
      const isHook = isFirstScene || scene.role === 'hook';
      const isHeroAccent = isHook || scene.role === 'reveal' || scene.role === 'twist';

      const useSplitVisual = Boolean(prep.secondaryPath);
      const secondaryAssetPath = prep.secondaryPath;
      const secondaryCrop = prep.secondaryCrop;

      const artPath = path.join(workDir, `art_${i}.png`);
      const artBPath = path.join(workDir, `art_${i}_b.png`);
      const chromePath = path.join(workDir, `chrome_${i}.png`);
      const ltPath = path.join(workDir, `lt_${i}.png`);
      const dgPath = path.join(workDir, `dg_${i}.png`);
      const chapPath = path.join(workDir, `chap_${i}.png`);
      const hasLowerThird = Boolean(scene.overlays?.lowerThirds?.title);
      const hasDataGraphic = Boolean(scene.overlays?.dataGraphic?.dataPoints?.length);
      const hasChapterCard = template.showChapterIntroCard && i > 0 && dur >= 9.0;

      const dynamicMaxBeats = Math.max(useExpandedBeats ? 14 : 6, Math.min(64, Math.ceil(spokenSpan / 2.2) + 2));
      const captionBeats = splitCaptionIntoBeats(displayCaption, isLandscape ? 7 : 5, dynamicMaxBeats);
      const effectiveBeats = captionBeats.length > 0 ? captionBeats : [displayCaption || ' '];
      const realFacts = Array.isArray(blueprint.realFacts) ? blueprint.realFacts : [];
      const candidateFact =
        isLandscape && realFacts.length > 0 && i >= 1 && i <= realFacts.length && scene.role !== 'cta'
          ? realFacts[(i - 1) % realFacts.length]
          : undefined;
      const factCallout =
        !hasLowerThird && candidateFact && (isHinglish || /[\u0900-\u097F]/.test(candidateFact))
          ? candidateFact
          : undefined;

      const framedWindow = getMbFramedPhotoWindow(template.frameMode, outW, outH);
      const useLockedWindowMotion = Boolean(framedWindow) && !isFastMode;
      const winAPath = path.join(workDir, `win_${i}_a.png`);
      const winBPath = path.join(workDir, `win_${i}_b.png`);
      const oversampleVal = isFastMode ? 1.0 : isLandscape ? 1.12 : 1.18;
      const bgOversample = useLockedWindowMotion ? 1.0 : oversampleVal;

      // Extract concise per-scene takeaway & headline stat for editorial split cards
      const sceneStatMatch = (spokenLineForScene || shortCaption || '').match(
        /(₹[\d,]+(?:\s*(?:करोड़|लाख|हज़ार))?|[\d]+(?:\.[\d]+)?%|\b(?:18|19|20)\d{2}\b|\$[\d,]+(?:\s*(?:B|M|billion|million))?)/iu
      );
      const sceneHighlightStat =
        scene.overlays?.lowerThirds?.subtitle?.trim() ||
        (sceneStatMatch ? sceneStatMatch[1].trim() : undefined);
      const sceneTakeawayRaw =
        factCallout ||
        (scene.onScreenCaption && scene.onScreenCaption.trim().length > 10 ? scene.onScreenCaption.trim() : '') ||
        spokenLineForScene.split(/[।!?]/)[0]?.trim() ||
        '';
      const sceneTakeaway = sceneTakeawayRaw.slice(0, 125) || undefined;

      const renderPromises: Promise<Buffer>[] = [
        renderMbArtBackdropPng({
          assetPath: prep.primaryPath,
          cropPreset: scene.cropPreset,
          moodTheme: sceneTheme,
          width: outW,
          height: outH,
          oversample: bgOversample,
          vignetteOpacity: epVignetteOpacity,
          contrastSlope: epContrastSlope,
          template,
          includeLetterboxBars: false, // Locked razor-sharp bars composited post-motion
        }),
        renderMbChromeOverlayPng({
          sceneIndex: i,
          role: scene.role,
          epic: params.blueprint.epic,
          pillar: params.blueprint.pillar,
          themeId: sceneTheme,
          sceneCount: matchedScenes.length,
          language: params.blueprint.language || 'hi',
          sourceType: params.blueprint.sourceType,
          sourceRef: params.blueprint.sourceRef,
          yearTag: params.blueprint.yearTag,
          sceneLabel: scene.label,
          factCallout,
          sceneTakeaway,
          sceneHighlightStat,
          overlays: scene.overlays,
          width: outW,
          height: outH,
          brandWordmark: params.brandWordmark,
          brandHandle: params.brandHandle,
          includeScrims: false,
          includeProgressBar: false,
          excludeLowerThird: hasLowerThird,
          excludeDataGraphic: hasDataGraphic,
          hudVariant,
          template,
          episodeSeed,
        }),
      ];
      let artBPromiseIdx = -1;
      if (useSplitVisual && secondaryAssetPath) {
        artBPromiseIdx = renderPromises.length;
        renderPromises.push(
          renderMbArtBackdropPng({
            assetPath: secondaryAssetPath,
            cropPreset: secondaryCrop,
            moodTheme: sceneTheme,
            width: outW,
            height: outH,
            oversample: bgOversample,
            vignetteOpacity: epVignetteOpacity,
            contrastSlope: epContrastSlope,
            template,
            includeLetterboxBars: false,
          })
        );
      }
      let winAPromiseIdx = -1;
      let winBPromiseIdx = -1;
      if (useLockedWindowMotion && framedWindow) {
        winAPromiseIdx = renderPromises.length;
        renderPromises.push(
          renderMbArtBackdropPng({
            assetPath: prep.primaryPath,
            cropPreset: scene.cropPreset,
            moodTheme: sceneTheme,
            width: framedWindow.w,
            height: framedWindow.h,
            oversample: oversampleVal,
            vignetteOpacity: epVignetteOpacity,
            contrastSlope: epContrastSlope,
            template,
            photoOnly: true,
          })
        );
        if (useSplitVisual && secondaryAssetPath) {
          winBPromiseIdx = renderPromises.length;
          renderPromises.push(
            renderMbArtBackdropPng({
              assetPath: secondaryAssetPath,
              cropPreset: secondaryCrop,
              moodTheme: sceneTheme,
              width: framedWindow.w,
              height: framedWindow.h,
              oversample: oversampleVal,
              vignetteOpacity: epVignetteOpacity,
              contrastSlope: epContrastSlope,
              template,
              photoOnly: true,
            })
          );
        }
      }
      let ltPromiseIdx = -1;
      if (hasLowerThird && scene.overlays?.lowerThirds) {
        ltPromiseIdx = renderPromises.length;
        renderPromises.push(
          renderMbLowerThirdPng({
            lowerThird: scene.overlays.lowerThirds,
            themeId: sceneTheme,
            hudVariant,
            template,
            width: outW,
            height: outH,
          })
        );
      }
      let dgPromiseIdx = -1;
      if (hasDataGraphic && scene.overlays?.dataGraphic) {
        dgPromiseIdx = renderPromises.length;
        renderPromises.push(
          renderMbDataGraphicPng({
            dataGraphic: scene.overlays.dataGraphic,
            themeId: sceneTheme,
            template,
            position: template.dataGraphicPosition,
            width: outW,
            height: outH,
          })
        );
      }
      let chapPromiseIdx = -1;
      if (hasChapterCard) {
        chapPromiseIdx = renderPromises.length;
        renderPromises.push(
          renderMbChapterCardPng({
            chapterNum: i + 1,
            label: blueprint.chapters?.[i] || scene.label || `Part ${i + 1}`,
            yearTag: params.blueprint.yearTag,
            language: params.blueprint.language || 'hi',
            role: scene.role,
            themeId: sceneTheme,
            template,
            width: outW,
            height: outH,
          })
        );
      }

      const beatStartPromiseIdx = renderPromises.length;
      effectiveBeats.forEach((beatText, bi) => {
        renderPromises.push(
          renderMbCaptionBeatPng({
            text: beatText,
            secondarySubCaption: bi === 0 ? bilingualSubLine : undefined,
            highlightWords: highlightWords || [],
            themeId: sceneTheme,
            isHook,
            captionStyle: template.captionStyle,
            frameMode: template.frameMode,
            accentColor: template.colorGrade.accentColor,
            highlightColor: template.colorGrade.highlightColor,
            width: outW,
            height: outH,
          })
        );
      });

      const renderedBuffers = await Promise.all(renderPromises);
      fs.writeFileSync(artPath, renderedBuffers[0]);
      fs.writeFileSync(chromePath, renderedBuffers[1]);
      if (artBPromiseIdx >= 0) fs.writeFileSync(artBPath, renderedBuffers[artBPromiseIdx]);
      if (winAPromiseIdx >= 0) fs.writeFileSync(winAPath, renderedBuffers[winAPromiseIdx]);
      if (winBPromiseIdx >= 0) fs.writeFileSync(winBPath, renderedBuffers[winBPromiseIdx]);
      if (ltPromiseIdx >= 0) fs.writeFileSync(ltPath, renderedBuffers[ltPromiseIdx]);
      if (dgPromiseIdx >= 0) fs.writeFileSync(dgPath, renderedBuffers[dgPromiseIdx]);
      if (chapPromiseIdx >= 0) fs.writeFileSync(chapPath, renderedBuffers[chapPromiseIdx]);

      const beatPaths: string[] = [];
      renderedBuffers.slice(beatStartPromiseIdx).forEach((buf, bi) => {
        const bp = path.join(workDir, `cap_${i}_${bi}.png`);
        fs.writeFileSync(bp, buf);
        beatPaths.push(bp);
      });

      const clipPath = path.join(workDir, `clip_${i}.mp4`);
      const sceneFrames = Math.max(fps * 2, Math.round(dur * fps));
      const loopTail = buildStaticLoopFilter(sceneFrames, fps);

      const textStart = sched.textStartSec;
      const textEnd = sched.textEndSec;

      const sceneInputs: string[] = [];
      let nextInputIdx = 0;
      const pushInput = (p: string): number => {
        sceneInputs.push('-framerate', String(fps), '-i', p);
        return nextInputIdx++;
      };

      const artIdx = pushInput(artPath);
      const emFarIdx = useEmbers ? pushInput(embersFarPath) : -1;
      const emNearIdx = useEmbers ? pushInput(embersNearPath) : -1;
      const texIdx = useTexture ? pushInput(texturePath) : -1;
      const scrimIdx = pushInput(scrimPath);
      const lbIdx = useLetterbox ? pushInput(letterboxPath) : -1;
      chromePaths[i] = chromePath;
      const artBIdx = useSplitVisual ? pushInput(artBPath) : -1;
      const winAIdx = winAPromiseIdx >= 0 ? pushInput(winAPath) : -1;
      const winBIdx = winBPromiseIdx >= 0 ? pushInput(winBPath) : -1;
      const dgIdx = hasDataGraphic ? pushInput(dgPath) : -1;
      const ltIdx = hasLowerThird ? pushInput(ltPath) : -1;
      const beatInputIndices = beatPaths.map((bp) => pushInput(bp));
      const chapIdx = hasChapterCard ? pushInput(chapPath) : -1;

      const filterParts: string[] = [];
      const motionPool = template.rhythm.motionPool;
      const primaryMotion: MBCameraMotion =
        motionPool && motionPool.length > 0
          ? motionPool[(episodeSeed + i) % motionPool.length]
          : scene.cameraMotion;
      const splitRatio = Math.max(0.30, Math.min(0.70, template.rhythm.shotBSplitRatio || 0.50));

      if (useLockedWindowMotion && framedWindow && winAIdx >= 0) {
        const lockedBgFilter = buildFastStaticFrameFilter(dur, fps, { width: outW, height: outH });
        if (useSplitVisual && winBIdx >= 0 && artBIdx >= 0) {
          const subXfadeFrames = Math.max(4, Math.min(18, Math.round(fps * template.rhythm.xfadeDurationSec)));
          const subXfade = subXfadeFrames / fps;
          const shotAFrames = Math.max(subXfadeFrames + fps, Math.round(sceneFrames * splitRatio + subXfadeFrames * 0.5));
          const shotBFrames = Math.max(subXfadeFrames + fps, sceneFrames - shotAFrames + subXfadeFrames);
          const shotADur = shotAFrames / fps;
          const shotBDur = shotBFrames / fps;
          const shotBOffset = (shotAFrames - subXfadeFrames) / fps;
          const altMotion = ALT_CAMERA_MOTION[primaryMotion] || 'pan_right';
          const motionWinA = buildSmoothSubpixelKenBurnsFilter(primaryMotion, shotADur, fps, {
            width: framedWindow.w,
            height: framedWindow.h,
          });
          const motionWinB = buildSmoothSubpixelKenBurnsFilter(altMotion, shotBDur, fps, {
            width: framedWindow.w,
            height: framedWindow.h,
          });
          const subTrans =
            template.rhythm.transitionPool[(episodeSeed + i + 1) % template.rhythm.transitionPool.length] || 'fade';
          const bgAFilter = buildFastStaticFrameFilter(shotADur, fps, { width: outW, height: outH });
          const bgBFilter = buildFastStaticFrameFilter(shotBDur, fps, { width: outW, height: outH });
          filterParts.push(
            `[${artIdx}:v]${bgAFilter},format=yuv420p[bg_a]`,
            `[${artBIdx}:v]${bgBFilter},format=yuv420p[bg_b]`,
            `[bg_a][bg_b]xfade=transition=fade:duration=${subXfade.toFixed(6)}:offset=${shotBOffset.toFixed(6)},settb=1/${fps},fps=${fps}[locked_bg]`,
            `[${winAIdx}:v]${motionWinA},format=yuv420p[win_a]`,
            `[${winBIdx}:v]${motionWinB},format=yuv420p[win_b]`,
            `[win_a][win_b]xfade=transition=${subTrans}:duration=${subXfade.toFixed(6)}:offset=${shotBOffset.toFixed(6)},settb=1/${fps},fps=${fps}[win_kb]`,
            `[locked_bg][win_kb]overlay=x=${framedWindow.x}:y=${framedWindow.y}:shortest=1[scene_kb_raw]`
          );
        } else {
          const motionWin = buildSmoothSubpixelKenBurnsFilter(primaryMotion, dur, fps, {
            width: framedWindow.w,
            height: framedWindow.h,
          });
          filterParts.push(
            `[${artIdx}:v]${lockedBgFilter},format=yuv420p[locked_bg]`,
            `[${winAIdx}:v]${motionWin},format=yuv420p[win_kb]`,
            `[locked_bg][win_kb]overlay=x=${framedWindow.x}:y=${framedWindow.y}:shortest=1[scene_kb_raw]`
          );
        }
      } else if (useSplitVisual && artBIdx >= 0) {
        const subXfadeFrames = Math.max(4, Math.min(18, Math.round(fps * template.rhythm.xfadeDurationSec)));
        const subXfade = subXfadeFrames / fps;
        const shotAFrames = Math.max(subXfadeFrames + fps, Math.round(sceneFrames * splitRatio + subXfadeFrames * 0.5));
        const shotBFrames = Math.max(subXfadeFrames + fps, sceneFrames - shotAFrames + subXfadeFrames);
        const shotADur = shotAFrames / fps;
        const shotBDur = shotBFrames / fps;
        const shotBOffset = (shotAFrames - subXfadeFrames) / fps;
        const altMotion = ALT_CAMERA_MOTION[primaryMotion] || 'pan_right';
        const motionA = isFastMode
          ? buildFastStaticFrameFilter(shotADur, fps, { width: outW, height: outH })
          : buildSmoothSubpixelKenBurnsFilter(primaryMotion, shotADur, fps, { width: outW, height: outH });
        const motionB = isFastMode
          ? buildFastStaticFrameFilter(shotBDur, fps, { width: outW, height: outH })
          : buildSmoothSubpixelKenBurnsFilter(altMotion, shotBDur, fps, { width: outW, height: outH });
        const subTrans =
          template.rhythm.transitionPool[(episodeSeed + i + 1) % template.rhythm.transitionPool.length] || 'fade';

        filterParts.push(
          `[${artIdx}:v]${motionA},format=yuv420p[shot_a]`,
          `[${artBIdx}:v]${motionB},format=yuv420p[shot_b]`,
          `[shot_a][shot_b]xfade=transition=${subTrans}:duration=${subXfade.toFixed(6)}:offset=${shotBOffset.toFixed(6)},settb=1/${fps},fps=${fps}[scene_kb_raw]`
        );
      } else {
        const motion = isFastMode
          ? buildFastStaticFrameFilter(dur, fps, { width: outW, height: outH })
          : buildSmoothSubpixelKenBurnsFilter(primaryMotion, dur, fps, { width: outW, height: outH });
        filterParts.push(`[${artIdx}:v]${motion},format=yuv420p[scene_kb_raw]`);
      }

      const grainStrength = Math.max(0, Math.min(12, Math.round(template.colorGrade.grainStrength || 0)));
      if (grainStrength > 0) {
        filterParts.push(`[scene_kb_raw]noise=alls=${grainStrength}:allf=t+u[scene_kb]`);
      } else {
        filterParts.push(`[scene_kb_raw]null[scene_kb]`);
      }

      let baseLabel = '[scene_kb]';
      if (useEmbers && emFarIdx >= 0 && emNearIdx >= 0) {
        filterParts.push(
          `[${emFarIdx}:v]format=yuva420p,colorchannelmixer=aa=${epEmberFarAlpha},${loopTail}[em_far]`,
          `${baseLabel}[em_far]overlay=0:0:shortest=1[with_far]`,
          `[${emNearIdx}:v]format=yuva420p,colorchannelmixer=aa=${epEmberNearAlpha},${loopTail}[em_near]`,
          `[with_far][em_near]overlay=0:0:shortest=1[with_near]`
        );
        baseLabel = '[with_near]';
      }
      if (useTexture && texIdx >= 0) {
        const texAlpha =
          template.textureMode === 'warm_leak'
            ? isHeroAccent ? '0.32' : '0.18'
            : template.textureMode === 'halftone_grid'
              ? '0.88'
              : '0.78';
        filterParts.push(
          `[${texIdx}:v]format=yuva420p,colorchannelmixer=aa=${texAlpha},${loopTail}[tex_ov]`,
          `${baseLabel}[tex_ov]overlay=0:0:shortest=1[with_tex]`
        );
        baseLabel = '[with_tex]';
      }
      filterParts.push(
        `[${scrimIdx}:v]format=yuva420p,${loopTail}[scrim]`,
        `${baseLabel}[scrim]overlay=0:0:shortest=1[with_scrim]`
      );
      baseLabel = '[with_scrim]';

      if (useLetterbox && lbIdx >= 0) {
        filterParts.push(
          `[${lbIdx}:v]format=yuva420p,${loopTail}[lb_ov]`,
          `${baseLabel}[lb_ov]overlay=0:0:shortest=1[with_lb]`
        );
        baseLabel = '[with_lb]';
      }

      // Persistent HUD chrome is composited AFTER xfade in the final join pass so chapter badges
      // hard-swap cleanly without overlapping double text during transitions.
      let currentLabel = baseLabel;

      const slidePx = Math.round(outW * 0.055);
      const slideInSec = 0.30;
      const slideOutSec = 0.24;

      // On the final scene, exit overlays and captions at least 0.42s before textEnd so they clear cleanly
      // before the 0.35s crossfade into the Outro / CTA End Card (prevents subtitle-over-disclaimer overlap).
      const sceneTailCutoff = isLastScene
        ? Math.max(textStart + 0.4, Math.min(textEnd, textEnd - 0.42))
        : textEnd;

      if (hasDataGraphic && dgIdx >= 0) {
        const dgStart = Math.min(Math.max(textStart, sceneTailCutoff - 1.2), textStart + (hasChapterCard ? 1.7 : 0.45));
        const dgDurTarget = Math.max(2.5, Math.min(9, template.dataGraphicDurationSec || 6.5));
        const dgEnd = Math.min(sceneTailCutoff, dgStart + dgDurTarget);
        const dgDur = Math.max(0.6, dgEnd - dgStart);
        const dgFrames = Math.max(2, Math.round(dgDur * fps) + 2);
        const dgSign = template.dataGraphicPosition === 'top_left' ? -1 : 1;
        const dgX = `if(lt(t-${dgStart.toFixed(3)},${slideInSec}),${dgSign * slidePx}*(1-(t-${dgStart.toFixed(3)})/${slideInSec}),if(gt(t,${(dgEnd - slideOutSec).toFixed(3)}),${dgSign * slidePx}*(t-${(dgEnd - slideOutSec).toFixed(3)})/${slideOutSec},0))`;
        filterParts.push(
          `[${dgIdx}:v]format=yuva420p,${buildStaticLoopFilter(dgFrames, fps)},fade=t=in:st=0:d=0.18:alpha=1,fade=t=out:st=${Math.max(0.2, dgDur - 0.22).toFixed(2)}:d=0.20:alpha=1,setpts=PTS+${dgStart.toFixed(3)}/TB[ov_dg]`,
          `${currentLabel}[ov_dg]overlay=x='${dgX}':y=0:eval=frame:enable='between(t,${dgStart.toFixed(3)},${dgEnd.toFixed(3)})':eof_action=pass[with_dg]`
        );
        currentLabel = '[with_dg]';
      }

      if (hasLowerThird && ltIdx >= 0 && scene.overlays?.lowerThirds) {
        const ltSpec = scene.overlays.lowerThirds;
        const reqStart = Math.max(hasChapterCard ? 1.65 : 0, Number(ltSpec.startSec ?? 0));
        const reqDur = Math.max(1.2, Math.min(12, Number(ltSpec.durationSec ?? template.lowerThirdDurationSec ?? 5.5)));
        const ltStart = Math.min(Math.max(textStart, sceneTailCutoff - 0.8), textStart + reqStart);
        const ltEnd = Math.min(sceneTailCutoff, ltStart + reqDur);
        const ltDur = Math.max(0.5, ltEnd - ltStart);
        const ltFrames = Math.max(2, Math.round(ltDur * fps) + 2);
        const ltX = `if(lt(t-${ltStart.toFixed(3)},${slideInSec}),-${slidePx}*(1-(t-${ltStart.toFixed(3)})/${slideInSec}),if(gt(t,${(ltEnd - slideOutSec).toFixed(3)}),-${slidePx}*(t-${(ltEnd - slideOutSec).toFixed(3)})/${slideOutSec},0))`;
        filterParts.push(
          `[${ltIdx}:v]format=yuva420p,${buildStaticLoopFilter(ltFrames, fps)},fade=t=in:st=0:d=0.16:alpha=1,fade=t=out:st=${Math.max(0.18, ltDur - 0.18).toFixed(2)}:d=0.16:alpha=1,setpts=PTS+${ltStart.toFixed(3)}/TB[ov_lt]`,
          `${currentLabel}[ov_lt]overlay=x='${ltX}':y=0:eval=frame:enable='between(t,${ltStart.toFixed(3)},${ltEnd.toFixed(3)})':eof_action=pass[with_lt]`
        );
        currentLabel = '[with_lt]';
      }

      const beatCursorStart = textStart;
      const capShowStart = hasChapterCard ? textStart + 1.40 : beatCursorStart;
      // Keep the final caption visible through brief end-of-scene breathing room while clearing before outro fade
      const rawCapWindowEnd = Math.max(beatCursorStart + 0.5, textStart + spokenSpan + 0.25);
      const capWindowEnd = Math.min(sceneTailCutoff, sceneTailCutoff - rawCapWindowEnd <= 0.85 ? sceneTailCutoff : rawCapWindowEnd);
      const wbMeta = sceneWordBoundaries[i];
      const beatTimings = alignCaptionBeatsToWordBoundaries(
        effectiveBeats,
        wbMeta?.boundaries,
        beatCursorStart,
        capWindowEnd,
        wbMeta?.leadingTrimSec || 0
      );

      let prevBeatEndFrame = -1;
      let renderedBeatCount = 0;
      const windowEndFrame = Math.max(1, Math.round(capWindowEnd * fps));
      beatInputIndices.forEach((inputIdx, bi) => {
        const isLastBeat = bi === beatInputIndices.length - 1;
        const timing = beatTimings[bi] || { startSec: beatCursorStart, endSec: capWindowEnd };
        const rawEndSec = isLastBeat
          ? capWindowEnd
          : beatTimings[bi + 1]?.startSec && beatTimings[bi + 1].startSec > timing.startSec + 0.2
            ? beatTimings[bi + 1].startSec
            : timing.endSec;
        // Skip earlier beats that finish completely before the opaque chapter card exits; never drop the final beat
        if (hasChapterCard && !isLastBeat && rawEndSec <= capShowStart + 0.12) {
          return;
        }
        const effectiveStartSec = renderedBeatCount === 0 ? capShowStart : Math.max(capShowStart, timing.startSec);
        const startFrame = prevBeatEndFrame >= 0
          ? prevBeatEndFrame
          : Math.max(0, Math.round(effectiveStartSec * fps));
        const rawEndFrame = isLastBeat
          ? windowEndFrame
          : Math.round(rawEndSec * fps);
        const endFrame = isLastBeat
          ? Math.max(startFrame + Math.ceil(0.2 * fps), windowEndFrame)
          : Math.max(startFrame + Math.ceil(0.2 * fps), Math.min(windowEndFrame, rawEndFrame));
        prevBeatEndFrame = endFrame;
        const bStart = startFrame / fps;
        const bEnd = endFrame / fps;
        const bDur = Math.max(0.2, bEnd - bStart);
        const bFrames = Math.max(2, endFrame - startFrame + 2);
        // Only softly fade the very first appearance of a scene caption and the final exit;
        // zero fade-to-alpha-0 dips between consecutive beats prevents blank caption frames.
        const isFirstRendered = renderedBeatCount === 0;
        const fadeIn = isFirstRendered && !isFirstScene ? Math.min(0.08, bDur * 0.15) : 0;
        const fadeOut = isLastBeat ? Math.min(0.08, bDur * 0.12) : 0;
        const ovLbl = `[ov_cap_${bi}]`;
        const isFinalOverlay = isLastBeat && !hasChapterCard;
        const nextLbl = isFinalOverlay ? '[outv]' : `[with_cap_${bi}]`;
        const fadeChain = [
          ...(fadeIn > 0 ? [`fade=t=in:st=0:d=${fadeIn.toFixed(3)}:alpha=1`] : []),
          ...(fadeOut > 0 ? [`fade=t=out:st=${Math.max(0.04, bDur - fadeOut).toFixed(3)}:d=${fadeOut.toFixed(3)}:alpha=1`] : []),
        ];
        // For intermediate beats, end window at exact bEnd so next beat takes over on the very next frame with zero gap
        const enableEnd = isLastBeat ? Math.max(bStart + 0.05, bEnd) : Math.max(bStart + 0.05, bEnd - 0.0005);

        filterParts.push(
          `[${inputIdx}:v]format=yuva420p,${buildStaticLoopFilter(bFrames, fps)}${fadeChain.length ? `,${fadeChain.join(',')}` : ''},setpts=PTS+${bStart.toFixed(6)}/TB${ovLbl}`,
          `${currentLabel}${ovLbl}overlay=0:0:enable='between(t,${Math.max(0, bStart - 0.0005).toFixed(6)},${enableEnd.toFixed(6)})':eof_action=pass${isFinalOverlay ? ',format=yuv420p' : ''}${nextLbl}`
        );
        currentLabel = nextLbl;
        renderedBeatCount++;
      });

      if (hasChapterCard && chapIdx >= 0) {
        const cStart = textStart;
        const cDur = 1.55;
        const cEnd = Math.min(textEnd, cStart + cDur);
        const cFrames = Math.max(2, Math.round(Math.max(0.6, cEnd - cStart) * fps) + 2);
        filterParts.push(
          `[${chapIdx}:v]format=yuva420p,${buildStaticLoopFilter(cFrames, fps)},fade=t=in:st=0:d=0.14:alpha=1,fade=t=out:st=${Math.max(0.2, cEnd - cStart - 0.24).toFixed(2)}:d=0.22:alpha=1,setpts=PTS+${cStart.toFixed(3)}/TB[ov_chap]`,
          `${currentLabel}[ov_chap]overlay=0:0:enable='between(t,${cStart.toFixed(3)},${cEnd.toFixed(3)})':eof_action=pass,format=yuv420p[outv]`
        );
      }

      await runFfmpeg(
        [
          '-y',
          '-v',
          'error',
          '-threads',
          isFastMode ? '2' : '0',
          ...sceneInputs,
          '-filter_complex',
          filterParts.join(';'),
          '-map',
          '[outv]',
          '-c:v',
          'libx264',
          '-preset',
          'veryfast',
          '-crf',
          isFastMode ? '21' : '12',
          '-bf',
          '0',
          '-x264-params',
          isFastMode ? 'weightp=0:no-scenecut=1' : 'weightp=0',
          ...(isFastMode ? ['-profile:v', 'main', '-level', '4.1', '-maxrate', '3500k', '-bufsize', '7M'] : []),
          '-pix_fmt',
          'yuv420p',
          '-colorspace',
          'bt709',
          '-color_primaries',
          'bt709',
          '-color_trc',
          'bt709',
          '-color_range',
          'tv',
          '-r',
          String(fps),
          '-vsync',
          'cfr',
          '-t',
          (sceneFrames / fps).toFixed(6),
          '-an',
          clipPath,
        ],
        `scene_${i + 1}`
      );

      for (const tmpImg of [
        artPath,
        artBPath,
        ...(hasLowerThird ? [ltPath] : []),
        ...(hasDataGraphic ? [dgPath] : []),
        ...(hasChapterCard ? [chapPath] : []),
        ...beatPaths,
      ]) {
        try {
          if (fs.existsSync(tmpImg)) fs.unlinkSync(tmpImg);
        } catch {
          // ignore per-scene cleanup error
        }
      }

      return clipPath;
    };

    const sceneConcurrency = isFastMode || is720Cinema ? 2 : 1;
    let scenesDone = 0;
    for (let startIdx = 0; startIdx < matchedScenes.length; startIdx += sceneConcurrency) {
      const endIdx = Math.min(matchedScenes.length, startIdx + sceneConcurrency);
      const batchIndices = Array.from({ length: endIdx - startIdx }, (_, k) => startIdx + k);
      const paths = await Promise.all(batchIndices.map((idx) => renderSceneClip(idx)));
      clipPaths.push(...paths);
      scenesDone = endIdx;
      const prog = computeRenderJobProgress('scene', scenesDone, matchedScenes.length);
      await db.run(`UPDATE render_jobs SET progress = ? WHERE job_id = ?`, prog, jobId);
    }

    // 4. Chain template-driven FFmpeg xfade transitions + progress bar style in BOTH 1080p & 720p.
    //    For long documentaries (>10 clips), pre-merge in batches of 10 so FFmpeg stays well within container RAM.
    const videoOnlyPath = path.join(workDir, 'video_composited.mp4');
    const estTotalDur = Math.max(2, xfadeSchedule.totalVisualDurSec);
    const hexColor = (template.colorGrade.highlightColor || theme.highlightColor || '#FBBF24').replace('#', '0x');
    const progBarStyle = template.progressBarStyle;
    const progBarH = progBarStyle === 'bottom_thin'
      ? Math.max(3, Math.round(outH * 0.004))
      : Math.max(3, Math.round(outH * 0.0042));
    const progBarY = progBarStyle === 'bottom_thin' ? outH - progBarH : 0;

    const runXfadeChainBatch = async (
      clips: string[],
      transitions: string[],
      durationsSec: number[],
      outFile: string,
      batchLabel: string,
      withProgressBar: boolean
    ): Promise<void> => {
      const renderBar = withProgressBar && progBarStyle !== 'none';
      const validHudEntries = withProgressBar
        ? chromePaths
            .map((p, idx) => ({ path: p, idx }))
            .filter((e) => Boolean(e.path && fs.existsSync(e.path)))
        : [];
      const joinInputs = [
        ...clips.flatMap((p) => ['-i', p]),
        ...validHudEntries.flatMap((e) => ['-i', e.path]),
        ...(renderBar
          ? [
              '-f', 'lavfi', '-i', `color=c=black@0.35:s=${outW}x${progBarH}:r=${fps}:d=${(estTotalDur + 2).toFixed(2)},format=rgba`,
              '-f', 'lavfi', '-i', `color=c=${hexColor}@0.96:s=${outW}x${progBarH}:r=${fps}:d=${(estTotalDur + 2).toFixed(2)},format=rgba`,
            ]
          : []),
      ];
      const joinParts: string[] = [];
      let joinedLabel = '[0:v]';
      let accDur = durationsSec[0];

      if (clips.length > 1) {
        for (let i = 1; i < clips.length; i++) {
          const rawTrans = transitions[i] || 'fade';
          const trans = rawTrans === 'dissolve' || rawTrans === 'fadegrays' ? 'fade' : rawTrans;
          const outLabel = i === clips.length - 1 ? '[vjoined]' : `[v${i}]`;
          const rawOffset = Math.max(0.1, accDur - xfadeDur);
          const offset = Math.round(rawOffset * fps) / fps;
          joinParts.push(
            `${joinedLabel}[${i}:v]xfade=transition=${trans}:duration=${xfadeDur.toFixed(6)}:offset=${offset.toFixed(6)}${outLabel}`
          );
          joinedLabel = outLabel;
          accDur = offset + Math.round(durationsSec[i] * fps) / fps;
        }
      }

      // Composite persistent HUD chrome cleanly AFTER xfade with hard-swapped non-overlapping windows
      if (validHudEntries.length > 0) {
        validHudEntries.forEach((entry, hudPos) => {
          const inIdx = clips.length + hudPos;
          const schedItem = xfadeSchedule.items[entry.idx];
          const nextItem = xfadeSchedule.items[entry.idx + 1];
          const startSec = entry.idx === 0 ? 0 : Math.max(0, schedItem?.voiceStartGlobalSec ?? 0);
          const endSec = nextItem
            ? Math.max(startSec + 0.1, nextItem.voiceStartGlobalSec - 0.002)
            : estTotalDur + 2;
          const outLbl = `[vhud_${hudPos}]`;
          joinParts.push(
            `${joinedLabel}[${inIdx}:v]overlay=0:0:enable='between(t,${startSec.toFixed(3)},${endSec.toFixed(3)})':eof_action=repeat${outLbl}`
          );
          joinedLabel = outLbl;
        });
      }

      if (renderBar) {
        const trackIdx = clips.length + validHudEntries.length;
        const fillIdx = trackIdx + 1;
        joinParts.push(
          `${joinedLabel}[${trackIdx}:v]overlay=0:${progBarY}:shortest=1[v_track]`,
          `[v_track][${fillIdx}:v]overlay=x='-${outW}+${outW}*min(1,t/${estTotalDur.toFixed(3)})':y=${progBarY}:shortest=1,setsar=1,format=yuv420p[vfinal]`
        );
      } else {
        joinParts.push(`${joinedLabel}setsar=1,format=yuv420p[vfinal]`);
      }

      const isFinalPass = withProgressBar;
      await runFfmpeg(
        [
          '-y',
          '-v',
          'error',
          '-threads',
          '0',
          ...joinInputs,
          '-filter_complex',
          joinParts.join(';'),
          '-map',
          '[vfinal]',
          '-c:v',
          'libx264',
          '-preset',
          isFinalPass && renderMode === 'cinema' ? 'medium' : 'veryfast',
          '-crf',
          isFastMode ? '21' : isFinalPass ? (is720Cinema ? '19' : '18') : '12',
          '-bf',
          '0',
          '-x264-params',
          isFinalPass ? 'weightp=0:no-scenecut=1' : 'weightp=0',
          ...(isFinalPass
            ? [
                '-maxrate',
                `${targetBitrateMbps}M`,
                '-bufsize',
                `${targetBitrateMbps * 2}M`,
                '-profile:v',
                'main',
                '-level',
                '4.1',
              ]
            : []),
          '-pix_fmt',
          'yuv420p',
          '-colorspace',
          'bt709',
          '-color_primaries',
          'bt709',
          '-color_trc',
          'bt709',
          '-color_range',
          'tv',
          '-r',
          String(fps),
          '-vsync',
          'cfr',
          outFile,
        ],
        batchLabel
      );
    };

    const clipDurations = xfadeSchedule.items.map((it) => it.clipDurSec);
    const tPool = template.rhythm.transitionPool;
    const clipTransitions = matchedScenes.map((sc, idx) => {
      if (template.rhythm.hardCutOnTwists && (sc.role === 'twist' || sc.role === 'reveal')) {
        return idx % 2 === 0 ? 'fadeblack' : 'wipeleft';
      }
      if (tPool && tPool.length > 0) {
        return tPool[(episodeSeed + idx) % tPool.length];
      }
      return mapToCinemaXfadeTransition(sc.transition, sc.hookShift, idx);
    });

    if (clipPaths.length <= 10) {
      await runXfadeChainBatch(clipPaths, clipTransitions, clipDurations, videoOnlyPath, 'xfade_join', true);
    } else {
      const BATCH_SIZE = 10;
      const batchFiles: string[] = [];
      const batchDurations: number[] = [];
      const batchTransitions: string[] = [];

      for (let startIdx = 0; startIdx < clipPaths.length; startIdx += BATCH_SIZE) {
        const endIdx = Math.min(clipPaths.length, startIdx + BATCH_SIZE);
        const subClips = clipPaths.slice(startIdx, endIdx);
        const subTrans = clipTransitions.slice(startIdx, endIdx);
        const subDurs = clipDurations.slice(startIdx, endIdx);

        if (subClips.length === 1) {
          batchFiles.push(subClips[0]);
          batchDurations.push(subDurs[0]);
        } else {
          const bPath = path.join(workDir, `batch_${batchFiles.length}.mp4`);
          await runXfadeChainBatch(subClips, subTrans, subDurs, bPath, `xfade_batch_${batchFiles.length + 1}`, false);
          batchFiles.push(bPath);
          const probedBatchDur = await probeAudioDurationSec(bPath);
          const snappedEst =
            subDurs.reduce((a, b) => a + Math.round(b * fps) / fps, 0) -
            (Math.round(xfadeDur * fps) / fps) * (subClips.length - 1);
          batchDurations.push(probedBatchDur && probedBatchDur > 0.5 ? probedBatchDur : snappedEst);
        }
        batchTransitions.push(subTrans[0] || 'fade');
      }

      await runXfadeChainBatch(batchFiles, batchTransitions, batchDurations, videoOnlyPath, 'xfade_join_final', true);
    }

    // Append a varied 2.6s–3.8s Outro / CTA End Card with distinct visual layout, CTA wording & smooth fade
    const outroDurSec = Number((2.6 + (episodeSeed % 7) * 0.2).toFixed(2));
    const outroMeta = selectOutroVariantMeta(episodeSeed, isHinglish ? 'hinglish' : 'hi');
    let outroApplied = false;
    try {
      const outroOverlapSec = 0.35;
      const outroPngBuf = await renderMbOutroEndCardPng({
        ctaLine:
          (isHinglish ? blueprint.ctaLoopLineHinglish : blueprint.ctaLoopLine) ||
          blueprint.ctaLoopLine ||
          blueprint.ctaLoopLineHinglish ||
          '',
        disclaimer:
          (isHinglish
            ? blueprint.compliance?.financialDisclaimerHinglish
            : blueprint.compliance?.financialDisclaimerHi) ||
          blueprint.compliance?.financialDisclaimerHi ||
          blueprint.compliance?.financialDisclaimerHinglish ||
          '',
        brandWordmark: params.brandWordmark,
        brandHandle: params.brandHandle,
        epic: blueprint.epic,
        themeId: blueprint.themeId,
        language: blueprint.language || 'hi',
        episodeSeed,
        variant: outroMeta.variant,
        width: outW,
        height: outH,
      });
      const outroPngPath = path.join(workDir, 'outro_card.png');
      const outroClipPath = path.join(workDir, 'outro_card.mp4');
      const joinedWithOutroPath = path.join(workDir, 'video_with_outro.mp4');
      fs.writeFileSync(outroPngPath, outroPngBuf);
      await runFfmpeg(
        [
          '-y',
          '-v',
          'error',
          '-loop',
          '1',
          '-framerate',
          String(fps),
          '-t',
          outroDurSec.toFixed(2),
          '-i',
          outroPngPath,
          '-vf',
          `fade=t=out:st=${(outroDurSec - 0.45).toFixed(2)}:d=0.45,setsar=1,format=yuv420p`,
          '-c:v',
          'libx264',
          '-preset',
          'veryfast',
          '-crf',
          is720Cinema ? '19' : '18',
          '-bf',
          '0',
          '-x264-params',
          'weightp=0:no-scenecut=1',
          '-maxrate',
          `${targetBitrateMbps}M`,
          '-bufsize',
          `${targetBitrateMbps * 2}M`,
          '-profile:v',
          'main',
          '-level',
          '4.1',
          '-colorspace',
          'bt709',
          '-color_primaries',
          'bt709',
          '-color_trc',
          'bt709',
          '-color_range',
          'tv',
          '-r',
          String(fps),
          '-vsync',
          'cfr',
          '-an',
          outroClipPath,
        ],
        'outro_card_clip'
      );
      const baseVidDur = (await probeAudioDurationSec(videoOnlyPath)) || Math.max(totalVoiceDur, xfadeSchedule.totalVisualDurSec);
      const xfadeOffset = Math.max(0.1, Math.round((baseVidDur - outroOverlapSec) * fps) / fps);
      await runFfmpeg(
        [
          '-y',
          '-v',
          'error',
          '-i',
          videoOnlyPath,
          '-i',
          outroClipPath,
          '-filter_complex',
          `[0:v][1:v]xfade=transition=fade:duration=${outroOverlapSec.toFixed(3)}:offset=${xfadeOffset.toFixed(3)},setsar=1,format=yuv420p[voutro]`,
          '-map',
          '[voutro]',
          '-c:v',
          'libx264',
          '-preset',
          renderMode === 'cinema' ? 'medium' : 'veryfast',
          '-crf',
          isFastMode ? '21' : is720Cinema ? '19' : '18',
          '-bf',
          '0',
          '-x264-params',
          'weightp=0:no-scenecut=1',
          '-maxrate',
          `${targetBitrateMbps}M`,
          '-bufsize',
          `${targetBitrateMbps * 2}M`,
          '-profile:v',
          'main',
          '-level',
          '4.1',
          '-pix_fmt',
          'yuv420p',
          '-colorspace',
          'bt709',
          '-color_primaries',
          'bt709',
          '-color_trc',
          'bt709',
          '-color_range',
          'tv',
          '-r',
          String(fps),
          '-vsync',
          'cfr',
          joinedWithOutroPath,
        ],
        'outro_card_join'
      );
      if (fs.existsSync(joinedWithOutroPath) && fs.statSync(joinedWithOutroPath).size > 20_000) {
        fs.renameSync(joinedWithOutroPath, videoOnlyPath);
        outroApplied = true;
      }
      try { fs.unlinkSync(outroPngPath); } catch { /* ignore */ }
      try { fs.unlinkSync(outroClipPath); } catch { /* ignore */ }
    } catch {
      warnings.push('outro_end_card_skipped');
    }

    await db.run(`UPDATE render_jobs SET progress = ? WHERE job_id = ?`, computeRenderJobProgress('mux'), jobId);

    const visualDuration = (await probeAudioDurationSec(videoOnlyPath)) || Math.max(totalVoiceDur, xfadeSchedule.totalVisualDurSec);

    // Export dedicated high-CTR 1080x1920 cover thumbnail (hero painting + bold hook headline)
    const coverFileName = `${jobId}_cover.jpg`;
    const coverAbsPath = path.join(config.generatedDir, coverFileName);
    const heroScene = matchedScenes[0];
    const thumbConcept = blueprint.thumbnailConcept;
    const dedicatedThumbCandidate =
      (thumbConcept?.imageAssetId ? await resolveMbAssetDiskPath(db, thumbConcept.imageAssetId) : null) ||
      (thumbConcept?.imageAssetKey ? await resolveMbAssetDiskPath(db, thumbConcept.imageAssetKey) : null) ||
      (await resolveMbAssetDiskPath(db, `fin_gen_s${params.scriptId}_thumb`));
    // Guard against double-text collisions on covers: reject both unsafe prompt wording
    // AND actual baked-text pixel patterns detected on the left half of landscape thumbnails.
    let dedicatedThumbResolved: typeof dedicatedThumbCandidate = null;
    if (dedicatedThumbCandidate) {
      const thumbMeta = await db
        .get<{ prompt_text?: string | null }>(
          `SELECT prompt_text FROM mb_visual_assets WHERE asset_key = ? LIMIT 1`,
          thumbConcept?.imageAssetKey || `fin_gen_s${params.scriptId}_thumb`
        )
        .catch(() => null);
      const pTxt = String(thumbMeta?.prompt_text || thumbConcept?.imagePrompt || '');
      const promptSafe = isThumbnailPromptSafeTextFree(pTxt);
      if (!promptSafe) {
        warnings.push('cover_thumbnail_text_guard_used_clean_scene');
      } else {
        const pixelCheck = outW > outH ? await detectImageTextOnLeftPanel(dedicatedThumbCandidate.filePath) : { likelyHasBakedText: false, edgeDensity: 0, strongRows: 0 };
        if (pixelCheck.likelyHasBakedText) {
          warnings.push(`cover_baked_text_detected_used_clean_scene:rows_${pixelCheck.strongRows}_edge_${pixelCheck.edgeDensity}`);
        } else {
          dedicatedThumbResolved = dedicatedThumbCandidate;
        }
      }
    }
    const heroAssetResolved =
      dedicatedThumbResolved ||
      (heroScene?.imageAssetId ? await resolveMbAssetDiskPath(db, heroScene.imageAssetId) : null) ||
      (heroScene?.imageAssetKey ? await resolveMbAssetDiskPath(db, heroScene.imageAssetKey) : null) ||
      (allAssets[0] ? await resolveMbAssetDiskPath(db, allAssets[0].id) : null);

    let coverCreated = false;
    if (heroAssetResolved) {
      try {
        const headline = (
          isHinglish
            ? thumbConcept?.headlineHinglish || activeHook?.onScreenTextHinglish || activeHook?.onScreenText || blueprint.title
            : activeHook?.onScreenText || thumbConcept?.headlineHi || blueprint.title
        ).trim();
        const coverBuf = await renderMbCoverThumbnailPng({
          assetPath: heroAssetResolved.filePath,
          headline,
          highlightWords: activeHook?.highlightWords || heroScene?.captionHighlightWords || [],
          epic: blueprint.epic,
          sourceType: blueprint.sourceType,
          sourceRef: blueprint.sourceRef,
          yearTag: blueprint.yearTag,
          colorScheme: thumbConcept?.colorScheme,
          subLabel:
            !isHinglish && thumbConcept?.headlineHinglish && /\$|₹|%|\d/.test(thumbConcept.headlineHinglish)
              ? thumbConcept.headlineHinglish
              : undefined,
          themeId: heroScene?.moodTheme || blueprint.themeId,
          cropPreset: dedicatedThumbResolved ? 'full' : (heroScene?.cropPreset || 'full'),
          language: params.blueprint.language || 'hi',
          brandWordmark: params.brandWordmark,
          brandHandle: params.brandHandle,
          layoutVariant: template.thumbnailVariant,
          episodeSeed: `${params.scriptId || jobId}:${blueprint.title}`,
          width: outW,
          height: outH,
        });
        fs.writeFileSync(coverAbsPath, coverBuf);
        coverCreated = true;
      } catch {
        coverCreated = false;
      }
    }
    if (!coverCreated) {
      await runFfmpeg(
        ['-y', '-v', 'error', '-ss', '0.8', '-i', videoOnlyPath, '-frames:v', '1', '-q:v', '2', coverAbsPath],
        'cover_extract'
      ).catch(() => undefined);
    }

    // 5. Mix full unbroken soundtrack: voice + sidechain-ducked multi-mood underscore + SFX
    const finalAudioWav = path.join(workDir, 'soundtrack_master.wav');
    const audioMixMeta = await mixFullVideoSoundtrack({
      totalDurationSec: visualDuration,
      voiceWavPath: continuousVoiceWav,
      themeId: blueprint.themeId,
      audioBed: blueprint.audioBed,
      sceneStartsSec: sceneStarts,
      musicEnabled,
      musicVolume,
      sfxEnabled,
      episodeSeed: `${params.scriptId || jobId}:${blueprint.title}`,
      bgmDir: config.audioBgmDir,
      recentBgmTracks,
      workDir,
      outWavPath: finalAudioWav,
    });

    // Build FFMETADATA1 chapters file so the MP4 container embeds chapter markers matching exact render timing
    const chaptersMetaPath = path.join(workDir, 'chapters_ffmeta.txt');
    const chapterMetaLines: string[] = [
      ';FFMETADATA1',
      `title=${escapeFfMetaValue(blueprint.title)}`,
      `artist=${escapeFfMetaValue(params.brandWordmark || 'Finance ki files')}`,
      `comment=${escapeFfMetaValue(`${blueprint.epic} | ${blueprint.sourceRef || ''}`)}`,
    ];
    for (let ci = 0; ci < matchedScenes.length; ci++) {
      const startMs = Math.max(0, Math.round(xfadeSchedule.items[ci].voiceStartGlobalSec * 1000));
      const nextStartMs =
        ci + 1 < matchedScenes.length
          ? Math.round(xfadeSchedule.items[ci + 1].voiceStartGlobalSec * 1000)
          : Math.round(visualDuration * 1000);
      const endMs = Math.max(startMs + 200, nextStartMs);
      const rawChapTitle = (blueprint.chapters?.[ci] || matchedScenes[ci].label || `Chapter ${ci + 1}`)
        .replace(/^\d{1,2}:\d{2}\s*[-–—]?\s*/, '')
        .trim();
      chapterMetaLines.push(
        '[CHAPTER]',
        'TIMEBASE=1/1000',
        `START=${startMs}`,
        `END=${endMs}`,
        `title=${escapeFfMetaValue(rawChapTitle || `Chapter ${ci + 1}`)}`
      );
    }
    fs.writeFileSync(chaptersMetaPath, chapterMetaLines.join('\n') + '\n', 'utf-8');

    // 6. Mux final broadcast-quality MP4 with exact A/V length sync, clean metadata, chapters & embedded cover JPG
    const fileName = `${jobId}.mp4`;
    const outAbsPath = path.join(config.generatedDir, fileName);
    const hasCoverForEmbed = fs.existsSync(coverAbsPath);
    const metaInputIdx = hasCoverForEmbed ? 3 : 2;
    const baseMuxArgs = [
      '-y',
      '-v',
      'error',
      '-threads',
      '2',
      '-i',
      videoOnlyPath,
      '-i',
      finalAudioWav,
      ...(hasCoverForEmbed ? ['-i', coverAbsPath] : []),
      '-i',
      chaptersMetaPath,
      '-map',
      '0:v:0',
      '-map',
      '1:a:0',
      ...(hasCoverForEmbed ? ['-map', '2:v:0'] : []),
      '-map_metadata',
      String(metaInputIdx),
      '-map_chapters',
      String(metaInputIdx),
      '-c:v:0',
      'copy',
      ...(hasCoverForEmbed ? ['-c:v:1', 'copy', '-disposition:v:1', 'attached_pic'] : []),
      '-c:a',
      'aac',
      '-b:a',
      '192k',
      '-ar',
      '48000',
      '-ac',
      '2',
      '-t',
      visualDuration.toFixed(3),
      '-metadata',
      `title=${escapeFfMeta(blueprint.title)}`,
      '-metadata',
      `artist=${escapeFfMeta(params.brandWordmark || 'Finance ki files')}`,
      '-metadata',
      `comment=${escapeFfMeta(`${blueprint.epic} | ${blueprint.sourceRef || ''}`)}`,
      '-movflags',
      '+faststart',
      outAbsPath,
    ];
    try {
      await runFfmpeg(baseMuxArgs, 'final_mux');
    } catch (muxErr) {
      if (!hasCoverForEmbed) throw muxErr;
      // Fallback safely without attached_pic if container rejected MJPEG stream
      await runFfmpeg(
        [
          '-y', '-v', 'error', '-threads', '2',
          '-i', videoOnlyPath, '-i', finalAudioWav, '-i', chaptersMetaPath,
          '-map', '0:v:0', '-map', '1:a:0',
          '-map_metadata', '2', '-map_chapters', '2',
          '-c:v', 'copy', '-af', 'apad', '-c:a', 'aac', '-b:a', '192k', '-ar', '48000', '-ac', '2',
          '-t', visualDuration.toFixed(3),
          '-metadata', `title=${escapeFfMeta(blueprint.title)}`,
          '-metadata', `artist=${escapeFfMeta(params.brandWordmark || 'Finance ki files')}`,
          '-metadata', `comment=${escapeFfMeta(`${blueprint.epic} | ${blueprint.sourceRef || ''}`)}`,
          '-movflags', '+faststart',
          outAbsPath,
        ],
        'final_mux_fallback'
      );
    }

    const stat = fs.statSync(outAbsPath);
    const qaGate = await runPostRenderMp4QaGate(outAbsPath, { width: outW, height: outH }, { fastCheck: isFastMode });
    for (const w of qaGate.warnings) {
      if (w && !warnings.includes(w)) warnings.push(w);
    }
    if (!qaGate.passed) {
      throw new Error(`Post-render Auto QA Gate failed: ${qaGate.blockers.join(' | ')}`);
    }
    const probe = qaGate.metrics;
    const totalDuration = probe.containerDurationSec || (await probeAudioDurationSec(outAbsPath));

    const avgSceneDurationSec = clipPaths.length > 0 ? Number((totalDuration / clipPaths.length).toFixed(1)) : 0;
    const isFreeFallbackTts = /^(edge_neural|google_tts)/i.test(String(voiceProviderUsed || ''));
    const policyRisks: string[] = [];
    if (builtinAssetScenes > 0) {
      policyRisks.push(
        `${builtinAssetScenes}/${clipPaths.length} scenes used built-in stock images (fin_builtin_*). Generate unique Flux images to avoid YouTube repetitious-content flags.`
      );
    }
    if (isFastMode) {
      policyRisks.push('Rendered in fast static-frame mode. Use standard/cinematic mode with motion before uploading to YouTube.');
    }
    if (avgSceneDurationSec > 20) {
      policyRisks.push(`Average scene duration is ${avgSceneDurationSec}s (>20s). Add more visual beats or sub-scenes to boost retention.`);
    }
    if (isFreeFallbackTts && !useCustomVoice) {
      policyRisks.push(`Voice used free backup TTS (${voiceProviderUsed}) instead of your custom TTS API or uploaded voiceover.`);
    }
    for (const r of policyRisks) {
      if (!warnings.includes(r)) warnings.push(r);
    }

    await db.run(
      `UPDATE render_jobs
       SET status = 'COMPLETED',
           progress = 100,
           output_path = ?,
           validation_report = ?::jsonb,
           completed_at = NOW()
       WHERE job_id = ?`,
      outAbsPath,
      JSON.stringify({
        scriptId: params.scriptId,
        durationSec: totalDuration,
        videoDurationSec: probe.videoDurationSec,
        audioDurationSec: probe.audioDurationSec,
        avSyncDeltaSec: probe.avSyncDeltaSec,
        audioStreams: probe.audioStreams,
        sizeBytes: stat.size,
        sceneCount: clipPaths.length,
        voiceProviderUsed,
        voiceName,
        fallbackUsed,
        warnings,
        musicEnabled,
        sfxEnabled,
        renderMode,
        width: probe.width,
        height: probe.height,
        resolution: `${probe.width}x${probe.height}`,
        outputResolution: `${probe.width}x${probe.height}`,
        renderTemplateId: template.id,
        renderTemplateName: template.name,
        templateSelectionMode: templatePick.mode,
        templateMatchScore: templatePick.matchScore,
        templateMatchReason: templatePick.matchReason,
        captionStyle: template.captionStyle,
        frameMode: template.frameMode,
        textureMode: template.textureMode,
        headerStyle: template.headerStyle,
        progressBarStyle: template.progressBarStyle,
        thumbnailVariant: template.thumbnailVariant,
        templatePoolReset: templatePick.poolReset,
        templateSkippedCount: templatePick.skippedCount,
        bgmTrackFile: audioMixMeta.bgmTrackFile,
        bgmStartOffsetSec: audioMixMeta.bgmStartOffsetSec,
        bgmToneProfile: audioMixMeta.bgmToneProfile,
        outroVariant: outroMeta.variant,
        outroDurationSec: outroApplied ? outroDurSec : 0,
        outroCtaLabel: outroMeta.ctaButtonLabel,
        outroDisclaimerVariant: outroMeta.disclaimerIndex,
        fps,
        coverFileName: fs.existsSync(coverAbsPath) ? coverFileName : null,
        codec: probe.videoCodec
          ? `${probe.videoCodec} (${probe.videoProfile || 'Main'}, BT.709)`
          : 'h264 (Main, BT.709)',
        audioCodec: probe.audioCodec ? `${probe.audioCodec} 192k 48kHz` : 'aac 192k 48kHz',
        youtubePolicyAudit: {
          monetizationReady: policyRisks.length === 0,
          riskLevel: policyRisks.length >= 2 ? 'high' : policyRisks.length === 1 ? 'medium' : 'low',
          builtinAssetScenes,
          customAssetScenes,
          avgSceneDurationSec,
          isFastStaticMode: isFastMode,
          usedFreeFallbackTts: isFreeFallbackTts && !useCustomVoice,
          risks: policyRisks,
        },
        preRenderQa: {
          fixes: preQa.fixes,
          warnings: preQa.warnings,
          estimatedDurationSec: preQa.estimatedDurationSec,
          recommendedDurationBucket: preQa.recommendedDurationBucket,
        },
        qaGate,
      }),
      jobId
    );

    await db.run(
      `UPDATE mb_scripts
       SET video_path = ?, render_job_id = ?, status = 'rendered', updated_at = NOW()
       WHERE id = ?`,
      outAbsPath,
      jobId,
      params.scriptId
    );

    const fileHash = crypto.createHash('sha256').update(`${jobId}:${stat.size}:${stat.mtimeMs}`).digest('hex');
    await db
      .run(
        `INSERT INTO media_assets (asset_type, title, file_path, file_hash, metadata)
         VALUES ('video_mp4', ?, ?, ?, ?::jsonb)`,
        params.blueprint.title,
        outAbsPath,
        fileHash,
        JSON.stringify({
          jobId,
          scriptId: params.scriptId,
          source: 'arth_rahasya_studio',
          aspectRatio,
          width: outW,
          height: outH,
          sizeBytes: stat.size,
          validation: {
            width: outW,
            height: outH,
            durationSec: totalDuration,
            fileSizeBytes: stat.size,
          },
        })
      )
      .catch(() => undefined);

    // Keep disk usage bounded across hundreds of videos by pruning older superseded renders for this script
    await pruneSupersededRendersForScript(db, params.scriptId).catch(() => undefined);

    return {
      renderJobId: jobId,
      outputPath: outAbsPath,
      fileName,
      durationSec: totalDuration,
      sizeBytes: stat.size,
      voiceProviderUsed,
      voiceName,
      fallbackUsed,
      warnings,
      musicEnabled,
      sfxEnabled,
      sceneCount: clipPaths.length,
    };
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    await db.run(
      `UPDATE render_jobs SET status = 'FAILED', error_message = ?, completed_at = NOW() WHERE job_id = ?`,
      msg.slice(0, 800),
      jobId
    );
    throw err;
    } finally {
      try {
        fs.rmSync(workDir, { recursive: true, force: true });
      } catch {
        // ignore cleanup error
      }
    }
}

/**
 * Ensures production-scale indexes exist on documentary tables so lookups remain fast at 1,000+ stories.
 */
export async function ensureMbScaleIndexes(db: AppDb): Promise<void> {
  const stmts = [
    `CREATE INDEX IF NOT EXISTS idx_mb_scripts_story_id ON mb_scripts (story_id)`,
    `CREATE INDEX IF NOT EXISTS idx_mb_scripts_updated_at ON mb_scripts (updated_at DESC)`,
    `CREATE INDEX IF NOT EXISTS idx_mb_visual_assets_script_id ON mb_visual_assets (script_id)`,
    `CREATE INDEX IF NOT EXISTS idx_render_jobs_type_status ON render_jobs (job_type, status, id DESC)`,
    `ALTER TABLE render_jobs ADD COLUMN IF NOT EXISTS attempts INTEGER NOT NULL DEFAULT 0`,
    `ALTER TABLE render_jobs ADD COLUMN IF NOT EXISTS max_attempts INTEGER NOT NULL DEFAULT 2`,
    `ALTER TABLE render_jobs ADD COLUMN IF NOT EXISTS lease_owner TEXT`,
    `ALTER TABLE render_jobs ADD COLUMN IF NOT EXISTS lease_expires_at TIMESTAMPTZ`,
  ];
  for (const sql of stmts) {
    try {
      await db.exec(sql);
    } catch {
      // non-fatal if table not initialized yet
    }
  }
}

/**
 * Recovers queued & interrupted mb_rahasya_video jobs on server boot so large multi-story
 * render batches resume seamlessly across restarts instead of losing queued work.
 */
export async function recoverMbRahasyaRenderJobsOnBoot(db: AppDb): Promise<number> {
  await ensureMbScaleIndexes(db);

  // Mark jobs that already exhausted max attempts as FAILED
  await db.run(
    `UPDATE render_jobs
     SET status = 'FAILED',
         error_message = 'Interrupted by server restart after max recovery attempts — safe to re-render.',
         completed_at = COALESCE(completed_at, NOW())
     WHERE job_type = 'mb_rahasya_video'
       AND status IN ('PENDING', 'QUEUED', 'RUNNING')
       AND COALESCE(attempts, 0) >= COALESCE(max_attempts, 2)`
  );

  // Reset attempt-eligible interrupted RUNNING/PENDING jobs back to QUEUED
  await db.run(
    `UPDATE render_jobs
     SET status = 'QUEUED',
         progress = 2,
         error_message = NULL,
         locked_until = NULL
     WHERE job_type = 'mb_rahasya_video'
       AND status IN ('PENDING', 'RUNNING')
       AND COALESCE(attempts, 0) < COALESCE(max_attempts, 2)`
  );

  const pendingRows = await db.all<{
    job_id: string;
    input_manifest: string;
    brand_group_id: number | null;
  }>(
    `SELECT job_id, input_manifest, brand_group_id
     FROM render_jobs
     WHERE job_type = 'mb_rahasya_video'
       AND status = 'QUEUED'
     ORDER BY id ASC
     LIMIT 250`
  );

  let requeued = 0;
  for (const r of pendingRows) {
    let manifest: Record<string, unknown> = {};
    try {
      manifest =
        typeof r.input_manifest === 'string'
          ? (JSON.parse(r.input_manifest) as Record<string, unknown>)
          : ((r.input_manifest as Record<string, unknown>) || {});
    } catch {
      manifest = {};
    }

    const scriptId = Number(manifest.scriptId || 0);
    if (!Number.isInteger(scriptId) || scriptId <= 0) {
      await db.run(
        `UPDATE render_jobs SET status = 'FAILED', error_message = 'Missing scriptId in manifest.', completed_at = NOW() WHERE job_id = ?`,
        r.job_id
      );
      continue;
    }

    const scriptRow = await db.get<Record<string, unknown>>(
      `SELECT id, title, epic, pillar, hook_mood, selected_hook_index, theme_id, voice_provider, audio_path, script_json
       FROM mb_scripts WHERE id = ? LIMIT 1`,
      scriptId
    );
    if (!scriptRow) {
      await db.run(
        `UPDATE render_jobs SET status = 'FAILED', error_message = 'Source script deleted before render recovery.', completed_at = NOW() WHERE job_id = ?`,
        r.job_id
      );
      continue;
    }

    let rawBlueprint: MBScriptBlueprint;
    try {
      rawBlueprint =
        typeof scriptRow.script_json === 'string'
          ? (JSON.parse(scriptRow.script_json) as MBScriptBlueprint)
          : (scriptRow.script_json as MBScriptBlueprint);
    } catch {
      rawBlueprint = { scenes: [] } as unknown as MBScriptBlueprint;
    }

    const rawHooks = rawBlueprint.hooks || [];
    const requestedHook =
      typeof manifest.selectedHookIndex === 'number'
        ? manifest.selectedHookIndex
        : Number(scriptRow.selected_hook_index ?? rawBlueprint.selectedHookIndex ?? 0);
    const safeHookIdx =
      rawHooks.length > 0 ? Math.max(0, Math.min(rawHooks.length - 1, requestedHook)) : 0;
    const activeHook = rawHooks[safeHookIdx];
    const shouldReplaceScene1 = inferHookMode(rawBlueprint) !== 'prepend';
    const aspectRatio: MBVideoAspectRatio =
      manifest.aspectRatio === '9:16' || rawBlueprint.aspectRatio === '9:16' ? '9:16' : '16:9';
    const renderMode: MBRenderMode =
      manifest.renderMode === 'fast'
        ? 'fast'
        : manifest.renderMode === 'cinema_720'
          ? 'cinema_720'
          : 'cinema';

    const renderBlueprint: MBScriptBlueprint = {
      ...rawBlueprint,
      aspectRatio,
      selectedHookIndex: safeHookIdx,
      hookMood: activeHook?.mood || rawBlueprint.hookMood || String(scriptRow.hook_mood || ''),
      scenes: (rawBlueprint.scenes || []).map((s, idx) =>
        idx === 0 && activeHook && shouldReplaceScene1
          ? {
              ...s,
              narrationLine: activeHook.spokenLine || s.narrationLine,
              narrationDevanagari: activeHook.spokenDevanagari || activeHook.spokenLine || s.narrationDevanagari,
              narrationHinglish: activeHook.spokenHinglish || s.narrationHinglish,
              onScreenCaption: activeHook.onScreenText || s.onScreenCaption,
              onScreenCaptionHinglish: activeHook.onScreenTextHinglish || s.onScreenCaptionHinglish,
              captionHighlightWords: activeHook.highlightWords?.length
                ? activeHook.highlightWords
                : s.captionHighlightWords,
            }
          : s
      ),
    };

    const customVoicePath =
      scriptRow.audio_path && fs.existsSync(String(scriptRow.audio_path)) ? String(scriptRow.audio_path) : null;
    const voiceProvider = (manifest.voiceProvider || scriptRow.voice_provider || 'edge_neural_madhur') as MBVoiceId;
    const templateId = String(manifest.requestedTemplateId || 'auto');

    await db.run(
      `UPDATE render_jobs SET attempts = COALESCE(attempts, 0) + 1 WHERE job_id = ?`,
      r.job_id
    );

    requeued += 1;
    const jobId = r.job_id;
    void workerPool
      .runInLane('render', async () => {
        await renderMbRahasyaVideo(db, {
          jobId,
          scriptId,
          blueprint: renderBlueprint,
          aspectRatio,
          renderMode,
          templateId,
          voiceProvider,
          narrationStyle: (manifest.narrationStyle as MBNarrationStyleId | undefined) || 'epic_mystery',
          customStylePrompt: typeof manifest.customStylePrompt === 'string' ? manifest.customStylePrompt : undefined,
          customVoicePath,
          musicEnabled: typeof manifest.musicEnabled === 'boolean' ? manifest.musicEnabled : undefined,
          musicVolume: typeof manifest.musicVolume === 'number' ? manifest.musicVolume : undefined,
          sfxEnabled: typeof manifest.sfxEnabled === 'boolean' ? manifest.sfxEnabled : undefined,
          brandWordmark: typeof manifest.brandWordmark === 'string' ? manifest.brandWordmark : undefined,
          brandHandle: typeof manifest.brandHandle === 'string' ? manifest.brandHandle : undefined,
          brandGroupId:
            typeof manifest.brandGroupId === 'number'
              ? manifest.brandGroupId
              : r.brand_group_id ?? undefined,
        });
      })
      .catch(async (err) => {
        try {
          await db.run(
            `UPDATE render_jobs
             SET status = 'FAILED',
                 error_message = COALESCE(error_message, ?),
                 completed_at = COALESCE(completed_at, NOW())
             WHERE job_id = ? AND status IN ('PENDING', 'QUEUED', 'RUNNING', 'RETRYING')`,
            (err instanceof Error ? err.message : 'Recovered render job failed.').slice(0, 800),
            jobId
          );
        } catch {
          // ignore
        }
      });
  }

  return requeued;
}
