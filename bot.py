#!/usr/bin/env python3
# =====================================================
#   Khmer Dubbing Bot v6.2
#   by Kairozen
#   New: Speaker diarization — ប្រុស/ស្រី ឮសំឡេងត្រឹមត្រូវ + Voice Clone
#   + Auto Khmer title + auto split large video into parts
#   + TikTok/FB/IG/Twitter + queue system
# =====================================================

import os, re, sys, uuid, asyncio, logging, tempfile, subprocess, shutil
from collections import deque
from pathlib import Path

import whisper
import edge_tts
import yt_dlp
from deep_translator import GoogleTranslator
from telegram import Update
from telegram.ext import (
    Application, CommandHandler, MessageHandler, ContextTypes, filters
)

# OpenVoice v2 — tone/timbre cloning, works cross-language incl. Khmer
# pip install git+https://github.com/myshell-ai/OpenVoice
try:
    import torch
    from openvoice import se_extractor
    from openvoice.api import ToneColorConverter
    OPENVOICE_AVAILABLE = True
except ImportError:
    OPENVOICE_AVAILABLE = False

# pyannote.audio — speaker diarization (pip install pyannote.audio)
# Requires HuggingFace token: export HF_TOKEN=hf_xxx
try:
    from pyannote.audio import Pipeline as PyannotePipeline
    PYANNOTE_AVAILABLE = True
except ImportError:
    PYANNOTE_AVAILABLE = False

# librosa — pitch/gender detection fallback (pip install librosa)
try:
    import librosa, numpy as np
    LIBROSA_AVAILABLE = True
except ImportError:
    LIBROSA_AVAILABLE = False

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
BOT_TOKEN        = os.getenv("BOT_TOKEN", "")
WHISPER_MODEL    = os.getenv("WHISPER_MODEL", "base")
MAX_SIZE_MB      = 50    # Telegram video limit
MAX_DOC_SIZE_MB  = 2000  # allow large files, send as document
KH_VOICE         = os.getenv("KH_VOICE", "km-KH-PisethNeural")
KH_VOICE_MALE    = os.getenv("KH_VOICE_MALE",   "km-KH-PisethNeural")
KH_VOICE_FEMALE  = os.getenv("KH_VOICE_FEMALE", "km-KH-SreymomNeural")
HF_TOKEN         = os.getenv("HF_TOKEN", "")   # HuggingFace token for pyannote
MAX_QUEUE        = 10    # max queued jobs

TEMP_DIR = Path(tempfile.gettempdir()) / "khmer_dub_bot"
TEMP_DIR.mkdir(parents=True, exist_ok=True)


VOICE_DIR = Path(tempfile.gettempdir()) / "khmer_dub_voices"
VOICE_DIR.mkdir(parents=True, exist_ok=True)

# user_id -> path to their saved voice sample (.wav)
user_voice_samples: dict = {}

# OpenVoice converter (loaded lazily)
_ov_converter = None
_ov_device    = None

def get_openvoice():
    global _ov_converter, _ov_device
    if _ov_converter is None and OPENVOICE_AVAILABLE:
        import logging as _l
        _log = _l.getLogger(__name__)
        _log.info("Loading OpenVoice v2 ToneColorConverter...")
        import torch, os
        _ov_device = "cuda" if torch.cuda.is_available() else "cpu"
        # Download checkpoint on first run (~200MB)
        ckpt_dir = os.path.join(os.path.expanduser("~"), ".openvoice_v2")
        config_path = os.path.join(ckpt_dir, "config.json")
        ckpt_path   = os.path.join(ckpt_dir, "checkpoint.pth")
        if not os.path.exists(config_path):
            import urllib.request, zipfile, io
            _log.info("Downloading OpenVoice v2 checkpoint (~200MB)...")
            url = "https://myshell-public-repo-host.s3.amazonaws.com/openvoice/checkpoints_v2_0417.zip"
            with urllib.request.urlopen(url) as resp:
                zf = zipfile.ZipFile(io.BytesIO(resp.read()))
                zf.extractall(os.path.expanduser("~"))
            import shutil
            extracted = os.path.join(os.path.expanduser("~"), "checkpoints_v2", "converter")
            os.makedirs(ckpt_dir, exist_ok=True)
            for fn in os.listdir(extracted):
                shutil.copy(os.path.join(extracted, fn), ckpt_dir)
        _ov_converter = ToneColorConverter(config_path, device=_ov_device)
        _ov_converter.load_ckpt(ckpt_path)
        _log.info(f"OpenVoice v2 ready! device={_ov_device}")
    return _ov_converter, _ov_device
logging.basicConfig(
    format="%(asctime)s | %(levelname)s | %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)

logger.info(f"⏳ Loading Whisper ({WHISPER_MODEL})...")
model = whisper.load_model(WHISPER_MODEL)
logger.info("✅ Whisper ready!")

# ─────────────────────────────────────────────
# QUEUE
# ─────────────────────────────────────────────
job_queue: asyncio.Queue = None   # initialized in main()
active_jobs: set = set()          # track user_ids currently processing




# ─────────────────────────────────────────────
# SPEAKER DIARIZATION + GENDER DETECTION
# ─────────────────────────────────────────────

_diarize_pipeline = None

def get_diarize_pipeline():
    global _diarize_pipeline
    if _diarize_pipeline is None and PYANNOTE_AVAILABLE and HF_TOKEN:
        logger.info("Loading pyannote diarization pipeline...")
        _diarize_pipeline = PyannotePipeline.from_pretrained(
            "pyannote/speaker-diarization-3.1",
            use_auth_token=HF_TOKEN
        )
        logger.info("Diarization ready!")
    return _diarize_pipeline


def estimate_gender_pitch(audio_path: str, start: float, end: float) -> str:
    """
    Estimate speaker gender from pitch (F0) of audio segment.
    Male: F0 < 165 Hz | Female: F0 >= 165 Hz
    Returns 'M' or 'F'
    """
    if not LIBROSA_AVAILABLE:
        return "M"
    try:
        y, sr = librosa.load(audio_path, sr=22050, offset=start, duration=max(end-start, 0.5), mono=True)
        if len(y) < sr * 0.1:
            return "M"
        f0, voiced, _ = librosa.pyin(
            y, fmin=librosa.note_to_hz("C2"),
            fmax=librosa.note_to_hz("C7"),
            sr=sr
        )
        voiced_f0 = f0[voiced] if (voiced is not None and f0 is not None) else np.array([])
        if len(voiced_f0) == 0:
            return "M"
        mean_f0 = float(np.nanmedian(voiced_f0))
        return "F" if mean_f0 >= 165.0 else "M"
    except Exception as e:
        logger.warning(f"Pitch detect error: {e}")
        return "M"


def diarize_segments(audio_path: str, segments: list) -> list:
    """
    Assign gender to each segment.
    Strategy:
      1. pyannote diarization → map SPEAKER_XX → gender via pitch
      2. If pyannote unavailable → direct pitch per segment
    Returns segments with added 'gender' key: 'M' or 'F'
    """
    result = []

    pipeline = get_diarize_pipeline()

    if pipeline is not None:
        try:
            logger.info("Running pyannote diarization...")
            diarization = pipeline(audio_path)

            # Build speaker→gender map via pitch sampling
            speaker_gender: dict = {}
            speaker_times: dict = {}
            for turn, _, speaker in diarization.itertracks(yield_label=True):
                if speaker not in speaker_times:
                    speaker_times[speaker] = (turn.start, turn.end)

            for speaker, (s, e) in speaker_times.items():
                speaker_gender[speaker] = estimate_gender_pitch(audio_path, s, min(e, s+3.0))
                logger.info(f"  {speaker} → {speaker_gender[speaker]} (pitch @ {s:.1f}s)")

            # Assign each whisper segment → speaker → gender
            for seg in segments:
                mid = (seg["start"] + seg["end"]) / 2
                best_speaker = None
                best_overlap = 0.0
                for turn, _, speaker in diarization.itertracks(yield_label=True):
                    ov = min(turn.end, seg["end"]) - max(turn.start, seg["start"])
                    if ov > best_overlap:
                        best_overlap = ov
                        best_speaker = speaker
                gender = speaker_gender.get(best_speaker, "M") if best_speaker else "M"
                new = dict(seg)
                new["gender"] = gender
                result.append(new)
            return result
        except Exception as e:
            logger.warning(f"Pyannote failed, fallback pitch: {e}")

    # Fallback: direct pitch per segment
    logger.info("Using pitch-per-segment gender detection...")
    for seg in segments:
        new = dict(seg)
        new["gender"] = estimate_gender_pitch(audio_path, seg["start"], seg["end"])
        result.append(new)
    return result

# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────

def seconds_to_srt(s: float) -> str:
    ms = int((s % 1) * 1000)
    si = int(s)
    h, rem = divmod(si, 3600)
    m, sec = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{sec:02d},{ms:03d}"


def build_srt(segments: list) -> str:
    out = []
    for i, seg in enumerate(segments, 1):
        out += [str(i),
                f"{seconds_to_srt(seg['start'])} --> {seconds_to_srt(seg['end'])}",
                seg["text"].strip(), ""]
    return "\n".join(out)


def translate_to_khmer(text: str, src_lang: str) -> str:
    """
    2-layer translation for best accuracy:
    Layer 1: deep-translator GoogleTranslator (primary)
    Layer 2: fallback keep original if failed
    """
    if not text.strip():
        return text
    try:
        result = GoogleTranslator(source=src_lang, target="km").translate(text[:4999])
        return result or text
    except Exception as e:
        logger.warning(f"Translate failed: {e}")
        return text


def translate_segments(segments: list, src_lang: str) -> list:
    """
    FIX v4: Whisper already gives English via task='translate'.
    We then translate English → Khmer for best quality.
    English → Khmer is more accurate than direct language → Khmer.
    """
    translated = []
    for seg in segments:
        new = dict(seg)
        new["text"] = translate_to_khmer(seg["text"].strip(), "en")
        translated.append(new)
    return translated


def get_duration(path: str) -> float:
    r = subprocess.run([
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", path
    ], capture_output=True, text=True)
    try:
        return float(r.stdout.strip())
    except Exception:
        return 0.0


def extract_audio(video_path: str, audio_path: str):
    r = subprocess.run([
        "ffmpeg", "-y", "-i", video_path,
        "-vn", "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", audio_path
    ], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"Extract audio failed:\n{r.stderr[-400:]}")


async def tts_generate(text: str, out_path: str, voice_sample: str = None, gender: str = 'M'):
    """
    Generate Khmer TTS audio.
    Flow when voice_sample set:
      1. edge-tts → generate Khmer speech (tmp wav)
      2. OpenVoice v2 → convert tone/timbre to match user voice sample
    Fallback: edge-tts only (no cloning).
    """
    # Step 1: always generate base Khmer TTS first
    voice = KH_VOICE_FEMALE if gender == 'F' else KH_VOICE_MALE
    base_mp3 = out_path + "_base.mp3"
    for attempt in range(3):
        try:
            comm = edge_tts.Communicate(text=text, voice=voice)
            await comm.save(base_mp3)
            if Path(base_mp3).exists() and Path(base_mp3).stat().st_size > 100:
                break
        except Exception as e:
            logger.warning(f"TTS attempt {attempt+1} failed: {e}")
            await asyncio.sleep(1)
    else:
        raise RuntimeError(f"TTS failed after 3 attempts: {text[:50]}")

    # Step 2: OpenVoice tone color conversion (if sample provided)
    if voice_sample and OPENVOICE_AVAILABLE:
        def _clone():
            converter, device = get_openvoice()
            if converter is None:
                return False
            try:
                # Convert base mp3 → wav for processing
                base_wav = base_mp3 + ".wav"
                subprocess.run([
                    "ffmpeg", "-y", "-i", base_mp3,
                    "-ar", "22050", "-ac", "1", base_wav
                ], capture_output=True, check=True)

                # Extract speaker embedding from user voice sample
                target_se, _ = se_extractor.get_se(
                    voice_sample, converter, vad=True
                )
                # Extract source (edge-tts) embedding
                source_se, _ = se_extractor.get_se(
                    base_wav, converter, vad=False
                )

                out_wav = out_path + ".wav"
                converter.convert(
                    audio_src_path=base_wav,
                    src_se=source_se,
                    tgt_se=target_se,
                    output_path=out_wav,
                    tau=0.3,          # tone strength 0=original 1=full clone
                )
                # wav → mp3
                subprocess.run([
                    "ffmpeg", "-y", "-i", out_wav,
                    "-ar", "24000", "-ac", "1", out_path
                ], capture_output=True, check=True)
                Path(base_wav).unlink(missing_ok=True)
                Path(out_wav).unlink(missing_ok=True)
                return True
            except Exception as e:
                logger.warning(f"OpenVoice convert failed: {e}")
                return False

        try:
            ok = await asyncio.to_thread(_clone)
            if ok and Path(out_path).exists() and Path(out_path).stat().st_size > 100:
                Path(base_mp3).unlink(missing_ok=True)
                return
            logger.warning("OpenVoice output invalid, fallback to edge-tts output")
        except Exception as e:
            logger.warning(f"OpenVoice thread error: {e}")

    # No cloning (or clone failed) — use base edge-tts output
    shutil.move(base_mp3, out_path)



def adjust_speed(input_path: str, output_path: str, target_dur: float):
    """Adjust audio speed to fit target duration using atempo."""
    src_dur = get_duration(input_path)
    if src_dur <= 0 or target_dur <= 0:
        shutil.copy2(input_path, output_path)
        return

    ratio = src_dur / target_dur
    ratio = max(0.5, min(ratio, 3.5))

    # atempo max=2.0 per filter, chain if needed
    if ratio <= 2.0:
        tempo = f"atempo={ratio:.4f}"
    else:
        tempo = f"atempo=2.0,atempo={ratio/2:.4f}"

    r = subprocess.run([
        "ffmpeg", "-y", "-i", input_path,
        "-filter:a", tempo,
        "-ar", "24000", "-ac", "1", output_path
    ], capture_output=True, text=True)

    if r.returncode != 0:
        shutil.copy2(input_path, output_path)


def make_silence(path: str, duration: float):
    subprocess.run([
        "ffmpeg", "-y", "-f", "lavfi",
        "-i", "anullsrc=r=24000:cl=mono",
        "-t", str(max(duration, 0.01)),
        "-c:a", "libmp3lame", path
    ], capture_output=True)


def build_dub_audio(segments: list, video_dur: float, work_dir: Path, voice_sample: str = None) -> str:
    """
    Build complete dubbed audio track:
    - TTS each segment → speed-adjust to fit timestamp → concat with silence gaps
    - Output: single MP3 matching video duration
    """
    files = []
    prev_end = 0.0

    for i, seg in enumerate(segments):
        start = seg["start"]
        end   = seg["end"]
        dur   = max(end - start, 0.1)
        text  = seg["text"].strip()

        if not text:
            prev_end = end
            continue

        seg_raw   = str(work_dir / f"s{i:04d}_raw.mp3")
        seg_adj   = str(work_dir / f"s{i:04d}_adj.mp3")
        seg_trim  = str(work_dir / f"s{i:04d}_trim.mp3")

        # TTS generate — use new event loop (safe inside thread)
        try:
            loop = asyncio.new_event_loop()
            gender = seg.get('gender', 'M')
            loop.run_until_complete(tts_generate(text, seg_raw, voice_sample=voice_sample, gender=gender))
            loop.close()
        except Exception as e:
            logger.warning(f"Seg {i} TTS skip: {e}")
            prev_end = end
            continue

        # Speed adjust to fit timestamp
        adjust_speed(seg_raw, seg_adj, dur)

        # Trim to exact duration
        r = subprocess.run([
            "ffmpeg", "-y", "-i", seg_adj,
            "-t", str(dur), "-ar", "24000", "-ac", "1", seg_trim
        ], capture_output=True)
        final_seg = seg_trim if r.returncode == 0 else seg_adj

        # Silence gap before segment
        gap = start - prev_end
        if gap > 0.05:
            sil = str(work_dir / f"sil_{i:04d}.mp3")
            make_silence(sil, gap)
            if Path(sil).exists():
                files.append(sil)

        files.append(final_seg)
        prev_end = end

    # Tail silence
    tail = video_dur - prev_end
    if tail > 0.05:
        tail_sil = str(work_dir / "tail.mp3")
        make_silence(tail_sil, tail)
        if Path(tail_sil).exists():
            files.append(tail_sil)

    if not files:
        raise RuntimeError("No audio segments generated!")

    # Concat all
    concat_txt = str(work_dir / "concat.txt")
    with open(concat_txt, "w") as f:
        for fp in files:
            f.write(f"file '{fp}'\n")

    full_audio = str(work_dir / "full_dub.mp3")
    r = subprocess.run([
        "ffmpeg", "-y", "-f", "concat", "-safe", "0",
        "-i", concat_txt,
        "-ar", "24000", "-ac", "1", full_audio
    ], capture_output=True, text=True)

    if r.returncode != 0:
        raise RuntimeError(f"Concat failed:\n{r.stderr[-400:]}")

    return full_audio


def merge_audio_into_video(video_path: str, dub_audio: str, output_path: str):
    """
    FIX v4: Replace original audio 100% with Khmer dubbed audio.
    No amix — original audio completely removed.
    """
    r = subprocess.run([
        "ffmpeg", "-y",
        "-i", video_path,
        "-i", dub_audio,
        "-map", "0:v:0",      # video from original
        "-map", "1:a:0",      # audio from dub ONLY (no original)
        "-c:v", "copy",
        "-c:a", "aac", "-b:a", "128k",
        "-shortest",
        output_path
    ], capture_output=True, text=True)

    if r.returncode != 0:
        raise RuntimeError(f"Merge failed:\n{r.stderr[-400:]}")


def cleanup(*paths):
    for p in paths:
        try:
            if Path(p).is_dir():
                shutil.rmtree(p, ignore_errors=True)
            else:
                Path(p).unlink(missing_ok=True)
        except Exception:
            pass


def generate_title(segments: list) -> str:
    """
    Auto-generate Khmer title from transcript:
    - Take first ~500 chars of English transcript
    - Translate to Khmer summary as title
    - Fallback: "វីដេអូខ្មែរ"
    """
    try:
        # Collect first ~500 chars of English text from segments
        full_text = " ".join(s["text"].strip() for s in segments[:20])[:500]
        if not full_text.strip():
            return "វីដេអូខ្មែរ"

        prompt = f"Summarize this in 1 short Khmer sentence (max 10 words) as a video title. English text: {full_text}"
        title_kh = GoogleTranslator(source="en", target="km").translate(prompt[:4999])

        # Clean up — remove quotes, trim
        title_kh = re.sub(r'["""\'\'\'«»]', '', title_kh or "").strip()
        if not title_kh or len(title_kh) < 3:
            return "វីដេអូខ្មែរ"

        # Cap at 60 chars
        return title_kh[:60]
    except Exception as e:
        logger.warning(f"Title gen failed: {e}")
        return "វីដេអូខ្មែរ"


def split_video_parts(video_path: str, work_dir: Path, part_size_mb: float = 45.0) -> list:
    """
    Split video into parts each ≤ part_size_mb using ffmpeg segment.
    Returns list of part file paths.
    """
    total_size_mb = Path(video_path).stat().st_size / 1024 / 1024
    if total_size_mb <= part_size_mb:
        return [video_path]

    video_dur = get_duration(video_path)
    if video_dur <= 0:
        return [video_path]

    # Estimate segment duration proportional to size ratio
    ratio = part_size_mb / total_size_mb
    seg_dur = max(video_dur * ratio, 30.0)  # min 30s per part

    pattern = str(work_dir / "part_%03d.mp4")
    r = subprocess.run([
        "ffmpeg", "-y", "-i", video_path,
        "-c", "copy",
        "-f", "segment",
        "-segment_time", str(int(seg_dur)),
        "-reset_timestamps", "1",
        pattern
    ], capture_output=True, text=True)

    if r.returncode != 0:
        logger.warning(f"Split failed, sending as single file: {r.stderr[-200:]}")
        return [video_path]

    parts = sorted(work_dir.glob("part_*.mp4"))
    return [str(p) for p in parts] if parts else [video_path]


# ─────────────────────────────────────────────
# MAIN PIPELINE
# ─────────────────────────────────────────────

async def process_video(video_path: str, status_msg, voice_sample: str = None) -> tuple:
    job_id   = uuid.uuid4().hex[:8]
    work_dir = TEMP_DIR / job_id
    work_dir.mkdir(parents=True, exist_ok=True)

    audio_path  = str(work_dir / "audio.wav")
    srt_path    = str(work_dir / "khmer.srt")
    output_path = str(work_dir / "output.mp4")

    try:
        # Step 1: Extract audio
        await status_msg.edit_text("🔊 *[1/5] Extract audio...*", parse_mode="Markdown")
        await asyncio.to_thread(extract_audio, video_path, audio_path)
        video_dur = get_duration(video_path)
        logger.info(f"Video: {video_dur:.1f}s")

        # Step 2: Whisper transcribe → translate to English in one step
        # task="translate" = Whisper outputs English regardless of input language
        # This is MORE accurate than separate translation step
        await status_msg.edit_text(
            "🎙️ *[2/5] Whisper Transcribe + Translate...*\n_(1-3 នាទី)_",
            parse_mode="Markdown"
        )
        result = await asyncio.to_thread(
            model.transcribe, audio_path,
            task="translate",   # ← KEY FIX: output always English
            fp16=False,
            verbose=False
        )
        segments  = result.get("segments", [])
        src_lang  = result.get("language", "unknown").upper()

        if not segments:
            raise ValueError("Whisper មិនរកឃើញ speech ណាមួយទេ។")

        logger.info(f"Transcribed {len(segments)} segments, src={src_lang}")

        # Step 3: English → Khmer (Google Translate) + generate title
        await status_msg.edit_text(
            f"🌍 *[3/5] ភាសាដើម `{src_lang}` → 🇰🇭 ខ្មែរ...*",
            parse_mode="Markdown"
        )
        translated = await asyncio.to_thread(translate_segments, segments, src_lang)
        video_title = await asyncio.to_thread(generate_title, segments)
        logger.info(f"Auto title: {video_title}")

        # Write SRT
        with open(srt_path, "w", encoding="utf-8") as f:
            f.write(build_srt(translated))

        # Step 4: Speaker diarization → assign gender per segment
        await status_msg.edit_text(
            "🎭 *[4/6] Detect speaker gender (ប្រុស/ស្រី)...*",
            parse_mode="Markdown"
        )
        translated = await asyncio.to_thread(diarize_segments, audio_path, translated)
        m_count = sum(1 for s in translated if s.get('gender') == 'M')
        f_count = sum(1 for s in translated if s.get('gender') == 'F')
        logger.info(f"Gender: {m_count} male, {f_count} female segments")

        # Step 5: TTS + build dub audio
        await status_msg.edit_text(
            f"🗣️ *[5/6] Generate Khmer voice ({len(translated)} segments)...*\n"
            f"👨 `{KH_VOICE_MALE}` · 👩 `{KH_VOICE_FEMALE}`",
            parse_mode="Markdown"
        )
        dub_audio = await asyncio.to_thread(
            build_dub_audio, translated, video_dur, work_dir, voice_sample
        )

        # Step 5: Merge — replace audio 100%
        await status_msg.edit_text("🎬 *[6/6] Merge audio ចូល video...*", parse_mode="Markdown")
        await asyncio.to_thread(merge_audio_into_video, video_path, dub_audio, output_path)

        out_size = Path(output_path).stat().st_size
        if out_size < 1000:
            raise RuntimeError("Output video ខ្នាតតូចពេក!")

        logger.info(f"✅ Done: {output_path} ({out_size} bytes)")
        return output_path, srt_path, src_lang, video_title

    except Exception:
        cleanup(str(work_dir))
        raise


def download_url_video(url: str) -> str:
    """Download from YouTube, TikTok, or any yt-dlp supported URL."""
    job_id = uuid.uuid4().hex[:8]
    tmpl   = str(TEMP_DIR / f"{job_id}_dl.%(ext)s")
    opts   = {
        "format": "bestvideo[ext=mp4][height<=720]+bestaudio[ext=m4a]/best[ext=mp4][height<=720]/best[ext=mp4]/best",
        "outtmpl": tmpl,
        "merge_output_format": "mp4",
        "quiet": True, "no_warnings": True,
    }
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(url, download=True)
        actual = ydl.prepare_filename(info)
        if not actual.endswith(".mp4"):
            actual = actual.rsplit(".", 1)[0] + ".mp4"
    return actual




# ─────────────────────────────────────────────
# VOICE CLONE HANDLERS
# ─────────────────────────────────────────────

async def cmd_setvoice(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "🎤 *Set Voice Clone*\n\n"
        "ផ្ញើ voice message មួយ (5-30 វិនាទី) \n"
        "bot នឹង save ហើយប្រើសំឡេងអ្នកពេល dub វីដេអូ។\n\n"
        "_ចូរ record ដោយ natural, clear_",
        parse_mode="Markdown"
    )
    context.user_data["waiting_voice"] = True


async def cmd_clearvoice(update: Update, context: ContextTypes.DEFAULT_TYPE):
    uid = update.effective_user.id
    old = user_voice_samples.pop(uid, None)
    if old:
        Path(old).unlink(missing_ok=True)
    context.user_data["waiting_voice"] = False
    await update.message.reply_text(
        "🗑️ Voice sample បានលប់ចោល។\n"
        f"🇰🇭 ប្រើ edge-tts: `{KH_VOICE}` វិញ។",
        parse_mode="Markdown"
    )


async def handle_voice(update: Update, context: ContextTypes.DEFAULT_TYPE):
    uid = update.effective_user.id
    voice = update.message.voice or update.message.audio

    if not voice:
        return

    if not context.user_data.get("waiting_voice"):
        await update.message.reply_text(
            "💡 ចង់ clone សំឡេងអ្នក? ប្រើ /setvoice ជាមុន។"
        )
        return

    st = await update.message.reply_text("⏳ *Save voice sample...*", parse_mode="Markdown")
    try:
        job_id = uuid.uuid4().hex[:8]
        ogg_path = str(VOICE_DIR / f"{uid}_{job_id}.ogg")
        wav_path = str(VOICE_DIR / f"{uid}.wav")

        f = await context.bot.get_file(voice.file_id)
        await f.download_to_drive(ogg_path)

        # Convert ogg → wav 22050Hz mono (OpenVoice requirement)
        r = subprocess.run([
            "ffmpeg", "-y", "-i", ogg_path,
            "-ar", "22050", "-ac", "1", wav_path
        ], capture_output=True)
        Path(ogg_path).unlink(missing_ok=True)

        if r.returncode != 0:
            raise RuntimeError("Convert voice failed")

        # Remove old sample
        old = user_voice_samples.get(uid)
        if old and old != wav_path:
            Path(old).unlink(missing_ok=True)

        user_voice_samples[uid] = wav_path
        context.user_data["waiting_voice"] = False

        dur = voice.duration or 0
        mode = "🎤 OpenVoice Clone" if OPENVOICE_AVAILABLE else "⚠️ edge-tts (OpenVoice មិនទាន់ install)"
        await st.edit_text(
            f"✅ *Voice saved!* ({dur}s)\n\n"
            f"🔊 Mode: {mode}\n\n"
            "ឥឡូវផ្ញើ video ហើយ bot នឹងប្រើសំឡេងអ្នក!\n"
            "/clearvoice — លប់ sample",
            parse_mode="Markdown"
        )
    except Exception as e:
        await st.edit_text(f"❌ Save failed: `{e}`", parse_mode="Markdown")

# ─────────────────────────────────────────────
# HANDLERS
# ─────────────────────────────────────────────

async def cmd_start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "🎙️ *Khmer Dubbing Bot v6.2*\n"
        "_by Kairozen_\n\n"
        "✨ *ថ្មីក្នុង v5.2:*\n"
        "• 🏷️ Auto ចំណងជើងខ្មែរ តាមសាច់រឿង\n"
        "• ✂️ Video ធំ → split ជាភាគ ហើយ send ម្តងៗ\n"
        "• 🎵 YouTube · TikTok · Facebook · IG · Twitter\n"
        "• 🔁 Queue system\n\n"
        "ផ្ញើ:\n"
        "📁 Video file\n"
        "🔗 Link\n\n"
        "/help",
        parse_mode="Markdown"
    )


async def cmd_help(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "❓ *របៀបប្រើ:*\n\n"
        "ផ្ញើ video file (.mp4 .mkv .avi)\n"
        "ឬ link: YouTube · TikTok · Facebook · Instagram · Twitter\n\n"
        f"⚙️ Whisper: `{WHISPER_MODEL}`\n"
        f"🗣️ Voice: `{KH_VOICE}`\n"
        f"📦 Video ≤{MAX_SIZE_MB}MB → reply\\_video\n"
        f"📦 Video >{MAX_SIZE_MB}MB → reply\\_document\n\n"
        "🗣️ *Gender-aware voice:*\n"
        "👨 ប្រុស → `km-KH-PisethNeural`\n"
        "👩 ស្រី  → `km-KH-SreymomNeural`\n"
        "_(auto detect ពី pitch / pyannote)_\n\n"
        "🎤 *Voice Clone:*\n"
        "/setvoice → ផ្ញើ voice msg → bot clone tone\n"
        "/clearvoice → ត្រឡប់ default\n"
        f"🧬 OpenVoice v2: {'✅' if OPENVOICE_AVAILABLE else '❌ pip install openvoice'}\n"
        f"🎭 Pyannote: {'✅' if PYANNOTE_AVAILABLE else '❌ pip install pyannote.audio (+ HF_TOKEN)'}",
        parse_mode="Markdown"
    )


async def _do_process(update: Update, context: ContextTypes.DEFAULT_TYPE, video_path: str):
    msg    = update.message
    uid    = update.effective_user.id
    status = await msg.reply_text("⚙️ *កំពុង Process...*", parse_mode="Markdown")
    work_dir_ref = None
    voice_sample = user_voice_samples.get(uid)
    if voice_sample and not Path(voice_sample).exists():
        voice_sample = None
        user_voice_samples.pop(uid, None)
    try:
        output_path, srt_path, lang_name, video_title = await process_video(video_path, status, voice_sample=voice_sample)
        work_dir_ref = str(Path(output_path).parent)

        out_size_mb = Path(output_path).stat().st_size / 1024 / 1024
        await status.edit_text("✂️ *កំពុង Split / Upload...*", parse_mode="Markdown")

        voice_label = "🎤 Clone សំឡេងអ្នក" if voice_sample else f"👨`{KH_VOICE_MALE}` · 👩`{KH_VOICE_FEMALE}`"
        base_caption = (
            f"🎬 *{video_title}*\n\n"
            f"🌍 ភាសាដើម: `{lang_name}`\n"
            f"🇰🇭 Voice: {voice_label}\n"
            f"🔇 Audio ដើម: បានដក\n"
            f"_Kairozen Dubbing Bot v6.2_"
        )

        # Split if output > 45MB
        parts = await asyncio.to_thread(
            split_video_parts, output_path, Path(output_path).parent
        )
        total_parts = len(parts)

        for i, part_path in enumerate(parts, 1):
            part_mb   = Path(part_path).stat().st_size / 1024 / 1024
            part_cap  = base_caption
            if total_parts > 1:
                part_cap += f"\n📂 *ភាគ {i}/{total_parts}*"

            with open(part_path, "rb") as vf:
                if part_mb <= MAX_SIZE_MB:
                    await msg.reply_video(vf, caption=part_cap, parse_mode="Markdown")
                else:
                    fname = f"khmer_dubbed_part{i}.mp4" if total_parts > 1 else "khmer_dubbed.mp4"
                    await msg.reply_document(
                        vf, filename=fname,
                        caption=part_cap + f"\n📦 `{part_mb:.1f}MB`",
                        parse_mode="Markdown"
                    )

        # Send SRT once
        with open(srt_path, "rb") as sf:
            await msg.reply_document(sf, filename="khmer_subtitle.srt",
                                     caption="📄 SRT subtitle (ខ្មែរ)")

        await status.delete()
        if work_dir_ref:
            cleanup(work_dir_ref)

    except Exception as e:
        logger.exception("Process error")
        await status.edit_text(
            f"❌ *Error:*\n`{str(e)[:300]}`\n\n"
            "💡 ព្យាយាម video ខ្លីជាង 5 នាទី",
            parse_mode="Markdown"
        )
    finally:
        cleanup(video_path)
        active_jobs.discard(update.effective_user.id)


async def enqueue_job(update: Update, context: ContextTypes.DEFAULT_TYPE, video_path: str):
    """Add job to queue; notify position if waiting."""
    uid = update.effective_user.id

    if job_queue.qsize() >= MAX_QUEUE:
        await update.message.reply_text("⚠️ Queue ពេញហើយ! សូមព្យាយាម ១ ភ្លែតទៀត។")
        cleanup(video_path)
        return

    pos = job_queue.qsize() + (1 if uid in active_jobs else 0)
    if pos > 0:
        await update.message.reply_text(
            f"⏳ *Queue:* លេខ {pos + 1}\nរង់ចាំ job មុន រួចហើយនឹងចាប់ផ្ដើម។",
            parse_mode="Markdown"
        )

    await job_queue.put((update, context, video_path))


async def queue_worker():
    """Background worker — process one job at a time."""
    while True:
        update, context, video_path = await job_queue.get()
        uid = update.effective_user.id
        active_jobs.add(uid)
        try:
            await _do_process(update, context, video_path)
        finally:
            active_jobs.discard(uid)
            job_queue.task_done()


async def handle_video(update: Update, context: ContextTypes.DEFAULT_TYPE):
    msg   = update.message
    media = msg.video or msg.document
    if not media:
        await msg.reply_text("❌ មិនរកឃើញ video ទេ។")
        return

    size_mb = (media.file_size or 0) / 1024 / 1024
    if size_mb > MAX_DOC_SIZE_MB:
        await msg.reply_text(f"❌ File ធំពេក ({size_mb:.1f}MB)! Max {MAX_DOC_SIZE_MB}MB")
        return

    st = await msg.reply_text("⬇️ *Download...*", parse_mode="Markdown")
    job_id     = uuid.uuid4().hex[:8]
    video_path = str(TEMP_DIR / f"{job_id}_input.mp4")
    try:
        f = await context.bot.get_file(media.file_id)
        await f.download_to_drive(video_path)
        await st.delete()
    except Exception as e:
        await st.edit_text(f"❌ Download failed: `{e}`", parse_mode="Markdown")
        return

    await enqueue_job(update, context, video_path)


async def handle_text(update: Update, context: ContextTypes.DEFAULT_TYPE):
    text = update.message.text.strip()
    url_re = (
        r"(https?://)?(www\.)?"
        r"(youtube\.com/(watch\?v=|shorts/)|youtu\.be/"
        r"|tiktok\.com/|vm\.tiktok\.com/"
        r"|facebook\.com/|fb\.watch/"
        r"|instagram\.com/(reel|p|tv)/"
        r"|twitter\.com/\w+/status/|x\.com/\w+/status/"
        r")[\w\-\?=&@/%#.]+"
    )
    if not re.search(url_re, text):
        await update.message.reply_text(
            "💬 ផ្ញើ video file ឬ link:\n"
            "▸ YouTube / TikTok\n"
            "▸ Facebook / Instagram / Twitter\n/help",
        )
        return

    if "tiktok" in text.lower():
        platform = "TikTok"
    elif "facebook" in text.lower() or "fb.watch" in text.lower():
        platform = "Facebook"
    elif "instagram" in text.lower():
        platform = "Instagram"
    elif "twitter" in text.lower() or "x.com" in text.lower():
        platform = "Twitter/X"
    else:
        platform = "YouTube"

    st = await update.message.reply_text(f"⬇️ *{platform} Download...*", parse_mode="Markdown")
    video_path = None
    try:
        video_path = await asyncio.to_thread(download_url_video, text)
        size_mb = Path(video_path).stat().st_size / 1024 / 1024
        if size_mb > MAX_DOC_SIZE_MB:
            await st.edit_text(f"❌ Video ធំពេក ({size_mb:.1f}MB)!")
            cleanup(video_path)
            return
        await st.delete()
    except Exception as e:
        await st.edit_text(f"❌ Download failed:\n`{str(e)[:200]}`", parse_mode="Markdown")
        return

    await enqueue_job(update, context, video_path)


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

def main():
    global job_queue

    if not BOT_TOKEN:
        print("❌ Set BOT_TOKEN env var!\n   export BOT_TOKEN='xxx'")
        sys.exit(1)

    async def post_init(app):
        global job_queue
        job_queue = asyncio.Queue(maxsize=MAX_QUEUE)
        asyncio.create_task(queue_worker())
        logger.info("✅ Queue worker started")

    app = Application.builder().token(BOT_TOKEN).post_init(post_init).build()
    app.add_handler(CommandHandler("start", cmd_start))
    app.add_handler(CommandHandler("help",  cmd_help))
    app.add_handler(CommandHandler("setvoice",   cmd_setvoice))
    app.add_handler(CommandHandler("clearvoice", cmd_clearvoice))
    app.add_handler(MessageHandler(filters.VOICE | filters.AUDIO, handle_voice))
    app.add_handler(MessageHandler(
        filters.VIDEO | filters.Document.VIDEO | filters.Document.MimeType("video/mp4"),
        handle_video
    ))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_text))

    logger.info(f"🤖 Khmer Dubbing Bot v6.2 | voice={KH_VOICE} | whisper={WHISPER_MODEL}")
    app.run_polling(allowed_updates=Update.ALL_TYPES)


if __name__ == "__main__":
    main()
