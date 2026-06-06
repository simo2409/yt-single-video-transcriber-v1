"""
YouTube single-video transcriber: downloads a video as MP4,
extracts audio as MP3, converts to WAV, and transcribes with whisper.cpp.

Usage:
    uv run main.py <youtube-url> [--output-dir PATH] [--language LANG]
"""

import argparse
import json
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path

# ── Configuration ──────────────────────────────────────────────────────────────

CONFIG_FILE = Path(__file__).parent / "config.json"


def load_config() -> dict:
    return json.loads(CONFIG_FILE.read_text())


# ── Logging ────────────────────────────────────────────────────────────────────

def log(msg: str) -> None:
    ts = datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


# ── Helpers ────────────────────────────────────────────────────────────────────

def slugify(text: str) -> str:
    text = re.sub(r"[^\w\s-]", "", text.lower())
    return re.sub(r"[\s_-]+", "-", text).strip("-")[:80]


def video_id_from_url(url: str) -> str | None:
    m = re.search(r"(?:v=|youtu\.be/)([a-zA-Z0-9_-]{11})", url)
    return m.group(1) if m else None


_SEGMENT_RE = re.compile(
    r'\[(\d{2}:\d{2}:\d{2}\.\d{3}) --> (\d{2}:\d{2}:\d{2}\.\d{3})\]\s*(.*)'
)


# ── Download & conversion steps ────────────────────────────────────────────────

def fetch_video_metadata(url: str) -> dict:
    log("  Fetching video metadata …")
    result = subprocess.run(
        [sys.executable, "-m", "yt_dlp", "-J", "--no-download", "--no-warnings", url],
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(result.stdout)


def download_mp4(url: str, dest_dir: Path, dest_stem: str) -> Path:
    log(f"  ↓ Downloading MP4 …")
    output_template = str(dest_dir / f"{dest_stem}.%(ext)s")
    subprocess.run(
        [
            sys.executable,
            "-m",
            "yt_dlp",
            "-f",
            "bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best",
            "--merge-output-format",
            "mp4",
            "--no-warnings",
            "-o",
            output_template,
            url,
        ],
        check=True,
        capture_output=True,
    )
    mp4_path = dest_dir / f"{dest_stem}.mp4"
    if not mp4_path.exists():
        mp4s = list(dest_dir.glob("*.mp4"))
        if mp4s:
            mp4_path = mp4s[0]
    log(f"  ✓ MP4 saved: {mp4_path.name} ({mp4_path.stat().st_size // (1024 * 1024)} MB)")
    return mp4_path


def extract_mp3(mp4: Path, mp3: Path) -> None:
    log("  ⚙ Extracting MP3 from MP4 …")
    subprocess.run(
        [
            "ffmpeg", "-y",
            "-i", str(mp4),
            "-vn",
            "-acodec", "libmp3lame",
            "-q:a", "0",
            str(mp3),
        ],
        check=True,
        capture_output=True,
    )
    log(f"  ✓ MP3 extracted: {mp3.name} ({mp3.stat().st_size // 1024} KB)")


def convert_to_wav(mp3: Path, wav: Path) -> None:
    log("  ⚙ Converting to WAV (16 kHz mono) …")
    subprocess.run(
        [
            "ffmpeg", "-y",
            "-i", str(mp3),
            "-ar", "16000",
            "-ac", "1",
            "-c:a", "pcm_s16le",
            str(wav),
        ],
        check=True,
        capture_output=True,
    )
    log(f"  ✓ WAV ready: {wav.name}")


# ── Whisper transcription ──────────────────────────────────────────────────────

def _ts_to_sec(ts: str) -> float:
    h, m, s = ts.split(":")
    return int(h) * 3600 + int(m) * 60 + float(s)


def _parse_segments(output: str) -> list[tuple[float, float, str]]:
    out = []
    for line in output.splitlines():
        m = _SEGMENT_RE.match(line.strip())
        if m:
            out.append((_ts_to_sec(m.group(1)), _ts_to_sec(m.group(2)), m.group(3).strip()))
    return out


def _is_loop(text: str) -> bool:
    words = [w.lower().strip(".,!?;:\"'") for w in text.split()]
    words = [w for w in words if w]
    if len(words) < 6:
        return False
    top = max(set(words), key=words.count)
    return words.count(top) / len(words) >= 0.4


def _run_whisper(wav: Path, whisper_bin: Path, model: Path, whisper_dir: Path, language: str) -> str:
    result = subprocess.run(
        [
            str(whisper_bin),
            "-m", str(model),
            "-f", str(wav.resolve()),
            "--language", language,
        ],
        check=True,
        capture_output=True,
        text=True,
        cwd=str(whisper_dir),
    )
    return result.stdout


def _cut_wav(src: Path, dest: Path, start_sec: float) -> None:
    subprocess.run(
        [
            "ffmpeg", "-y",
            "-i", str(src),
            "-ss", str(start_sec),
            "-ar", "16000",
            "-ac", "1",
            "-c:a", "pcm_s16le",
            str(dest),
        ],
        check=True,
        capture_output=True,
    )


def transcribe(
    wav: Path,
    txt: Path,
    whisper_dir: Path,
    whisper_model: str,
    language: str,
    title: str | None = None,
    upload_date: str | None = None,
) -> None:
    log("  🎙 Transcribing with whisper.cpp …")
    whisper_bin = whisper_dir / "build/bin/whisper-cli"
    model = whisper_dir / whisper_model

    collected: list[str] = []
    current_wav = wav
    temp_wavs: list[Path] = []
    abs_offset = 0.0
    MAX_PASSES = 8

    try:
        for pass_num in range(MAX_PASSES):
            if pass_num > 0:
                log(f"  🔄 Pass {pass_num + 1}: restarting from {abs_offset:.1f}s …")

            raw = _run_whisper(current_wav, whisper_bin, model, whisper_dir, language)
            segments = _parse_segments(raw)

            if not segments:
                break

            loop_start: float | None = None
            for start, end, text in segments:
                if _is_loop(text):
                    loop_start = start
                    log(f"  ⚠ Loop at +{start:.1f}s (abs {abs_offset + start:.1f}s) — skipping ahead")
                    break
                collected.append(text)

            if loop_start is None:
                break

            skip = loop_start + 0.5
            remaining = segments[-1][1] - skip
            if remaining < 2.0:
                log("  ℹ Less than 2s remaining after loop — stopping.")
                break

            temp_wav = wav.parent / f"_temp_{pass_num}.wav"
            temp_wavs.append(temp_wav)
            _cut_wav(current_wav, temp_wav, skip)
            abs_offset += skip
            current_wav = temp_wav

    finally:
        for f in temp_wavs:
            f.unlink(missing_ok=True)

    final = "\n".join(t for t in collected if t)

    header_lines = []
    if title:
        header_lines.append(f"Title: {title}")
    if upload_date and len(str(upload_date)) == 8:
        ud = str(upload_date)
        header_lines.append(f"Published: {ud[:4]}-{ud[4:6]}-{ud[6:]}")

    if header_lines:
        final = "\n".join(header_lines) + "\n\n" + final

    txt.write_text(final)
    log(f"  ✓ Transcript saved: {txt.name} ({len(final)} chars)")


# ── Main ───────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download a YouTube video, extract audio and transcribe it with whisper.cpp."
    )
    parser.add_argument("url", help="YouTube video URL")
    parser.add_argument("--output-dir", help="Override output_dir from config.json")
    parser.add_argument("--language", help="Override transcription language from config.json")
    args = parser.parse_args()

    cfg = load_config()
    whisper_dir = Path(cfg["whisper_dir"])
    whisper_model = cfg["whisper_model"]
    language = args.language or cfg.get("language", "it")
    output_dir = Path(args.output_dir) if args.output_dir else Path(cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    want_mp4 = cfg.get("output_mp4", False)
    want_mp3 = cfg.get("output_mp3", False)
    want_wav = cfg.get("output_wav", False)
    want_txt = cfg.get("output_txt", True)

    url = args.url

    log(f"Processing: {url}")

    try:
        meta = fetch_video_metadata(url)
    except subprocess.CalledProcessError as e:
        log(f"✗ Failed to fetch metadata: {e.stderr[:200] if e.stderr else e}")
        sys.exit(1)

    video_id = meta.get("id") or video_id_from_url(url) or "video"
    title = meta.get("title", "untitled")
    upload_date = meta.get("upload_date")

    stem = f"{slugify(title)}-{video_id}"
    video_dir = output_dir / stem
    video_dir.mkdir(parents=True, exist_ok=True)

    mp4_path = video_dir / f"{stem}.mp4"
    mp3_path = video_dir / f"{stem}.mp3"
    wav_path = video_dir / f"{stem}.wav"
    txt_path = video_dir / f"{stem}.txt"

    try:
        if not mp4_path.exists():
            download_mp4(url, video_dir, stem)
        else:
            log("  ℹ MP4 already exists, skipping download")

        if not mp3_path.exists():
            extract_mp3(mp4_path, mp3_path)
        else:
            log("  ℹ MP3 already exists, skipping extraction")

        if (want_txt or want_wav) and not wav_path.exists():
            convert_to_wav(mp3_path, wav_path)
        elif wav_path.exists():
            log("  ℹ WAV already exists, skipping conversion")

        if want_txt and not txt_path.exists():
            transcribe(wav_path, txt_path, whisper_dir, whisper_model, language, title, upload_date)
        elif txt_path.exists():
            log("  ℹ Transcript already exists, skipping transcription")

        if not want_mp4 and mp4_path.exists():
            mp4_path.unlink()
        if not want_mp3 and mp3_path.exists():
            mp3_path.unlink()
        if not want_wav and wav_path.exists():
            wav_path.unlink()

    except subprocess.CalledProcessError as e:
        log(f"✗ Subprocess error: {e.stderr[:300] if e.stderr else e}")
        sys.exit(1)
    except Exception as e:
        log(f"✗ Unexpected error: {e}")
        sys.exit(1)

    log(f"\n✓ Done → {video_dir}")


if __name__ == "__main__":
    main()
