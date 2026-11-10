"""
M2 - Synchronisation and frame export.

Phones never start recording at the same instant. We clap once at the start
(and once at the end) of the take; the clap is a sharp jump in loudness that we
find in every video's audio track. Its time in each video gives the offset
between videos. Then every video is cut so that frame 0 is the clap instant.

Input : captures/<name>/raw/cam_XX.mp4
Output: captures/<name>/frames/cam_XX/frame_NNNNN.png  (identical numbering)
        captures/<name>/sync.json                      (offsets, fps, drift check)

Fallback without sound: method="flash" finds a sudden brightness jump instead
(a phone flashlight pointed at all cameras).
"""
from __future__ import annotations

import json
import subprocess
import tempfile
import wave
from pathlib import Path

import numpy as np

from .io import Capture


# ------------------------------------------------------------------ ffmpeg helpers
def _run(cmd: list[str]) -> None:
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def video_duration(video: Path) -> float:
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                          "-of", "default=nw=1:nk=1", str(video)],
                         capture_output=True, text=True, check=True).stdout
    return float(out.strip())


def load_audio(video: Path, sr: int = 16000) -> np.ndarray:
    """Mono audio as float32 in [-1, 1]."""
    with tempfile.TemporaryDirectory() as td:
        wav = Path(td) / "a.wav"
        _run(["ffmpeg", "-y", "-i", str(video), "-vn", "-ac", "1", "-ar", str(sr), str(wav)])
        with wave.open(str(wav)) as w:
            x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32)
    return x / 32768.0


def brightness_curve(video: Path, t0: float, t1: float, fps: float) -> np.ndarray:
    """Mean brightness of each frame between t0 and t1 (computed on tiny frames)."""
    w, h = 64, 36
    raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", str(t0), "-t", str(t1 - t0), "-i", str(video),
                          "-vf", f"scale={w}:{h},format=gray", "-r", str(fps), "-f", "rawvideo", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.uint8).reshape(-1, h * w).mean(axis=1)


# ------------------------------------------------------------------ event detection
def clap_time(x: np.ndarray, sr: int, t0: float, t1: float, hop_s: float = 0.002) -> float:
    """Time (s) of the sharpest rise in loudness between t0 and t1."""
    hop = int(sr * hop_s)
    seg = x[int(t0 * sr):int(t1 * sr)]
    n = len(seg) // hop
    env = np.sqrt((seg[:n * hop].reshape(n, hop) ** 2).mean(axis=1) + 1e-12)   # loudness every 2 ms
    rise = np.diff(env, prepend=env[0])
    return t0 + int(np.argmax(rise)) * hop / sr


def flash_time(video: Path, t0: float, t1: float, fps: float) -> float:
    b = brightness_curve(video, t0, t1, fps)
    return t0 + int(np.argmax(np.diff(b, prepend=b[0]))) / fps


# ------------------------------------------------------------------ main entry
def sync_capture(capture: Capture, method: str = "audio", fps: float = 30.0, search_s: float = 5.0,
                 skip_s: float = 0.5, duration_s: float | None = None, width: int | None = None) -> dict:
    """Find the clap in every raw video, then export synced frames.

    skip_s: seconds kept out after the clap (the hands are in view). Use 0 for synthetic tests.
    width : optional output width in pixels (e.g. 1280) to save memory later.
    """
    videos = sorted(capture.raw_dir.glob("cam_*.mp4"))
    if len(videos) < 2:
        raise FileNotFoundError(f"need raw/cam_XX.mp4 videos in {capture.raw_dir}")
    audio = {}
    info = []
    for v in videos:
        dur = video_duration(v)
        win = min(search_s, dur / 2)            # start and end windows must not overlap
        if method == "audio":
            audio[v] = load_audio(v)
            t_start = clap_time(audio[v], 16000, 0.0, win)
            t_end = clap_time(audio[v], 16000, dur - win, dur)
        else:
            t_start = flash_time(v, 0.0, win, fps)
            t_end = flash_time(v, dur - win, dur, fps)
        info.append(dict(camera=v.stem, video=str(v), duration=dur, start_event=t_start, end_event=t_end))

    # Drift check: time between the two claps must be the same in every video.
    spans = np.array([c["end_event"] - c["start_event"] for c in info])
    drift_ms = (spans - spans[0]) * 1000
    for c, d in zip(info, drift_ms):
        c["drift_ms"] = float(d)
        c["offset_s"] = c["start_event"] - info[0]["start_event"]
    starts = [c["start_event"] + skip_s for c in info]
    length = min(c["duration"] - s for c, s in zip(info, starts))
    if duration_s:
        length = min(length, duration_s)

    report = dict(method=method, fps=fps, skip_s=skip_s, length_s=length,
                  max_drift_ms=float(np.abs(drift_ms).max()), frame_ms=1000 / fps, cameras=info)
    if report["max_drift_ms"] > 1000 / fps:
        report["warning"] = "drift larger than one frame: check constant frame rate or the detected claps"

    for c, s in zip(info, starts):
        out = capture.path("frames", c["camera"])
        out.mkdir(parents=True, exist_ok=True)
        for old in out.glob("frame_*.png"):
            old.unlink()
        vf = f"fps={fps}" + (f",scale={width}:-2" if width else "")
        # "-ss" after "-i" seeks exactly (frame-accurate) instead of to the nearest keyframe
        _run(["ffmpeg", "-y", "-i", c["video"], "-ss", f"{s:.4f}", "-t", f"{length:.4f}",
              "-vf", vf, "-start_number", "0", str(out / "frame_%05d.png")])
        c["frames"] = len(list(out.glob("frame_*.png")))

    (capture.root / "sync.json").write_text(json.dumps(report, indent=2))
    return report


def extract_clip_frames(video: Path, out_dir: Path, n: int = 10, every_s: float = 0.3,
                        width: int | None = None) -> list[Path]:
    """Extract n frames from a calibration clip (board/, empty/ or lens/ videos)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    vf = f"fps={1 / every_s}" + (f",scale={width}:-2" if width else "")
    _run(["ffmpeg", "-y", "-i", str(video), "-vf", vf, "-frames:v", str(n),
          "-start_number", "0", str(out_dir / "frame_%05d.png")])
    return sorted(out_dir.glob("frame_*.png"))


def clip_frames(clip_root: Path, cam: str, **kw) -> list[Path]:
    """Frames of a calibration clip: from cam_XX/ images if present, else from cam_XX.mp4."""
    d = clip_root / cam
    if d.is_dir() and any(d.glob("*.png")):
        return sorted(d.glob("*.png"))
    v = clip_root / f"{cam}.mp4"
    if v.exists():
        return extract_clip_frames(v, d, **kw)
    return []
