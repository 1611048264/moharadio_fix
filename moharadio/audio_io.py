#!/usr/bin/env python3
"""Cross-Platform Universal Audio Loader & PCM WAV Writer (Linux / Windows / macOS).

Decoding priority:
  1. Native pure-NumPy RIFF/WAVE parser for all .wav files (8/16/24/32-bit PCM & 32/64-bit IEEE float);
  2. Cross-platform `ffmpeg` CLI for .m4a / .mp3 / .flac / .ogg / .aac / .mp4 / .mkv (standard on Linux GPU boxes);
  3. Optional `soundfile` / `torchaudio` Python backends if installed;
  4. Windows Media Foundation (`native/wmf_audio_decode.c`) auto-compiled fallback on Windows.
"""

from __future__ import annotations

import os
import pathlib
import shutil
import struct
import subprocess
import tempfile
import wave

import numpy as np

PKG_DIR = pathlib.Path(__file__).resolve().parent
REPO_ROOT = PKG_DIR.parent


def _read_wav_any(path: pathlib.Path) -> tuple[np.ndarray, int]:
    """Read 8/16/24/32-bit PCM or 32/64-bit IEEE float WAV -> float64 (N, C), sr."""
    raw_bytes = path.read_bytes()
    if len(raw_bytes) < 44 or raw_bytes[:4] != b"RIFF" or raw_bytes[8:12] != b"WAVE":
        raise ValueError(f"Not a standard RIFF/WAVE file: {path}")

    pos = 12
    fmt_tag = 1
    nch = 1
    sr = 48000
    bits = 16
    data_buf = b""

    while pos + 8 <= len(raw_bytes):
        cid = raw_bytes[pos:pos + 4]
        csz = struct.unpack_from("<I", raw_bytes, pos + 4)[0]
        cstart = pos + 8
        cend = min(len(raw_bytes), cstart + csz)
        if cid == b"fmt " and csz >= 16:
            fmt_tag, nch, sr, _, _, bits = struct.unpack_from("<HHIIHH", raw_bytes, cstart)
            if fmt_tag == 0xFFFE and csz >= 40:
                fmt_tag = struct.unpack_from("<H", raw_bytes, cstart + 24)[0]
        elif cid == b"data":
            data_buf = raw_bytes[cstart:cend]
            break
        pos = cstart + csz + (csz & 1)

    if not data_buf:
        raise ValueError(f"No 'data' chunk found in WAV: {path}")

    if fmt_tag == 1:
        if bits == 8:
            arr = (np.frombuffer(data_buf, dtype=np.uint8).astype(np.float64) - 128.0) / 128.0
        elif bits == 16:
            arr = np.frombuffer(data_buf, dtype="<i2").astype(np.float64) / 32768.0
        elif bits == 24:
            n_samp = len(data_buf) // 3
            b = np.frombuffer(data_buf[:n_samp * 3], dtype=np.uint8).reshape(n_samp, 3)
            i32 = (b[:, 0].astype(np.int32)
                   | (b[:, 1].astype(np.int32) << 8)
                   | (b[:, 2].astype(np.int32) << 16))
            i32 = np.where(i32 & 0x800000, i32 - 0x1000000, i32)
            arr = i32.astype(np.float64) / 8388608.0
        elif bits == 32:
            arr = np.frombuffer(data_buf, dtype="<i4").astype(np.float64) / 2147483648.0
        else:
            raise ValueError(f"Unsupported PCM bit depth: {bits}")
    elif fmt_tag == 3:
        if bits == 32:
            arr = np.frombuffer(data_buf, dtype="<f4").astype(np.float64)
        elif bits == 64:
            arr = np.frombuffer(data_buf, dtype="<f8").copy()
        else:
            raise ValueError(f"Unsupported float WAV bit depth: {bits}")
    else:
        raise ValueError(f"Unsupported WAV format tag: 0x{fmt_tag:04x}")

    n_frames = len(arr) // nch
    return arr[:n_frames * nch].reshape(n_frames, nch), int(sr)


def _ensure_wmf_decoder() -> pathlib.Path | None:
    """Locate or auto-compile wmf_audio_decode.exe on Windows."""
    if os.name != "nt":
        return None
    cache_dir = REPO_ROOT / ".cache"
    exe_path = cache_dir / "wmf_audio_decode.exe"
    src_path = PKG_DIR / "native" / "wmf_audio_decode.c"
    if exe_path.exists():
        return exe_path
    if not src_path.exists():
        return None

    gcc = shutil.which("gcc")
    if not gcc:
        cand = pathlib.Path(r"C:\Program Files\mingw64\bin\gcc.exe")
        if cand.exists():
            gcc = str(cand)
    if not gcc:
        return None

    cache_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        gcc, "-O2", "-municode", str(src_path),
        "-lmfplat", "-lmfreadwrite", "-lmfuuid", "-lole32",
        "-o", str(exe_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    return exe_path if (res.returncode == 0 and exe_path.exists()) else None


def load_audio(
    path: pathlib.Path | str,
    channel: str = "mix",
    t_start: float = 0.0,
    t_end: float | None = None,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Load audio/video file -> (mono_selected, full_channels, sample_rate)."""
    path = pathlib.Path(path)
    if path.suffix.lower() == ".wav":
        pcm, sr = _read_wav_any(path)
    else:
        decoded = False
        pcm = np.zeros((0, 1), dtype=np.float64)
        sr = 48000
        with tempfile.TemporaryDirectory(prefix="moharadio_") as tmpd:
            tmp_wav = pathlib.Path(tmpd) / "decoded.wav"
            ffmpeg = shutil.which("ffmpeg")
            if ffmpeg:
                r = subprocess.run(
                    [ffmpeg, "-y", "-v", "error", "-i", str(path), "-acodec", "pcm_s16le", str(tmp_wav)],
                    capture_output=True, text=True,
                )
                if r.returncode == 0 and tmp_wav.exists():
                    pcm, sr = _read_wav_any(tmp_wav)
                    decoded = True

            if not decoded:
                try:
                    import soundfile as sf  # type: ignore[import-not-found]
                    data_sf, sr_sf = sf.read(str(path), always_2d=True, dtype="float64")
                    pcm, sr = data_sf, int(sr_sf)
                    decoded = True
                except Exception:
                    pass

            if not decoded:
                wmf_exe = _ensure_wmf_decoder()
                if wmf_exe:
                    r = subprocess.run([str(wmf_exe), str(path), str(tmp_wav)], capture_output=True, text=True)
                    if r.returncode == 0 and tmp_wav.exists():
                        pcm, sr = _read_wav_any(tmp_wav)
                        decoded = True

            if not decoded:
                raise RuntimeError(
                    f"Cannot decode '{path.name}': install `ffmpeg` (Linux: sudo apt install ffmpeg / Windows: winget install Gyan.FFmpeg)."
                )

    i0 = max(0, int(round(t_start * sr)))
    i1 = len(pcm) if t_end is None else min(len(pcm), int(round(t_end * sr)))
    if i1 <= i0:
        raise ValueError(f"Empty time slice [{t_start}, {t_end}] on {len(pcm)/sr:.2f}s audio.")

    sub = pcm[i0:i1]
    if sub.shape[1] == 1 or channel == "left":
        mono = sub[:, 0].copy()
    elif channel == "right":
        mono = sub[:, min(1, sub.shape[1] - 1)].copy()
    else:
        mono = np.mean(sub, axis=1)
    return mono, pcm, sr


def write_wav_int16(path: pathlib.Path | str, data: np.ndarray, sr: int) -> None:
    """Write (N,) or (N, C) float array in [-1, +1] as 16-bit PCM WAV."""
    path = pathlib.Path(path)
    arr = np.asarray(data, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    pcm16 = np.clip(np.round(arr * 30000.0), -32767, 32767).astype("<i2")
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(arr.shape[1])
        wf.setsampwidth(2)
        wf.setframerate(int(sr))
        wf.writeframes(pcm16.tobytes())
