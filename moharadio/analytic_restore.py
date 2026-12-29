#!/usr/bin/env python3
"""EM Audio -> Original 3-Level Line-to-Line Voltage & 3-Phase PWM Gate Restorer.

Compensates the two dominant physical distortions of railway traction VVVF
electromagnetic pickup recordings:
  1. AC Coupling (inductive coil / preamp RC blocking capacitor + ADC DC-block),
     which attenuates & phase-shifts the fundamental (f1 = 15..120 Hz) and causes
     severe baseline sinusoidal swing and flat-top pulse droop;
  2. Conductive Shielding / Eddy-Current Diffusion (inverter enclosure, carbody
     floor, stator frame), which rolls off and lags high-frequency edges.

Pipeline:
  - Stage 1: Automatic (or manual) 1P six-step window detection & de-chirped
             instantaneous-phase coherent averaging -> empirical complex channel
             H(f) = H_AC(f) * H_shield(f) + spatial coupling angle offset d_psi.
             (Falls back cleanly to blind 3-level plateau optimization if the
             clip contains no 1P six-step region.)
  - Stage 2: Streaming 50%-overlap-add regularized Wiener inverse equalization
             + switching-edge step-height auto-gain (immune to train distance &
             recorder AGC variations) + half-cycle unipolar Zero-Rail Clamping.
  - Stage 3: Vectorized batch 3-state Viterbi decoder -> glitch-free 3-level
             line-to-line voltage q_ab(t) in {-1, 0, +1}.
  - Stage 4: 3-phase bridge switching state reconstruction (s_a, s_b, s_c) in
             {0, 1}^3 via instantaneous fundamental/carrier phase alignment and
             Hamming-distance-1 zero-vector (000 vs 111) disambiguation.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import pathlib
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import wave
from dataclasses import asdict, dataclass

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


# ---------------------------------------------------------------------------
# Universal Audio Loader (.wav 16/24/32-bit PCM & IEEE float + .m4a/.mp3/...)
# ---------------------------------------------------------------------------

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
            if fmt_tag == 0xFFFE and csz >= 40:  # WAVE_FORMAT_EXTENSIBLE
                fmt_tag = struct.unpack_from("<H", raw_bytes, cstart + 24)[0]
        elif cid == b"data":
            data_buf = raw_bytes[cstart:cend]
            break
        pos = cstart + csz + (csz & 1)

    if not data_buf:
        raise ValueError(f"No 'data' chunk found in WAV: {path}")

    if fmt_tag == 1:  # PCM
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
    elif fmt_tag == 3:  # IEEE float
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


def _ensure_wmf_decoder(tool_dir: pathlib.Path) -> pathlib.Path | None:
    """Locate or auto-compile wmf_audio_decode.exe on Windows."""
    if os.name != "nt":
        return None
    cache_dir = tool_dir.parent / ".cache"
    exe_path = cache_dir / "wmf_audio_decode.exe"
    src_path = tool_dir / "native" / "wmf_audio_decode.c"
    if exe_path.exists():
        return exe_path
    if not src_path.exists():
        return None

    gcc = shutil.which("gcc")
    if not gcc:
        candidate = pathlib.Path(r"C:\Program Files\mingw64\bin\gcc.exe")
        if candidate.exists():
            gcc = str(candidate)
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
    path: pathlib.Path,
    channel: str = "mix",
    t_start: float = 0.0,
    t_end: float | None = None,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Load audio file -> (mono_selected, full_channels_slice, sample_rate)."""
    tool_dir = pathlib.Path(__file__).resolve().parent
    if path.suffix.lower() == ".wav":
        pcm, sr = _read_wav_any(path)
    else:
        with tempfile.TemporaryDirectory(prefix="em_restore_") as tmpd:
            tmp_wav = pathlib.Path(tmpd) / "decoded.wav"
            ffmpeg = shutil.which("ffmpeg")
            decoded = False
            if ffmpeg:
                r = subprocess.run(
                    [ffmpeg, "-y", "-v", "error", "-i", str(path), "-acodec", "pcm_s16le", str(tmp_wav)],
                    capture_output=True, text=True,
                )
                decoded = (r.returncode == 0 and tmp_wav.exists())
            if not decoded:
                wmf_exe = _ensure_wmf_decoder(tool_dir)
                if wmf_exe:
                    r = subprocess.run([str(wmf_exe), str(path), str(tmp_wav)], capture_output=True, text=True)
                    decoded = (r.returncode == 0 and tmp_wav.exists())
            if not decoded:
                raise RuntimeError(
                    f"Cannot decode '{path.name}': install ffmpeg or MinGW-w64 gcc (for Windows Media Foundation helper)."
                )
            pcm, sr = _read_wav_any(tmp_wav)

    i0 = max(0, int(round(t_start * sr)))
    i1 = len(pcm) if t_end is None else min(len(pcm), int(round(t_end * sr)))
    if i1 <= i0:
        raise ValueError(f"Empty time slice [{t_start}, {t_end}] on {len(pcm)/sr:.2f}s audio.")

    # Keep full audio accessible via helper if needed, return requested slice
    sub = pcm[i0:i1]
    if sub.shape[1] == 1 or channel == "left":
        mono = sub[:, 0].copy()
    elif channel == "right":
        mono = sub[:, min(1, sub.shape[1] - 1)].copy()
    else:
        mono = np.mean(sub, axis=1)
    return mono, pcm, sr


def write_wav_int16(path: pathlib.Path, data: np.ndarray, sr: int) -> None:
    """Write (N,) or (N, C) float array in [-1, +1] as 16-bit PCM WAV."""
    arr = np.asarray(data, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    pcm16 = np.clip(np.round(arr * 30000.0), -32767, 32767).astype("<i2")
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(arr.shape[1])
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())


# ---------------------------------------------------------------------------
# Stage 1: Automatic 1P Detection & De-chirped Complex Channel Calibration
# ---------------------------------------------------------------------------

@dataclass
class ChannelCalibration:
    method: str
    cal_time_s: float
    cal_f1_hz: float
    cal_cycles: int
    f_hp1_hz: float
    f_hp2_hz: float
    spatial_offset_deg: float
    polarity: int
    ref_step_amp: float
    freqs_hz: list[float]
    shield_log_mag: list[float]
    shield_phase_rad: list[float]
    h1_atten_db: float
    h1_phase_deg: float


def find_best_1p_window(mono_full: np.ndarray, sr: int) -> tuple[float, float, float] | None:
    """Scan full audio for cleanest true 1P six-step window -> (score, t_center_s, f1_hz).

    Rejects synchronous 3P/5P/7P/9P coasting windows by verifying that h * A_h
    across h = 5..25 follows a smooth channel curve (quadratic fit residual < 2.0 dB,
    no high-order PWM carrier lobes) and weighting by fundamental h1 presence.
    """
    dur = len(mono_full) / sr
    wlen = min(len(mono_full), int(0.24 * sr))
    if wlen < 2048:
        return None
    step_s = max(0.35, min(1.2, dur / 90.0))
    win = np.hanning(wlen)
    nfft = 65536
    df = sr / nfft
    f_grid = np.arange(42.0, 125.0, 0.25)
    hs_chk = np.array([5, 7, 11, 13, 17, 19, 23, 25], dtype=np.float64)

    global_rms = float(np.sqrt(np.mean(mono_full ** 2))) + 1e-12
    best: tuple[float, float, float] | None = None

    for tc in np.arange(wlen / (2 * sr), dur - wlen / (2 * sr), step_s):
        i0 = int(round(tc * sr)) - wlen // 2
        seg = mono_full[i0:i0 + wlen]
        seg_rms = float(np.sqrt(np.mean(seg ** 2)))
        if seg_rms < 0.15 * global_rms or np.max(np.abs(seg)) < 1e-4:
            continue
        X = np.abs(np.fft.rfft(seg * win, n=nfft))
        bins = np.round(np.outer(f_grid, [1, 5, 7, 11, 13, 17, 19]) / df).astype(int)
        valid = bins < len(X)
        scores = np.sum(np.where(valid, X[np.minimum(bins, len(X) - 1)], 0.0), axis=1)
        f1 = float(f_grid[int(np.argmax(scores))])

        # Peak-pick exact amplitudes at h = 1 and h = 5..25
        def pk_amp(h_val: float) -> float:
            kc = int(round(h_val * f1 / df))
            if kc < 2 or kc >= len(X) - 3:
                return 1e-12
            return float(np.max(X[kc - 2:kc + 3])) + 1e-12

        a1 = pk_amp(1.0)
        amps = np.array([pk_amp(h) for h in hs_chk])
        # True 1P has no PWM carrier bump: h*A_h at h=17,19,23,25 cannot exceed h=5,7 by >2.5 dB
        ha_db = 20.0 * np.log10(hs_chk * amps)
        if np.max(ha_db[2:]) > np.max(ha_db[:2]) + 2.5:
            continue

        # Smoothness check: fit quadratic to ha_db vs log10(h); true 1P has RMS residual < 2.0 dB!
        lx = np.log10(hs_chk)
        poly = np.polyfit(lx, ha_db, 2)
        rms_1p_db = float(np.sqrt(np.mean((ha_db - np.polyval(poly, lx)) ** 2)))
        if rms_1p_db > 2.1:
            continue

        b_lo, b_hi = int(120.0 / df), min(len(X), int(3200.0 / df))
        tot_e = float(np.sum(X[b_lo:b_hi] ** 2)) + 1e-18
        harm_e = 0.0
        for h in (1, 5, 7, 11, 13, 17, 19, 23, 25, 29, 31, 35, 37):
            if h * f1 < 3200.0:
                k0 = max(b_lo, int(round((h * f1 - 7.0) / df)))
                k1 = min(b_hi, int(round((h * f1 + 7.0) / df)) + 1)
                harm_e += float(np.sum(X[k0:k1] ** 2))
        purity = harm_e / tot_e
        if purity < 0.65:
            continue

        # Prefer high fundamental M (full 1P vs low-M coasting) and low 1/h fit residual
        h1_ratio = min(2.0, (a1 / (5.0 * amps[0])) * 4.0)
        score = purity * (0.5 + h1_ratio) / (0.35 + rms_1p_db)
        if best is None or score > best[0]:
            best = (score, float(tc), f1)
    return best


def calibrate_from_1p(
    mono_full: np.ndarray,
    sr: int,
    t_center: float,
    f1_hint: float | None = None,
    f_hp2_default: float = 18.0,
) -> ChannelCalibration:
    """De-chirped 1P calibration of AC-coupling poles, shielding complex H(f), and spatial angle."""
    dur_win = 0.30
    i0 = max(0, min(len(mono_full) - int(dur_win * sr), int(round((t_center - dur_win / 2) * sr))))
    sig = mono_full[i0:i0 + int(dur_win * sr)]
    N1 = len(sig)

    # Coarse f1 refinement if hint not supplied
    F_pad = np.abs(np.fft.rfft(sig * np.hanning(N1), n=131072))
    df_p = sr / 131072.0
    if f1_hint is None:
        fg = np.arange(38.0, 128.0, 0.2)
        b = np.round(np.outer(fg, [5, 7, 11, 13, 17, 19]) / df_p).astype(int)
        f1_hint = float(fg[int(np.argmax(np.sum(F_pad[np.minimum(b, len(F_pad) - 1)], axis=1)))])

    ests = []
    for hr in (5, 7, 11, 13, 17, 19):
        kh = int(round(hr * f1_hint / df_p))
        if 15 < kh < len(F_pad) - 16:
            kp = kh + int(np.argmax(F_pad[kh - 12:kh + 13])) - 12
            ests.append((kp * df_p) / hr)
    f1_c = float(np.median(ests)) if ests else float(f1_hint)

    # Track instantaneous phase via 5*f1 analytic narrowband filter (de-chirps speed slew!)
    F1 = np.fft.rfft(sig)
    F_h5 = np.zeros(N1, dtype=np.complex128)
    bw = max(30.0, 0.42 * f1_c)
    k_lo = max(1, int(round((5.0 * f1_c - bw) * N1 / sr)))
    k_hi = min(len(F1) - 1, int(round((5.0 * f1_c + bw) * N1 / sr)))
    F_h5[k_lo:k_hi + 1] = 2.0 * F1[k_lo:k_hi + 1]
    phi5 = np.unwrap(np.angle(np.fft.ifft(F_h5)))

    trim = int(0.035 * sr)
    theta1 = (phi5[trim:N1 - trim] - phi5[trim]) / 5.0
    n_cyc = max(4, int(theta1[-1] // (2.0 * np.pi)))
    f1_exact = float((theta1[-1] - theta1[0]) / (2.0 * np.pi * ((N1 - 2 * trim) / sr)))

    n_grid = 2048
    th_grid = np.linspace(0.0, 2.0 * np.pi, n_grid, endpoint=False)
    avg_1p = np.zeros(n_grid)
    sig_sub = sig[trim:N1 - trim]
    for c in range(n_cyc):
        avg_1p += np.interp(c * 2.0 * np.pi + th_grid, theta1, sig_sub) / n_cyc

    Yr = np.fft.rfft(avg_1p)
    hs = [h for h in range(1, 105, 2) if h % 3 != 0 and h * f1_exact <= min(9000.0, 0.40 * sr)]
    f_hs = np.array(hs, dtype=np.float64) * f1_exact
    sh_arr = np.array([1.0 if (h % 6 == 1) else -1.0 for h in hs])
    h_arr = np.array(hs, dtype=np.float64)

    sa0 = np.where(np.sin(th_grid) >= 0.0, 0.5, -0.5)
    sb0 = np.where(np.sin(th_grid - 2.0 * np.pi / 3.0) >= 0.0, 0.5, -0.5)
    V_ab0 = np.fft.rfft(sa0 - sb0)[hs]
    Y_sub = Yr[hs]

    # Search fundamental angle th0 + polarity (+1/-1) + residual spatial angle d_psi in [-30°, +30°]
    best_align = (1e18, 0.0, 0.0, 1)
    n_pairs = min(4, (len(hs) - 1) // 2)
    for pol in (1, -1):
        for th0 in np.linspace(0.0, 2.0 * np.pi, 720, endpoint=False):
            H0 = (pol * Y_sub) / (V_ab0 * np.exp(-1j * h_arr * th0))
            ratios = [H0[2 * p + 2] / H0[2 * p + 1] for p in range(n_pairs)]
            d_psi = 0.5 * float(np.angle(np.mean(ratios)))
            # Keep d_psi inside [-30°, +30°] (pure line-to-line voltages sit at 0° mod 60°!)
            if abs(d_psi) > (math.pi / 6.0 + 0.05):
                continue
            H_cand = H0 * np.exp(-1j * sh_arr * d_psi)
            if np.real(np.mean(H_cand[1:min(7, len(hs))])) <= 0.0:
                continue
            hi_end = min(18, len(hs))
            H_unit = H_cand[1:hi_end] / (np.abs(H_cand[1:hi_end]) + 1e-18)
            rough = float(np.sum(np.abs(np.diff(H_unit)) ** 2)) + 0.15 * (d_psi ** 2)
            if rough < best_align[0]:
                best_align = (rough, float(th0), d_psi, pol)

    _, th0_opt, d_psi_opt, pol_opt = best_align
    H_emp = (pol_opt * Y_sub) / (V_ab0 * np.exp(1j * (-h_arr * th0_opt + sh_arr * d_psi_opt)))
    g_mid = float(np.abs(np.mean(H_emp[2:min(8, len(hs))]))) + 1e-18

    h1_db = float(20.0 * math.log10(max(abs(H_emp[0]), 1e-15) / g_mid))
    h1_ph = float(math.degrees(np.angle(H_emp[0])))

    # Split AC-coupling attenuation across primary pole f_hp1 (<= 260 Hz) and secondary pole f_hp2:
    # avoids over-estimating a single pole >300 Hz when the recorder actually has 2 cascaded RC stages!
    atten_tot = g_mid / max(float(abs(H_emp[0])), 1e-6)
    f_hp1_raw = float(f_hs[0] * math.sqrt(max(0.04, atten_tot ** 2 - 1.0)))
    f_hp1 = float(np.clip(f_hp1_raw, 15.0, 265.0))
    atten_p1 = math.sqrt(1.0 + (f_hp1 / f_hs[0]) ** 2)
    rem_atten = atten_tot / atten_p1
    if rem_atten > 1.08:
        f_hp2 = float(np.clip(f_hs[0] * math.sqrt(rem_atten ** 2 - 1.0), f_hp2_default, 135.0))
    else:
        f_hp2 = float(f_hp2_default)

    # Separate empirical high-frequency shielding response (>= 450 Hz)
    ac_hs = (1j * f_hs / (f_hp1 + 1j * f_hs)) * (1j * f_hs / (f_hp2 + 1j * f_hs))
    H_sh_emp = (H_emp / ac_hs) / g_mid
    sh_log_mag = np.log(np.maximum(np.abs(H_sh_emp), 1e-4))
    sh_ph_rad = np.unwrap(np.angle(H_sh_emp))
    w_hi = np.clip((f_hs - 420.0) / 380.0, 0.0, 1.0)
    sh_log_mag *= w_hi
    sh_ph_rad *= w_hi

    # Measure reference switching-edge step amplitude on the 1P calibration window (anchors global AGC noise floor!)
    freqs_1p = np.fft.rfftfreq(N1, 1.0 / sr)
    f_cal_tmp = np.asarray(f_hs, dtype=np.float64)
    lm_tmp = np.interp(np.maximum(freqs_1p, 1.0), f_cal_tmp, sh_log_mag) * np.clip((freqs_1p - 420.0) / 380.0, 0.0, 1.0)
    ph_tmp = np.interp(np.maximum(freqs_1p, 1.0), f_cal_tmp, sh_ph_rad) * np.clip((freqs_1p - 420.0) / 380.0, 0.0, 1.0)
    H_sh_1p = np.exp(lm_tmp + 1j * ph_tmp)
    hf_reg_1p = np.where(freqs_1p > 1500.0, 0.004 * ((freqs_1p / 2000.0) ** 2), 1.2e-4)
    lp_1p = np.exp(-0.5 * (freqs_1p / min(15000.0, 0.45 * sr)) ** 4)
    G_sh_1p = np.conj(H_sh_1p) / (np.abs(H_sh_1p) ** 2 + np.maximum(8e-4, hf_reg_1p)) * lp_1p
    G_sh_1p[0] = 0.0
    y_desh_1p = np.fft.irfft(np.fft.rfft(sig * float(pol_opt)) * G_sh_1p, n=N1)
    sp_1p = max(2, int(round(0.000065 * sr)))
    ref_step = float(np.percentile(np.abs(y_desh_1p[trim + sp_1p:-trim] - y_desh_1p[trim:-trim - sp_1p]), 99.0))

    return ChannelCalibration(
        method="auto_1p_dechirped",
        cal_time_s=round(float(i0 / sr + dur_win / 2), 3),
        cal_f1_hz=round(f1_exact, 3),
        cal_cycles=n_cyc,
        f_hp1_hz=round(f_hp1, 2),
        f_hp2_hz=round(f_hp2, 2),
        spatial_offset_deg=round(math.degrees(d_psi_opt), 2),
        polarity=int(pol_opt),
        ref_step_amp=round(max(ref_step, 1e-5), 6),
        freqs_hz=[round(float(x), 2) for x in f_hs],
        shield_log_mag=[round(float(x), 6) for x in sh_log_mag],
        shield_phase_rad=[round(float(x), 6) for x in sh_ph_rad],
        h1_atten_db=round(h1_db, 2),
        h1_phase_deg=round(h1_ph, 2),
    )


def calibrate_blind_fallback(
    mono: np.ndarray,
    sr: int,
    f_hp1_override: float | None = None,
    f_hp2: float = 18.0,
    f_lp: float = 4500.0,
) -> ChannelCalibration:
    """Fallback calibration when recording has no 1P six-step region."""
    f_grid = np.linspace(80.0, 8000.0, 40)
    jw = 1j * 2.0 * np.pi * f_grid
    H_lp = 1.0 / (1.0 + jw / (2.0 * np.pi * f_lp))
    w_hi = np.clip((f_grid - 420.0) / 380.0, 0.0, 1.0)

    # Measure reference step amplitude on peak-energy window
    wlen_ref = min(len(mono), int(0.40 * sr))
    _, k_ref = max(
        (float(np.mean(mono[k:k + wlen_ref] ** 2)), k)
        for k in range(0, max(1, len(mono) - wlen_ref), max(1, wlen_ref))
    )
    seg_ref = mono[k_ref:k_ref + wlen_ref]
    sp_r = max(2, int(round(0.000065 * sr)))
    ref_step = float(np.percentile(np.abs(seg_ref[sp_r:] - seg_ref[:-sp_r]), 98.8)) if len(seg_ref) > sp_r + 8 else 0.05

    if f_hp1_override is not None:
        best_fhp = float(f_hp1_override)
    else:
        seg = seg_ref
        wlen = len(seg)
        best_sc = (1e9, 200.0)
        for cand_hp in np.linspace(60.0, 340.0, 15):
            cal_tmp = ChannelCalibration(
                method="blind_3level_opt", cal_time_s=round(k_ref / sr, 2), cal_f1_hz=0.0, cal_cycles=0,
                f_hp1_hz=float(cand_hp), f_hp2_hz=f_hp2, spatial_offset_deg=0.0, polarity=1,
                ref_step_amp=max(ref_step, 1e-5),
                freqs_hz=list(f_grid),
                shield_log_mag=list(np.log(np.abs(H_lp)) * w_hi),
                shield_phase_rad=list(np.unwrap(np.angle(H_lp)) * w_hi),
                h1_atten_db=0.0, h1_phase_deg=0.0,
            )
            v_r, _ = _restore_single_block(seg, sr, cal_tmp)
            core = v_r[wlen // 8:-wlen // 8]
            dv = np.abs(np.gradient(core))
            plat = dv < np.percentile(dv, 65)
            err = float(np.sqrt(np.mean((core[plat] - np.clip(np.round(core[plat]), -1.0, 1.0)) ** 2)))
            if err < best_sc[0]:
                best_sc = (err, float(cand_hp))
        best_fhp = best_sc[1]

    return ChannelCalibration(
        method="parametric_or_blind",
        cal_time_s=0.0,
        cal_f1_hz=0.0,
        cal_cycles=0,
        f_hp1_hz=round(best_fhp, 2),
        f_hp2_hz=round(f_hp2, 2),
        spatial_offset_deg=0.0,
        polarity=1,
        ref_step_amp=round(max(ref_step, 1e-5), 6),
        freqs_hz=[round(float(x), 2) for x in f_grid],
        shield_log_mag=[round(float(x), 6) for x in (np.log(np.abs(H_lp)) * w_hi)],
        shield_phase_rad=[round(float(x), 6) for x in (np.unwrap(np.angle(H_lp)) * w_hi)],
        h1_atten_db=0.0,
        h1_phase_deg=0.0,
    )


# ---------------------------------------------------------------------------
# Stage 2 & 3: Streaming Block Restoration + Batch Vectorized Viterbi Decoder
# ---------------------------------------------------------------------------

def _build_shield_response(freqs: np.ndarray, cal: ChannelCalibration) -> np.ndarray:
    f_safe = np.maximum(freqs, 1.0)
    f_cal = np.asarray(cal.freqs_hz, dtype=np.float64)
    lm_cal = np.asarray(cal.shield_log_mag, dtype=np.float64)
    ph_cal = np.asarray(cal.shield_phase_rad, dtype=np.float64)

    log_mag = np.interp(f_safe, f_cal, lm_cal)
    ph_rad = np.interp(f_safe, f_cal, ph_cal)
    w_hi = np.clip((f_safe - 420.0) / 380.0, 0.0, 1.0)
    log_mag *= w_hi
    ph_rad *= w_hi

    over = f_safe > f_cal[-1]
    if np.any(over) and len(f_cal) >= 5:
        df_tail = max(100.0, f_cal[-1] - f_cal[-5])
        sl_m = min(0.0, (lm_cal[-1] - lm_cal[-5]) / df_tail)
        sl_p = (ph_cal[-1] - ph_cal[-5]) / df_tail
        log_mag[over] = np.maximum(-4.5, lm_cal[-1] + sl_m * (f_safe[over] - f_cal[-1]))
        ph_rad[over] = ph_cal[-1] + sl_p * (f_safe[over] - f_cal[-1])
    return np.exp(log_mag + 1j * ph_rad)


def _dfe_track_batch(
    Y0: np.ndarray,
    mu: float = 0.060,
    leak: float = 0.0005,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized 3-level MLT-3 decision-feedback baseline tracker over (B, N) batch.

    Tracks arbitrary AC-coupling sag and motor back-EMF baseline drift directly in
    time domain without assuming a fixed fundamental phase angle, making restoration
    invariant across traction, coasting, 1P six-step, and regenerative braking.
    """
    B, N = Y0.shape
    B_out = np.zeros((B, N), dtype=np.float64)
    Q_out = np.zeros((B, N), dtype=np.float64)
    b_cur = np.zeros(B, dtype=np.float64)
    q_cur = np.zeros(B, dtype=np.float64)
    decay = 1.0 - leak

    for n in range(N):
        v = Y0[:, n] + b_cur
        q_new = q_cur.copy()
        m0 = q_cur == 0.0
        mp = q_cur == 1.0
        mn = q_cur == -1.0
        q_new[m0 & (v > 0.53)] = 1.0
        q_new[m0 & (v < -0.53)] = -1.0
        q_new[mp & (v < 0.47)] = 0.0
        q_new[mp & (v < -0.47)] = -1.0
        q_new[mn & (v > -0.47)] = 0.0
        q_new[mn & (v > 0.47)] = 1.0
        q_cur = q_new
        Q_out[:, n] = q_cur
        err = q_cur - v
        b_cur = decay * b_cur + np.where(np.abs(err) < 0.48, mu * err, 0.0)
        B_out[:, n] = b_cur
    return Q_out, B_out


def _restore_blocks_batch(
    segs: np.ndarray,
    sr: int,
    cal: ChannelCalibration,
    f_cut_hz: float = 15000.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Restore a (B, N) batch of blocks -> (V_restored_analog, V_fundamental_norm)."""
    B, N = segs.shape
    freqs = np.fft.rfftfreq(N, 1.0 / sr)
    f_safe = np.maximum(freqs, 0.5)
    H_sh = _build_shield_response(freqs, cal)
    lp_gauss = np.exp(-0.5 * (freqs / min(f_cut_hz, 0.45 * sr)) ** 4)
    hf_reg = np.where(freqs > 1500.0, 0.004 * ((freqs / 2000.0) ** 2), 1.2e-4)

    G_sh_inv = np.conj(H_sh) / (np.abs(H_sh) ** 2 + np.maximum(8e-4, hf_reg)) * lp_gauss
    G_sh_inv[0] = 0.0

    S_bat = np.fft.rfft(segs * float(cal.polarity), axis=1)
    Y_desh = np.fft.irfft(S_bat * G_sh_inv[None, :], n=N, axis=1)

    # Optional linear AC+shielding fallback for off-axis stator-phase pickups (|d_psi| > 6 deg)
    spatial_w = float(np.clip(1.0 - (abs(cal.spatial_offset_deg) - 6.0) / 12.0, 0.0, 1.0))
    if spatial_w < 0.99:
        H_ac = (1j * f_safe / (cal.f_hp1_hz + 1j * f_safe)) * (1j * f_safe / (cal.f_hp2_hz + 1j * f_safe))
        H_tot = H_sh * H_ac
        reg_lo = (freqs / np.sqrt(freqs ** 2 + 6.0 ** 2)) ** 2
        G_lin = np.conj(H_tot) / (np.abs(H_tot) ** 2 + hf_reg) * reg_lo * lp_gauss
        G_lin[0] = 0.0
        V_lin_bat = np.fft.irfft(S_bat * G_lin[None, :], n=N, axis=1)
    else:
        V_lin_bat = Y_desh

    pad = max(8, N // 10)
    span = max(2, int(round(0.000065 * sr)))
    ref_s = max(cal.ref_step_amp, 1e-5)
    min_floor = 0.16 * ref_s

    act_gates = np.zeros(B, dtype=np.float64)
    raw_steps = np.zeros(B, dtype=np.float64)
    Y0_active_rows: list[np.ndarray] = []
    act_indices: list[int] = []

    for b in range(B):
        rms_in = float(np.sqrt(np.mean(segs[b] ** 2)))
        if rms_in < 1e-5:
            continue
        yd = Y_desh[b]
        jumps = np.abs(yd[pad + span:-pad] - yd[pad:-pad - span])
        r_step = float(np.percentile(jumps, 98.8)) if len(jumps) > 16 else 0.0
        raw_steps[b] = r_step
        ag = float(np.clip((r_step - 0.065 * ref_s) / (0.115 * ref_s), 0.0, 1.0))
        act_gates[b] = ag
        if ag > 1e-3:
            step_A = max(r_step, min_floor)
            y0 = yd / step_A
            act_indices.append(b)
            Y0_active_rows.append(y0)
            Y0_active_rows.append(y0[::-1])

    V_out = (Y_desh / ref_s) * 0.20
    F_out = np.zeros((B, N), dtype=np.float64)
    if not act_indices:
        return V_out, F_out

    # Bidirectional MLT-3 decision-feedback baseline tracking across all active blocks in SIMD parallel!
    Q_fb, B_fb = _dfe_track_batch(np.asarray(Y0_active_rows, dtype=np.float64))
    sl_core = slice(pad, N - pad)

    for k_act, b in enumerate(act_indices):
        ag = act_gates[b]
        r_step = raw_steps[b]
        step_A = max(r_step, min_floor)
        y0 = Y_desh[b] / step_A
        q_init = 0.5 * (Q_fb[2 * k_act] + Q_fb[2 * k_act + 1, ::-1])
        b_est = 0.5 * (B_fb[2 * k_act] + B_fb[2 * k_act + 1, ::-1])

        # Extract true PWM fundamental f1_loc & v_f1 directly from q_init (100% immune to braking back-EMF phase!)
        Fq = np.fft.rfft(q_init)
        k_lo = max(1, int(2.5 * N / sr))
        k_hi = min(len(Fq) - 1, int(135.0 * N / sr))
        k_f1 = k_lo + int(np.argmax(np.abs(Fq[k_lo:k_hi + 1])))
        f1_loc = max(3.0, k_f1 * sr / N)
        f1_bw = max(4.0, 0.45 * f1_loc)
        f1_win = np.exp(-0.5 * ((freqs - f1_loc) / f1_bw) ** 4)
        f1_win[0] = 0.0
        v_f1 = np.fft.irfft(Fq * f1_win, n=N)
        f1_pk = float(np.percentile(np.abs(v_f1[sl_core]), 90)) + 1e-9

        # Low-pass b_est to <= max(45 Hz, 3.4 * f1_loc) (covers 3*f1 RC decay in 1P while rejecting 500 Hz carrier ripple!)
        cut_b = min(380.0, max(45.0, 3.4 * f1_loc))
        b_mask = np.exp(-0.5 * (freqs / cut_b) ** 4)
        b_mask[0] = 1.0
        v_mlt3 = y0 + np.fft.irfft(np.fft.rfft(b_est) * b_mask, n=N)

        if spatial_w < 0.99:
            v_active = spatial_w * v_mlt3 + (1.0 - spatial_w) * (V_lin_bat[b] / step_A)
        else:
            v_active = v_mlt3

        v_curr = ag * v_active + (1.0 - ag) * V_out[b]

        # Zero-phase rail clamping & plateau span refinement
        pos_m = v_f1 > 0.28 * f1_pk
        neg_m = v_f1 < -0.28 * f1_pk
        mid_m = ~(pos_m | neg_m)
        clamp_gain = 0.78 * spatial_w * (ag ** 2)

        if clamp_gain > 1e-3:
            for it in range(6):
                q_leg = np.zeros_like(v_curr)
                q_leg[pos_m] = np.clip(np.round(v_curr[pos_m]), 0.0, 1.0)
                q_leg[neg_m] = np.clip(np.round(v_curr[neg_m]), -1.0, 0.0)
                q_leg[mid_m] = np.clip(np.round(v_curr[mid_m]), -1.0, 1.0)

                if it == 1 and r_step >= min_floor and spatial_w > 0.5:
                    same_l = np.zeros(N, dtype=bool)
                    same_r = np.zeros(N, dtype=bool)
                    same_l[1:] = q_leg[1:] == q_leg[:-1]
                    same_r[:-1] = q_leg[:-1] == q_leg[1:]
                    interior = same_l & same_r
                    pol_s = np.where(pos_m, 1.0, np.where(neg_m, -1.0, 0.0))
                    act_int = interior[sl_core] & (np.abs(q_leg[sl_core]) == 1.0) & (pol_s[sl_core] != 0.0)
                    zer_int = interior[sl_core] & (q_leg[sl_core] == 0.0) & (pol_s[sl_core] != 0.0)
                    if int(np.sum(act_int)) >= 40 and int(np.sum(zer_int)) >= 40:
                        v_sc = v_curr[sl_core] * pol_s[sl_core]
                        span_est = float(np.median(v_sc[act_int]) - np.median(v_sc[zer_int]))
                        if 0.65 < span_est < 1.50:
                            v_curr /= span_est
                            q_leg[pos_m] = np.clip(np.round(v_curr[pos_m]), 0.0, 1.0)
                            q_leg[neg_m] = np.clip(np.round(v_curr[neg_m]), -1.0, 0.0)
                            q_leg[mid_m] = np.clip(np.round(v_curr[mid_m]), -1.0, 1.0)

                dv = np.abs(np.gradient(v_curr))
                w_tr = (dv < np.percentile(dv, 72)).astype(np.float64)
                num = np.fft.irfft(np.fft.rfft((v_curr - q_leg) * w_tr) * b_mask, n=N)
                den = np.fft.irfft(np.fft.rfft(w_tr) * b_mask, n=N) + 1e-2
                v_curr -= clamp_gain * (num / den)

        V_out[b] = v_curr
        F_out[b] = (v_f1 / f1_pk) * ag

    return V_out, F_out


def _restore_single_block(
    seg: np.ndarray,
    sr: int,
    cal: ChannelCalibration,
    f_cut_hz: float = 15000.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Single-block wrapper around _restore_blocks_batch."""
    V_b, F_b = _restore_blocks_batch(seg[None, :], sr, cal, f_cut_hz)
    return V_b[0], F_b[0]


def batch_viterbi_3level(
    v_rest: np.ndarray,
    v_f1_norm: np.ndarray,
    sr: int,
    switch_penalty: float = 0.12,
) -> np.ndarray:
    """Vectorized chunk-batched 3-state Viterbi decoder {-1, 0, +1} (processes 5 min in <0.4s)."""
    total = len(v_rest)
    if total == 0:
        return np.zeros(0)

    # Split into overlapped chunks of ~0.25 s (guard = 64 samples each side) for SIMD batching across chunks!
    core_len = max(1024, int(0.25 * sr))
    guard = 64
    starts = list(range(0, total, core_len))
    B = len(starts)
    win_len = core_len + 2 * guard

    V_bat = np.zeros((B, win_len), dtype=np.float64)
    F_bat = np.zeros((B, win_len), dtype=np.float64)
    for b, s0 in enumerate(starts):
        for idx_src_lo, idx_dst_lo in ((s0 - guard, 0),):
            src_a = max(0, idx_src_lo)
            src_b = min(total, idx_src_lo + win_len)
            dst_a = src_a - idx_src_lo
            dst_b = dst_a + (src_b - src_a)
            V_bat[b, dst_a:dst_b] = v_rest[src_a:src_b]
            F_bat[b, dst_a:dst_b] = v_f1_norm[src_a:src_b]

    states = np.array([-1.0, 0.0, 1.0], dtype=np.float64)
    lam = float(switch_penalty)
    trans = np.array([
        [0.0, lam, 2.8 * lam],
        [lam, 0.0, lam],
        [2.8 * lam, lam, 0.0],
    ], dtype=np.float64)  # (prev_s, next_s)

    dp = np.zeros((B, 3), dtype=np.float64)
    ptr = np.zeros((win_len, B, 3), dtype=np.uint8)
    b_idx = np.arange(B)[:, None]
    s_idx = np.arange(3)[None, :]

    for t in range(win_len):
        vt = V_bat[:, t:t + 1]  # (B, 1)
        ft = F_bat[:, t]        # (B,)
        # Slightly lower effective active rail target (0.92) so bandlimited 2~3-sample narrow pulses (~40-65 us)
        # near fundamental zero-crossings aren't missed when AAC/anti-aliasing attenuates their peak to ~0.55..0.80.
        states_eff = np.array([-0.92, 0.0, 0.92], dtype=np.float64)
        emit = (vt - states_eff[None, :]) ** 2  # (B, 3)
        # Only penalize opposite-polarity glitches deep inside the half-cycle (|sin(theta)| > 0.42, >25° from zero-crossing)
        emit[ft > 0.42, 0] += 0.55
        emit[ft < -0.42, 2] += 0.55
        cand = dp[:, :, None] + trans[None, :, :] + emit[:, None, :]  # (B, 3_prev, 3_next)
        best_prev = np.argmin(cand, axis=1).astype(np.uint8)          # (B, 3_next)
        ptr[t] = best_prev
        dp = cand[b_idx, best_prev, s_idx]

    q_bat = np.zeros((B, win_len), dtype=np.int8)
    st = np.argmin(dp, axis=1)
    for t in range(win_len - 1, -1, -1):
        q_bat[:, t] = st - 1
        st = ptr[t, np.arange(B), st]

    # Stitch interior [guard : guard + core_len] back into full timeline
    q_out = np.zeros(total, dtype=np.int8)
    for b, s0 in enumerate(starts):
        e0 = min(total, s0 + core_len)
        q_out[s0:e0] = q_bat[b, guard:guard + (e0 - s0)]

    # Mute silent / inverter-off regions (RMS < 0.11 in 25ms window)
    k_sil = max(32, int(0.025 * sr))
    env_sq = np.convolve(v_rest ** 2, np.ones(k_sil) / k_sil, mode="same")
    q_out[env_sq < 0.012] = 0
    return q_out


def restore_full_stream(
    mono: np.ndarray,
    sr: int,
    cal: ChannelCalibration,
    block_sec: float = 0.60,
    switch_penalty: float = 0.12,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """50%-overlapped Hann OLA restoration over full audio -> (v_rest, q_ab, f1_track_hz)."""
    total = len(mono)
    blen = int(round(block_sec * sr))
    if blen % 2 == 1:
        blen += 1
    if total <= blen:
        vr, vf1 = _restore_single_block(mono, sr, cal)
        q = batch_viterbi_3level(vr, vf1, sr, switch_penalty)
        f1_est = _track_instantaneous_f1(vr, sr)
        return vr, q, f1_est

    hop = blen // 2
    win = np.hanning(blen)
    v_acc = np.zeros(total + blen, dtype=np.float64)
    f_acc = np.zeros(total + blen, dtype=np.float64)
    w_acc = np.zeros(total + blen, dtype=np.float64)

    padded = np.pad(mono, (hop, blen), mode="reflect")
    starts = [bi * hop for bi in range((total + hop) // hop) if bi * hop + blen <= len(padded)]
    batch_sz = 32
    for b0 in range(0, len(starts), batch_sz):
        sub_starts = starts[b0:b0 + batch_sz]
        segs_bat = np.stack([padded[i0:i0 + blen] for i0 in sub_starts], axis=0)
        V_bat, F_bat = _restore_blocks_batch(segs_bat, sr, cal)
        for k, i0 in enumerate(sub_starts):
            v_acc[i0:i0 + blen] += V_bat[k] * win
            f_acc[i0:i0 + blen] += F_bat[k] * win
            w_acc[i0:i0 + blen] += win

    sl = slice(hop, hop + total)
    v_rest = v_acc[sl] / np.maximum(w_acc[sl], 1e-8)
    v_f1_n = f_acc[sl] / np.maximum(w_acc[sl], 1e-8)
    q_ab = batch_viterbi_3level(v_rest, v_f1_n, sr, switch_penalty)
    f1_track = _track_instantaneous_f1(v_rest, sr)
    return v_rest, q_ab, f1_track


# ---------------------------------------------------------------------------
# Stage 4: 3-Phase Bridge Gate Sequence (s_a, s_b, s_c) Reconstruction
# ---------------------------------------------------------------------------

def _track_instantaneous_f1(v_rest: np.ndarray, sr: int) -> np.ndarray:
    """Track smooth fundamental frequency f1(t) across full timeline via 0.4s STFT ridge."""
    total = len(v_rest)
    wlen = min(total, max(2048, int(0.40 * sr)))
    hop = max(512, wlen // 4)
    nfft = 32768
    df = sr / nfft
    win = np.hanning(wlen)
    k_lo, k_hi = max(1, int(3.0 / df)), int(135.0 / df)

    t_pts, f_pts = [], []
    for i0 in range(0, max(1, total - wlen + 1), hop):
        seg = v_rest[i0:i0 + wlen]
        if len(seg) < wlen:
            seg = np.pad(seg, (0, wlen - len(seg)))
        X = np.abs(np.fft.rfft(seg * win, n=nfft))
        kp = k_lo + int(np.argmax(X[k_lo:k_hi + 1]))
        if 1 < kp < len(X) - 1 and X[kp] > 1e-3:
            y0, y1, y2 = math.log(X[kp - 1] + 1e-12), math.log(X[kp] + 1e-12), math.log(X[kp + 1] + 1e-12)
            denom = y0 - 2 * y1 + y2
            d = max(-0.5, min(0.5, 0.5 * (y0 - y2) / denom)) if abs(denom) > 1e-12 else 0.0
            f_est = (kp + d) * df
        else:
            f_est = 0.0
        t_pts.append(i0 + wlen * 0.5)
        f_pts.append(f_est)

    if not t_pts:
        return np.zeros(total)
    # Median-smooth 3 frames to reject brief glitches
    f_arr = np.asarray(f_pts, dtype=np.float64)
    if len(f_arr) >= 3:
        f_med = np.array([
            np.median(f_arr[max(0, i - 1):min(len(f_arr), i + 2)]) for i in range(len(f_arr))
        ])
    else:
        f_med = f_arr
    return np.interp(np.arange(total, dtype=np.float64), np.asarray(t_pts), f_med)


def reconstruct_3phase_gates(
    q_ab: np.ndarray,
    v_rest: np.ndarray,
    f1_track: np.ndarray,
    sr: int,
    leg_switch_penalty: float = 0.42,
) -> np.ndarray:
    """Reconstruct glitch-free 3-phase upper-leg switching states (s_a, s_b, s_c) in {0, 1}^3.

    Uses an 8-state chunk-batched Viterbi decoder over bridge vectors s in {0..7}:
      1. Hard Kirchhoff constraint: s_a[n] - s_b[n] == q_ab[n] at EVERY sample;
      2. Soft companion observations (v_bc_est, v_ca_est) obtained by continuous
         instantaneous-phase lookup (-120° / +120°, carrier-phase-aligned in async PWM);
      3. Hamming-distance transition cost (1-leg flip = gamma, 2-leg simultaneous = 2.6*gamma,
         3-leg = 6*gamma), which eliminates 1~3-sample edge-misalignment burrs (e.g. 100->000->110
         or 100->101->100) and uniquely resolves 000 vs 111 zero vectors.
    """
    T = len(q_ab)
    gates = np.zeros((T, 3), dtype=np.uint8)
    if T == 0:
        return gates

    # 1. Build continuous +/-120° companion line-voltage estimates (v_bc_est, v_ca_est)
    f_clean = np.maximum(f1_track, 3.0)
    theta = np.cumsum(2.0 * np.pi * f_clean / sr)
    t_idx = np.arange(T, dtype=np.float64)

    # Continuous sample index corresponding to theta(t) - 2*pi/3 and theta(t) + 2*pi/3
    idx_minus120 = np.interp(theta - 2.0 * np.pi / 3.0, theta, t_idx, left=0.0, right=float(T - 1))
    idx_plus120 = np.interp(theta + 2.0 * np.pi / 3.0, theta, t_idx, left=0.0, right=float(T - 1))

    # In async high-carrier-ratio regimes (N > 10.5), snap the local 120° time lag smoothly per frame to integer carrier periods
    step = max(1024, int(0.25 * sr))
    v_src = np.clip(v_rest, -1.25, 1.25)
    v_bc_est = np.zeros(T, dtype=np.float64)
    v_ca_est = np.zeros(T, dtype=np.float64)

    for i0 in range(0, T, step):
        i1 = min(T, i0 + step)
        f1_m = float(np.median(f_clean[i0:i1]))
        edges = int(np.sum(np.abs(np.diff(np.abs(q_ab[i0:i1]))) > 0))
        f_pulse = edges / (4.0 * max((i1 - i0) / sr, 1e-3))

        if f_pulse > 10.5 * f1_m and f_pulse > 120.0:
            tc_samp = sr / f_pulse
            shift_120 = sr / (3.0 * f1_m)
            lag = round(shift_120 / tc_samp) * tc_samp
            cur = np.arange(i0, i1, dtype=np.float64)
            src_bc = np.clip(cur - lag, 0.0, float(T - 1))
            src_ca = np.clip(cur + lag, 0.0, float(T - 1))
            # If near file boundary where +lag clips, fall back to -2*lag (+120° == -240°)
            over_r = (cur + lag) > (T - 2)
            if np.any(over_r):
                lag2 = round((2.0 * shift_120) / tc_samp) * tc_samp
                src_ca[over_r] = np.clip(cur[over_r] - lag2, 0.0, float(T - 1))
            over_l = (cur - lag) < 1
            if np.any(over_l):
                lag2 = round((2.0 * shift_120) / tc_samp) * tc_samp
                src_bc[over_l] = np.clip(cur[over_l] + lag2, 0.0, float(T - 1))
        else:
            src_bc = idx_minus120[i0:i1].copy()
            src_ca = idx_plus120[i0:i1].copy()
            # Boundary wrap fallback using +240° / -240° when within first/last 120° of recording
            near_l = theta[i0:i1] < (2.0 * np.pi / 3.0)
            if np.any(near_l):
                src_bc[near_l] = np.interp(theta[i0:i1][near_l] + 4.0 * np.pi / 3.0, theta, t_idx)
            near_r = theta[i0:i1] > (theta[-1] - 2.0 * np.pi / 3.0)
            if np.any(near_r):
                src_ca[near_r] = np.interp(theta[i0:i1][near_r] - 4.0 * np.pi / 3.0, theta, t_idx)

        v_bc_est[i0:i1] = np.interp(src_bc, t_idx, v_src)
        v_ca_est[i0:i1] = np.interp(src_ca, t_idx, v_src)

    # 3. 8-state chunk-batched Viterbi decoder over bridge states 0..7 (s_a<<2 | s_b<<1 | s_c)
    st_bits = np.array([[(c >> 2) & 1, (c >> 1) & 1, c & 1] for c in range(8)], dtype=np.float64)
    st_vab = (st_bits[:, 0] - st_bits[:, 1]).astype(np.int8)  # (8,)
    st_vbc = st_bits[:, 1] - st_bits[:, 2]                     # (8,)
    st_vca = st_bits[:, 2] - st_bits[:, 0]                     # (8,)

    ham = np.sum(np.abs(st_bits[:, None, :] - st_bits[None, :, :]), axis=2)  # (8, 8)
    gam = float(leg_switch_penalty)
    trans8 = np.where(ham == 0, 0.0,
             np.where(ham == 1, gam,
             np.where(ham == 2, 2.7 * gam, 6.5 * gam)))

    core_len = max(1024, int(0.25 * sr))
    guard = 96
    starts = list(range(0, T, core_len))
    B = len(starts)
    win_len = core_len + 2 * guard

    Q_bat = np.zeros((B, win_len), dtype=np.int8)
    Vbc_b = np.zeros((B, win_len), dtype=np.float64)
    Vca_b = np.zeros((B, win_len), dtype=np.float64)
    for b, s0 in enumerate(starts):
        idx_lo = s0 - guard
        sa = max(0, idx_lo)
        sb = min(T, idx_lo + win_len)
        da = sa - idx_lo
        db = da + (sb - sa)
        Q_bat[b, da:db] = q_ab[sa:sb]
        Vbc_b[b, da:db] = v_bc_est[sa:sb]
        Vca_b[b, da:db] = v_ca_est[sa:sb]

    INF = 1e9
    # Precompute legal-state mask per q_ab value in {-1, 0, +1} -> index q+1 in {0, 1, 2}
    illegal_pen = np.array([
        np.where(st_vab == q_val, 0.0, INF) for q_val in (-1, 0, 1)
    ], dtype=np.float64)  # (3, 8)

    dp = np.zeros((B, 8), dtype=np.float64)
    ptr = np.zeros((win_len, B, 8), dtype=np.uint8)
    b_idx = np.arange(B)[:, None]
    s_idx = np.arange(8)[None, :]

    for t in range(win_len):
        qt = Q_bat[:, t] + 1          # (B,) in {0, 1, 2}
        vbct = Vbc_b[:, t:t + 1]      # (B, 1)
        vcat = Vca_b[:, t:t + 1]      # (B, 1)
        emit = 0.5 * ((vbct - st_vbc[None, :]) ** 2 + (vcat - st_vca[None, :]) ** 2) + illegal_pen[qt]
        # Slight tie-breaker favoring 000 over 111 during long inverter-off silent intervals
        emit[:, 7] += 1e-3
        cand = dp[:, :, None] + trans8[None, :, :] + emit[:, None, :]  # (B, 8, 8)
        best_prev = np.argmin(cand, axis=1).astype(np.uint8)
        ptr[t] = best_prev
        dp = cand[b_idx, best_prev, s_idx]

    code_bat = np.zeros((B, win_len), dtype=np.uint8)
    st = np.argmin(dp, axis=1)
    for t in range(win_len - 1, -1, -1):
        code_bat[:, t] = st
        st = ptr[t, np.arange(B), st]

    vec_code = np.zeros(T, dtype=np.uint8)
    for b, s0 in enumerate(starts):
        e0 = min(T, s0 + core_len)
        vec_code[s0:e0] = code_bat[b, guard:guard + (e0 - s0)]

    gates[:, 0] = (vec_code >> 2) & 1
    gates[:, 1] = (vec_code >> 1) & 1
    gates[:, 2] = vec_code & 1

    # Final 1~2-sample glitch cleanup on s_c (safe since s_c does not affect s_a - s_b == q_ab!)
    for _ in range(2):
        if T >= 3:
            b1 = np.flatnonzero((gates[1:-1, 2] != gates[:-2, 2]) & (gates[:-2, 2] == gates[2:, 2])) + 1
            gates[b1, 2] = gates[b1 - 1, 2]
        if T >= 4:
            b2 = np.flatnonzero(
                (gates[1:-2, 2] != gates[:-3, 2])
                & (gates[2:-1, 2] == gates[1:-2, 2])
                & (gates[:-3, 2] == gates[3:, 2])
            ) + 1
            gates[b2, 2] = gates[b2 - 1, 2]
            gates[b2 + 1, 2] = gates[b2 - 1, 2]

    return gates


# ---------------------------------------------------------------------------
# Exports: Pulse Edge CSV & Diagnostic Oscilloscope Plot
# ---------------------------------------------------------------------------

def export_pulse_csv(
    csv_path: pathlib.Path,
    q_ab: np.ndarray,
    gates: np.ndarray,
    f1_track: np.ndarray,
    sr: int,
    t_offset: float = 0.0,
) -> int:
    """Export RLE-compressed switching state transitions to CSV -> returns row count."""
    if len(q_ab) == 0:
        return 0
    state_pack = ((gates[:, 0].astype(np.int32) << 2)
                  | (gates[:, 1].astype(np.int32) << 1)
                  | gates[:, 2].astype(np.int32))
    changes = np.flatnonzero(np.diff(state_pack) != 0) + 1
    starts = np.concatenate(([0], changes))
    ends = np.concatenate((changes, [len(q_ab)]))

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.writer(fp)
        writer.writerow(["time_s", "duration_us", "v_ab", "s_a", "s_b", "s_c", "f1_hz"])
        for s0, e0 in zip(starts, ends):
            t_s = t_offset + s0 / sr
            dur_us = (e0 - s0) * 1e6 / sr
            writer.writerow([
                f"{t_s:.6f}",
                f"{dur_us:.1f}",
                int(q_ab[s0]),
                int(gates[s0, 0]),
                int(gates[s0, 1]),
                int(gates[s0, 2]),
                f"{f1_track[s0]:.2f}",
            ])
    return len(starts)


def save_diagnostic_plot(
    png_path: pathlib.Path,
    mono: np.ndarray,
    v_rest: np.ndarray,
    q_ab: np.ndarray,
    gates: np.ndarray,
    f1_track: np.ndarray,
    sr: int,
    cal: ChannelCalibration,
    t_offset: float = 0.0,
) -> bool:
    """Render 4-panel oscilloscope verification summary PNG if matplotlib is installed."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False

    matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    matplotlib.rcParams["axes.unicode_minus"] = False

    dur = len(mono) / sr
    # Pick up to 3 representative zoom windows across active signal regions (25%, 55%, 85% quantiles of active time)
    k_act = max(64, int(0.05 * sr))
    act_idx = np.flatnonzero(np.convolve(np.abs(q_ab), np.ones(k_act) / k_act, mode="same") > 0.08)
    if len(act_idx) < sr // 10:
        act_idx = np.arange(len(mono))

    q_centers = [int(act_idx[int(p * (len(act_idx) - 1))]) for p in (0.15, 0.50, 0.85)]

    fig = plt.figure(figsize=(14.0, 10.5), dpi=140)
    gs = fig.add_gridspec(4, 1, height_ratios=[1.05, 1.05, 1.05, 1.15])

    for idx_p, c_samp in enumerate(q_centers):
        ax = fig.add_subplot(gs[idx_p, 0])
        f1_loc = max(22.0, float(f1_track[c_samp]))
        win_s = min(0.045, max(0.018, 1.8 / f1_loc))
        i0 = max(0, min(len(mono) - int(win_s * sr), c_samp - int(0.5 * win_s * sr)))
        i1 = min(len(mono), i0 + int(win_s * sr))
        t_ms = np.arange(i1 - i0) / sr * 1000.0

        raw_s = mono[i0:i1] * cal.polarity
        raw_s /= (np.percentile(np.abs(raw_s), 96) + 1e-12)
        vr_s = v_rest[i0:i1]
        qv_s = q_ab[i0:i1]

        dv = np.abs(np.gradient(vr_s))
        plat = dv < np.percentile(dv, 68)
        rm_raw = float(np.sqrt(np.mean((raw_s[plat] - qv_s[plat]) ** 2))) if np.any(plat) else 0.0
        rm_res = float(np.sqrt(np.mean((vr_s[plat] - qv_s[plat]) ** 2))) if np.any(plat) else 0.0

        ax.plot(t_ms, raw_s, color="#9aa0a6", lw=0.95, alpha=0.72,
                label=f"原始录音 (台阶RMSE={rm_raw:.3f})")
        ax.plot(t_ms, vr_s, color="#1a73e8", lw=1.30,
                label=f"逆信道+零轨钳位恢复 (台阶RMSE={rm_res:.3f})")
        ax.step(t_ms, qv_s, where="mid", color="#d93025", lw=1.45, alpha=0.92,
                label="Viterbi解码线电压 V_ab ∈ {-1, 0, +1}")
        ax.axhline(0, color="#dadce0", lw=0.7, zorder=0)
        ax.set_ylim(-1.45, 1.45)
        ax.set_ylabel("线电压")
        ax.set_title(
            f"窗口 {idx_p + 1}: t = {t_offset + i0 / sr:.2f} s (f1 ≈ {f1_track[c_samp]:.1f} Hz)",
            fontsize=10.5, fontweight="bold",
        )
        ax.legend(loc="upper right", fontsize=8.5, framealpha=0.92)
        ax.grid(True, alpha=0.25)

    # Panel 4: Reconstructed 3-phase bridge gate signals (Sa, Sb, Sc) at window 2!
    ax4 = fig.add_subplot(gs[3, 0])
    c_mid = q_centers[1]
    f1_mid = max(22.0, float(f1_track[c_mid]))
    win_s = min(0.045, max(0.018, 1.8 / f1_mid))
    i0 = max(0, min(len(mono) - int(win_s * sr), c_mid - int(0.5 * win_s * sr)))
    i1 = min(len(mono), i0 + int(win_s * sr))
    t_ms = np.arange(i1 - i0) / sr * 1000.0

    colors = ("#d93025", "#188038", "#1a73e8")
    labels = ("S_a (U相上桥臂)", "S_b (V相上桥臂)", "S_c (W相上桥臂)")
    for ph in range(3):
        offset = (2 - ph) * 1.35
        ax4.step(t_ms, gates[i0:i1, ph] * 0.92 + offset, where="mid",
                 color=colors[ph], lw=1.35, label=labels[ph])
        ax4.axhline(offset, color="#e8eaed", lw=0.6, zorder=0)
    ax4.set_yticks([0.45, 1.80, 3.15])
    ax4.set_yticklabels(["S_c (0/1)", "S_b (0/1)", "S_a (0/1)"])
    ax4.set_ylim(-0.25, 3.95)
    ax4.set_xlabel("窗口相对时间 (ms)")
    ax4.set_title(
        f"重构三相桥臂原始开关信号 (t = {t_offset + i0 / sr:.2f} s, 严格满足 S_a - S_b ≡ V_ab)",
        fontsize=10.5, fontweight="bold",
    )
    ax4.legend(loc="upper right", ncol=3, fontsize=8.5, framealpha=0.92)
    ax4.grid(True, alpha=0.25)

    fig.suptitle(
        f"电磁录音还原报告 | 标定: {cal.method} (f_HP={cal.f_hp1_hz:.0f}+{cal.f_hp2_hz:.0f}Hz, "
        f"Δψ={cal.spatial_offset_deg:+.1f}°, pol={cal.polarity:+d}) | 总时长 {dur:.1f}s @ {sr}Hz",
        fontsize=12.0, fontweight="bold", y=0.995,
    )
    plt.tight_layout()
    png_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(str(png_path))
    plt.close(fig)
    return True


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Restore raw 3-level line-to-line voltage and 3-phase PWM switching signals from EM audio recordings."
    )
    p.add_argument("input", type=pathlib.Path, help="Input audio/video file (.wav, .m4a, .mp3, .mp4, .flac)")
    p.add_argument("-o", "--out-dir", type=pathlib.Path, default=None,
                   help="Output directory (default: ./out_<input_stem>)")
    p.add_argument("--prefix", type=str, default=None, help="Filename prefix (default: input stem)")
    p.add_argument("--channel", choices=("mix", "left", "right"), default="mix",
                   help="Audio channel selection (default: mix)")
    p.add_argument("--t-start", type=float, default=0.0, help="Start time in seconds (default: 0.0)")
    p.add_argument("--t-end", type=float, default=None, help="End time in seconds (default: full duration)")
    p.add_argument("--cal-1p-time", type=float, default=None,
                   help="Explicit timestamp (s) of a 1P six-step window for channel calibration")
    p.add_argument("--no-auto-1p", action="store_true",
                   help="Skip 1P search and use blind/parametric AC+shielding model")
    p.add_argument("--f-hp1", type=float, default=None,
                   help="Override primary AC-coupling high-pass cutoff frequency (Hz)")
    p.add_argument("--f-hp2", type=float, default=18.0,
                   help="Secondary sub-audio ADC DC-block cutoff frequency in Hz (default: 18.0)")
    p.add_argument("--f-lp", type=float, default=4500.0,
                   help="Fallback shielding low-pass cutoff in Hz when no 1P is available (default: 4500)")
    p.add_argument("--switch-penalty", type=float, default=0.12,
                   help="3-state Viterbi minimum-pulse transition penalty (default: 0.12)")
    p.add_argument("--no-csv", action="store_true", help="Skip exporting switching edge CSV")
    p.add_argument("--no-3phase-wav", action="store_true", help="Skip exporting 4-ch 3-phase gate WAV")
    p.add_argument("--no-plot", action="store_true", help="Skip generating diagnostic overview PNG")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    in_path: pathlib.Path = args.input.resolve()
    if not in_path.exists():
        print(f"[ERROR] Input file not found: {in_path}", file=sys.stderr)
        return 1

    prefix = args.prefix or in_path.stem
    out_dir: pathlib.Path = (args.out_dir or (pathlib.Path.cwd() / f"out_{prefix}")).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    t0_wall = time.perf_counter()
    print(f"[1/4] Loading audio: {in_path.name} ...")
    mono_slice, pcm_full, sr = load_audio(in_path, args.channel, args.t_start, args.t_end)
    mono_full = (pcm_full[:, 0] if (pcm_full.shape[1] == 1 or args.channel == "left")
                 else (pcm_full[:, 1] if args.channel == "right" else np.mean(pcm_full, axis=1)))
    print(f"      Sample rate = {sr} Hz | Total = {len(mono_full)/sr:.2f} s | Slice = {len(mono_slice)/sr:.2f} s")

    print("[2/4] Calibrating AC-coupling & shielding transfer function H(f) ...")
    cal: ChannelCalibration | None = None
    if args.cal_1p_time is not None:
        cal = calibrate_from_1p(mono_full, sr, args.cal_1p_time, f_hp2_default=args.f_hp2)
    elif not args.no_auto_1p:
        found = find_best_1p_window(mono_full, sr)
        if found is not None:
            purity, t1p, f1_est = found
            print(f"      Auto-detected 1P six-step window at t = {t1p:.2f} s (f1 ≈ {f1_est:.1f} Hz, purity = {purity:.2f})")
            cal = calibrate_from_1p(mono_full, sr, t1p, f1_hint=f1_est, f_hp2_default=args.f_hp2)

    if cal is None:
        print("      No 1P window used; running blind 3-level plateau AC-coupling calibration ...")
        cal = calibrate_blind_fallback(mono_slice, sr, args.f_hp1, args.f_hp2, args.f_lp)
    elif args.f_hp1 is not None:
        cal.f_hp1_hz = float(args.f_hp1)

    print(f"      Calibrated: method={cal.method}, f_HP1={cal.f_hp1_hz:.1f} Hz, f_HP2={cal.f_hp2_hz:.1f} Hz, "
          f"d_psi={cal.spatial_offset_deg:+.2f}°, pol={cal.polarity:+d}")

    print("[3/4] Restoring 3-level line-to-line voltage & decoding Viterbi sequence ...")
    v_rest, q_ab, f1_track = restore_full_stream(
        mono_slice, sr, cal, block_sec=0.60, switch_penalty=args.switch_penalty
    )
    # Remove isolated 1-sample (20 us) burrs in q_ab (2 passes so adjacent single-sample toggles collapse cleanly)
    for _ in range(2):
        if len(q_ab) >= 3:
            b1 = np.flatnonzero((q_ab[1:-1] != q_ab[:-2]) & (q_ab[:-2] == q_ab[2:])) + 1
            if len(b1) == 0:
                break
            q_ab[b1] = q_ab[b1 - 1]
    gates = reconstruct_3phase_gates(q_ab, v_rest, f1_track, sr)
    assert np.all(gates[:, 0].astype(np.int8) - gates[:, 1].astype(np.int8) == q_ab), "Kirchhoff V_ab mismatch!"

    # Global quality metric on active regions
    dv = np.abs(np.gradient(v_rest))
    act_mask = (np.abs(q_ab) > 0) | (np.convolve(np.abs(q_ab), np.ones(128) / 128, mode="same") > 0.1)
    plat_mask = act_mask & (dv < np.percentile(dv, 68))
    plat_rmse = float(np.sqrt(np.mean((v_rest[plat_mask] - q_ab[plat_mask]) ** 2))) if np.any(plat_mask) else 0.0

    print("[4/4] Exporting restored waveforms, switching events, and report ...")
    # 1a) Standalone Mono Analog Restored Line Voltage WAV (AC-coupling & shielding compensated continuous wave)
    analog_wav = out_dir / f"{prefix}_analog_line.wav"
    analog_sig = np.clip(v_rest * 0.72, -0.99, 0.99)
    write_wav_int16(analog_wav, analog_sig, sr)

    # 1b) Standalone Mono Pure Digital Switching Line Voltage WAV (noise-free {-1, 0, +1} switching levels only)
    digital_wav = out_dir / f"{prefix}_digital_line.wav"
    digital_sig = q_ab.astype(np.float64) * 0.72
    write_wav_int16(digital_wav, digital_sig, sr)

    # 1c) Side-by-side Stereo Comparison WAV (Ch1 = Analog Restored, Ch2 = Pure Digital Switching)
    line_wav = out_dir / f"{prefix}_line_restored.wav"
    write_wav_int16(line_wav, np.column_stack([analog_sig, digital_sig]), sr)

    # 2) 4-channel 3-phase gate WAV: Ch1..3 = Sa, Sb, Sc in {0, +0.8}, Ch4 = V_ab in {-0.8, 0, +0.8}
    gate_wav = out_dir / f"{prefix}_3phase_gates.wav"
    if not args.no_3phase_wav:
        quad_gate = np.column_stack([
            gates[:, 0].astype(np.float64) * 0.80,
            gates[:, 1].astype(np.float64) * 0.80,
            gates[:, 2].astype(np.float64) * 0.80,
            q_ab.astype(np.float64) * 0.80,
        ])
        write_wav_int16(gate_wav, quad_gate, sr)

    # 3) Switching edges CSV
    csv_path = out_dir / f"{prefix}_switching_edges.csv"
    n_edges = 0
    if not args.no_csv:
        n_edges = export_pulse_csv(csv_path, q_ab, gates, f1_track, sr, t_offset=args.t_start)

    # 4) JSON calibration & quality report
    json_path = out_dir / f"{prefix}_report.json"
    rep = {
        "input_file": str(in_path),
        "sample_rate_hz": sr,
        "slice_start_s": args.t_start,
        "slice_duration_s": round(len(mono_slice) / sr, 4),
        "plateau_3level_rmse": round(plat_rmse, 4),
        "switching_events_count": n_edges,
        "calibration": asdict(cal),
    }
    json_path.write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")

    # 5) Diagnostic PNG
    png_path = out_dir / f"{prefix}_diagnostic.png"
    plotted = False
    if not args.no_plot:
        plotted = save_diagnostic_plot(
            png_path, mono_slice, v_rest, q_ab, gates, f1_track, sr, cal, t_offset=args.t_start
        )

    elapsed = time.perf_counter() - t0_wall
    print(f"\nDone in {elapsed:.2f} s! 3-level plateau RMSE = {plat_rmse:.4f}")
    print(f"  - Pure Analog Restored WAV (mono, no AC sag)  : {analog_wav}")
    print(f"  - Pure Digital Switching WAV (mono, -1/0/+1)  : {digital_wav}")
    print(f"  - Side-by-side Compare WAV (Ch1=Ana, Ch2=Dig) : {line_wav}")
    if not args.no_3phase_wav:
        print(f"  - 3-Phase gate WAV (Ch1..3=Sa,Sb,Sc, Ch4=Vab) : {gate_wav}")
    if not args.no_csv:
        print(f"  - Switching edges CSV ({n_edges} states)         : {csv_path}")
    print(f"  - Calibration & quality JSON                  : {json_path}")
    if plotted:
        print(f"  - Oscilloscope diagnostic plot                : {png_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
