#!/usr/bin/env python3
"""Slanted-Ridge-Guided Time-Frequency Pre-Denoising Pipeline for VVVF EM Recordings.

Core physical principle:
  True traction VVVF PWM signals manifest in the time-frequency plane as coherent,
  temporally continuous slanted/curved trajectories:
    - Synchronous & 1P harmonics:  f_h(t) = h * f_1(t),  df_h/dt = h * df_1/dt
    - Asynchronous carrier V-fans: f_{m,n}(t) = m * f_c +- n * f_1(t) (with null at m*f_c)
    - Gated switching bands active strictly when VVVF trajectories are present.

  Conversely, non-VVVF interferences occupy orthogonal subspaces:
    1. Vertical broadband flashes (dt -> 0): pantograph / collector-shoe arcing clicks;
    2. Horizontal stationary lines (df/dt = 0): 50/60 Hz mains, 4QC, SIV auxiliary tones;
    3. Decoupled low-frequency mechanical wheel/bogie rumble (< 0.68 * f_1(t));
    4. Incoherent isotropic 2D background noise speckles.

This module removes (1)-(4) with strictly zero-phase filtering so PWM switching edge
timings and pulse widths remain bit-aligned to the original recording.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy import ndimage, signal
from scipy.interpolate import CubicSpline


@dataclass
class DenoiseReport:
    declicked_pct: float
    stationary_comb_pct: float
    rumble_removed_pct: float
    snr_gain_db: float
    f1_track_hz: np.ndarray        # (N,) instantaneous fundamental Hz (0 when idle)
    active_gate: np.ndarray        # (N,) float in [0, 1]
    spatial_psi_deg: float = 0.0   # Estimated off-axis 3-phase sensor angle (deg)
    T1_samples: np.ndarray | None = None  # Sub-sample fundamental period where periodic


def track_subsample_T1_and_demix_spatial(
    mono: np.ndarray,
    sr: int,
) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    """Estimate sensor spatial off-axis angle d_psi in [-24°, +24°] & apply unitary 3-phase demixing.

    In balanced 3-phase inverters, off-axis pickup coupling mixes (v_bc - v_ca) = v_ab(t - T1/3) - v_ab(t + T1/3),
    which injects third-phase (Phase C) switching spikes into the middle (90° / 270°) of wide W3/W5/W7/1P pulses.
    Applying the unitary inverse rotation:
        y_demix(t) = cos(psi) * y(t) - (sin(psi)/sqrt(3)) * [y(t - T1/3) - y(t + T1/3)]
    restores pure line-to-line axis alignment without amplifying noise (cos^2 + sin^2 == 1).

    Returns:
      (y_demixed, best_psi_deg, T1_samples, periodic_conf)
    """
    N = len(mono)
    if N < int(sr * 0.6):
        return mono.copy(), 0.0, np.zeros(N), np.zeros(N)

    sos = signal.butter(2, min(80.0, sr * 0.1), "hp", fs=sr, output="sos")
    xh = signal.sosfiltfilt(sos, mono.astype(np.float64))

    hop = max(256, int(0.025 * sr))
    win_l = max(1024, int(0.085 * sr))
    nfft_ac = 1 << int(np.ceil(np.log2(2 * win_l)))
    l_min = max(16, int(sr / (2.0 * 145.0)))
    l_max = min(win_l - 6, int(sr / (2.0 * 14.0)))

    centers: list[int] = []
    T1_list: list[float] = []
    conf_list: list[float] = []

    for c in range(win_l // 2, N - win_l // 2, hop):
        w = xh[c - win_l // 2:c + win_l // 2]
        e0 = float(np.dot(w, w))
        if e0 < 1e-12:
            centers.append(c)
            T1_list.append(0.0)
            conf_list.append(0.0)
            continue
        W = np.fft.rfft(w, n=nfft_ac)
        ac = np.fft.irfft(W * np.conj(W), n=nfft_ac)[:win_l] / e0
        # Half-wave antisymmetry y(t + T1/2) = -y(t) yields sharp positive peak in -ac at T1/2
        sub = -ac[l_min:l_max]
        mx = float(np.max(sub))
        if mx < 0.36:
            centers.append(c)
            T1_list.append(0.0)
            conf_list.append(max(0.0, mx))
            continue
        pks, _ = signal.find_peaks(sub, height=max(0.32, 0.72 * mx), distance=max(4, l_min // 2))
        if len(pks) == 0:
            pk = int(np.argmax(sub)) + l_min
        else:
            pk = int(pks[0]) + l_min
        if 1 <= pk < win_l - 1:
            y0, y1, y2 = -ac[pk - 1], -ac[pk], -ac[pk + 1]
            den = y0 - 2.0 * y1 + y2
            delta = float(np.clip(0.5 * (y0 - y2) / den, -0.5, 0.5)) if abs(den) > 1e-12 else 0.0
            L_half = pk + delta
        else:
            L_half = float(pk)
        centers.append(c)
        T1_list.append(2.0 * L_half)
        conf_list.append(min(1.0, mx))

    if len(centers) < 4:
        return mono.copy(), 0.0, np.zeros(N), np.zeros(N)

    T1_arr = np.array(T1_list, dtype=np.float64)
    conf_arr = np.array(conf_list, dtype=np.float64)
    good = (conf_arr >= 0.48) & (T1_arr > 0)
    if int(np.sum(good)) < 4:
        idx_all = np.arange(N)
        return mono.copy(), 0.0, np.interp(idx_all, centers, T1_arr), np.interp(idx_all, centers, conf_arr)

    # Interpolate smooth T1(t) across periodic regions
    T1_interp_c = np.interp(np.arange(len(centers)), np.flatnonzero(good), T1_arr[good])
    T1_interp_c = signal.medfilt(T1_interp_c, kernel_size=min(len(T1_interp_c) | 1, 5))
    idx_s = np.arange(N, dtype=np.float64)
    T1_samps = np.interp(idx_s, centers, T1_interp_c)
    p_conf = np.interp(idx_s, centers, conf_arr)

    # Account for local chirp slope dT1/dt when computing backward (-120°) vs forward (+120°) delays!
    dT_dt = np.gradient(T1_samps)
    tau_m120 = (T1_samps / 3.0) * (1.0 - dT_dt / 6.0)
    tau_p120 = (T1_samps / 3.0) * (1.0 + dT_dt / 6.0)
    valid = (idx_s - tau_m120 >= 2.0) & (idx_s + tau_p120 <= N - 3.0) & (p_conf >= 0.52)
    if int(np.sum(valid)) < int(0.3 * sr):
        return mono.copy(), 0.0, T1_samps, p_conf

    x64 = mono.astype(np.float64)
    cs = CubicSpline(idx_s, x64, bc_type="natural")
    y_diff = np.zeros(N, dtype=np.float64)
    v_idx = np.flatnonzero(valid)
    y_diff[v_idx] = cs(idx_s[v_idx] - tau_m120[v_idx]) - cs(idx_s[v_idx] + tau_p120[v_idx])

    # Estimate global sensor spatial angle d_psi on top-confidence periodic samples via L0.5/L2 derivative sparsity
    dx0 = np.gradient(x64)
    dx_d = np.gradient(y_diff)
    cal_mask = valid & (p_conf >= max(0.58, float(np.percentile(p_conf[valid], 50))))
    if int(np.sum(cal_mask)) < int(0.2 * sr):
        cal_mask = valid

    d0_c = dx0[cal_mask]
    dd_c = dx_d[cal_mask]
    # Subsample to at most 180k points for <15ms grid search
    if len(d0_c) > 180000:
        step_c = len(d0_c) // 180000 + 1
        d0_c = d0_c[::step_c]
        dd_c = dd_c[::step_c]

    raw_sp = float(np.mean(np.sqrt(np.abs(d0_c) + 1e-9)) ** 2 / (np.sqrt(np.mean(d0_c ** 2)) + 1e-12))
    best_sp = raw_sp
    best_psi = 0.0
    for psi_deg in np.linspace(-24.0, 24.0, 97):
        pr = np.deg2rad(psi_deg)
        g_try = np.cos(pr) * d0_c - (np.sin(pr) / np.sqrt(3.0)) * dd_c
        sp = float(np.mean(np.sqrt(np.abs(g_try) + 1e-9)) ** 2 / (np.sqrt(np.mean(g_try ** 2)) + 1e-12))
        if sp < best_sp:
            best_sp = sp
            best_psi = float(psi_deg)

    if abs(best_psi) < 2.0 or (raw_sp - best_sp) < 0.0015:
        return mono.copy(), 0.0, T1_samps, p_conf

    pr = np.deg2rad(best_psi)
    blend = np.clip((p_conf - 0.45) / 0.18, 0.0, 1.0)
    blend[~valid] = 0.0
    y_rot = np.cos(pr) * x64 - (np.sin(pr) / np.sqrt(3.0)) * y_diff
    y_out = (1.0 - blend) * x64 + blend * y_rot
    return y_out, round(best_psi, 2), T1_samps, p_conf


def declick_arcing_impulses(mono: np.ndarray, sr: int) -> tuple[np.ndarray, float]:
    """Remove isolated broadband pantograph/shoe arcing spikes without clipping PWM edges."""
    N = len(mono)
    if N < 1024:
        return mono.copy(), 0.0

    x = mono.astype(np.float64, copy=True)
    dx = np.abs(np.diff(x, prepend=x[0]))

    blk = max(512, int(round(0.12 * sr)))
    n_blk = (N + blk - 1) // blk
    pad_len = n_blk * blk - N
    dx_pad = np.pad(dx, (0, pad_len), mode="edge").reshape(n_blk, blk)
    p98 = np.percentile(dx_pad, 98.0, axis=1)
    med_blk = np.median(dx_pad, axis=1) + 1e-9

    t_blk = (np.arange(n_blk) + 0.5) * blk
    ceil_pwm = np.interp(np.arange(N), t_blk, p98)
    floor_med = np.interp(np.arange(N), t_blk, med_blk)

    # Spike must exceed BOTH 3.8x local 98% PWM edge height AND 18x local median |dx|
    thr = np.maximum(3.8 * ceil_pwm, 18.0 * floor_med)
    spike_raw = dx > thr
    if not np.any(spike_raw):
        return x, 0.0

    mask = np.convolve(spike_raw.astype(np.int32), np.ones(7, dtype=np.int32), mode="same") > 0
    idx = np.flatnonzero(mask)
    if len(idx) == 0:
        return x, 0.0

    splits = np.where(np.diff(idx) > 1)[0] + 1
    runs = np.split(idx, splits)
    replaced = 0
    max_run = max(12, int(round(0.0006 * sr)))
    for run in runs:
        if len(run) > max_run:
            continue
        i0 = int(run[0])
        i1 = int(run[-1]) + 1
        left_v = float(np.median(x[max(0, i0 - 4):max(1, i0)])) if i0 > 0 else 0.0
        right_v = float(np.median(x[min(N - 1, i1):min(N, i1 + 4)])) if i1 < N else left_v
        x[i0:i1] = np.linspace(left_v, right_v, i1 - i0)
        replaced += (i1 - i0)

    return x, round(100.0 * replaced / N, 4)


def track_slanted_f1_and_denoise_stft(
    mono: np.ndarray,
    sr: int,
    remove_stationary: bool = True,
    remove_rumble: bool = True,
    ridge_wiener: bool = True,
) -> tuple[np.ndarray, float, float, float, np.ndarray, np.ndarray]:
    """Fast (<0.9s per 140s audio) zero-phase STFT slanted-ridge tracker & denoiser."""
    N = len(mono)
    if N < int(sr * 0.4):
        return mono.copy(), 0.0, 0.0, 0.0, np.zeros(N), np.ones(N)

    nfft = 4096
    hop = 1024
    win = np.hanning(nfft)
    pad = nfft // 2
    x_pad = np.pad(mono.astype(np.float64), (pad, pad + hop), mode="reflect")
    frames = np.lib.stride_tricks.sliding_window_view(x_pad, nfft)[::hop]
    Z = np.fft.rfft(frames * win[None, :], axis=1)  # (T, F)
    T, F_bins = Z.shape
    freqs = np.fft.rfftfreq(nfft, 1.0 / sr)
    df = freqs[1] - freqs[0]
    mag = np.abs(Z).astype(np.float32)

    mid_m = (freqs >= 180.0) & (freqs <= 4200.0)
    e_mid_init = float(np.sum(mag[:, mid_m] ** 2)) + 1e-15

    # ------------------------------------------------------------------
    # 1. Stationary Horizontal Tonal-Comb Suppression (df/dt == 0 lines)
    # ------------------------------------------------------------------
    gain_stat = np.ones_like(mag)
    comb_pct = 0.0
    if remove_stationary and T >= 10:
        q_low = np.percentile(mag, 22 if T >= 30 else 12, axis=0).astype(np.float32)
        bg_q = ndimage.median_filter(q_low, size=29)
        stat_tonal = np.maximum(0.0, q_low - 1.18 * bg_q)

        bb_frame = np.median(mag[:, mid_m], axis=1)
        idle_frames = bb_frame <= np.percentile(bb_frame, 20)
        has_idle = int(np.sum(idle_frames)) >= 4
        if has_idle:
            idle_med = np.median(mag[idle_frames], axis=0).astype(np.float32)
            bg_idle = ndimage.median_filter(idle_med, size=29)
            idle_tonal = np.maximum(0.0, idle_med - 1.15 * bg_idle)
            stat_tonal = np.maximum(stat_tonal, idle_tonal)

        p82_t = np.percentile(mag, 82, axis=0).astype(np.float32) + 1e-12
        is_stat = (q_low / p82_t) > 0.24
        if has_idle:
            is_stat = is_stat | (idle_tonal > 0.35 * bg_idle)

        stat_prof = np.where(is_stat, stat_tonal * 1.30, 0.0).astype(np.float32)
        stat_prof[freqs < 38.0] = 0.0
        gain_stat = np.maximum(0.03, 1.0 - (stat_prof[None, :] / (mag + 1e-11)) ** 2)
        e_after_stat = float(np.sum((mag[:, mid_m] * gain_stat[:, mid_m]) ** 2))
        comb_pct = max(0.0, (1.0 - e_after_stat / e_mid_init) * 100.0)
        if comb_pct < 0.15:
            gain_stat[:] = 1.0
            comb_pct = 0.0

    mag1 = mag * gain_stat

    # ------------------------------------------------------------------
    # 2. Anti-Aliased Continuous Slanted-Line Trajectory Tracker f1(t)
    # ------------------------------------------------------------------
    F_sal = min(F_bins, int(round(3600.0 / df)))
    bg_2d = ndimage.median_filter(mag1[:, :F_sal], size=(1, 23))
    ridge_sal = np.maximum(0.0, mag1[:, :F_sal] - 1.15 * bg_2d)
    # Normalize each frame by its active broadband level so quiet startup & loud 1P score equally
    frame_scale = np.percentile(mag1[:, (freqs >= 150.0) & (freqs <= 3200.0)], 92, axis=1, keepdims=True) + 1e-9
    ridge_norm = ridge_sal / frame_scale

    f_grid = np.linspace(3.0, 115.0, 225, dtype=np.float32)  # 0.5 Hz grid
    G = len(f_grid)

    # (a) Harmonic Fan Score with Forbidden Even/Triplen Subharmonic Anti-Aliasing!
    # True 3-phase line-to-line VVVF has h in {5,7,11,13,17,19,23,25} and ZERO at {2,3,4,6,8,9,10,12,14,15}.
    # Also require multi-harmonic co-occurrence (log1p saturation per harmonic prevents a single 25*f_sub hit from winning!)
    harm_pos = [(5, 2.10), (7, 1.75), (11, 1.15), (13, 1.05), (17, 1.00), (19, 0.85), (23, 0.80), (25, 0.85)]
    harm_forbid = [2, 3, 4, 6, 8, 9, 10, 12, 14, 15, 16, 18]
    score_harm = np.zeros((T, G), dtype=np.float32)
    hit_count = np.zeros((T, G), dtype=np.float32)

    for h_ord, hw in harm_pos:
        bins_h = np.round((h_ord * f_grid) / df).astype(np.int32)
        valid = (bins_h >= 3) & (bins_h < F_sal - 1)
        if np.any(valid):
            bv = bins_h[valid]
            pk = np.maximum(ridge_norm[:, bv], np.maximum(ridge_norm[:, bv - 1], ridge_norm[:, bv + 1]))
            # Saturating response rewards HAVING ALL harmonics (5,7,11,13...) rather than 1 giant match at 25*f_sub!
            score_harm[:, valid] += hw * np.log1p(4.0 * pk)
            hit_count[:, valid] += (pk > 0.18).astype(np.float32)

    for h_bad in harm_forbid:
        bins_b = np.round((h_bad * f_grid) / df).astype(np.int32)
        valid = (bins_b >= 4) & (bins_b < F_sal - 1)
        if np.any(valid):
            bv = bins_b[valid]
            pk_b = ridge_norm[:, bv]
            score_harm[:, valid] -= 0.42 * np.log1p(4.0 * pk_b)

    # Require at least 3 distinct odd non-triplen harmonics present simultaneously
    score_harm = np.maximum(0.0, score_harm) * np.clip((hit_count - 1.5) / 2.5, 0.15, 1.0)

    # (b) Carrier V-Fan Score: f_c +- 2*f1 and f_c +- 4*f1 WITH center-null check at f_c!
    # In balanced 3-phase odd carrier clusters (e.g. 525 Hz), center line f_c is NULL while f_c +- 2f1 are strong;
    # requiring center null prevents a broadband random cloud (e.g. 1050 Hz hump) from faking f1 = 3 Hz!
    cand_fcs = [450.0, 500.0, 525.0, 600.0, 750.0, 850.0, 1000.0]
    score_vfan = np.zeros((T, G), dtype=np.float32)
    f_v_mask = (f_grid >= 5.5) & (f_grid <= 36.0)
    f_sub = f_grid[f_v_mask]

    for fc0 in cand_fcs:
        b_c = int(round(fc0 / df))
        if b_c < 15 or b_c >= F_sal - 15:
            continue
        center_val = np.mean(ridge_norm[:, b_c - 1:b_c + 2], axis=1, keepdims=True)
        b_m2 = np.round((fc0 - 2.0 * f_sub) / df).astype(np.int32)
        b_p2 = np.round((fc0 + 2.0 * f_sub) / df).astype(np.int32)
        b_m4 = np.round((fc0 - 4.0 * f_sub) / df).astype(np.int32)
        b_p4 = np.round((fc0 + 4.0 * f_sub) / df).astype(np.int32)
        ok = (b_m4 >= 4) & (b_p4 < F_sal - 2)
        if not np.any(ok):
            continue
        e_m2 = np.maximum(ridge_norm[:, b_m2[ok]], ridge_norm[:, b_m2[ok] - 1])
        e_p2 = np.maximum(ridge_norm[:, b_p2[ok]], ridge_norm[:, b_p2[ok] + 1])
        e_m4 = np.maximum(ridge_norm[:, b_m4[ok]], ridge_norm[:, b_m4[ok] - 1])
        e_p4 = np.maximum(ridge_norm[:, b_p4[ok]], ridge_norm[:, b_p4[ok] + 1])
        pair2 = np.maximum(0.0, np.sqrt(e_m2 * e_p2) - 0.85 * center_val)
        pair4 = np.maximum(0.0, np.sqrt(e_m4 * e_p4) - 0.65 * center_val)
        v_sc = 1.15 * np.log1p(4.0 * pair2) + 0.85 * np.log1p(4.0 * pair4)
        cur = score_vfan[:, f_v_mask]
        cur[:, ok] = np.maximum(cur[:, ok], v_sc)
        score_vfan[:, f_v_mask] = cur

    score_tot = score_harm + score_vfan

    # Active VVVF gate detection (>240 Hz switching band RMS + max narrowband carrier peak for low-duty startup!)
    sw_m = (freqs >= 240.0) & (freqs <= 4500.0)
    sw_rms = np.sqrt(np.mean(mag1[:, sw_m] ** 2, axis=1))
    sw_pk = np.max(mag1[:, sw_m], axis=1)
    sw_p90 = float(np.percentile(sw_rms, 90)) + 1e-12
    sw_min = float(np.percentile(sw_rms, 8))
    pk_p90 = float(np.percentile(sw_pk, 90)) + 1e-12
    pk_min = float(np.percentile(sw_pk, 8))
    if sw_min < 0.30 * sw_p90:
        thr_rms = sw_min + 0.075 * (sw_p90 - sw_min)
        g_rms = np.clip((sw_rms - thr_rms) / (0.11 * (sw_p90 - sw_min) + 1e-12), 0.0, 1.0)
        thr_pk = pk_min + 0.042 * (pk_p90 - pk_min)
        g_pk = np.clip((sw_pk - thr_pk) / (0.07 * (pk_p90 - pk_min) + 1e-12), 0.0, 1.0)
        act_frame = np.maximum(g_rms, 0.85 * g_pk)
    else:
        act_frame = np.ones(T, dtype=np.float64)
    # Remove isolated 1-2 frame false triggers during coast/stop, then dilate active blocks gently
    act_bin = signal.medfilt((act_frame > 0.35).astype(np.float64), kernel_size=min(T | 1, 9))
    act_frame = np.where(act_bin > 0.5, np.maximum(act_frame, 0.85), 0.0)
    act_frame = np.clip(np.convolve(act_frame, np.ones(5) / 3.5, mode="same"), 0.0, 1.0)

    # Also add prior toward low f1 during very low-power startup/stop (<15% RMS) where V-fans haven't diverged yet
    low_power = (sw_rms < (sw_min + 0.14 * (sw_p90 - sw_min))) & (act_frame > 0.25)

    # Viterbi continuous trajectory tracking with physical train inertia (<= 23.5 Hz/s = +-0.5 Hz / 21.3ms hop!)
    # Across inactive gaps (coasting -> re-excitation at high speed), allow jump-reset so re-excitation locks at 61 Hz!
    sc_scale = float(np.percentile(np.max(score_tot, axis=1), 92)) + 1e-9
    norm_sc = (score_tot / sc_scale).astype(np.float64)
    if np.any(low_power):
        norm_sc[low_power] -= 0.025 * f_grid[None, :]

    dp = norm_sc[0].copy()
    ptr = np.zeros((T, G), dtype=np.int32)
    offsets_act = np.array([-1, 0, 1], dtype=np.int32)
    pen_act = np.array([0.14, 0.0, 0.14], dtype=np.float64)

    for t_i in range(1, T):
        if act_frame[t_i] > 0.30 and act_frame[t_i - 1] <= 0.30:
            # Re-excitation after coasting/stop: free frequency acquisition!
            global_best_prev = int(np.argmax(dp))
            ptr[t_i, :] = global_best_prev
            dp = dp[global_best_prev] + norm_sc[t_i]
            continue

        best_val = np.full(G, -1e18)
        best_idx = np.arange(G, dtype=np.int32)
        for off, pen in zip(offsets_act, pen_act):
            if off == 0:
                cand = dp - pen
                src = np.arange(G, dtype=np.int32)
            elif off > 0:
                cand = np.pad(dp[:-off] - pen, (off, 0), constant_values=-1e18)
                src = np.maximum(0, np.arange(G, dtype=np.int32) - off)
            else:
                ko = -off
                cand = np.pad(dp[ko:] - pen, (0, ko), constant_values=-1e18)
                src = np.minimum(G - 1, np.arange(G, dtype=np.int32) + ko)
            better = cand > best_val
            best_val[better] = cand[better]
            best_idx[better] = src[better]

        ptr[t_i] = best_idx
        dp = best_val + norm_sc[t_i] * (0.08 + 0.92 * act_frame[t_i])

    f_idx = np.zeros(T, dtype=np.int32)
    f_idx[-1] = int(np.argmax(dp))
    for t_i in range(T - 1, 0, -1):
        f_idx[t_i - 1] = ptr[t_i, f_idx[t_i]]

    f1_frame = signal.medfilt(f_grid[f_idx].astype(np.float64), kernel_size=min(T | 1, 7))
    f1_frame = f1_frame * (act_frame > 0.30)

    # ------------------------------------------------------------------
    # 3. Dynamic Sub-Fundamental Mechanical Rumble Notch (< 0.68 * f1(t))
    # ------------------------------------------------------------------
    gain_rumble = np.ones_like(mag1)
    rumble_pct = 0.0
    if remove_rumble:
        ridge_conf = np.max(norm_sc, axis=1) > 0.25
        f_cut_t = np.where((f1_frame > 16.0) & ridge_conf, np.maximum(2.0, 0.68 * f1_frame), 2.0)[:, None]
        f_2d = freqs[None, :].astype(np.float32)
        f_cut_32 = f_cut_t.astype(np.float32)
        gain_rumble = (f_2d ** 4) / (f_2d ** 4 + f_cut_32 ** 4 + 1e-12)
        gain_rumble *= (0.18 + 0.82 * act_frame[:, None]).astype(np.float32)

        lo_m = freqs < 120.0
        e_lo_bef = float(np.sum(mag1[:, lo_m] ** 2)) + 1e-15
        e_lo_aft = float(np.sum((mag1[:, lo_m] * gain_rumble[:, lo_m]) ** 2))
        rumble_pct = max(0.0, (1.0 - e_lo_aft / e_lo_bef) * 100.0)

    mag2 = mag1 * gain_rumble

    # ------------------------------------------------------------------
    # 4. Fast Vectorized 2D Slanted-Ridge Anisotropic Wiener Denoising
    # ------------------------------------------------------------------
    gain_wiener = np.ones_like(mag2)
    snr_gain_db = 0.0
    if ridge_wiener and T >= 10:
        if sw_min < 0.28 * sw_p90 and int(np.sum(act_frame < 0.20)) >= 4:
            noise_psd = np.median(mag2[act_frame < 0.20] ** 2, axis=0) * 1.45
        else:
            noise_psd = (np.percentile(mag2, 10, axis=0) ** 2) * 0.85

        # Pure NumPy 2D slicing along 3 slanted trajectories (0, +df/dt, -df/dt) -> 20x faster than convolve2d!
        p2 = mag2 ** 2
        pp = np.pad(p2, ((1, 1), (1, 1)), mode="edge")
        p_s0 = 0.22 * pp[:-2, 1:-1] + 0.56 * pp[1:-1, 1:-1] + 0.22 * pp[2:, 1:-1]
        p_sp = 0.22 * pp[:-2, :-2]  + 0.56 * pp[1:-1, 1:-1] + 0.22 * pp[2:, 2:]
        p_sn = 0.22 * pp[:-2, 2:]   + 0.56 * pp[1:-1, 1:-1] + 0.22 * pp[2:, :-2]
        p_ridge = np.maximum(p_s0, np.maximum(p_sp, p_sn))

        in_sw = ((freqs >= 220.0) & (freqs <= 6500.0))[None, :]
        min_g = np.where(in_sw & (act_frame[:, None] > 0.45), 0.30, 0.05).astype(np.float32)
        snr_post = np.maximum(0.0, p_ridge - noise_psd[None, :]) / (p_ridge + 1e-15)
        gain_wiener = np.maximum(min_g, np.sqrt(snr_post))

        n_bef = float(np.sum(noise_psd[mid_m])) * T + 1e-15
        n_aft = float(np.sum(noise_psd[None, mid_m] * (gain_wiener[:, mid_m] ** 2))) + 1e-15
        snr_gain_db = max(0.0, float(10.0 * np.log10(n_bef / n_aft)))

    total_gain = (gain_stat * gain_rumble * gain_wiener).astype(np.float64)
    total_gain[:, 0] = 0.0

    Z_clean = Z * total_gain
    ir = np.fft.irfft(Z_clean, n=nfft, axis=1) * win[None, :]
    y_acc = np.zeros(len(x_pad), dtype=np.float64)
    w_acc = np.zeros(len(x_pad), dtype=np.float64)
    for i in range(T):
        i0 = i * hop
        y_acc[i0:i0 + nfft] += ir[i]
        w_acc[i0:i0 + nfft] += win ** 2
    y_clean = (y_acc / np.maximum(w_acc, 1e-9))[pad:pad + N]

    t_frames = np.arange(T) * hop
    t_samps = np.arange(N)
    f1_samp = np.interp(t_samps, t_frames, f1_frame)
    act_samp = np.interp(t_samps, t_frames, act_frame)
    return y_clean, round(comb_pct, 2), round(rumble_pct, 2), round(snr_gain_db, 2), f1_samp, act_samp


def denoise_em_recording(
    mono: np.ndarray,
    sr: int,
    remove_stationary: bool = True,
    remove_rumble: bool = True,
    ridge_wiener: bool = True,
) -> tuple[np.ndarray, DenoiseReport]:
    """Full pre-processing denoising & slanted-line trajectory tracking pipeline."""
    x_declick, click_pct = declick_arcing_impulses(mono, sr)
    y_clean, comb_pct, rumble_pct, snr_db, f1_s, act_s = track_slanted_f1_and_denoise_stft(
        x_declick,
        sr,
        remove_stationary=remove_stationary,
        remove_rumble=remove_rumble,
        ridge_wiener=ridge_wiener,
    )
    y_demix, psi_deg, T1_s, _pconf = track_subsample_T1_and_demix_spatial(y_clean, sr)
    return y_demix, DenoiseReport(
        declicked_pct=click_pct,
        stationary_comb_pct=comb_pct,
        rumble_removed_pct=rumble_pct,
        snr_gain_db=snr_db,
        f1_track_hz=f1_s,
        active_gate=act_s,
        spatial_psi_deg=psi_deg,
        T1_samples=T1_s,
    )
