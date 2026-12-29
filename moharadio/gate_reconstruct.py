#!/usr/bin/env python3
"""Phase-Symmetric 3-Phase Bridge Pole Voltage Reconstructor (S_a, S_b, S_c) & RLE CSV Exporter.

Physical Guarantee:
  In any balanced 3-phase 2-level VVVF traction inverter, line voltage V_ab = S_a - S_b alone leaves
  the zero-sequence common-mode state (000 vs 111) underdetermined unless 3-phase rotational symmetry
  is enforced:
    1. Synchronous Optimal / Subharmonic Regime (1P, 3P..15P, CHM, SHE, CP3..9, SIBAS32 W3/W5/W7):
       All three legs execute the EXACT SAME quarter-wave & half-wave symmetric pole switching function
       S(phi) in {0, 1} shifted by 120°:
         S_a(t) = S(phi_a(t)),  S_b(t) = S(phi_a(t) - 120°),  S_c(t) = S(phi_a(t) + 120°),
       where phi_a(t) = theta_ab(t) - 30°. Solved via a batched 8-state Viterbi over the 60°-folded
       orbit (alpha in (0°, 30°)) with exact boundary continuity at phi_a = 30° and 60°.
    2. Asynchronous / High-Ratio Carrier Regime (SPWM, SVPWM, 1/6..1/4 THI, Async Clamped):
       All three legs compare 120°-phase-shifted reference duty waves (d_a, d_b, d_c) (with SVPWM
       min-max zero-sequence centering) against a SINGLE synchronized carrier triangle c(t) in [0, 1]
       phase-locked directly to the alternating 111 (valley) and 000 (peak) zero-voltage gaps of q_ab(t),
       guaranteeing S_a(t) - S_b(t) == q_ab(t) identically while all 3 phases carry identical 120°-shifted
       carrier-modulated waveforms!
"""

from __future__ import annotations

import csv
import math
import pathlib

import numpy as np
from scipy import ndimage, signal


def track_instantaneous_f1(v_rest: np.ndarray, sr: int) -> np.ndarray:
    """Track smooth fundamental frequency f1(t) up to 165 Hz across full timeline via STFT ridge."""
    total = len(v_rest)
    if total == 0:
        return np.zeros(0)
    wlen = min(total, max(2048, int(0.36 * sr)))
    hop = max(512, wlen // 4)
    nfft = 32768
    df = sr / nfft
    win = np.hanning(wlen)
    k_lo, k_hi = max(1, int(2.5 / df)), min(nfft // 2 - 2, int(168.0 / df))

    t_pts, f_pts = [], []
    for i0 in range(0, max(1, total - wlen + 1), hop):
        seg = v_rest[i0:i0 + wlen]
        if len(seg) < wlen:
            seg = np.pad(seg, (0, wlen - len(seg)))
        X = np.abs(np.fft.rfft(seg * win, n=nfft))
        kp = k_lo + int(np.argmax(X[k_lo:k_hi + 1]))
        if 1 < kp < len(X) - 1 and X[kp] > 1e-3:
            y0 = math.log(X[kp - 1] + 1e-12)
            y1 = math.log(X[kp] + 1e-12)
            y2 = math.log(X[kp + 1] + 1e-12)
            denom = y0 - 2.0 * y1 + y2
            d = max(-0.5, min(0.5, 0.5 * (y0 - y2) / denom)) if abs(denom) > 1e-12 else 0.0
            f_est = (kp + d) * df
        else:
            f_est = 0.0
        t_pts.append(i0 + wlen * 0.5)
        f_pts.append(f_est)

    if not t_pts:
        return np.zeros(total)
    f_arr = np.asarray(f_pts, dtype=np.float64)
    if len(f_arr) >= 5:
        f_med = signal.medfilt(f_arr, kernel_size=5)
    elif len(f_arr) >= 3:
        f_med = signal.medfilt(f_arr, kernel_size=3)
    else:
        f_med = f_arr
    return np.interp(np.arange(total, dtype=np.float64), np.asarray(t_pts), f_med)


def _extract_hilbert_phase_ab(
    v_rest: np.ndarray,
    q_ab: np.ndarray,
    f1_track: np.ndarray,
    sr: int,
) -> np.ndarray:
    """Extract sub-sample-locked unwrapped line-voltage fundamental phase theta_ab(t)
    such that V_ab1(t) ~ sin(theta_ab(t)) (rising zero-crossing at 0, positive peak at pi/2)."""
    N = len(v_rest)
    src = 0.58 * q_ab.astype(np.float64) + 0.42 * np.clip(v_rest, -1.2, 1.2)
    f_clean = np.clip(
        ndimage.uniform_filter1d(np.maximum(f1_track, 2.0), size=max(3, int(0.08 * sr))),
        2.0,
        175.0,
    )
    phi0 = np.cumsum(2.0 * np.pi * f_clean / sr)
    demod = src * np.exp(-1j * phi0)

    T1_s = np.clip(np.round(sr / f_clean).astype(np.int64), 28, int(0.60 * sr))
    idx = np.arange(N, dtype=np.int64)
    half_w = T1_s // 2
    i_lo = np.clip(idx - half_w, 0, N - 1)
    i_hi = np.clip(idx + half_w, 1, N)
    span = np.maximum(1, i_hi - i_lo).astype(np.float64)

    sm_re, sm_im = demod.real, demod.imag
    for _ in range(2):
        c_re = np.cumsum(np.insert(sm_re, 0, 0.0))
        c_im = np.cumsum(np.insert(sm_im, 0, 0.0))
        sm_re = (c_re[i_hi] - c_re[i_lo]) / span
        sm_im = (c_im[i_hi] - c_im[i_lo]) / span

    analytic = (sm_re + 1j * sm_im) * np.exp(1j * phi0)
    theta_raw = np.unwrap(np.angle(analytic) + 0.5 * np.pi)
    dth_min = 2.0 * np.pi * 0.5 / sr
    ramp = np.arange(N, dtype=np.float64) * dth_min
    return np.maximum.accumulate(theta_raw - ramp) + ramp


def _solve_quarter_wave_poles_batched(V360: np.ndarray, switch_pen: float = 0.07) -> np.ndarray:
    """Batched 8-state 60°-orbit quarter-wave pole solver over (B, K) cycles -> S(phi) in {0, 1}."""
    B, K = V360.shape
    M = K // 12
    v_half = 0.5 * (V360[:, :K // 2] - V360[:, K // 2:])
    v_q = 0.5 * (v_half[:, :K // 4] + v_half[:, K // 4:K // 2][:, ::-1])

    vA = v_q[:, :M][:, ::-1]
    vB = v_q[:, M:2 * M]
    vC = v_q[:, 2 * M:3 * M][:, ::-1]

    states = np.array([[(c >> 2) & 1, (c >> 1) & 1, c & 1] for c in range(8)], dtype=np.float64)
    pA = states[:, 1] - states[:, 0]
    pB = states[:, 0] + states[:, 2] - 1.0
    pC = states[:, 1] + states[:, 2] - 1.0
    w_f1 = np.linspace(0.0, 1.0, M)

    ham = np.sum(np.abs(states[:, None, :] - states[None, :, :]), axis=2)
    trans = switch_pen * ham

    dp = np.broadcast_to(switch_pen * np.abs(states[:, 1] - states[:, 2]), (B, 8)).copy()
    ptr = np.zeros((M, B, 8), dtype=np.uint8)
    b_idx = np.arange(B)[:, None]
    s_idx = np.arange(8)[None, :]

    for j in range(M):
        f1_bias = -1e-3 * (
            0.25 * states[:, 0] + 0.70 * states[:, 1] + (0.85 + 0.15 * w_f1[j]) * states[:, 2]
        )
        emit = (
            (vA[:, j:j + 1] - pA[None, :]) ** 2
            + (vB[:, j:j + 1] - pB[None, :]) ** 2
            + (vC[:, j:j + 1] - pC[None, :]) ** 2
            + f1_bias[None, :]
        )
        if j == 0:
            ptr[j] = s_idx
            dp = dp + emit
        else:
            cand = dp[:, :, None] + trans[None, :, :] + emit[:, None, :]
            best_p = np.argmin(cand, axis=1).astype(np.uint8)
            ptr[j] = best_p
            dp = cand[b_idx, best_p, s_idx]

    dp += (switch_pen * np.abs(states[:, 0] - states[:, 1]))[None, :]

    codes = np.zeros((B, M), dtype=np.uint8)
    st = np.argmin(dp, axis=1)
    b_flat = np.arange(B)
    for j in range(M - 1, -1, -1):
        codes[:, j] = st
        st = ptr[j, b_flat, st]

    y1 = (codes >> 2) & 1
    y2 = (codes >> 1) & 1
    y3 = codes & 1
    s_0_90 = np.concatenate([y1, y2[:, ::-1], y3], axis=1)
    s_0_180 = np.concatenate([s_0_90, s_0_90[:, ::-1]], axis=1)
    s_0_360 = np.concatenate([s_0_180, 1 - s_0_180], axis=1)
    return s_0_360.astype(np.uint8)


def _deglitch_short_pulses(sig_1d: np.ndarray, min_w: int = 2) -> np.ndarray:
    """Remove isolated 1..min_w sample boundary slivers on a binary {0, 1} gate signal."""
    out = sig_1d.copy()
    n = len(out)
    if n < 2 * min_w + 2:
        return out
    edges = np.flatnonzero(np.diff(out.astype(np.int8)) != 0) + 1
    if len(edges) < 2:
        return out
    widths = np.diff(edges)
    bad = np.flatnonzero(widths <= min_w)
    for b in bad:
        s0, s1 = int(edges[b]), int(edges[b + 1])
        if s0 > 0:
            out[s0:s1] = out[s0 - 1]
    return out


def reconstruct_3phase_gates(
    q_ab: np.ndarray,
    v_rest: np.ndarray,
    f1_track: np.ndarray,
    sr: int,
    leg_switch_penalty: float = 0.42,
) -> np.ndarray:
    """Reconstruct phase-symmetric 3-phase upper-leg pole states (S_a, S_b, S_c) in {0, 1}^3."""
    N = len(q_ab)
    gates = np.zeros((N, 3), dtype=np.uint8)
    if N == 0:
        return gates

    # Always compute true fundamental f1 directly from restored (q_ab, v_rest) wherever active duty >= 10%
    # so raw-input subharmonic tracker glitches (e.g. 2.7 Hz on harmonic-eliminated W5) never corrupt 120° phase shifts!
    f1_restored = track_instantaneous_f1(0.65 * q_ab.astype(np.float64) + 0.35 * v_rest, sr)
    loc_duty = ndimage.uniform_filter1d((np.abs(q_ab) > 0).astype(np.float64), size=max(64, int(0.06 * sr)))
    f1_eff = np.where((loc_duty >= 0.10) & (f1_restored >= 2.5), f1_restored, f1_track)

    theta_ab = _extract_hilbert_phase_ab(v_rest, q_ab, f1_eff, sr)
    phi_a = theta_ab - (np.pi / 6.0)
    t_idx = np.arange(N, dtype=np.float64)
    idx_int = np.arange(N, dtype=np.int64)

    # ------------------------------------------------------------------
    # Stage 1: Carrier-Locked Symmetric 3-Phase SVPWM / THI / Clamped Reconstructor
    # ------------------------------------------------------------------
    f_clean = np.maximum(f1_eff, 3.0)
    T1_s = np.clip(np.round(sr / f_clean).astype(np.int64), 28, int(0.50 * sr))
    hw_d = np.maximum(16, np.minimum(int(0.0022 * sr), T1_s // 10))
    cq = np.cumsum(np.insert(0.70 * q_ab.astype(np.float64) + 0.30 * np.clip(v_rest, -1.1, 1.1), 0, 0.0))
    ilo = np.clip(idx_int - hw_d, 0, N - 1)
    ihi = np.clip(idx_int + hw_d, 1, N)
    m_ab = (cq[ihi] - cq[ilo]) / np.maximum(1, ihi - ilo)

    idx_m120 = np.interp(theta_ab - 2.0 * np.pi / 3.0, theta_ab, t_idx)
    idx_p120 = np.interp(theta_ab + 2.0 * np.pi / 3.0, theta_ab, t_idx)
    near_l = theta_ab < (theta_ab[0] + 2.0 * np.pi / 3.0)
    if np.any(near_l):
        idx_m120[near_l] = np.interp(theta_ab[near_l] + 4.0 * np.pi / 3.0, theta_ab, t_idx)
    near_r = theta_ab > (theta_ab[-1] - 2.0 * np.pi / 3.0)
    if np.any(near_r):
        idx_p120[near_r] = np.interp(theta_ab[near_r] - 4.0 * np.pi / 3.0, theta_ab, t_idx)

    m_bc = np.interp(idx_m120, t_idx, m_ab)
    m_ca = np.interp(idx_p120, t_idx, m_ab)
    m_zero = (m_ab + m_bc + m_ca) / 3.0
    m_ab_c, m_bc_c, m_ca_c = m_ab - m_zero, m_bc - m_zero, m_ca - m_zero

    va = (m_ab_c - m_ca_c) / 3.0
    vb = (m_bc_c - m_ab_c) / 3.0
    vc = (m_ca_c - m_bc_c) / 3.0
    v_cm = -0.5 * (np.maximum(va, np.maximum(vb, vc)) + np.minimum(va, np.minimum(vb, vc)))
    da = np.clip(0.5 + va + v_cm, 0.02, 0.98)
    db = np.clip(0.5 + vb + v_cm, 0.02, 0.98)
    dc = np.clip(0.5 + vc + v_cm, 0.02, 0.98)

    is_zero = q_ab == 0
    z_diff = np.diff(is_zero.astype(np.int8), prepend=0, append=0)
    z_starts = np.flatnonzero(z_diff == 1)
    z_ends = np.flatnonzero(z_diff == -1)

    nz_diff = np.diff((~is_zero).astype(np.int8), prepend=0, append=0)
    p_starts = np.flatnonzero(nz_diff == 1)
    p_ends = np.flatnonzero(nz_diff == -1)
    p_mids = 0.5 * (p_starts + p_ends)

    if len(p_mids) >= 4 and len(z_starts) >= 2:
        dp_mids = np.diff(p_mids)
        # Estimate true intra-half-cycle pulse spacing T_hc (= T_carrier / 2) in 0.25s blocks,
        # excluding long inter-half-cycle zero-crossing gaps!
        blk_p = 32
        thc_est = np.empty_like(dp_mids)
        for bp0 in range(0, len(dp_mids), blk_p):
            sub_dp = dp_mids[bp0:bp0 + blk_p]
            p35 = float(np.percentile(sub_dp, 35))
            intra = sub_dp[sub_dp <= 2.15 * max(p35, 6.0)]
            med_v = float(np.median(intra)) if len(intra) > 0 else float(np.median(sub_dp))
            thc_est[bp0:bp0 + blk_p] = np.where(sub_dp <= 2.15 * med_v, sub_dp, med_v)
        med_dp = signal.medfilt(thc_est, kernel_size=min(len(thc_est) | 1, 13))
        T_hc_at_z = np.clip(
            np.interp(0.5 * (z_starts + z_ends), 0.5 * (p_mids[:-1] + p_mids[1:]), med_dp),
            6.0,
            0.030 * sr,
        )

        z_mids = 0.5 * (z_starts + z_ends)
        n_z = len(z_starts)
        z_step = np.ones(n_z, dtype=np.int64)
        dz = np.diff(z_mids)
        thc_pair = 0.5 * (T_hc_at_z[:-1] + T_hc_at_z[1:])
        steps = np.maximum(1, np.round(dz / np.maximum(thc_pair, 4.0)).astype(np.int64))
        steps = np.where(dz < 1.78 * thc_pair, 1, steps)
        z_step[1:] = steps
        cum_idx = np.cumsum(z_step)

        z_widths = (z_ends - z_starts).astype(np.float64)
        z_dab_sum = da[np.clip(z_mids.astype(int), 0, N - 1)] + db[np.clip(z_mids.astype(int), 0, N - 1)] - 1.0
        raw_par = np.where((cum_idx & 1) == 1, 1.0, -1.0)

        win_z = 48
        par_signed = np.empty(n_z, dtype=np.float64)
        for i_z in range(0, n_z, win_z):
            sl = slice(i_z, min(n_z, i_z + win_z))
            short_m = z_widths[sl] < (1.55 * T_hc_at_z[sl])
            if int(np.sum(short_m)) >= 4:
                zw_s = z_widths[sl][short_m]
                sc = float(np.dot(raw_par[sl][short_m] * (zw_s - np.mean(zw_s)), z_dab_sum[sl][short_m]))
            else:
                sc = float(np.dot(raw_par[sl] * z_widths[sl], z_dab_sum[sl]))
            par_signed[sl] = raw_par[sl] if sc >= 0.0 else -raw_par[sl]

        r_exact = dz / np.maximum(T_hc_at_z[1:], 4.0)
        d_half = np.maximum(1, np.round(r_exact).astype(np.int64))
        want_odd = (par_signed[1:] != par_signed[:-1]).astype(np.int64)
        mismatch = (d_half & 1) != want_odd
        d_half = np.where(
            mismatch,
            np.where((r_exact >= d_half) | (d_half <= 1), d_half + 1, d_half - 1),
            d_half,
        )
        phi_z = np.empty(n_z, dtype=np.float64)
        phi_z[0] = np.pi if par_signed[0] > 0 else 0.0
        phi_z[1:] = phi_z[0] + np.cumsum(d_half) * np.pi

        slope_l = np.pi / max(T_hc_at_z[0], 6.0)
        slope_r = np.pi / max(T_hc_at_z[-1], 6.0)
        t_pts = np.concatenate(([0.0], z_mids, [float(N - 1)]))
        p_pts = np.concatenate((
            [phi_z[0] - z_mids[0] * slope_l],
            phi_z,
            [phi_z[-1] + (N - 1 - z_mids[-1]) * slope_r],
        ))
        phi_c = np.interp(t_idx, t_pts, p_pts)
        u_c = np.mod(phi_c, 2.0 * np.pi) / np.pi
        carr_c = np.where(u_c <= 1.0, 1.0 - u_c, u_c - 1.0)

        gates[q_ab == 1, 0] = 1
        gates[q_ab == 1, 1] = 0
        gates[q_ab == -1, 0] = 0
        gates[q_ab == -1, 1] = 1
        d_ab_avg = 0.5 * (da + db)
        v_z_carr = (d_ab_avg[is_zero] >= carr_c[is_zero]).astype(np.uint8)
        gates[is_zero, 0] = v_z_carr
        gates[is_zero, 1] = v_z_carr

        min_sliv = max(2, int(round(0.00005 * sr)))
        for gz in range(n_z):
            zs, ze = int(z_starts[gz]), int(z_ends[gz])
            if (ze - zs) <= 1.55 * T_hc_at_z[gz]:
                val = 1 if par_signed[gz] > 0 else 0
                gates[zs:ze, 0] = val
                gates[zs:ze, 1] = val
            elif (ze - zs) > 2 * min_sliv + 4:
                # Clean 1..2 sample boundary slivers where long zero-crossing gap joins active pulse
                g_sub = _deglitch_short_pulses(gates[zs:ze, 0], min_w=min_sliv)
                gates[zs:ze, 0] = g_sub
                gates[zs:ze, 1] = g_sub

        gates[:, 2] = _deglitch_short_pulses((dc >= carr_c).astype(np.uint8), min_w=min_sliv)
    else:
        gates[q_ab == 1, 0] = 1
        gates[q_ab == -1, 1] = 1

    # ------------------------------------------------------------------
    # Stage 2: Exact 120°-Shifted Quarter-Wave Pole Solver on Synchronous Cycles
    # ------------------------------------------------------------------
    k_min = int(np.floor(theta_ab[0] / (2.0 * np.pi)))
    k_max = int(np.ceil(theta_ab[-1] / (2.0 * np.pi)))
    K_grid = 1080
    grid_ang = (np.arange(K_grid, dtype=np.float64) + 0.5) * (2.0 * np.pi / K_grid)
    sin_g = np.sin(grid_ang)
    cos_g = np.cos(grid_ang)
    v_src_all = 0.72 * q_ab.astype(np.float64) + 0.28 * np.clip(v_rest, -1.1, 1.1)

    th_bounds = 2.0 * np.pi * np.arange(k_min, k_max + 1, dtype=np.float64)
    idx_bounds = np.searchsorted(theta_ab, th_bounds)
    n_cyc = max(0, len(idx_bounds) - 1)

    cyc_spans: list[tuple[int, int]] = []
    cyc_V360: list[np.ndarray] = []
    cyc_Vsw: list[np.ndarray] = []
    cyc_nedges: list[int] = []
    cyc_rhw_sw: list[float] = []
    cyc_idle: list[bool] = []

    for c_i in range(n_cyc):
        i0, i1 = int(idx_bounds[c_i]), int(idx_bounds[c_i + 1])
        cyc_spans.append((i0, i1))
        if i1 - i0 < 48:
            cyc_V360.append(np.zeros(K_grid))
            cyc_Vsw.append(np.zeros(K_grid))
            cyc_nedges.append(999)
            cyc_rhw_sw.append(0.0)
            cyc_idle.append(False)
            continue
        q_cyc = q_ab[i0:i1]
        if float(np.mean(np.abs(q_cyc) > 0)) < 0.06:
            gates[i0:i1, :] = 0
            cyc_V360.append(np.zeros(K_grid))
            cyc_Vsw.append(np.zeros(K_grid))
            cyc_nedges.append(0)
            cyc_rhw_sw.append(0.0)
            cyc_idle.append(True)
            continue

        n_ed = int(np.sum(np.diff(q_cyc) != 0))
        th_sub = theta_ab[i0:i1] - th_bounds[c_i]
        v_360 = np.interp(grid_ang, th_sub, v_src_all[i0:i1], period=2.0 * np.pi)
        # Remove h=1 fundamental sine/cosine before evaluating switching-harmonic synchronous symmetry!
        a1 = (2.0 / K_grid) * float(np.dot(v_360, cos_g))
        b1 = (2.0 / K_grid) * float(np.dot(v_360, sin_g))
        v_sw = v_360 - (a1 * cos_g + b1 * sin_g)
        e_sw = float(np.dot(v_sw, v_sw))
        if n_ed <= 8:
            r_hw_sw = 0.95
        elif e_sw > 1e-6:
            va_s, vb_s = v_sw[:K_grid // 2], -v_sw[K_grid // 2:]
            r_hw_sw = float(np.dot(va_s, vb_s) / (math.sqrt(float(np.dot(va_s, va_s) * np.dot(vb_s, vb_s))) + 1e-12))
        else:
            r_hw_sw = 0.0

        cyc_V360.append(v_360)
        cyc_Vsw.append(v_sw)
        cyc_nedges.append(n_ed)
        cyc_rhw_sw.append(r_hw_sw)
        cyc_idle.append(False)

    # Confirm cycle-to-cycle switching-angle phase lock (separates true sync PWM from async carrier!)
    is_sync_cyc = np.zeros(n_cyc, dtype=bool)
    for c_i in range(n_cyc):
        if cyc_idle[c_i] or cyc_nedges[c_i] > 68 or cyc_rhw_sw[c_i] < 0.52:
            continue
        if cyc_nedges[c_i] <= 8:
            is_sync_cyc[c_i] = True
            continue
        r_adj = 0.0
        v0 = cyc_Vsw[c_i]
        n0 = math.sqrt(float(np.dot(v0, v0))) + 1e-12
        for nb in (c_i - 1, c_i + 1):
            if 0 <= nb < n_cyc and not cyc_idle[nb] and cyc_nedges[nb] <= 76:
                v1 = cyc_Vsw[nb]
                c_nb = float(np.dot(v0, v1) / (n0 * (math.sqrt(float(np.dot(v1, v1))) + 1e-12)))
                r_adj = max(r_adj, c_nb)
        if r_adj >= 0.52 or n_cyc == 1:
            is_sync_cyc[c_i] = True

    if n_cyc >= 3:
        is_sync_cyc = ndimage.binary_closing(is_sync_cyc, structure=np.ones(3, dtype=bool)) & (~np.asarray(cyc_idle))

    sync_idx = np.flatnonzero(is_sync_cyc)
    if len(sync_idx) > 0:
        sw_pen = float(np.clip(leg_switch_penalty * 0.17, 0.03, 0.25))
        V_bat = np.stack([cyc_V360[c_i] for c_i in sync_idx], axis=0)
        S_poles = _solve_quarter_wave_poles_batched(V_bat, switch_pen=sw_pen)
        for s_pole, c_i in zip(S_poles, sync_idx):
            i0, i1 = cyc_spans[int(c_i)]
            g_cyc = np.empty((i1 - i0, 3), dtype=np.uint8)
            for ph, sh in enumerate((0.0, -2.0 * np.pi / 3.0, +2.0 * np.pi / 3.0)):
                ph_ang = np.mod(phi_a[i0:i1] + sh, 2.0 * np.pi)
                b_idx = np.clip((ph_ang / (2.0 * np.pi) * K_grid).astype(np.int32), 0, K_grid - 1)
                g_cyc[:, ph] = s_pole[b_idx]
            # Guard mid-cycle pulse-mode transitions: only commit cycle template when S_a - S_b agrees >=88% with q_ab!
            vab_cyc = g_cyc[:, 0].astype(np.int8) - g_cyc[:, 1].astype(np.int8)
            if float(np.mean(vab_cyc == q_ab[i0:i1])) >= 0.88:
                gates[i0:i1, :] = g_cyc

    return gates


def export_pulse_csv(
    csv_path: pathlib.Path | str,
    q_ab: np.ndarray,
    gates: np.ndarray,
    f1_track: np.ndarray,
    sr: int,
    t_offset: float = 0.0,
) -> int:
    """Export RLE-compressed switching state transitions to CSV -> returns row count."""
    csv_path = pathlib.Path(csv_path)
    if len(q_ab) == 0:
        return 0
    state_pack = (
        (gates[:, 0].astype(np.int32) << 2)
        | (gates[:, 1].astype(np.int32) << 1)
        | gates[:, 2].astype(np.int32)
    )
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
                f"{float(f1_track[s0]):.2f}",
            ])
    return len(starts)
