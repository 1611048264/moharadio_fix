#!/usr/bin/env python3
"""3-Phase Bridge Gate Sequence (S_a, S_b, S_c) Viterbi Reconstructor & RLE CSV Exporter."""

from __future__ import annotations

import csv
import math
import pathlib

import numpy as np


def track_instantaneous_f1(v_rest: np.ndarray, sr: int) -> np.ndarray:
    """Track smooth fundamental frequency f1(t) across full timeline via 0.4s STFT ridge."""
    total = len(v_rest)
    if total == 0:
        return np.zeros(0)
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
            y0 = math.log(X[kp - 1] + 1e-12)
            y1 = math.log(X[kp] + 1e-12)
            y2 = math.log(X[kp + 1] + 1e-12)
            denom = y0 - 2 * y1 + y2
            d = max(-0.5, min(0.5, 0.5 * (y0 - y2) / denom)) if abs(denom) > 1e-12 else 0.0
            f_est = (kp + d) * df
        else:
            f_est = 0.0
        t_pts.append(i0 + wlen * 0.5)
        f_pts.append(f_est)

    if not t_pts:
        return np.zeros(total)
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
    """Reconstruct glitch-free 3-phase upper-leg switching states (S_a, S_b, S_c) in {0, 1}^3."""
    T = len(q_ab)
    gates = np.zeros((T, 3), dtype=np.uint8)
    if T == 0:
        return gates

    f_clean = np.maximum(f1_track, 3.0)
    theta = np.cumsum(2.0 * math.pi * f_clean / sr)
    t_idx = np.arange(T, dtype=np.float64)

    idx_minus120 = np.interp(theta - 2.0 * math.pi / 3.0, theta, t_idx, left=0.0, right=float(T - 1))
    idx_plus120 = np.interp(theta + 2.0 * math.pi / 3.0, theta, t_idx, left=0.0, right=float(T - 1))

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
            near_l = theta[i0:i1] < (2.0 * math.pi / 3.0)
            if np.any(near_l):
                src_bc[near_l] = np.interp(theta[i0:i1][near_l] + 4.0 * math.pi / 3.0, theta, t_idx)
            near_r = theta[i0:i1] > (theta[-1] - 2.0 * math.pi / 3.0)
            if np.any(near_r):
                src_ca[near_r] = np.interp(theta[i0:i1][near_r] - 4.0 * math.pi / 3.0, theta, t_idx)

        v_bc_est[i0:i1] = np.interp(src_bc, t_idx, v_src)
        v_ca_est[i0:i1] = np.interp(src_ca, t_idx, v_src)

    st_bits = np.array([[(c >> 2) & 1, (c >> 1) & 1, c & 1] for c in range(8)], dtype=np.float64)
    st_vab = (st_bits[:, 0] - st_bits[:, 1]).astype(np.int8)
    st_vbc = st_bits[:, 1] - st_bits[:, 2]
    st_vca = st_bits[:, 2] - st_bits[:, 0]

    ham = np.sum(np.abs(st_bits[:, None, :] - st_bits[None, :, :]), axis=2)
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
    illegal_pen = np.array([
        np.where(st_vab == q_val, 0.0, INF) for q_val in (-1, 0, 1)
    ], dtype=np.float64)

    dp = np.zeros((B, 8), dtype=np.float64)
    ptr = np.zeros((win_len, B, 8), dtype=np.uint8)
    b_idx = np.arange(B)[:, None]
    s_idx = np.arange(8)[None, :]

    for t in range(win_len):
        qt = Q_bat[:, t] + 1
        vbct = Vbc_b[:, t:t + 1]
        vcat = Vca_b[:, t:t + 1]
        emit = 0.5 * ((vbct - st_vbc[None, :]) ** 2 + (vcat - st_vca[None, :]) ** 2) + illegal_pen[qt]
        emit[:, 7] += 1e-3
        cand = dp[:, :, None] + trans8[None, :, :] + emit[:, None, :]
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
                f"{float(f1_track[s0]):.2f}",
            ])
    return len(starts)
