#!/usr/bin/env python3
"""Recipe-Driven Synthetic VVVF PWM & Degraded EM Recording Generator (V3).

Directly loads the project's real Flash switching-angle asset `sim/configs/angle_lut.bin`
(53 CHM3..15 & SHE5..15 tables) alongside continuous/synchronous carrier recipes:
  - SPWM, 1/6..1/4 THI (minimum-WTHD optimal), SVPWM, DPWM1, Random-Frequency PWM;
  - Hitachi Fixed-Sampling-Period Random-Phase PWM (`sinc(m/2)` odd coherent V-fans at
    525/1575/2625 Hz + even broadband clouds at 1050/2100 Hz) & <4.5 Hz fixed startup;
  - Hitachi Quarter-Wave-Symmetric Center-60°-Clamped Synchronous Progression
    (`CP9 -> CP5 -> 3P -> 1P`, where all phase angles lie in (0°, 60°) and [60°, 120°]
    is 100% clamped) + ~750 Hz high-speed async soft re-excitation;
  - European & Japanese [0,+1] special-carrier CP3/CP5/CP7, Sync 21P/15P/9P, and 1P.

Synthesizes realistic non-slanted interferences so `EMRestoreNet` V3 learns to lock onto
continuous slanted spectral trajectories while ignoring:
  - Pantograph / collector-shoe broadband arcing impulse flashes (vertical curtains),
  - Stationary 50/60 Hz mains, 4QC, & multi-harmonic SIV combs (horizontal lines),
  - Decoupled low-frequency wheel/bogie mechanical rumble (4..32 Hz),
  - Heavy eddy-current metal shielding, multi-pole AC coupling, spatial phase mixing,
    traction/braking rotor back-EMF phase reversal, and colored + ambient noise.
"""

from __future__ import annotations

import math
import pathlib
import struct
from dataclasses import dataclass

import numpy as np


# ---------------------------------------------------------------------------
# 1. Exact Loader & Vectorized Evaluator for `sim/configs/angle_lut.bin`
# ---------------------------------------------------------------------------

ANGLE_LUT_MAGIC = 0x54554C41  # "ALUT"


@dataclass
class LutTableEntry:
    table_id: int
    first_code: int
    last_code: int
    angle_count: int
    polarity: int
    family: int
    angles_rad: np.ndarray  # shape: (num_rows, angle_count), values in [0, pi/2]


class ProjectAngleLutBank:
    """Bit-exact Python reader for `sim/configs/angle_lut.bin`."""

    def __init__(self, bin_path: pathlib.Path | None = None) -> None:
        if bin_path is None:
            repo_root = pathlib.Path(__file__).resolve().parents[1]
            bin_path = repo_root / "assets" / "angle_lut.bin"
        self.tables: dict[int, LutTableEntry] = {}
        self.by_pulse_num: dict[int, list[LutTableEntry]] = {}
        if bin_path.exists():
            self._load(bin_path)

    def _load(self, path: pathlib.Path) -> None:
        buf = path.read_bytes()
        if len(buf) < 36:
            return
        (magic, abi_ver, _flags, total_sz, _crc, tbl_cnt, _max_id,
         _br_cnt, _res, ent_off, _br_off, _lut_off) = struct.unpack_from("<IHHIIHHHHIII", buf, 0)
        if magic != ANGLE_LUT_MAGIC or abi_ver != 1 or total_sz > len(buf):
            return

        code_to_rad = (0.5 * math.pi) / 65535.0
        for i in range(tbl_cnt):
            off = ent_off + i * 20
            if off + 20 > len(buf):
                break
            tid, first, last, _brc, ang_cnt, pol, fam, _r, _boff, loff = struct.unpack_from(
                "<HHHHBBBBII", buf, off
            )
            if ang_cnt == 0 or last < first:
                continue
            nrows = last - first + 1
            nwords = nrows * ang_cnt
            if loff + nwords * 2 > len(buf):
                continue
            raw_u16 = np.frombuffer(buf, dtype="<u2", count=nwords, offset=loff).reshape(nrows, ang_cnt)
            ang_rad = np.minimum(raw_u16.astype(np.float64), 65535.0) * code_to_rad
            entry = LutTableEntry(
                table_id=int(tid),
                first_code=int(first),
                last_code=int(last),
                angle_count=int(ang_cnt),
                polarity=int(pol),
                family=int(fam),
                angles_rad=ang_rad,
            )
            self.tables[int(tid)] = entry
            p_num = 2 * int(ang_cnt) + 1
            self.by_pulse_num.setdefault(p_num, []).append(entry)

    def eval_3phase_gates(
        self,
        entry: LutTableEntry,
        theta_u: np.ndarray,
        m_traj: np.ndarray,
        angle_jitter_rad: float = 0.0,
    ) -> np.ndarray:
        """Vectorized firmware-exact `mt_leg_u` over time array -> (N, 3) uint8 in {0, 1}."""
        N = len(theta_u)
        m_code = np.clip(np.round(m_traj * 1000.0).astype(np.int32), entry.first_code, entry.last_code)
        row_idx = m_code - entry.first_code
        ang = entry.angles_rad[row_idx]
        if angle_jitter_rad > 0.0:
            ang = np.clip(ang + angle_jitter_rad, 0.002, 0.5 * math.pi - 0.002)
            ang = np.sort(ang, axis=1)

        p0 = 1 if entry.polarity else -1
        gates = np.zeros((N, 3), dtype=np.uint8)
        for ph, shift in enumerate((0.0, -2.0 * math.pi / 3.0, -4.0 * math.pi / 3.0)):
            t = np.mod(theta_u + shift, 2.0 * math.pi)
            hs = np.where(t < math.pi, 1, -1)
            th = np.where(t < math.pi, t, t - math.pi)
            x = np.where(th < 0.5 * math.pi, th, math.pi - th)
            active_ang = ang < (0.5 * math.pi - 1e-5)
            crossings = np.sum((x[:, None] >= ang) & active_ang, axis=1)
            sgn = p0 * hs * np.where((crossings & 1) != 0, -1, 1)
            gates[:, ph] = (sgn > 0).astype(np.uint8)
        return gates


# ---------------------------------------------------------------------------
# 2. Full Multi-Regime VVVF Recipe Trajectory & Gate Synthesizer
# ---------------------------------------------------------------------------

def _tri_wave_pm1(phase_rad: np.ndarray) -> np.ndarray:
    """Symmetric triangle carrier in [-1, +1] with peak +1 at 0, -1 at pi."""
    u = np.mod(phase_rad, 2.0 * math.pi) / math.pi
    return np.where(u <= 1.0, 1.0 - 2.0 * u, 2.0 * u - 3.0)


def _eval_cp_special_or_linear(
    theta_u: np.ndarray,
    m_traj: np.ndarray,
    pulse_num: int,
    japanese_special: bool,
) -> np.ndarray:
    """Center-60° synchronous CP3 / CP5 / CP7 (both European linear & Japanese [0,+1] carrier)."""
    N = len(theta_u)
    gates = np.zeros((N, 3), dtype=np.uint8)
    q = (pulse_num - 1) // 2
    for ph, shift in enumerate((0.0, -2.0 * math.pi / 3.0, -4.0 * math.pi / 3.0)):
        t = np.mod(theta_u + shift, 2.0 * math.pi)
        if japanese_special:
            a_amp = np.clip(m_traj * 0.92, 0.02, 1.25)
            ref = a_amp * np.sin(t)
            s3 = np.sin(3.0 * t)
            pol = np.where(s3 >= 0.0, -1.0, 1.0)
            tri01 = 0.5 * (1.0 + _tri_wave_pm1(6.0 * q * t))
            carr = pol * tri01
            gates[:, ph] = (ref >= carr).astype(np.uint8)
        else:
            hs = np.where(t < math.pi, 1, -1)
            th = np.where(t < math.pi, t, t - math.pi)
            x = np.where(th < 0.5 * math.pi, th, math.pi - th)
            notch_w = np.clip(1.08 - 0.90 * m_traj, 0.0, 0.88) * (math.pi / (6.0 * pulse_num))
            in_mid60 = x >= (math.pi / 3.0)
            g_leg = (hs > 0).astype(np.uint8)
            for k in range(q):
                center = math.pi / 3.0 + (k + 0.5) * (math.pi / 6.0) / q
                in_notch = in_mid60 & (np.abs(x - center) <= 0.5 * notch_w)
                g_leg = np.where(in_notch, 1 - g_leg, g_leg)
            gates[:, ph] = g_leg
    return gates


def _eval_hitachi_cp_qwave(
    theta_u: np.ndarray,
    m_traj: np.ndarray,
    line_pulses: int,
) -> np.ndarray:
    """Hitachi 2-Level Quarter-Wave-Symmetric Center-60°-Clamped Sync PWM (9P / 5P / 3P).

    Decoded directly from real Hitachi 2-level IGBT recordings (`03027`):
      - All phase-leg switching angles lie strictly inside (0°, 52°) subset (0°, 60°);
      - Center [60°, 120°] is 100% clamped (+1 in positive half, -1 in negative half);
      - [120°, 180°] is exact quarter-wave mirror of [0°, 60°]:
          * 9P (K=7 angles): zero-notch a1~7.3° + 3 notches at ~12.9°, 30.2°, 47.1° (17f1, 25f1 twin peaks!)
          * 5P (K=3 angles): zero-notch a1~9.2° + 1 notch at ~30.1° (13f1, 17f1 twin peaks!)
          * 3P (K=1 angle) : zero-notch a1~9.4° only (pre-1P transition!)
    """
    N = len(theta_u)
    m_norm = np.clip(m_traj / 1.273, 0.65, 0.995)  # M / M_1P

    if line_pulses == 9:
        # Scale notch widths smoothly as M/M_1P rises from 0.72 -> 0.93
        scale_w = np.clip((0.96 - m_norm) / 0.10, 0.45, 1.65)
        a1 = np.deg2rad(np.clip(7.3 * scale_w, 2.5, 10.5))
        hw = np.deg2rad(np.clip(1.15 * scale_w, 0.45, 2.4))
        c2, c3, c4 = math.radians(12.9), math.radians(30.15), math.radians(47.1)
        angs = np.stack([a1, c2 - hw, c2 + hw, c3 - hw, c3 + hw, c4 - 1.1 * hw, c4 + 1.1 * hw], axis=1)
        K = 7
    elif line_pulses == 5:
        scale_w = np.clip((0.985 - m_norm) / 0.06, 0.40, 1.60)
        a1 = np.deg2rad(np.clip(9.2 * scale_w, 3.0, 13.5))
        hw = np.deg2rad(np.clip(1.20 * scale_w, 0.45, 2.8))
        c3 = math.radians(30.1)
        angs = np.stack([a1, c3 - hw, c3 + hw], axis=1)
        K = 3
    else:  # 3P (K = 1)
        a1 = np.deg2rad(np.clip((1.0 - m_norm) * 180.0, 1.8, 15.5))
        angs = a1[:, None]
        K = 1

    s0 = -1 if (K % 2 == 1) else 1  # ensures u(90°) == +1!
    gates = np.zeros((N, 3), dtype=np.uint8)
    for ph, shift in enumerate((0.0, -2.0 * math.pi / 3.0, -4.0 * math.pi / 3.0)):
        t = np.mod(theta_u + shift, 2.0 * math.pi)
        hs = np.where(t < math.pi, 1, -1)
        th = np.where(t < math.pi, t, t - math.pi)
        x = np.where(th <= 0.5 * math.pi, th, math.pi - th)
        crossings = np.sum(x[:, None] >= angs, axis=1)
        sgn = s0 * hs * np.where((crossings & 1) != 0, -1, 1)
        gates[:, ph] = (sgn > 0).astype(np.uint8)
    return gates


def _eval_siemens_w_pulse(
    theta_u: np.ndarray,
    m_traj: np.ndarray,
    line_pulses: int,
) -> np.ndarray:
    """Siemens SIBAS32 Edge-Switching Wide-Pulse Sync PWM (W3 / W5 / W7).

    Unlike European Center-60° CP (which places notches near 90°), Siemens W3/W5/W7 places
    1, 2, or 3 narrow commutation notches strictly near the phase zero-crossing (0°..16°),
    leaving the entire wide line-voltage center [45°..135°] 100% clamped flat (+1 / -1).
    """
    N = len(theta_u)
    m_norm = np.clip(m_traj / 1.273, 0.72, 0.996)
    scale = np.clip((1.0 - m_norm) / 0.14, 0.25, 1.45)

    if line_pulses == 7:  # K = 3 angles in (0°, 18°): e.g. [4°, 9°, 14°]
        angs = np.deg2rad(np.stack([4.2 * scale, 9.0 * scale, 14.2 * scale], axis=1))
        K = 3
    elif line_pulses == 5:  # W5: K = 2? Wait: 5 line pulses/half -> 2 notches around 30° & 150°:
        # Phase leg switches at 0° PLUS K=2 angles (a1 < a2) in (0°, 14°) with u(0^+)=+1!
        # Check: u=+1 on (0, a1), -1 on (a1, a2), +1 on (a2, 180-a2) ->
        # On theta_ab in (0°, 60°), theta_a = theta_ab - 30° in (-30°, +30°):
        # u_a = +1 on (-a2, -a1), -1 on (-a1, 0), +1 on (0, a1), -1 on (a1, a2), +1 on (a2, 60°)!
        # That produces EXACTLY 2 narrow pulses before 42° + 1 wide center pulse [30°+a2 .. 150°-a2] + 2 narrow pulses after 138° = W5!!
        a1 = np.clip(5.2 * scale, 1.5, 8.5)
        a2 = np.clip(10.8 * scale, a1 + 1.8, 16.5)
        angs = np.deg2rad(np.stack([a1, a2], axis=1))
        K = 2
    else:  # W3: K = 1 angle in (0°, 14°)
        angs = np.deg2rad(np.clip(8.8 * scale, 1.8, 15.0))[:, None]
        K = 1

    s0 = -1 if (K % 2 == 1) else 1
    gates = np.zeros((N, 3), dtype=np.uint8)
    for ph, shift in enumerate((0.0, -2.0 * math.pi / 3.0, -4.0 * math.pi / 3.0)):
        t = np.mod(theta_u + shift, 2.0 * math.pi)
        hs = np.where(t < math.pi, 1, -1)
        th = np.where(t < math.pi, t, t - math.pi)
        x = np.where(th <= 0.5 * math.pi, th, math.pi - th)
        crossings = np.sum(x[:, None] >= angs, axis=1)
        sgn = s0 * hs * np.where((crossings & 1) != 0, -1, 1)
        gates[:, ph] = (sgn > 0).astype(np.uint8)
    return gates


def synthesize_recipe_segment(
    rng: np.random.Generator,
    lut_bank: ProjectAngleLutBank,
    dur_s: float = 0.80,
    sr: int = 48000,
    force_continuous_mode: bool = False,
) -> dict[str, np.ndarray | float | str]:
    """Generate one randomized multi-mode VVVF recipe segment with exact ground truth."""
    N = int(round(dur_s * sr))
    t = np.arange(N, dtype=np.float64) / sr

    if force_continuous_mode:
        scenario = "active_full"
    else:
        scenario = rng.choice(
            ["active_full", "startup_turn_on", "stop_turn_off", "coasting_reexcite", "pure_silence"],
            p=[0.64, 0.10, 0.10, 0.10, 0.06],
        )
    if scenario == "pure_silence":
        z = np.zeros(N, dtype=np.float64)
        return {
            "gates": np.zeros((N, 3), dtype=np.uint8),
            "q_ab": np.zeros(N, dtype=np.int8),
            "v_ab_aa": z,
            "v_f1_ab": z.astype(np.float32),
            "v_f1_cos": z.astype(np.float32),
            "f1_traj": z,
            "m_traj": z,
            "theta_u": z,
            "gate_en": np.zeros(N, dtype=bool),
            "regime": "silence",
        }

    band = rng.choice(
        ["ultra_low_breakaway", "very_low", "low_mid", "mid_high", "high_sync", "full_1p"],
        p=[0.14, 0.16, 0.26, 0.20, 0.16, 0.08],
    )
    if band == "ultra_low_breakaway":
        f_start = rng.uniform(0.45, 4.2)
        f_end = np.clip(f_start + rng.uniform(-1.5, 4.5) * dur_s, 0.4, 7.5)
    elif band == "very_low":
        f_start = rng.uniform(1.8, 14.0)
        f_end = np.clip(f_start + rng.uniform(-5.0, 9.0) * dur_s, 1.5, 22.0)
    elif band == "low_mid":
        f_start = rng.uniform(9.0, 48.0)
        f_end = np.clip(f_start + rng.uniform(-12.0, 12.0) * dur_s, 5.5, 56.0)
    elif band == "mid_high":
        f_start = rng.uniform(28.0, 88.0)
        f_end = np.clip(f_start + rng.uniform(-14.0, 14.0) * dur_s, 24.0, 102.0)
    elif band == "high_sync":
        f_start = rng.uniform(38.0, 138.0)
        f_end = np.clip(f_start + rng.uniform(-14.0, 14.0) * dur_s, 34.0, 150.0)
    else:
        f_start = rng.uniform(42.0, 145.0)
        f_end = np.clip(f_start + rng.uniform(-12.0, 12.0) * dur_s, 38.0, 155.0)

    f1_traj = np.linspace(f_start, f_end, N)
    theta_0 = rng.uniform(0.0, 2.0 * math.pi)
    theta_u = theta_0 + np.cumsum(2.0 * math.pi * f1_traj / sr)

    f_base = rng.uniform(38.0, 85.0)
    vf_scale = rng.uniform(0.76, 1.18)
    m_boost = rng.uniform(0.008, 0.045) if band == "ultra_low_breakaway" else rng.uniform(0.02, 0.08)
    m_traj = np.clip(m_boost + vf_scale * (f1_traj / f_base), 0.016, 1.273)
    if band == "ultra_low_breakaway" and rng.random() < 0.55:
        # Ultra-narrow breakaway / pre-excitation pulses (2%..9% duty cycle, like t=0.4s..3.5s!)
        m_traj = np.clip(rng.uniform(0.018, 0.095) * np.linspace(0.85, 1.15, N), 0.016, 0.14)
    elif rng.random() < 0.14:
        m_traj *= rng.uniform(0.55, 0.85)

    def render_single_mode(mode_kind: str, m_override: np.ndarray | None = None) -> np.ndarray:
        m_cur = m_override if m_override is not None else m_traj

        if mode_kind == "hitachi_rand_phase":
            # Hitachi Fixed-Sampling-Period Random-Phase PWM:
            # Fixed T0 = 1/fc0 (~525 Hz); below f_dither_on (~4.5 Hz) dither is OFF;
            # above f_dither_on, per-frame phase offset dt_k ~ U(-0.25*T0, +0.25*T0) -> sinc(m/2)!
            fc0 = float(rng.choice([450.0, 500.0, 525.0, 525.0, 600.0])) * rng.uniform(0.985, 1.015)
            T0 = 1.0 / fc0
            k_frame = (t / T0).astype(np.int32)
            n_frames = int(k_frame[-1]) + 2
            alpha_span = rng.uniform(0.22, 0.27)  # centered on exact 0.25 sinc(m/2) null at 2*fc0!
            dt_frames = rng.uniform(-alpha_span * T0, alpha_span * T0, size=n_frames)
            dt_s = dt_frames[k_frame]
            f_dither_on = rng.uniform(3.8, 5.2)
            dt_s = np.where(f1_traj >= f_dither_on, dt_s, 0.0)
            phi_c = rng.uniform(0.0, 2.0 * math.pi) + 2.0 * math.pi * fc0 * (t + dt_s)
            carr = _tri_wave_pm1(phi_c)

            m_lin = np.clip(m_cur, 0.03, 1.15)
            ua0 = m_lin * np.sin(theta_u)
            ub0 = m_lin * np.sin(theta_u - 2.0 * math.pi / 3.0)
            uc0 = m_lin * np.sin(theta_u - 4.0 * math.pi / 3.0)
            # Strong zero-sequence injection: 1/4 THI (k~0.22..0.26) or SVPWM!
            if rng.random() < 0.60:
                k_thi = rng.uniform(0.21, 0.26)
                v0 = k_thi * m_lin * np.sin(3.0 * theta_u)
            else:
                v0 = -0.5 * (np.maximum(np.maximum(ua0, ub0), uc0) + np.minimum(np.minimum(ua0, ub0), uc0))
            return np.stack([
                (np.clip(ua0 + v0, -1.05, 1.05) >= carr).astype(np.uint8),
                (np.clip(ub0 + v0, -1.05, 1.05) >= carr).astype(np.uint8),
                (np.clip(uc0 + v0, -1.05, 1.05) >= carr).astype(np.uint8),
            ], axis=1)

        if mode_kind == "hitachi_cp_qwave":
            p_line = int(rng.choice([9, 5, 3], p=[0.45, 0.28, 0.27]))
            return _eval_hitachi_cp_qwave(theta_u, m_cur, p_line)

        if mode_kind == "siemens_w_pulse":
            p_line = int(rng.choice([7, 5, 3], p=[0.25, 0.50, 0.25]))
            return _eval_siemens_w_pulse(theta_u, m_cur, p_line)

        if mode_kind in ("spwm", "thi", "svpwm", "dpwm1", "rand_pwm", "sync_carr", "soft_750_async", "high_freq_igbt"):
            if mode_kind == "sync_carr":
                cn = int(rng.choice([9, 15, 21]))
                phi_c = cn * theta_u + rng.choice([0.0, 0.5 * math.pi, math.pi])
            elif mode_kind == "soft_750_async":
                fc_soft = rng.uniform(680.0, 820.0)
                phi_c = rng.uniform(0, 2 * math.pi) + 2.0 * math.pi * fc_soft * t
            elif mode_kind == "high_freq_igbt":
                # Modern SiC / IGBT high-carrier startup & pre-excitation (1250 .. 3100 Hz, e.g. 2750 Hz -> 1100 Hz!)
                fc0 = rng.uniform(1250.0, 3100.0)
                fc1 = fc0 if rng.random() < 0.72 else np.clip(fc0 + rng.uniform(-600.0, 400.0), 900.0, 3200.0)
                fc_t = np.linspace(fc0, fc1, N)
                phi_c = rng.uniform(0, 2 * math.pi) + np.cumsum(2.0 * math.pi * fc_t / sr)
            elif mode_kind == "rand_pwm":
                fc0 = rng.uniform(380.0, 1450.0)
                dither_bw = rng.uniform(60.0, 240.0)
                noise_fm = np.interp(
                    np.linspace(0, 1, N),
                    np.linspace(0, 1, max(8, int(dur_s * 120))),
                    rng.uniform(-1.0, 1.0, max(8, int(dur_s * 120))),
                )
                fc_t = np.clip(fc0 + dither_bw * noise_fm, 180.0, 2200.0)
                phi_c = rng.uniform(0, 2 * math.pi) + np.cumsum(2.0 * math.pi * fc_t / sr)
            else:
                fc0 = rng.uniform(260.0, 1650.0)
                fc1 = fc0 if rng.random() < 0.75 else np.clip(fc0 + rng.uniform(-220.0, 280.0), 220.0, 1850.0)
                fc_t = np.linspace(fc0, fc1, N)
                phi_c = rng.uniform(0, 2 * math.pi) + np.cumsum(2.0 * math.pi * fc_t / sr)

            carr = _tri_wave_pm1(phi_c)
            m_lin = np.clip(m_cur, 0.03, 1.15) if mode_kind != "spwm" else np.clip(m_cur, 0.03, 1.02)
            ua0 = m_lin * np.sin(theta_u)
            ub0 = m_lin * np.sin(theta_u - 2.0 * math.pi / 3.0)
            uc0 = m_lin * np.sin(theta_u - 4.0 * math.pi / 3.0)

            if mode_kind == "spwm" or (mode_kind in ("rand_pwm", "sync_carr") and rng.random() < 0.35):
                v0 = 0.0
            elif mode_kind == "thi":
                k_thi = rng.uniform(0.15, 0.26)  # 1/6 (0.167), 1/5 (0.20), 1/4 (0.25)
                v0 = k_thi * m_lin * np.sin(3.0 * theta_u)
            elif mode_kind == "dpwm1":
                mx = np.maximum(np.maximum(ua0, ub0), uc0)
                mn = np.minimum(np.minimum(ua0, ub0), uc0)
                v0 = np.where(np.abs(mx) >= np.abs(mn), 1.0 - mx, -1.0 - mn)
            else:
                mx = np.maximum(np.maximum(ua0, ub0), uc0)
                mn = np.minimum(np.minimum(ua0, ub0), uc0)
                v0 = -0.5 * (mx + mn)

            return np.stack([
                (np.clip(ua0 + v0, -1.05, 1.05) >= carr).astype(np.uint8),
                (np.clip(ub0 + v0, -1.05, 1.05) >= carr).astype(np.uint8),
                (np.clip(uc0 + v0, -1.05, 1.05) >= carr).astype(np.uint8),
            ], axis=1)

        if mode_kind == "cp":
            p_num = int(rng.choice([3, 5, 7]))
            jp = bool(rng.random() < 0.55)
            return _eval_cp_special_or_linear(theta_u, m_cur, p_num, jp)

        if mode_kind == "lut_chm_she" and lut_bank.by_pulse_num:
            avail_p = sorted(lut_bank.by_pulse_num.keys())
            p_num = int(rng.choice(avail_p))
            entry = lut_bank.by_pulse_num[p_num][int(rng.integers(0, len(lut_bank.by_pulse_num[p_num])))]
            jit = rng.normal(0.0, 0.008) if rng.random() < 0.5 else 0.0
            return lut_bank.eval_3phase_gates(entry, theta_u, m_cur, jit)

        # 1P six-step square wave
        return np.stack([
            (np.sin(theta_u) >= 0.0).astype(np.uint8),
            (np.sin(theta_u - 2.0 * math.pi / 3.0) >= 0.0).astype(np.uint8),
            (np.sin(theta_u - 4.0 * math.pi / 3.0) >= 0.0).astype(np.uint8),
        ], axis=1)

    if band == "ultra_low_breakaway":
        pool = ["high_freq_igbt", "high_freq_igbt", "svpwm", "spwm", "dpwm1", "hitachi_rand_phase"]
    elif band in ("very_low", "low_mid"):
        pool = ["high_freq_igbt", "hitachi_rand_phase", "hitachi_rand_phase", "svpwm", "thi", "spwm", "dpwm1", "rand_pwm"]
    elif band == "mid_high":
        pool = ["hitachi_cp_qwave", "siemens_w_pulse", "hitachi_rand_phase", "svpwm", "thi", "sync_carr", "cp", "lut_chm_she"]
    elif band == "high_sync":
        pool = ["hitachi_cp_qwave", "siemens_w_pulse", "cp", "lut_chm_she", "sync_carr", "1p", "soft_750_async"]
    else:
        pool = ["1p", "1p", "siemens_w_pulse", "hitachi_cp_qwave", "cp", "lut_chm_she", "soft_750_async"]

    m1 = str(rng.choice(pool))
    gates = render_single_mode(m1)
    if (not force_continuous_mode) and rng.random() < 0.28 and len(pool) > 1:
        m2 = str(rng.choice(pool))
        if m2 != m1:
            g2 = render_single_mode(m2)
            sw_idx = int(rng.integers(N // 4, 3 * N // 4))
            gates[sw_idx:] = g2[sw_idx:]
            m1 = f"{m1}->{m2}"

    gate_en = np.ones(N, dtype=bool)
    if scenario == "startup_turn_on":
        i_on = int(rng.integers(N // 6, N // 2))
        gate_en[:i_on] = False
    elif scenario == "stop_turn_off":
        i_off = int(rng.integers(N // 2, 5 * N // 6))
        gate_en[i_off:] = False
    elif scenario == "coasting_reexcite":
        i_a = int(rng.integers(N // 6, 2 * N // 5))
        i_b = int(rng.integers(3 * N // 5, 4 * N // 5))
        gate_en[i_a:i_b] = False
        # 50% of high-speed re-excitations use Hitachi-style 750Hz soft-flux ramp -> 3P/1P!
        if np.mean(f1_traj) > 36.0 and rng.random() < 0.50:
            m_ramp = np.copy(m_traj)
            ramp_len = N - i_b
            m_ramp[i_b:] = np.linspace(0.28, float(m_traj[-1]), ramp_len)
            g_re = render_single_mode("soft_750_async", m_override=m_ramp)
            gates[i_b:] = g_re[i_b:]
            m1 = f"{m1}->coast->soft750"

    gates[~gate_en] = 0
    q_ab = gates[:, 0].astype(np.int8) - gates[:, 1].astype(np.int8)

    freqs = np.fft.rfftfreq(N, 1.0 / sr)
    lp_aa = np.exp(-0.5 * (freqs / min(15500.0, 0.44 * sr)) ** 4)
    v_ab_aa = np.fft.irfft(np.fft.rfft(q_ab.astype(np.float64)) * lp_aa, n=N)
    v_ab_aa[~gate_en] = 0.0

    return {
        "gates": gates,
        "q_ab": q_ab,
        "v_ab_aa": v_ab_aa,
        "v_f1_ab": (np.sin(theta_u + math.pi / 6.0) * gate_en.astype(np.float64)).astype(np.float32),
        "v_f1_cos": (np.cos(theta_u + math.pi / 6.0) * gate_en.astype(np.float64)).astype(np.float32),
        "f1_traj": f1_traj * gate_en.astype(np.float64),
        "m_traj": m_traj * gate_en.astype(np.float64),
        "theta_u": theta_u,
        "gate_en": gate_en,
        "regime": m1,
    }


def inject_episodic_burst_corruption(
    rng: np.random.Generator,
    y_rec: np.ndarray,
    act_mask: np.ndarray,
    sr: int = 48000,
    n_spans: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Inject 1-2 severe episodic burst corruptions / signal dropouts inside an active run.

    Leaves clean before/after margins (>=15% on both ends) so the model can predict the
    hidden middle waveform from the continuous flanking spectral slanted lines.
    """
    N = len(y_rec)
    y_out = y_rec.astype(np.float64, copy=True)
    mask = np.zeros(N, dtype=np.float32)
    if N < int(0.32 * sr) or int(np.sum(act_mask)) < int(0.65 * N):
        return y_rec.astype(np.float32), mask

    sig_rms = float(np.sqrt(np.mean(y_out[act_mask] ** 2))) + 1e-6
    guard = int(round(0.16 * N))
    if N - 2 * guard < int(0.06 * sr):
        return y_rec.astype(np.float32), mask

    k_spans = int(rng.choice([1, 1, 2])) if n_spans is None else n_spans
    freqs_all = np.fft.rfftfreq(N, 1.0 / sr)

    for _ in range(k_spans):
        dur_span = rng.uniform(0.018, min(0.175, 0.34 * N / sr))
        L_sp = max(int(round(0.015 * sr)), int(round(dur_span * sr)))
        if L_sp >= N - 2 * guard - 8:
            continue
        i0 = int(rng.integers(guard, N - guard - L_sp))
        i1 = i0 + L_sp
        if np.mean(act_mask[max(0, i0 - int(0.05 * sr)):min(N, i1 + int(0.05 * sr))]) < 0.85:
            continue

        fade = min(L_sp // 4, max(12, int(round(0.003 * sr))))
        env = np.ones(L_sp, dtype=np.float64)
        if fade >= 4:
            tp = 0.5 * (1.0 - np.cos(np.pi * np.arange(fade, dtype=np.float64) / fade))
            env[:fade] = tp
            env[-fade:] = tp[::-1]

        kind = str(rng.choice(["broadband_bang", "arc_roar", "signal_dropout", "tonal_pa_burst"]))
        if kind == "broadband_bang":
            # Wheel-rail joint bang / cough / door slam (-11 dB .. +1 dB local SIR)
            raw_n = rng.standard_normal(N)
            f_lo = rng.uniform(75.0, 420.0)
            f_hi = rng.uniform(1600.0, 5800.0)
            bp = ((freqs_all / np.sqrt(freqs_all ** 2 + f_lo ** 2)) ** 2) * np.exp(-0.5 * (freqs_all / f_hi) ** 4)
            burst = np.fft.irfft(np.fft.rfft(raw_n) * bp, n=N)[i0:i1]
            burst /= (float(np.sqrt(np.mean(burst ** 2))) + 1e-9)
            sir_db = rng.uniform(-11.0, 1.5)
            amp = sig_rms * (10.0 ** (-sir_db / 20.0))
            # Add asymmetric impact decay envelope
            t_u = np.linspace(0.0, 1.0, L_sp)
            imp_shape = (0.35 + 0.65 * np.exp(-2.2 * t_u))
            y_out[i0:i1] = (1.0 - 0.35 * env) * y_out[i0:i1] + env * imp_shape * amp * burst

        elif kind == "arc_roar":
            # Sustained multi-ms pantograph / collector-shoe arc crackle roar
            imp_train = rng.standard_normal(L_sp) * (rng.random(L_sp) < rng.uniform(0.12, 0.38)).astype(np.float64)
            nfft_s = 1 << int(np.ceil(np.log2(max(64, L_sp))))
            f_s = np.fft.rfftfreq(nfft_s, 1.0 / sr)
            f_r1 = rng.uniform(600.0, 3600.0)
            H_arc = 1.0 / (1.0 + 1j * 3.5 * (np.maximum(f_s, 1.0) / f_r1 - f_r1 / np.maximum(f_s, 1.0)))
            H_arc[0] = 0.0
            roar = np.fft.irfft(np.fft.rfft(imp_train, n=nfft_s) * H_arc, n=nfft_s)[:L_sp]
            roar /= (float(np.sqrt(np.mean(roar ** 2))) + 1e-9)
            amp = sig_rms * rng.uniform(1.6, 4.2)
            y_out[i0:i1] += env * amp * roar

        elif kind == "signal_dropout":
            # Temporary pickup occlusion / shielding shadow / AGC ducking (88%..99.5% signal loss)
            rem_gain = rng.uniform(0.005, 0.12)
            hiss = rng.standard_normal(L_sp) * sig_rms * rng.uniform(0.03, 0.12)
            y_out[i0:i1] = ((1.0 - env) + env * rem_gain) * y_out[i0:i1] + env * hiss

        else:
            # Non-harmonic PA chime / horn / cabin voice formant chord
            t_sp = np.arange(L_sp, dtype=np.float64) / sr
            chord = np.zeros(L_sp, dtype=np.float64)
            f0_pa = rng.uniform(240.0, 920.0)
            vib = 1.0 + 0.025 * np.sin(2.0 * math.pi * rng.uniform(4.0, 9.0) * t_sp)
            for mult, wt in ((1.0, 1.0), (1.498, 0.75), (2.03, 0.55), (3.12, 0.35)):
                if f0_pa * mult < 0.44 * sr:
                    ph = 2.0 * math.pi * np.cumsum(f0_pa * mult * vib) / sr + rng.uniform(0, 6.28)
                    chord += wt * np.sin(ph)
            chord /= (float(np.sqrt(np.mean(chord ** 2))) + 1e-9)
            amp = sig_rms * rng.uniform(1.4, 3.4)
            y_out[i0:i1] = (1.0 - 0.30 * env) * y_out[i0:i1] + env * amp * chord

        mask[i0:i1] = np.maximum(mask[i0:i1], env.astype(np.float32))

    return y_out.astype(np.float32), mask


# ---------------------------------------------------------------------------
# 3. Physical Recorder & Harsh Non-Slanted Noise / Channel Degradation Simulator
# ---------------------------------------------------------------------------

def degrade_em_recording(
    rng: np.random.Generator,
    clean: dict[str, np.ndarray | float | str],
    sr: int = 48000,
    severity: str = "mixed",
    real_noise_bank: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    """Pass clean 3-phase gates through realistic motor + shielding + non-slanted interference channel."""
    gates: np.ndarray = clean["gates"]      # type: ignore[assignment]
    theta_u: np.ndarray = clean["theta_u"]  # type: ignore[assignment]
    m_traj: np.ndarray = clean["m_traj"]    # type: ignore[assignment]
    N = len(gates)
    freqs = np.fft.rfftfreq(N, 1.0 / sr)
    f_safe = np.maximum(freqs, 0.5)

    v_ab = gates[:, 0].astype(np.float64) - gates[:, 1].astype(np.float64)
    v_bc = gates[:, 1].astype(np.float64) - gates[:, 2].astype(np.float64)
    v_ca = gates[:, 2].astype(np.float64) - gates[:, 0].astype(np.float64)

    if severity == "extreme":
        d_psi_deg = rng.uniform(-22.0, 22.0)
        f_skin = rng.uniform(260.0, 950.0)
        f_lp = rng.uniform(1100.0, 3200.0)
        snr_db = rng.uniform(-1.0, 11.0)
        n_res = int(rng.integers(2, 6))
    elif severity == "mild":
        d_psi_deg = rng.uniform(-6.0, 6.0)
        f_skin = rng.uniform(2200.0, 9500.0)
        f_lp = rng.uniform(4500.0, 14500.0)
        snr_db = rng.uniform(16.0, 30.0)
        n_res = int(rng.integers(0, 3))
    else:
        u_sev = rng.random()
        if u_sev < 0.22:
            return degrade_em_recording(rng, clean, sr, "mild", real_noise_bank)
        if u_sev < 0.62:
            d_psi_deg = rng.uniform(-16.0, 16.0)
            f_skin = rng.uniform(750.0, 3400.0)
            f_lp = rng.uniform(2200.0, 8000.0)
            snr_db = rng.uniform(8.0, 20.0)
            n_res = int(rng.integers(1, 4))
        else:
            return degrade_em_recording(rng, clean, sr, "extreme", real_noise_bank)

    # 1. Spatial 3-phase pickup angle projection
    d_psi = math.radians(d_psi_deg)
    v_spatial = math.cos(d_psi) * v_ab + (math.sin(d_psi) / math.sqrt(3.0)) * (v_bc - v_ca)

    # 2. Motor dynamic rotor back-EMF subtraction (traction & regenerative braking phase flip)
    if np.any(m_traj > 0):
        emf_ratio = rng.uniform(0.0, 0.85)
        phi_emf = math.radians(rng.uniform(-78.0, 78.0))
        e_bemf = emf_ratio * np.minimum(m_traj, 1.12) * np.sin(theta_u + math.pi / 6.0 + phi_emf)
        v_motor = v_spatial - e_bemf
    else:
        v_motor = v_spatial

    # 3. Cascaded AC-coupling high-pass (includes ~367..520 Hz fast RC poles!) + eddy-current shielding
    f_hp1 = rng.uniform(30.0, 520.0)
    f_hp2 = rng.uniform(8.0, 65.0)
    H_ac = (1j * f_safe / (f_hp1 + 1j * f_safe)) * (1j * f_safe / (f_hp2 + 1j * f_safe))
    if rng.random() < 0.25:
        f_hp3 = rng.uniform(80.0, 180.0)
        H_ac = H_ac * (1j * f_safe / (f_hp3 + 1j * f_safe))

    gamma_sh = np.sqrt(f_safe / f_skin)
    H_sh = np.exp(-gamma_sh * (1.0 + 1j)) / (1.0 + 1j * (f_safe / f_lp))
    H_res_all = np.ones_like(H_sh)
    for _ in range(n_res):
        f_r = rng.uniform(280.0, 5200.0)
        q_r = rng.uniform(3.0, 14.0)
        g_db = rng.uniform(-8.0, 11.0)
        g_lin = (10.0 ** (g_db / 20.0)) - 1.0
        H_res_all = H_res_all * (1.0 + g_lin / (1.0 + 1j * q_r * (f_safe / f_r - f_r / f_safe)))

    H_hf = H_sh * H_res_all
    H_hf[0] = 0.0
    h_imp = np.fft.irfft(H_hf, n=N)
    k_peak = int(np.argmax(h_imp[:min(96, N // 4)]))
    phase_align = np.exp(1j * 2.0 * np.pi * freqs * (k_peak / sr))

    H_tot = H_ac * H_hf * phase_align
    H_tot[0] = 0.0
    mid_bins = (freqs >= 350.0) & (freqs <= 1600.0)
    H_tot /= (float(np.sqrt(np.mean(np.abs(H_tot[mid_bins]) ** 2))) + 1e-8)

    y_filt = np.fft.irfft(np.fft.rfft(v_motor) * H_tot, n=N)

    # 4. Non-slanted interferences that must be IGNORED by the model:
    act_mask = m_traj > 0
    sig_ref_rms = (
        max(float(np.sqrt(np.mean(y_filt[act_mask] ** 2))), 0.08)
        if np.any(act_mask)
        else 0.22
    )

    # (a) Colored + real ambient station-stop noise
    Fn = np.fft.rfft(rng.standard_normal(N))
    pink_tilt = 1.0 / np.sqrt(np.maximum(freqs, 15.0) / 300.0)
    pink_tilt[freqs < 8.0] *= 0.2
    noise_col = np.fft.irfft(Fn * (0.65 * pink_tilt + 0.35), n=N)
    noise_col /= (float(np.sqrt(np.mean(noise_col ** 2))) + 1e-9)

    if real_noise_bank is not None and len(real_noise_bank) > N + 16 and rng.random() < 0.50:
        i_rn = int(rng.integers(0, len(real_noise_bank) - N))
        rn_seg = real_noise_bank[i_rn:i_rn + N].astype(np.float64)
        if rng.random() < 0.5:
            rn_seg = rn_seg[::-1].copy()
        rn_seg /= (float(np.sqrt(np.mean(rn_seg ** 2))) + 1e-9)
        mix_w = rng.uniform(0.35, 0.80)
        noise_col = mix_w * rn_seg + math.sqrt(max(0.0, 1.0 - mix_w ** 2)) * noise_col
        noise_col /= (float(np.sqrt(np.mean(noise_col ** 2))) + 1e-9)

    y_noisy = y_filt + sig_ref_rms * (10.0 ** (-snr_db / 20.0)) * noise_col
    t_arr = np.arange(N, dtype=np.float64) / sr

    # (b) Stationary horizontal tonal comb: 50/60 Hz mains + multi-harmonic SIV (300, 600, ..., 3300 Hz!)
    if rng.random() < 0.60:
        f_mains = float(rng.choice([50.0, 60.0])) * rng.uniform(0.996, 1.004)
        hum_a = sig_ref_rms * rng.uniform(0.02, 0.16)
        for hm in (1, 3, 5, 6, 12, 18, 30):
            if hm * f_mains < 0.45 * sr:
                y_noisy += (hum_a / math.sqrt(hm)) * np.sin(2.0 * math.pi * hm * f_mains * t_arr + rng.uniform(0, 6.28))
    if rng.random() < 0.50:
        f_siv = rng.uniform(1450.0, 5800.0)
        siv_a = sig_ref_rms * rng.uniform(0.02, 0.14)
        for df_siv, w_s in ((0.0, 1.0), (-150.0, 0.55), (+150.0, 0.55)):
            y_noisy += (siv_a * w_s) * np.sin(2.0 * math.pi * (f_siv + df_siv) * t_arr + rng.uniform(0, 6.28))

    # (c) Decoupled low-frequency mechanical wheel/bogie rumble (4..29 Hz, like Hitachi 03027's 23.7 Hz!)
    if rng.random() < 0.48:
        for _ in range(int(rng.integers(1, 3))):
            f_mech = rng.uniform(4.2, 28.5)
            mech_a = sig_ref_rms * rng.uniform(0.08, 0.42)
            ph_m = rng.uniform(0, 6.28) + 0.25 * np.sin(2.0 * math.pi * rng.uniform(0.8, 2.5) * t_arr)
            y_noisy += mech_a * np.sin(2.0 * math.pi * f_mech * t_arr + ph_m)

    # (d) Pantograph / third-rail collector-shoe arcing impulse pops (vertical broadband curtains!)
    if np.any(act_mask) and rng.random() < 0.35:
        n_pops = int(rng.integers(2, 16))
        for _ in range(n_pops):
            p_idx = int(rng.integers(8, N - 24))
            if not act_mask[p_idx]:
                continue
            amp_pop = sig_ref_rms * rng.uniform(1.8, 5.5) * float(rng.choice([-1.0, 1.0]))
            tau_pop = rng.uniform(1.5, 5.5)
            k_ar = np.arange(16, dtype=np.float64)
            burst = amp_pop * np.exp(-k_ar / tau_pop) * np.cos(rng.uniform(0.7, 2.1) * k_ar)
            e_end = min(N, p_idx + len(burst))
            y_noisy[p_idx:e_end] += burst[:e_end - p_idx]

    # 5. Recorder gain, optional soft preamp saturation, & codec bandlimit (including very low -45 dBFS recordings!)
    p985 = float(np.percentile(np.abs(y_noisy), 98.5)) + 1e-6
    if rng.random() < 0.20:
        gain_global = rng.uniform(0.004, 0.05) / p985  # Low-level raw EM pickup like 03027 (-48 dBFS)!
    else:
        gain_global = rng.uniform(0.12, 0.85) / p985
    y_rec = y_noisy * gain_global

    if rng.random() < 0.28:
        drive = rng.uniform(1.1, 1.9)
        y_rec = np.tanh(y_rec * drive) / math.tanh(drive)
    if rng.random() < 0.32:
        f_codec = rng.uniform(3600.0, 11500.0)
        lp_c = np.exp(-0.5 * (freqs / f_codec) ** 6)
        y_rec = np.fft.irfft(np.fft.rfft(y_rec) * lp_c, n=N)

    ref_scale = (
        float(np.percentile(np.abs(y_rec), 98.5))
        if np.any(act_mask)
        else float(np.max(np.abs(y_rec)) * 4.0 + 1e-3)
    )
    return y_rec.astype(np.float32), max(ref_scale, 1e-5)
