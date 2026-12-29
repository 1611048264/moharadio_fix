#!/usr/bin/env python3
"""Async WebUI Backend for MohaRadio Fix (Local Desktop & Remote NVIDIA GPU Server)."""

from __future__ import annotations

import argparse
import importlib
import json
import os
import pathlib
import re
import threading
import time
import uuid
import wave
import webbrowser

import numpy as np
import torch
from aiohttp import web

import moharadio
import moharadio.gate_reconstruct
import moharadio.infer
import moharadio.model
import moharadio.spectral_denoise
from moharadio.audio_io import REPO_ROOT
from moharadio.device_utils import get_hardware_info
from moharadio.train import run_training

WEBUI_DIR = pathlib.Path(__file__).resolve().parent
STATIC_DIR = WEBUI_DIR / "static"
OUTPUTS_DIR = REPO_ROOT / "outputs"
UPLOADS_DIR = REPO_ROOT / ".cache" / "uploads"
CKPT_DIR = REPO_ROOT / "checkpoints"

_LAST_PKG_MTIME = 0.0
_RELOAD_LOCK = threading.Lock()


def _get_live_moharadio_version() -> str:
    """Auto-reload moharadio algorithms whenever `git pull` updates .py files on disk."""
    global _LAST_PKG_MTIME
    pkg_dir = REPO_ROOT / "moharadio"
    cur_mtime = max((p.stat().st_mtime for p in pkg_dir.glob("*.py")), default=0.0)
    with _RELOAD_LOCK:
        if _LAST_PKG_MTIME == 0.0:
            _LAST_PKG_MTIME = cur_mtime
        elif cur_mtime > _LAST_PKG_MTIME:
            for mod in (
                moharadio.spectral_denoise,
                moharadio.gate_reconstruct,
                moharadio.model,
                moharadio.infer,
                moharadio,
            ):
                importlib.reload(mod)
            _LAST_PKG_MTIME = cur_mtime
    return moharadio.__version__


def _safe_name(s: str) -> str:
    cleaned = re.sub(r"[^\w\-. \u4e00-\u9fff]+", "_", s).strip(" ._")
    return cleaned or "audio"


def _read_wav_window_fast(
    wav_path: pathlib.Path,
    t0: float,
    t1: float,
    max_pts: int = 2400,
) -> dict | None:
    """Fast O(window) byte-offset WAV slice reader with min/max envelope decimation."""
    if not wav_path.exists():
        return None
    with wave.open(str(wav_path), "rb") as wf:
        nch = wf.getnchannels()
        sw = wf.getsampwidth()
        sr = wf.getframerate()
        nframes = wf.getnframes()
        dur = nframes / max(sr, 1)

        t0_c = max(0.0, min(dur, t0))
        t1_c = max(t0_c + 1e-4, min(dur, t1 if t1 > t0_c else dur))
        i0 = max(0, min(nframes - 1, int(t0_c * sr)))
        i1 = max(i0 + 1, min(nframes, int(np.ceil(t1_c * sr))))
        count = i1 - i0

        # If window is huge (> 1.5M frames), stride-read chunks so memory stays tiny
        if count <= 1_600_000 and sw == 2:
            wf.setpos(i0)
            raw = wf.readframes(count)
            arr = np.frombuffer(raw, dtype="<i2").reshape(-1, nch).astype(np.float32) / 30000.0
        else:
            # Coarse seek sampling across very long recordings
            n_buckets = min(max_pts, count)
            step = max(1, count // n_buckets)
            sampled = np.zeros((n_buckets, nch), dtype=np.float32)
            chunk_f = min(2048, step)
            for b in range(n_buckets):
                pos = min(nframes - 1, i0 + b * step)
                wf.setpos(pos)
                rb = wf.readframes(min(chunk_f, nframes - pos))
                if sw == 2 and len(rb) >= 2 * nch:
                    sub = np.frombuffer(rb, dtype="<i2").reshape(-1, nch).astype(np.float32) / 30000.0
                    # Pick extreme excursion sample per channel to preserve narrow pulses
                    idx_ext = np.argmax(np.abs(sub), axis=0)
                    for c in range(nch):
                        sampled[b, c] = sub[idx_ext[c], c]
            t_axis = np.linspace(i0 / sr, i1 / sr, n_buckets, endpoint=False).tolist()
            return {
                "sr": sr,
                "duration": round(dur, 4),
                "t": t_axis,
                "channels": [sampled[:, c].round(4).tolist() for c in range(nch)],
            }

        if len(arr) <= max_pts:
            t_axis = ((i0 + np.arange(len(arr))) / sr).tolist()
            return {
                "sr": sr,
                "duration": round(dur, 4),
                "t": t_axis,
                "channels": [arr[:, c].round(4).tolist() for c in range(nch)],
            }

        # Min-max interleaved envelope (2 points per bucket) so 60us pulses NEVER disappear at wide zoom!
        n_b = max(64, max_pts // 2)
        trim = (len(arr) // n_b) * n_b
        reshaped = arr[:trim].reshape(n_b, -1, nch)
        vmin = np.min(reshaped, axis=1)
        vmax = np.max(reshaped, axis=1)
        argmin = np.argmin(reshaped, axis=1)
        argmax = np.argmax(reshaped, axis=1)

        out_ch = []
        for c in range(nch):
            first = np.where(argmin[:, c] <= argmax[:, c], vmin[:, c], vmax[:, c])
            second = np.where(argmin[:, c] <= argmax[:, c], vmax[:, c], vmin[:, c])
            inter = np.empty(n_b * 2, dtype=np.float32)
            inter[0::2] = first
            inter[1::2] = second
            out_ch.append(inter.round(4).tolist())

        t_axis = np.linspace(i0 / sr, (i0 + trim) / sr, n_b * 2, endpoint=False).tolist()
        return {
            "sr": sr,
            "duration": round(dur, 4),
            "t": t_axis,
            "channels": out_ch,
        }


class AppState:
    def __init__(self) -> None:
        self.restore_jobs: dict[str, dict] = {}
        self.train_lock = threading.Lock()
        self.train_state: dict = {
            "running": False,
            "step": 0,
            "total_steps": 0,
            "elapsed_s": 0.0,
            "device": "auto",
            "message": "Idle",
            "history": [],
            "result": None,
            "error": None,
        }
        self.train_stop_ev: threading.Event | None = None


STATE = AppState()


def list_checkpoints() -> list[dict]:
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    items = []
    for p in sorted(CKPT_DIR.glob("*.pt")):
        meta: dict = {"name": p.name, "size_mb": round(p.stat().st_size / (1024 * 1024), 2)}
        try:
            ck = torch.load(str(p), map_location="cpu", weights_only=False)
            meta.update({
                "version": ck.get("version", 2),
                "step": ck.get("step", 0),
                "base_ch": ck.get("base_ch", 28),
                "n_params": ck.get("n_params", 0),
                "val_metrics": ck.get("val_metrics", {}),
            })
        except Exception:
            pass
        items.append(meta)
    return items


def list_sessions() -> list[dict]:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    sessions = []
    for d in sorted(OUTPUTS_DIR.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
        if not d.is_dir():
            continue
        for rep_f in sorted(d.glob("*_report.json"), key=lambda p: p.stat().st_mtime, reverse=True):
            pref = rep_f.name[:-len("_report.json")]
            try:
                rep = json.loads(rep_f.read_text(encoding="utf-8"))
            except Exception:
                rep = {}
            ana_f = d / f"{pref}_analog_line.wav"
            dig_f = d / f"{pref}_digital_line.wav"
            cmp_f = d / f"{pref}_line_restored.wav"
            raw_f = d / f"{pref}_raw_input.wav"
            gat_f = d / f"{pref}_3phase_gates.wav"
            png_f = d / f"{pref}_diagnostic.png"
            csv_f = d / f"{pref}_switching_edges.csv"
            if not (ana_f.exists() and dig_f.exists()):
                continue
            sid = f"{d.name}__{pref}"
            sessions.append({
                "session_id": sid,
                "folder": d.name,
                "prefix": pref,
                "mtime": round(rep_f.stat().st_mtime, 1),
                "duration_s": rep.get("duration_s", 0),
                "sample_rate_hz": rep.get("sample_rate_hz", 48000),
                "active_plateau_rmse": rep.get("active_plateau_rmse", None),
                "switching_events": rep.get("switching_events", 0),
                "declicked_arcing_pct": rep.get("declicked_arcing_pct", 0.0),
                "stationary_comb_removed_pct": rep.get("stationary_comb_removed_pct", 0.0),
                "mechanical_rumble_removed_pct": rep.get("mechanical_rumble_removed_pct", 0.0),
                "spatial_demix_psi_deg": rep.get("spatial_demix_psi_deg", 0.0),
                "slanted_ridge_wiener_gain_db": rep.get("slanted_ridge_wiener_gain_db", 0.0),
                "inpainted_burst_pct": rep.get("inpainted_burst_pct", 0.0),
                "inpainted_spans": rep.get("inpainted_spans", []),
                "device_used": rep.get("device_used", "cpu"),
                "files": {
                    "raw_wav": raw_f.name if raw_f.exists() else None,
                    "analog_wav": ana_f.name,
                    "digital_wav": dig_f.name,
                    "stereo_wav": cmp_f.name if cmp_f.exists() else None,
                    "gates_wav": gat_f.name if gat_f.exists() else None,
                    "diagnostic_png": png_f.name if png_f.exists() else None,
                    "edges_csv": csv_f.name if csv_f.exists() else None,
                    "report_json": rep_f.name,
                },
            })
    return sessions


def _resolve_session(session_id: str) -> tuple[pathlib.Path, str] | None:
    if "__" not in session_id:
        return None
    folder, pref = session_id.split("__", 1)
    if ".." in folder or "/" in folder or "\\" in folder or ".." in pref:
        return None
    d = (OUTPUTS_DIR / folder).resolve()
    if not str(d).startswith(str(OUTPUTS_DIR.resolve())) or not d.is_dir():
        return None
    return d, pref


async def handle_index(_req: web.Request) -> web.StreamResponse:
    return web.FileResponse(STATIC_DIR / "index.html")


async def handle_system(_req: web.Request) -> web.Response:
    ver = _get_live_moharadio_version()
    return web.json_response({
        "version": ver,
        "hardware": get_hardware_info(),
        "checkpoints": list_checkpoints(),
        "sessions": list_sessions(),
    })


async def handle_restore(req: web.Request) -> web.Response:
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    reader = await req.multipart()

    upload_path: pathlib.Path | None = None
    orig_filename = "audio.wav"
    params: dict[str, str] = {}

    while True:
        part = await reader.next()
        if part is None:
            break
        if part.name == "file" and part.filename:
            orig_filename = _safe_name(part.filename)
            upload_path = UPLOADS_DIR / f"{int(time.time())}_{orig_filename}"
            with upload_path.open("wb") as fp:
                while True:
                    chunk = await part.read_chunk(65536)
                    if not chunk:
                        break
                    fp.write(chunk)
        elif part.name:
            val = (await part.text()).strip()
            params[part.name] = val

    if upload_path is None or not upload_path.exists():
        srv_path = params.get("server_path", "").strip()
        if srv_path and pathlib.Path(srv_path).is_file():
            upload_path = pathlib.Path(srv_path).resolve()
            orig_filename = _safe_name(upload_path.name)
        else:
            return web.json_response({"error": "No audio file uploaded or valid server_path provided."}, status=400)

    stem = pathlib.Path(orig_filename).stem
    pref = _safe_name(params.get("prefix", "") or stem)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    folder_name = f"job_{stamp}_{pref}"
    out_dir = OUTPUTS_DIR / folder_name
    ckpt_name = params.get("ckpt", "em_restore_net.pt")
    ckpt_path = CKPT_DIR / _safe_name(ckpt_name)
    if not ckpt_path.exists():
        ckpt_path = CKPT_DIR / "em_restore_net.pt"

    device = params.get("device", "auto") or "auto"
    polarity = -1 if params.get("polarity") == "-1" else 1
    sw_pen = float(params.get("switch_penalty", "0.42") or 0.42)
    t_start = float(params.get("t_start", "0") or 0.0)
    t_end_str = params.get("t_end", "").strip()
    t_end = float(t_end_str) if t_end_str else None
    pre_dn = params.get("pre_denoise", "true").lower() != "false"
    comb_n = params.get("comb_notch", "true").lower() != "false"
    inp_b = params.get("inpaint_bursts", "true").lower() != "false"

    job_id = uuid.uuid4().hex[:12]
    STATE.restore_jobs[job_id] = {
        "job_id": job_id,
        "status": "queued",
        "progress": 0.02,
        "message": "Queued...",
        "session_id": f"{folder_name}__{pref}",
        "report": None,
        "error": None,
    }

    def _worker() -> None:
        def _cb(st: str, pct: float, msg: str) -> None:
            STATE.restore_jobs[job_id].update({
                "status": st,
                "progress": round(float(pct), 3),
                "message": msg,
            })

        try:
            ver = _get_live_moharadio_version()
            rep = moharadio.infer.restore_file(
                input_path=upload_path,
                out_dir=out_dir,
                prefix=pref,
                ckpt_path=ckpt_path,
                device=device,
                polarity=polarity,
                switch_penalty=sw_pen,
                t_start=t_start,
                t_end=t_end,
                pre_denoise=pre_dn,
                comb_notch=comb_n,
                inpaint_bursts=inp_b,
                status_cb=_cb,
            )
            STATE.restore_jobs[job_id].update({
                "status": "done",
                "progress": 1.0,
                "message": f"[V{ver}] Done in {rep['elapsed_s']}s ({rep['realtime_speedup']}x real-time on {rep['device_used']})",
                "report": rep,
            })
        except Exception as exc:
            STATE.restore_jobs[job_id].update({
                "status": "error",
                "error": str(exc),
                "message": f"Error: {exc}",
            })

    threading.Thread(target=_worker, daemon=True).start()
    return web.json_response({"job_id": job_id, "session_id": f"{folder_name}__{pref}"})


async def handle_restore_status(req: web.Request) -> web.Response:
    jid = req.match_info["job_id"]
    job = STATE.restore_jobs.get(jid)
    if not job:
        return web.json_response({"error": "Unknown job_id"}, status=404)
    return web.json_response(job)


async def handle_session_waveform(req: web.Request) -> web.Response:
    sid = req.match_info["session_id"]
    resolved = _resolve_session(sid)
    if not resolved:
        return web.json_response({"error": "Invalid session_id"}, status=404)
    d, pref = resolved

    t0 = float(req.query.get("t0", "0") or 0.0)
    t1 = float(req.query.get("t1", "0") or 0.0)
    max_pts = min(6000, max(200, int(req.query.get("max_pts", "2200") or 2200)))

    cmp_w = _read_wav_window_fast(d / f"{pref}_line_restored.wav", t0, t1, max_pts)
    if cmp_w is None:
        ana_w = _read_wav_window_fast(d / f"{pref}_analog_line.wav", t0, t1, max_pts)
        dig_w = _read_wav_window_fast(d / f"{pref}_digital_line.wav", t0, t1, max_pts)
        if ana_w is None or dig_w is None:
            return web.json_response({"error": "Session WAV files missing"}, status=404)
        base_t = ana_w["t"]
        sr = ana_w["sr"]
        dur = ana_w["duration"]
        ch_ana = [round(v / 0.72, 4) for v in ana_w["channels"][0]]
        ch_dig = [round(v / 0.72, 2) for v in dig_w["channels"][0]]
    else:
        base_t = cmp_w["t"]
        sr = cmp_w["sr"]
        dur = cmp_w["duration"]
        ch_ana = [round(v / 0.72, 4) for v in cmp_w["channels"][0]]
        ch_dig = [round(v / 0.72, 2) for v in cmp_w["channels"][1]]

    raw_w = _read_wav_window_fast(d / f"{pref}_raw_input.wav", t0, t1, max_pts)
    ch_raw = raw_w["channels"][0] if (raw_w and len(raw_w["t"]) == len(base_t)) else None

    gat_w = _read_wav_window_fast(d / f"{pref}_3phase_gates.wav", t0, t1, max_pts)
    gates_3 = None
    if gat_w and len(gat_w["channels"]) >= 3 and len(gat_w["t"]) == len(base_t):
        gates_3 = [[1 if v > 0.35 else 0 for v in gat_w["channels"][c]] for c in range(3)]

    return web.json_response({
        "session_id": sid,
        "sr": sr,
        "duration": dur,
        "t": base_t,
        "raw": ch_raw,
        "analog": ch_ana,
        "digital": ch_dig,
        "gates": gates_3,
    })


async def handle_session_file(req: web.Request) -> web.StreamResponse:
    sid = req.match_info["session_id"]
    fname = req.match_info["filename"]
    resolved = _resolve_session(sid)
    if not resolved or ".." in fname or "/" in fname or "\\" in fname:
        raise web.HTTPNotFound()
    d, _ = resolved
    fpath = (d / fname).resolve()
    if not str(fpath).startswith(str(d)) or not fpath.is_file():
        raise web.HTTPNotFound()
    headers = {"Cache-Control": "no-cache, must-revalidate"}
    if req.query.get("download") == "1":
        headers["Content-Disposition"] = f'attachment; filename="{fpath.name}"'
    return web.FileResponse(fpath, headers=headers)


async def handle_train_start(req: web.Request) -> web.Response:
    body = await req.json()
    with STATE.train_lock:
        if STATE.train_state["running"]:
            return web.json_response({"error": "A training job is already running."}, status=409)

        steps = max(2, int(body.get("steps", 320)))
        bsize_raw = body.get("batch_size")
        bsize = int(bsize_raw) if bsize_raw else None
        base_ch = int(body.get("base_ch", 28))
        lr = float(body.get("lr", 2.0e-3))
        device = str(body.get("device", "auto"))
        workers_raw = body.get("workers")
        workers = int(workers_raw) if (workers_raw is not None and str(workers_raw) != "") else None
        from_scratch = bool(body.get("from_scratch", False))
        ckpt_name = _safe_name(str(body.get("ckpt_name", "em_restore_net.pt")))
        if not ckpt_name.endswith(".pt"):
            ckpt_name += ".pt"
        out_ckpt = CKPT_DIR / ckpt_name

        stop_ev = threading.Event()
        STATE.train_stop_ev = stop_ev
        STATE.train_state = {
            "running": True,
            "step": 0,
            "total_steps": steps,
            "elapsed_s": 0.0,
            "device": device,
            "ckpt_name": ckpt_name,
            "message": f"Initializing EMRestoreNet (base_ch={base_ch}) on {device}...",
            "history": [],
            "result": None,
            "error": None,
        }

    def _train_worker() -> None:
        def _on_step(rec: dict) -> None:
            st = STATE.train_state
            st["step"] = rec["step"]
            st["elapsed_s"] = rec["elapsed_s"]
            st["device"] = rec["device"]
            msg = f"Step {rec['step']}/{rec['total_steps']} ({rec['elapsed_s']}s) | loss={rec['tot']:.4f}"
            if "val" in rec:
                v = rec["val"]
                msg += f" | Mild F1={v['mild']['pulse_f1']}% | Extreme F1={v['extreme']['pulse_f1']}%"
                st["history"].append(rec)
            st["message"] = msg

        try:
            res = run_training(
                steps=steps,
                batch_size=bsize,
                base_ch=base_ch,
                lr=lr,
                device=device,
                num_workers=workers,
                from_scratch=from_scratch,
                out_ckpt=out_ckpt,
                val_every=max(5, min(25, steps // 10)),
                progress_cb=_on_step,
                stop_event=stop_ev,
            )
            STATE.train_state.update({
                "running": False,
                "result": res,
                "message": f"Training finished! Best combined F1 = {res['best_combined_f1']}% ({ckpt_name})",
            })
        except Exception as exc:
            STATE.train_state.update({
                "running": False,
                "error": str(exc),
                "message": f"Training error: {exc}",
            })

    threading.Thread(target=_train_worker, daemon=True).start()
    return web.json_response({"started": True, "ckpt_name": ckpt_name})


async def handle_train_stop(_req: web.Request) -> web.Response:
    if STATE.train_stop_ev is not None:
        STATE.train_stop_ev.set()
    return web.json_response({"stopping": True})


async def handle_train_status(_req: web.Request) -> web.Response:
    return web.json_response(STATE.train_state)


def create_app() -> web.Application:
    app = web.Application(client_max_size=512 * 1024 * 1024)  # up to 512 MB uploads
    app.router.add_get("/", handle_index)
    app.router.add_get("/api/system", handle_system)
    app.router.add_post("/api/restore", handle_restore)
    app.router.add_get("/api/restore/status/{job_id}", handle_restore_status)
    app.router.add_get("/api/session/{session_id}/waveform", handle_session_waveform)
    app.router.add_get("/api/session/{session_id}/file/{filename}", handle_session_file)
    app.router.add_post("/api/train/start", handle_train_start)
    app.router.add_post("/api/train/stop", handle_train_stop)
    app.router.add_get("/api/train/status", handle_train_status)
    app.router.add_static("/static", STATIC_DIR)
    return app


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Launch MohaRadio Fix WebUI (Local & Remote NVIDIA GPU Server).")
    ap.add_argument("--host", type=str, default="0.0.0.0", help="Bind host (0.0.0.0 allows remote LAN/SSH access)")
    ap.add_argument("--port", type=int, default=7860, help="HTTP port (default: 7860)")
    ap.add_argument("--open-browser", action="store_true", help="Open local web browser automatically")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    hw = get_hardware_info()
    url_local = f"http://127.0.0.1:{args.port}"
    print("=" * 68)
    print(f"  MohaRadio Fix WebUI v{moharadio.__version__} | Default Device: {hw['default_device']} ({hw['device_name']})")
    print(f"  Local URL  : {url_local}")
    if args.host == "0.0.0.0":
        print(f"  Remote URL : http://<server-ip>:{args.port}")
    print("=" * 68, flush=True)

    if args.open_browser:
        threading.Timer(0.9, lambda: webbrowser.open(url_local)).start()

    web.run_app(create_app(), host=args.host, port=args.port, print=None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
