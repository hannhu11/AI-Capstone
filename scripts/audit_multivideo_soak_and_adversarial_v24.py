"""
scripts/audit_multivideo_soak_and_adversarial_v24.py
====================================================
Batch 1/2 Quantitative Empirical Audit for AEGIS-CCTV Enterprise VMS (Re-ID v2.4)
on RTX 3050 Laptop GPU (`Safe Production TF32 FP32`, `USE_HALF=False`,
`USE_SELECTIVE_AMP=False`, `ALLOW_TF32=True`, `CONSECUTIVE_VIOLATION_FRAMES=8`).

Three decoupled suites executed on a SINGLE `CCTVSurveillancePipeline` GPU instance:
  1. Multi-Video Quantitative Audit (Re-ID v2.4): >= 300 processed frames (or full
     clip if shorter) across all raw videos in `video_test/`. Logs resolution, frames,
     Mean/p95 E2E FPS & latency, Peak VRAM, Max Simultaneous Active Workers, Total
     Unique Canonical IDs (`next_id - 1`), confirmed bare-head (`none`) alerts, and
     honest PASS/WARN/FAIL status.
  2. 3,000-Frame Continuous Soak Test (`construction_site_workers_1080p.mp4`):
     Samples at frames 500, 1000, 1500, 2000, 2500, 3000 for RSS RAM, CUDA VRAM
     allocated/reserved, `len(gdut_reid.profiles)`, `len(_tentative_tracks)`,
     `len(hijack_excluded_ids)`, and per-window Mean FPS. Asserts bounded memory
     (RAM growth < 150 MB, VRAM allocated growth < 50 MB from 500 -> 3000).
  3. Adversarial Camera/Video Edge Cases (`TestClient(app)`):
     - Multi-Tab `/ws/webcam` concurrency (Tab A + Tab B; close Tab A while Tab B streams).
     - Corrupt / Empty / Disallowed upload to `POST /api/upload_video` (HTTP 400, 0 junk files).
     - Dead RTSP `rtsp://127.0.0.1:19999/dead` to `POST /api/switch_source` (HTTP 400 < 5s, no hang).

Outputs: `Output/task3_eval_opt/multivideo_soak_v24_audit.json`
"""

from __future__ import annotations

import gc
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np
import psutil
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Enforce Safe Production TF32 FP32 (matching deployed .env defaults)
os.environ.setdefault("USE_HALF", "False")
os.environ.setdefault("USE_SELECTIVE_AMP", "False")
os.environ.setdefault("ALLOW_TF32", "True")
os.environ.setdefault("CONSECUTIVE_VIOLATION_FRAMES", "8")

from fastapi.testclient import TestClient  # noqa: E402
from src.alerting.alert_manager import alert_manager  # noqa: E402
from src.config import SNAPSHOTS_DIR, config  # noqa: E402
from src.engine.pipeline import cctv_pipeline  # noqa: E402
from src.web.app import app  # noqa: E402

OUT_JSON = PROJECT_ROOT / "Output" / "task3_eval_opt" / "multivideo_soak_v24_audit.json"
VIDEO_DIR = PROJECT_ROOT / "video_test"
EXCLUDED_VIDEOS = {"annotated_cctv_construction_demo.mp4"}
KNOWN_BAREHEAD_INTRUDER_VIDEO = "real_cctv_unauthorized_person_violations.mp4"


def _stop_bg_stream_worker(pipe: Any) -> None:
    pipe.is_running = False
    t_pre = getattr(pipe, "_prewarm_thread", None)
    if t_pre is not None and t_pre.is_alive():
        t_pre.join(timeout=15.0)
    t_w = getattr(pipe, "worker_thread", None)
    if t_w is not None and t_w.is_alive():
        t_w.join(timeout=3.0)
    t_enc = getattr(pipe, "_encode_thread", None)
    if t_enc is not None and t_enc.is_alive():
        t_enc.join(timeout=2.0)


def _list_raw_videos() -> List[Path]:
    vids = []
    for p in sorted(VIDEO_DIR.glob("*.mp4")):
        if p.name in EXCLUDED_VIDEOS or p.name.startswith("."):
            continue
        vids.append(p)
    return vids


def _run_part1_multivideo(pipe: Any) -> Dict[str, Any]:
    videos = _list_raw_videos()
    results: List[Dict[str, Any]] = []

    print(f"\n[Part 1.1] Multi-Video Quantitative Audit (Re-ID v2.4) across {len(videos)} raw clips...")
    for vp in videos:
        cap_probe = cv2.VideoCapture(str(vp))
        src_w = int(cap_probe.get(cv2.CAP_PROP_FRAME_WIDTH))
        src_h = int(cap_probe.get(cv2.CAP_PROP_FRAME_HEIGHT))
        src_fps = float(cap_probe.get(cv2.CAP_PROP_FPS) or 30.0)
        src_frames = int(cap_probe.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        cap_probe.release()

        pipe.switch_source(str(vp))
        pipe.loop_enabled = False
        alert_manager.clear_alerts()

        stride = max(1, int(getattr(pipe, "frame_stride", 1)))
        max_nonloop_steps = max(1, src_frames // stride) if src_frames > 0 else 300
        target_steps = min(300, max_nonloop_steps)

        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()

        e2e_ms_list: List[float] = []
        infer_ms_list: List[float] = []
        max_sim_active = 0
        max_confirmed_active = 0
        frames_done = 0

        for _ in range(target_steps):
            t0 = time.perf_counter()
            out = pipe.process_next_frame()
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            dt_ms = (time.perf_counter() - t0) * 1000.0
            if out is None:
                break
            frames_done += 1
            e2e_ms_list.append(dt_ms)
            infer_ms_list.append(float(getattr(pipe, "inference_latency_ms", 0.0)))
            active_now = int(getattr(pipe, "active_workers_count", 0))
            if active_now > max_sim_active:
                max_sim_active = active_now
            reg_active = sum(
                1 for p in pipe.gdut_reid.profiles.values() if getattr(p, "is_active", False)
            )
            if reg_active > max_confirmed_active:
                max_confirmed_active = reg_active

        peak_alloc_mb = (
            round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 2)
            if torch.cuda.is_available()
            else 0.0
        )
        peak_res_mb = (
            round(torch.cuda.max_memory_reserved() / (1024.0 * 1024.0), 2)
            if torch.cuda.is_available()
            else 0.0
        )

        unique_canonical_ids = max(0, int(pipe.gdut_reid.next_id) - 1)
        registered_profiles = len(pipe.gdut_reid.profiles)
        bare_head_alerts = len(alert_manager.recent_alerts)
        mean_e2e_ms = float(np.mean(e2e_ms_list)) if e2e_ms_list else 0.0
        p95_e2e_ms = float(np.percentile(e2e_ms_list, 95)) if e2e_ms_list else 0.0
        mean_infer_ms = float(np.mean(infer_ms_list)) if infer_ms_list else 0.0
        mean_fps = (1000.0 / mean_e2e_ms) if mean_e2e_ms > 0 else 0.0
        id_ratio = round(unique_canonical_ids / max(1, max_sim_active), 2) if max_sim_active > 0 else float(unique_canonical_ids)

        flags: List[str] = []
        status = "PASS"
        if frames_done == 0:
            status = "FAIL"
            flags.append("zero_frames_processed")
        if vp.name == KNOWN_BAREHEAD_INTRUDER_VIDEO and bare_head_alerts == 0:
            status = "FAIL"
            flags.append("zero_alerts_on_barehead_intruder_video")
        # Flag extreme ID explosion (e.g., > 25 unique IDs on a 300-frame clip or > 5x max simultaneous with >= 10 IDs)
        if unique_canonical_ids >= 12 and id_ratio > 5.0:
            status = "WARN" if status == "PASS" else status
            flags.append(f"elevated_id_churn_ratio_{id_ratio}")

        rec = {
            "video": vp.name,
            "resolution": f"{src_w}x{src_h}",
            "source_fps": round(src_fps, 1),
            "source_total_frames": src_frames,
            "frame_stride": stride,
            "frames_processed": frames_done,
            "mean_e2e_ms": round(mean_e2e_ms, 2),
            "p95_e2e_ms": round(p95_e2e_ms, 2),
            "mean_e2e_fps": round(mean_fps, 2),
            "mean_infer_ms": round(mean_infer_ms, 2),
            "peak_vram_allocated_mb": peak_alloc_mb,
            "peak_vram_reserved_mb": peak_res_mb,
            "max_simultaneous_active_workers": max_sim_active,
            "max_confirmed_active_workers": max_confirmed_active,
            "total_unique_canonical_ids": unique_canonical_ids,
            "registered_profiles_count": registered_profiles,
            "id_to_peak_active_ratio": id_ratio,
            "bare_head_none_alerts": bare_head_alerts,
            "status": status,
            "flags": flags,
        }
        results.append(rec)
        print(
            f"  - {vp.name:44s} | {rec['resolution']:9s} | {frames_done:3d}f | "
            f"{mean_fps:5.1f} FPS (p95={p95_e2e_ms:5.1f}ms) | VRAM={peak_alloc_mb:5.1f}/{peak_res_mb:5.1f}MB | "
            f"Active={max_sim_active:2d} | IDs={unique_canonical_ids:2d} | Alerts={bare_head_alerts:2d} | {status}"
        )

    all_pass = all(r["status"] != "FAIL" for r in results)
    return {
        "video_count": len(results),
        "excluded_videos": sorted(EXCLUDED_VIDEOS),
        "all_hard_pass": all_pass,
        "warn_videos": [r["video"] for r in results if r["status"] == "WARN"],
        "fail_videos": [r["video"] for r in results if r["status"] == "FAIL"],
        "videos": results,
    }


def _run_part2_soak_3000(pipe: Any) -> Dict[str, Any]:
    clip = VIDEO_DIR / "construction_site_workers_1080p.mp4"
    print(f"\n[Part 1.2] 3,000-Frame Continuous Soak Test on {clip.name}...")
    pipe.switch_source(str(clip))
    pipe.loop_enabled = True
    alert_manager.clear_alerts()

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    proc = psutil.Process(os.getpid())
    checkpoints: List[Dict[str, Any]] = []
    window_e2e: List[float] = []
    total_target = 3000
    t_soak_start = time.perf_counter()

    for step in range(1, total_target + 1):
        t0 = time.perf_counter()
        out = pipe.process_next_frame()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        if out is None:
            raise RuntimeError(f"Soak test stopped early at frame {step}: process_next_frame returned None")
        window_e2e.append(dt_ms)

        if step % 500 == 0:
            rss_mb = round(proc.memory_info().rss / (1024.0 * 1024.0), 2)
            vram_alloc_mb = (
                round(torch.cuda.memory_allocated() / (1024.0 * 1024.0), 2)
                if torch.cuda.is_available()
                else 0.0
            )
            vram_res_mb = (
                round(torch.cuda.memory_reserved() / (1024.0 * 1024.0), 2)
                if torch.cuda.is_available()
                else 0.0
            )
            w_mean_ms = float(np.mean(window_e2e))
            w_p95_ms = float(np.percentile(window_e2e, 95))
            w_fps = (1000.0 / w_mean_ms) if w_mean_ms > 0 else 0.0
            cp = {
                "frame": step,
                "rss_ram_mb": rss_mb,
                "cuda_vram_allocated_mb": vram_alloc_mb,
                "cuda_vram_reserved_mb": vram_res_mb,
                "profiles_count": len(pipe.gdut_reid.profiles),
                "next_id": int(pipe.gdut_reid.next_id),
                "tentative_tracks_count": len(pipe.gdut_reid._tentative_tracks),
                "hijack_excluded_count": len(pipe.gdut_reid.hijack_excluded_ids),
                "window_mean_fps": round(w_fps, 2),
                "window_mean_e2e_ms": round(w_mean_ms, 2),
                "window_p95_e2e_ms": round(w_p95_ms, 2),
                "alerts_buffer_len": len(alert_manager.recent_alerts),
            }
            checkpoints.append(cp)
            window_e2e.clear()
            print(
                f"  - Frame {step:4d} | RSS={rss_mb:7.1f} MB | VRAM={vram_alloc_mb:5.1f}/{vram_res_mb:5.1f} MB | "
                f"Profiles={cp['profiles_count']:2d} (next_id={cp['next_id']}) | Tent={cp['tentative_tracks_count']:2d} | "
                f"HijackExcl={cp['hijack_excluded_count']:2d} | WindowFPS={w_fps:5.1f}"
            )

    total_soak_sec = round(time.perf_counter() - t_soak_start, 2)
    cp500 = checkpoints[0]
    cp3000 = checkpoints[-1]
    ram_delta = round(cp3000["rss_ram_mb"] - cp500["rss_ram_mb"], 2)
    vram_alloc_delta = round(cp3000["cuda_vram_allocated_mb"] - cp500["cuda_vram_allocated_mb"], 2)
    vram_res_delta = round(cp3000["cuda_vram_reserved_mb"] - cp500["cuda_vram_reserved_mb"], 2)
    max_profiles = max(c["profiles_count"] for c in checkpoints)
    profiles_bounded = (cp3000["profiles_count"] <= 20) and (cp3000["profiles_count"] - cp500["profiles_count"] <= 5)

    passed = (ram_delta < 150.0) and (vram_alloc_delta < 50.0) and (vram_res_delta < 50.0) and profiles_bounded
    print(
        f"  => Soak Summary ({total_soak_sec:.1f}s): RAM_delta(500->3000)={ram_delta:+.2f} MB (<150), "
        f"VRAM_alloc_delta={vram_alloc_delta:+.2f} MB (<50), VRAM_res_delta={vram_res_delta:+.2f} MB (<50), "
        f"Profiles_max={max_profiles} => {'PASS' if passed else 'FAIL'}"
    )
    return {
        "video": clip.name,
        "total_frames": total_target,
        "elapsed_seconds": total_soak_sec,
        "ram_growth_500_to_3000_mb": ram_delta,
        "vram_allocated_growth_500_to_3000_mb": vram_alloc_delta,
        "vram_reserved_growth_500_to_3000_mb": vram_res_delta,
        "max_profiles_observed": max_profiles,
        "profiles_bounded": profiles_bounded,
        "assertions": {
            "ram_growth_lt_150mb": ram_delta < 150.0,
            "vram_allocated_growth_lt_50mb": vram_alloc_delta < 50.0,
            "vram_reserved_growth_lt_50mb": vram_res_delta < 50.0,
            "profiles_bounded": profiles_bounded,
        },
        "passed": passed,
        "checkpoints": checkpoints,
    }


def _run_part3_adversarial(pipe: Any) -> Dict[str, Any]:
    print("\n[Part 1.3] Adversarial Camera/Video Edge Cases...")
    client = TestClient(app)

    # Extract a real 1080p frame resized to 640x360 for realistic /ws/webcam payloads
    cap = cv2.VideoCapture(str(VIDEO_DIR / "construction_site_workers_1080p.mp4"))
    ok_r, fr = cap.read()
    cap.release()
    if not ok_r or fr is None:
        fr = np.full((360, 640, 3), 120, dtype=np.uint8)
    else:
        fr = cv2.resize(fr, (640, 360), interpolation=cv2.INTER_AREA)
    ok_enc, buf = cv2.imencode(".jpg", fr, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
    assert ok_enc
    frame_bytes = buf.tobytes()

    # 3A. Multi-Tab /ws/webcam Contention
    ws_a_cm = client.websocket_connect("/ws/webcam?resolution=480p&device_label=TabA&return_image=false")
    ws_a = ws_a_cm.__enter__()
    tab_a_initial_clients = int(pipe._active_webcam_clients)
    try:
        for _ in range(8):
            ws_a.send_bytes(frame_bytes)
            r_a = ws_a.receive_json()
            assert r_a["status"] == "ok"
        profiles_after_a = len(pipe.gdut_reid.profiles)
        next_id_after_a = int(pipe.gdut_reid.next_id)
        frames_after_a = int(pipe.total_frames_processed)

        with client.websocket_connect("/ws/webcam?resolution=480p&device_label=TabB&return_image=false") as ws_b:
            clients_both_open = int(pipe._active_webcam_clients)
            profiles_preserved_on_tab_b_connect = (
                len(pipe.gdut_reid.profiles) == profiles_after_a
                and int(pipe.gdut_reid.next_id) == next_id_after_a
                and int(pipe.total_frames_processed) == frames_after_a
            )

            # Close Tab A while Tab B keeps streaming
            ws_a_cm.__exit__(None, None, None)
            ws_a = None
            clients_after_a_close = int(pipe._active_webcam_clients)
            ext_flag_after_a_close = bool(pipe._external_webcam_active)

            tab_b_ok_frames = 0
            for _ in range(5):
                ws_b.send_bytes(frame_bytes)
                r_b = ws_b.receive_json()
                if r_b.get("status") == "ok":
                    tab_b_ok_frames += 1
    finally:
        if ws_a is not None:
            ws_a_cm.__exit__(None, None, None)

    clients_after_all_close = int(pipe._active_webcam_clients)
    multitab_pass = (
        tab_a_initial_clients == 1
        and clients_both_open == 2
        and profiles_preserved_on_tab_b_connect
        and clients_after_a_close == 1
        and ext_flag_after_a_close is True
        and tab_b_ok_frames == 5
        and clients_after_all_close == 0
    )
    print(
        f"  - Multi-Tab /ws/webcam: clients 1->2->1->0, preserved={profiles_preserved_on_tab_b_connect}, "
        f"TabB_ok={tab_b_ok_frames}/5 => {'PASS' if multitab_pass else 'FAIL'}"
    )

    # Restore default MP4 before testing corrupt upload & dead RTSP
    default_mp4 = "video_test/construction_site_workers_1080p.mp4"
    r_sw = client.post("/api/switch_source", json={"video_source": default_mp4})
    assert r_sw.status_code == 200
    active_before = str(pipe.source_path)
    before_files = set(p.name for p in VIDEO_DIR.glob("*"))

    # 3B. Corrupt / Empty / Bad-Extension Upload
    r_empty = client.post("/api/upload_video", files={"file": ("_audit_empty.mp4", b"", "video/mp4")})
    r_corrupt = client.post(
        "/api/upload_video",
        files={"file": ("_audit_corrupt.mp4", b"CORRUPT_NOT_MP4_STREAM_0123456789", "video/mp4")},
    )
    r_badext = client.post("/api/upload_video", files={"file": ("_audit_bad.txt", b"plain text", "text/plain")})
    after_files = set(p.name for p in VIDEO_DIR.glob("*"))
    leaked_files = sorted(after_files - before_files)
    corrupt_upload_pass = (
        r_empty.status_code == 400
        and r_corrupt.status_code == 400
        and r_badext.status_code == 400
        and len(leaked_files) == 0
        and str(pipe.source_path) == active_before
    )
    print(
        f"  - Corrupt/Empty Upload: HTTP={r_empty.status_code}/{r_corrupt.status_code}/{r_badext.status_code}, "
        f"leaked_files={leaked_files} => {'PASS' if corrupt_upload_pass else 'FAIL'}"
    )

    # 3C. Dead RTSP Recovery
    t0 = time.perf_counter()
    r_rtsp = client.post("/api/switch_source", json={"video_source": "rtsp://127.0.0.1:19999/dead"})
    rtsp_elapsed_s = round(time.perf_counter() - t0, 3)
    # Also verify active video still decodes cleanly afterward
    fr_after = pipe.process_next_frame()
    dead_rtsp_pass = (
        r_rtsp.status_code == 400
        and rtsp_elapsed_s < 5.0
        and str(pipe.source_path) == active_before
        and fr_after is not None
    )
    print(
        f"  - Dead RTSP (rtsp://127.0.0.1:19999/dead): HTTP={r_rtsp.status_code}, "
        f"elapsed={rtsp_elapsed_s:.3f}s (<5s), source_intact={str(pipe.source_path) == active_before}, "
        f"decode_after={fr_after is not None} => {'PASS' if dead_rtsp_pass else 'FAIL'}"
    )

    return {
        "multitab_ws_webcam": {
            "tab_a_initial_clients": tab_a_initial_clients,
            "clients_both_open": clients_both_open,
            "profiles_after_a": profiles_after_a,
            "profiles_preserved_on_tab_b_connect": profiles_preserved_on_tab_b_connect,
            "clients_after_a_close": clients_after_a_close,
            "external_webcam_active_after_a_close": ext_flag_after_a_close,
            "tab_b_ok_frames": tab_b_ok_frames,
            "clients_after_all_close": clients_after_all_close,
            "passed": multitab_pass,
        },
        "corrupt_mp4_upload": {
            "empty_mp4_status": r_empty.status_code,
            "corrupt_mp4_status": r_corrupt.status_code,
            "bad_ext_status": r_badext.status_code,
            "leaked_files": leaked_files,
            "active_source_preserved": str(pipe.source_path) == active_before,
            "passed": corrupt_upload_pass,
        },
        "dead_rtsp_recovery": {
            "url": "rtsp://127.0.0.1:19999/dead",
            "http_status": r_rtsp.status_code,
            "elapsed_sec": rtsp_elapsed_s,
            "active_source_preserved": str(pipe.source_path) == active_before,
            "subsequent_frame_decoded": fr_after is not None,
            "passed": dead_rtsp_pass,
        },
        "all_passed": multitab_pass and corrupt_upload_pass and dead_rtsp_pass,
    }


def main() -> int:
    # Mute live Telegram/Zalo outbound dispatch during automated audit (alerts still logged locally)
    orig_tg_en = config.telegram_enabled
    orig_zalo_en = config.zalo_enabled
    config.telegram_enabled = False
    config.zalo_enabled = False

    before_snaps = set(p.name for p in SNAPSHOTS_DIR.glob("*")) if SNAPSHOTS_DIR.exists() else set()
    pipe = cctv_pipeline._get_instance()
    _stop_bg_stream_worker(pipe)

    try:
        # 20-frame CUDA warmup before timing
        pipe.switch_source(str(VIDEO_DIR / "construction_site_workers_1080p.mp4"))
        for _ in range(20):
            pipe.process_next_frame()
        if torch.cuda.is_available():
            torch.cuda.synchronize()

        part1 = _run_part1_multivideo(pipe)
        part2 = _run_part2_soak_3000(pipe)
        part3 = _run_part3_adversarial(pipe)

        payload = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "environment": {
                "gpu_model": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
                "torch_version": torch.__version__,
                "cudnn_version": torch.backends.cudnn.version() if torch.cuda.is_available() else None,
                "device": pipe.detector.device,
                "model_path": Path(pipe.detector.model_path).name,
                "use_half": bool(pipe.detector.use_half),
                "use_selective_amp": bool(pipe.detector.use_selective_amp),
                "matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32) if torch.cuda.is_available() else False,
                "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32) if torch.cuda.is_available() else False,
                "consecutive_violation_frames": int(pipe.safety_engine.consecutive_frames_thresh),
                "conf_threshold": float(pipe.detector.conf_thresh),
                "none_conf_threshold": float(pipe.detector.none_conf_thresh),
                "iou_threshold": float(pipe.detector.iou_thresh),
            },
            "part1_multivideo_reid_v24": part1,
            "part2_soak_3000_frames": part2,
            "part3_adversarial_edge_cases": part3,
            "overall_passed": bool(part1["all_hard_pass"] and part2["passed"] and part3["all_passed"]),
        }

        OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
        OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\n[DONE] Saved audit JSON -> {OUT_JSON} | overall_passed={payload['overall_passed']}")
        return 0 if payload["overall_passed"] else 1
    finally:
        config.telegram_enabled = orig_tg_en
        config.zalo_enabled = orig_zalo_en
        # Clean up temporary snapshots generated during automated audit
        if SNAPSHOTS_DIR.exists():
            for p in SNAPSHOTS_DIR.glob("*"):
                if p.name not in before_snaps:
                    try:
                        p.unlink()
                    except OSError:
                        pass
        after_snaps = set(p.name for p in SNAPSHOTS_DIR.glob("*")) if SNAPSHOTS_DIR.exists() else set()
        print(f"[Hygiene] snapshots/ count: before={len(before_snaps)}, after={len(after_snaps)}")


if __name__ == "__main__":
    raise SystemExit(main())
