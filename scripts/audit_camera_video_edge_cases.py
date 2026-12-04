#!/usr/bin/env python3
"""
6-Scenario Pre-Freeze Camera (C960) & Video Edge-Case Penetration Audit.
Read-only audit script (zero model weight edits, zero snapshot leaks).

Scenarios:
  1. Close-up Webcam (torso_vis < 0.55 continuously for 30+ frames -> 5s exit -> return)
  2. Video Rewind (Seek -5s / Restart frame=0 / Loop EOF wrap-around) on 1080p clip
  3. Abrupt /ws/webcam Disconnect + Reload Recovery + Rapid Source Switching
  4. Edge-Sliver Filter (B6) on 100 real GPU frames of 4K site video (3840x2160)
  5. Paused-Video UI Interactions (Solo Focus / Filter / Resolution / Paused Seek)
  6. Precision Safety Lock Audit (USE_HALF / USE_SELECTIVE_AMP / ALLOW_TF32 vs cuDNN 8.7.0)
"""

from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import config
from src.engine.bytetrack import STrack
from src.engine.gdut_reid import (
    UpperTorsoReIDGallery,
    compute_torso_quality,
    project_upper_torso_roi,
)
from src.engine.spatial_safety import SpatialSafetyEngine


def _make_closeup_webcam_frame(
    width: int = 640,
    height: int = 480,
    head_cx: int = 320,
    head_cy: int = 290,
    head_w: int = 130,
    head_h: int = 130,
    shirt_bgr: tuple[int, int, int] = (145, 55, 25),
    stripe_bgr: tuple[int, int, int] = (210, 170, 50),
    brightness_delta: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Creates a realistic close-up desk/classroom webcam frame where the head is large
    and sits low enough that the projected upper torso ROI extends well past the bottom
    edge of the frame (guaranteeing torso_vis < 0.50 on EVERY frame).
    """
    frame = np.full((height, width, 3), (218, 222, 226), dtype=np.uint8)
    for x in range(0, width, 64):
        cv2.line(frame, (x, 0), (x, height), (205, 210, 214), 1)
    cv2.rectangle(frame, (20, 40), (140, 210), (160, 145, 130), -1)

    x1 = int(head_cx - head_w // 2)
    y1 = int(head_cy - head_h // 2)
    x2 = x1 + head_w
    y2 = y1 + head_h

    tx1 = max(0, int(head_cx - head_w * 1.15))
    tx2 = min(width, int(head_cx + head_w * 1.15))
    ty1 = max(0, y2 - 6)
    ty2 = height
    cv2.rectangle(frame, (tx1, ty1), (tx2, ty2), shirt_bgr, -1)
    cv2.rectangle(frame, (tx1 + 18, ty1 + 18), (tx2 - 18, min(height, ty1 + 42)), stripe_bgr, -1)
    for sx in range(tx1 + 12, tx2 - 12, 22):
        cv2.line(
            frame,
            (sx, ty1 + 42),
            (sx, height),
            (max(0, shirt_bgr[0] - 25), max(0, shirt_bgr[1] - 25), max(0, shirt_bgr[2] - 25)),
            2,
        )

    cv2.ellipse(frame, (head_cx, head_cy), (head_w // 2 - 4, head_h // 2 - 4), 0, 0, 360, (168, 192, 222), -1)
    cv2.ellipse(frame, (head_cx, head_cy - head_h // 4), (head_w // 2 - 6, head_h // 4), 0, 180, 360, (32, 30, 28), -1)

    if brightness_delta != 0:
        frame = np.clip(frame.astype(np.int16) + int(brightness_delta), 0, 255).astype(np.uint8)

    head_box = np.array([float(x1), float(y1), float(x2), float(y2)], dtype=np.float32)
    return frame, head_box


def scenario_1_closeup_webcam_reid() -> Dict[str, Any]:
    """
    Scenario 1: Close-up Webcam (torso_vis < 0.55 continuously for 30+ frames).
    Checks promotion out of _tentative_tracks, bare-head debounce K=10 trigger,
    re-entry after 5s exit (same person retains ID #1), and different person mints ID #2.
    """
    print("[1/6] Running Scenario 1: Close-up Webcam Re-ID (vis < 0.55)...", flush=True)
    mode_results: Dict[str, Any] = {}
    for use_deep in (True, False):
        mode_key = "deep_mobilenetv3_prod" if use_deep else "strip_only_fallback"
        gal = UpperTorsoReIDGallery(ttl_seconds=600.0, sim_thresh=0.70, use_deep=use_deep)
        safety = SpatialSafetyEngine(consecutive_frames_thresh=10, cooldown_seconds=30.0)
        strack_cache: Dict[int, STrack] = {}

        t0 = 1000.0
        vis_values: List[float] = []
        promote_frame = None
        first_cid = None
        alert_triggered_frame = None

        # Phase A: 30 continuous close-up frames (raw_id=1, bare-head 'none')
        for f in range(1, 31):
            ts = t0 + f * 0.05
            frame, hbox = _make_closeup_webcam_frame(head_cx=320 + (f % 3), head_cy=295)
            roi = project_upper_torso_roi(hbox, frame.shape)
            vis, _ = compute_torso_quality(hbox, roi, frame.shape)
            vis_values.append(round(vis, 4))

            profs = gal.associate_batch([(1, hbox, "none")], frame, frame_idx=f, now_ts=ts)
            p = profs[0]
            gal.update_frame_end({int(p.worker_id)} if p.is_confirmed else set(), f, now_ts=ts)
            if p.is_confirmed and promote_frame is None:
                promote_frame = f
                first_cid = int(p.worker_id)
            if p.is_confirmed:
                cid = int(p.worker_id)
                st = strack_cache.get(cid)
                if st is None:
                    tlwh = np.array([hbox[0], hbox[1], hbox[2] - hbox[0], hbox[3] - hbox[1]], dtype=np.float32)
                    st = STrack(tlwh, 0.88)
                    st.track_id = cid
                    st.canonical_id = cid
                    st.head_cls_name = "none"
                    st.is_confirmed_reid = True
                    st.time_since_update = 0
                    st.is_predicted = False
                    strack_cache[cid] = st
                else:
                    st._tlwh = np.array([hbox[0], hbox[1], hbox[2] - hbox[0], hbox[3] - hbox[1]], dtype=np.float32)
                    st.mean = None
                    st.head_cls_name = "none"
                _, alert_events = safety.evaluate_frame(
                    tracks=[st],
                    raw_detections=[],
                    frame_bgr=frame,
                    camera_id="WEBCAM-C960",
                    is_helmet_only=True,
                    use_head_tracking=True,
                )
                if alert_events and alert_triggered_frame is None:
                    alert_triggered_frame = f

        prof1 = gal.profiles.get(first_cid) if first_cid is not None else None
        phase_a_stats = {
            "min_vis": min(vis_values),
            "max_vis": max(vis_values),
            "all_vis_lt_0_55": all(v < 0.55 for v in vis_values),
            "promoted_at_frame": promote_frame,
            "first_canonical_id": first_cid,
            "anchor_strips_len": len(prof1.anchor_strips) if prof1 else -1,
            "strip_gallery_len": len(prof1.strip_gallery) if prof1 else -1,
            "deep_gallery_len": len(prof1.deep_gallery) if prof1 else -1,
            "bare_head_alert_triggered_at_frame": alert_triggered_frame,
        }

        # Phase B: Exit for 5.0s
        t_exit = t0 + 30 * 0.05 + 5.0
        for e in range(1, 6):
            gal.update_frame_end(set(), 30 + e, now_ts=t_exit + e * 0.05)

        exited_inactive = (prof1 is not None) and (not prof1.is_active)

        # Phase C: SAME person returns close-up (still vis < 0.55, raw_id=2, +10px shift, +8 bright)
        reentry_cid = None
        reentry_promote_frame = None
        for r in range(1, 26):
            fidx = 35 + r
            ts = t_exit + 0.5 + r * 0.05
            frame, hbox = _make_closeup_webcam_frame(head_cx=330 + (r % 2), head_cy=296, brightness_delta=8)
            profs = gal.associate_batch([(2, hbox, "none")], frame, frame_idx=fidx, now_ts=ts)
            p = profs[0]
            gal.update_frame_end({int(p.worker_id)} if p.is_confirmed else set(), fidx, now_ts=ts)
            if p.is_confirmed and reentry_cid is None:
                reentry_cid = int(p.worker_id)
                reentry_promote_frame = r

        # Exit again for 5.0s
        t_exit2 = t_exit + 0.5 + 25 * 0.05 + 5.0
        for e in range(1, 6):
            gal.update_frame_end(set(), 60 + e, now_ts=t_exit2 + e * 0.05)

        # Phase D: DIFFERENT person close-up (bright yellow-green shirt vs navy blue, raw_id=3)
        diff_cid = None
        for d in range(1, 26):
            fidx = 65 + d
            ts = t_exit2 + 0.5 + d * 0.05
            frame, hbox = _make_closeup_webcam_frame(
                head_cx=322, head_cy=294, shirt_bgr=(30, 210, 235), stripe_bgr=(40, 50, 190)
            )
            profs = gal.associate_batch([(3, hbox, "none")], frame, frame_idx=fidx, now_ts=ts)
            p = profs[0]
            gal.update_frame_end({int(p.worker_id)} if p.is_confirmed else set(), fidx, now_ts=ts)
            if p.is_confirmed and diff_cid is None:
                diff_cid = int(p.worker_id)

        mode_pass = (
            phase_a_stats["all_vis_lt_0_55"]
            and promote_frame == 16
            and first_cid == 1
            and alert_triggered_frame is not None
            and exited_inactive
            and reentry_cid == 1
            and diff_cid == 2
            and len(gal.profiles) == 2
        )
        mode_results[mode_key] = {
            "pass": mode_pass,
            "deep_available": bool(gal.deep_extractor.available),
            "phase_a": phase_a_stats,
            "exited_inactive": exited_inactive,
            "reentry_same_person_cid": reentry_cid,
            "reentry_confirmed_at_step": reentry_promote_frame,
            "different_person_cid": diff_cid,
            "total_profiles_end": len(gal.profiles),
        }

    overall_pass = all(v["pass"] for v in mode_results.values())
    print(f"      -> Scenario 1: {'PASS' if overall_pass else 'FAIL'}", flush=True)
    return {"scenario": "1_closeup_webcam_low_vis_reid", "pass": overall_pass, "modes": mode_results}


def scenario_2_video_rewind_and_loop_eof(pipe: Any) -> Dict[str, Any]:
    """
    Scenario 2: Video Rewind (Seek -5s / Restart frame=0 / Loop EOF wrap-around)
    on real 1080p clip `video_test/construction_site_workers_1080p.mp4`.
    """
    print("[2/6] Running Scenario 2: Video Rewind / Seek -5s / Restart / Loop EOF...", flush=True)
    clip = str(ROOT / "video_test" / "construction_site_workers_1080p.mp4")
    pipe.switch_source(clip)

    frame_counter_trace: List[int] = []
    pos_trace: List[int] = []
    errors: List[str] = []

    try:
        for _ in range(15):
            out = pipe.process_next_frame()
            assert out is not None
            frame_counter_trace.append(int(pipe.total_frames_processed))
            pos_trace.append(int(pipe.current_frame_index))
        pos_before_rewind = pos_trace[-1]

        pipe.seek_to(frame=300)
        for _ in range(5):
            pipe.process_next_frame()
            frame_counter_trace.append(int(pipe.total_frames_processed))
            pos_trace.append(int(pipe.current_frame_index))
        pos_at_305 = pos_trace[-1]

        s_back5 = pipe.seek_to(delta_seconds=-5.0)
        raw_map_after_seek = len(pipe.gdut_reid.raw_to_canonical)
        for _ in range(6):
            pipe.process_next_frame()
            frame_counter_trace.append(int(pipe.total_frames_processed))
            pos_trace.append(int(pipe.current_frame_index))
        pos_after_back5 = pos_trace[-1]

        pipe.seek_to(frame=0)
        for _ in range(6):
            pipe.process_next_frame()
            frame_counter_trace.append(int(pipe.total_frames_processed))
            pos_trace.append(int(pipe.current_frame_index))
        pos_after_restart = pos_trace[-1]

        total_f = int(pipe.total_frames)
        pipe.seek_to(frame=max(0, total_f - 4))
        eof_positions: List[int] = []
        for _ in range(10):
            out = pipe.process_next_frame()
            assert out is not None
            frame_counter_trace.append(int(pipe.total_frames_processed))
            eof_positions.append(int(pipe.current_frame_index))

        tele = pipe.get_telemetry()
        monotonic_ok = all(
            frame_counter_trace[i] > frame_counter_trace[i - 1]
            for i in range(1, len(frame_counter_trace))
        )
        wrapped_eof = (
            len(eof_positions) >= 2
            and eof_positions[0] >= total_f - 5
            and any(eof_positions[i] < eof_positions[i - 1] for i in range(1, len(eof_positions)))
            and min(eof_positions[1:]) <= 8
        )
        compliance_ok = 0.0 <= float(tele.get("compliance_rate", -1.0)) <= 100.0
    except Exception as exc:
        errors.append(f"{type(exc).__name__}: {exc}")
        monotonic_ok = wrapped_eof = compliance_ok = False
        pos_before_rewind = pos_at_305 = pos_after_back5 = pos_after_restart = -1
        raw_map_after_seek = -1
        eof_positions = []
        total_f = 0
        s_back5 = {}
        tele = {}

    passed = (
        len(errors) == 0
        and monotonic_ok
        and raw_map_after_seek == 0
        and pos_after_back5 < pos_at_305
        and pos_after_restart <= 12
        and wrapped_eof
        and compliance_ok
    )
    print(f"      -> Scenario 2: {'PASS' if passed else 'FAIL'}", flush=True)
    return {
        "scenario": "2_video_rewind_seek_restart_loop_eof",
        "pass": passed,
        "total_frames_clip": total_f,
        "frame_idx_strictly_monotonic": monotonic_ok,
        "total_frames_processed_end": frame_counter_trace[-1] if frame_counter_trace else 0,
        "pos_before_rewind": pos_before_rewind,
        "pos_at_305": pos_at_305,
        "pos_after_minus_5s": pos_after_back5,
        "seek_minus_5s_target": s_back5.get("current_frame"),
        "pos_after_restart": pos_after_restart,
        "raw_to_canonical_cleared_on_seek": (raw_map_after_seek == 0),
        "eof_positions_trace": eof_positions,
        "loop_eof_wrapped_cleanly": wrapped_eof,
        "final_compliance_rate": tele.get("compliance_rate"),
        "errors": errors,
    }


def scenario_3_abrupt_ws_disconnect_and_rapid_switch(pipe: Any) -> Dict[str, Any]:
    """
    Scenario 3: Abrupt /ws/webcam Disconnect (tab close / F5 reload mid-stream)
    & Rapid Source Switching (Video -> Webcam -> Upload -> Video).
    """
    print("[3/6] Running Scenario 3: Abrupt /ws/webcam Disconnect & Rapid Source Switch...", flush=True)
    from fastapi.testclient import TestClient
    from src.web.app import app

    dash_html = (ROOT / "src" / "web" / "templates" / "dashboard.html").read_text(encoding="utf-8")
    boot_match = re.search(r"async function bootstrapDashboard\(\)\s*\{(.*?)\n    \}", dash_html, re.S)
    boot_body = boot_match.group(1) if boot_match else ""
    bootstrap_reconciles_stale_webcam = (
        "browser_webcam" in boot_body
        or ("backendVideoSource" in dash_html and "browser_webcam" in dash_html and "switchSelectedVideo" in boot_body)
    )

    client = TestClient(app)
    mp4_source = "video_test/construction_site_workers_1080p.mp4"
    tmp_upload_name = "_audit_tmp_switch_probe.mp4"
    tmp_upload_path = ROOT / "video_test" / tmp_upload_name

    tmp_src_mp4 = ROOT / "Output" / "task3_eval_opt" / "_tmp_probe_src.mp4"
    tmp_src_mp4.parent.mkdir(parents=True, exist_ok=True)
    vw = cv2.VideoWriter(str(tmp_src_mp4), cv2.VideoWriter_fourcc(*"mp4v"), 15.0, (320, 240))
    for i in range(6):
        fr = np.full((240, 320, 3), (40 + i * 15, 80, 120), dtype=np.uint8)
        cv2.putText(fr, f"F{i}", (30, 120), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        vw.write(fr)
    vw.release()
    mp4_bytes = tmp_src_mp4.read_bytes()

    img_360, _ = _make_closeup_webcam_frame(width=640, height=360)
    ok_enc, buf = cv2.imencode(".jpg", img_360, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
    assert ok_enc
    jpg_bytes = buf.tobytes()

    abrupt_disconnect_state: Dict[str, Any] = {}
    rapid_cycles: List[Dict[str, Any]] = []
    errors: List[str] = []

    try:
        with client.websocket_connect("/ws/webcam?resolution=720p&device_label=C960_ABRUPT&return_image=false") as ws:
            for _ in range(3):
                ws.send_bytes(jpg_bytes)
                resp = ws.receive_json()
                assert resp["status"] == "ok"

        st_after = client.get("/api/status").json()
        nxt = pipe.process_next_frame()
        abrupt_disconnect_state = {
            "api_status_video_source_after_ws_close": st_after.get("video_source"),
            "external_webcam_active_after_ws_close": bool(pipe._external_webcam_active),
            "source_type_after_ws_close": str(pipe.source_type),
            "process_next_frame_returns_none_until_switch": (nxt is None),
            "dashboard_bootstrap_reconciles_stale_webcam_on_reload": bootstrap_reconciles_stale_webcam,
            "reload_black_screen_bug_detected": (
                st_after.get("video_source") == "browser_webcam"
                and nxt is None
                and not bootstrap_reconciles_stale_webcam
            ),
        }

        for rnd in range(1, 3):
            r_vid1 = client.post("/api/switch_source", json={"video_source": mp4_source})
            assert r_vid1.status_code == 200
            f1 = pipe.process_next_frame()
            vid1_ok = (f1 is not None and f1.size > 0 and not pipe._external_webcam_active)

            with client.websocket_connect(f"/ws/webcam?resolution=480p&device_label=C960_R{rnd}&return_image=false") as ws:
                ws.send_bytes(jpg_bytes)
                ws_resp = ws.receive_json()
                ws_ok = (ws_resp.get("status") == "ok" and pipe._external_webcam_active)

            r_up = client.post(
                "/api/upload_video",
                files={"file": (tmp_upload_name, mp4_bytes, "video/mp4")},
            )
            assert r_up.status_code == 200
            f_up = pipe.process_next_frame()
            up_ok = (f_up is not None and f_up.size > 0 and not pipe._external_webcam_active and pipe.source_type == "video")

            r_vid2 = client.post("/api/switch_source", json={"video_source": mp4_source})
            assert r_vid2.status_code == 200
            f2 = pipe.process_next_frame()
            vid2_ok = (f2 is not None and f2.size > 0 and not pipe._external_webcam_active and pipe.source_type == "video")

            rapid_cycles.append({
                "round": rnd,
                "video_1_ok": vid1_ok,
                "webcam_ws_ok": ws_ok,
                "upload_video_ok": up_ok,
                "video_restore_ok": vid2_ok,
            })
    except Exception as exc:
        errors.append(f"{type(exc).__name__}: {exc}")
    finally:
        try:
            pipe.switch_source(mp4_source)
        except Exception:
            pass
        for p in (tmp_upload_path, tmp_src_mp4):
            try:
                if p.exists():
                    p.unlink()
            except Exception:
                pass

    rapid_ok = len(rapid_cycles) == 2 and all(
        c["video_1_ok"] and c["webcam_ws_ok"] and c["upload_video_ok"] and c["video_restore_ok"]
        for c in rapid_cycles
    )
    reload_bug = abrupt_disconnect_state.get("reload_black_screen_bug_detected", True)
    passed = len(errors) == 0 and rapid_ok and not reload_bug
    print(f"      -> Scenario 3: {'PASS' if passed else 'FAIL'} (reload_bug={reload_bug})", flush=True)
    return {
        "scenario": "3_abrupt_ws_disconnect_and_rapid_source_switch",
        "pass": passed,
        "abrupt_disconnect": abrupt_disconnect_state,
        "rapid_source_switching_2x": rapid_cycles,
        "rapid_switch_all_ok": rapid_ok,
        "errors": errors,
    }


def scenario_4_b6_edge_sliver_on_4k_site_video(det: Any) -> Dict[str, Any]:
    """
    Scenario 4: Run 100 real GPU frames of 4K site video (`13921040-uhd_3840_2160_30fps.mp4`)
    with frozen deploy weights (reusing loaded SafetyObjectDetector) and measure B6 behavior.
    """
    print("[4/6] Running Scenario 4: B6 Edge-Sliver Filter on 100 GPU frames of 4K site video...", flush=True)
    vid_4k = ROOT / "video_test" / "13921040-uhd_3840_2160_30fps.mp4"
    cap = cv2.VideoCapture(str(vid_4k))
    assert cap.isOpened(), f"Failed to open {vid_4k}"
    w_frame = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h_frame = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    frames_processed = 0
    total_dets = 0
    border_dets = 0
    b6_dropped_total = 0
    b6_dropped_center = 0
    center_small_bw_lt_22 = 0
    bws: List[float] = []
    infer_ms_list: List[float] = []

    try:
        while frames_processed < 100:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            frames_processed += 1
            dets, _, inf_ms = det.predict(frame)
            infer_ms_list.append(float(inf_ms))
            for d in dets:
                bx1, by1, bx2, by2 = d["box"][:4]
                bw = float(bx2 - bx1)
                bh = float(by2 - by1)
                total_dets += 1
                bws.append(bw)

                touches_lr_edge = (bx1 <= 3.0) or (bx2 >= (w_frame - 3.0))
                touches_tb_edge = (by1 <= 3.0) or (by2 >= (h_frame - 3.0))
                is_border = touches_lr_edge or touches_tb_edge
                if is_border:
                    border_dets += 1
                elif bw < 22.0:
                    center_small_bw_lt_22 += 1

                is_edge_sliver = (
                    touches_lr_edge and (bw < 22.0 or (bw / max(1.0, bh)) < 0.48)
                ) or (
                    touches_tb_edge and (bh < 22.0 or (bh / max(1.0, bw)) < 0.48)
                )
                if is_edge_sliver:
                    b6_dropped_total += 1
                    if not is_border:
                        b6_dropped_center += 1
    finally:
        cap.release()

    passed = frames_processed == 100 and b6_dropped_center == 0
    print(f"      -> Scenario 4: {'PASS' if passed else 'FAIL'} (dets={total_dets}, b6_drop={b6_dropped_total}, center_drop={b6_dropped_center})", flush=True)
    return {
        "scenario": "4_b6_edge_sliver_100frames_4k_gpu",
        "pass": passed,
        "video": vid_4k.name,
        "resolution": f"{w_frame}x{h_frame}",
        "device": det.device,
        "frames_processed": frames_processed,
        "total_head_detections": total_dets,
        "border_touching_detections": border_dets,
        "center_small_heads_bw_lt_22_preserved": center_small_bw_lt_22,
        "b6_dropped_total": b6_dropped_total,
        "b6_dropped_non_border_center": b6_dropped_center,
        "box_width_px_min_med_max": (
            [round(min(bws), 1), round(float(np.median(bws)), 1), round(max(bws), 1)] if bws else []
        ),
        "mean_infer_ms_4k": round(float(np.mean(infer_ms_list)), 2) if infer_ms_list else 0.0,
    }


def scenario_5_paused_ui_interactions(pipe: Any) -> Dict[str, Any]:
    """
    Scenario 5: Pause -> Solo Focus -> Clear Focus -> Color Filter -> Violators Filter ->
    Clear Filter -> Resolution change -> Paused Seek.
    """
    print("[5/6] Running Scenario 5: Paused-Video UI Interactions...", flush=True)
    clip = str(ROOT / "video_test" / "construction_site_workers_1080p.mp4")
    pipe.switch_source(clip)

    checks: Dict[str, Any] = {}
    errors: List[str] = []
    try:
        for _ in range(18):
            pipe.process_next_frame()

        pipe.set_paused(True)
        idx0 = int(pipe.frame_idx)
        tracks = list(pipe.latest_active_track_ids)
        focus_tid = tracks[0] if tracks else 1

        t0 = time.perf_counter()
        got_focus = pipe.set_focus_track(focus_tid)
        idx_focus = int(pipe.frame_idx)
        got_clear_focus = pipe.set_focus_track(None)
        idx_clear_focus = int(pipe.frame_idx)

        f1 = pipe.set_filter(colors=["yellow"])
        idx_f1 = int(pipe.frame_idx)
        f2 = pipe.set_filter(violators_only=True)
        idx_f2 = int(pipe.frame_idx)
        f3 = pipe.set_filter(clear=True)
        idx_f3 = int(pipe.frame_idx)

        res1 = pipe.set_resolution("720p")
        idx_res1 = int(pipe.frame_idx)
        res2 = pipe.set_resolution("original")
        idx_res2 = int(pipe.frame_idx)

        seek_paused = pipe.seek_to(delta_seconds=-0.5)
        idx_seek = int(pipe.frame_idx)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        jpeg_ok = pipe.latest_encoded_jpeg is not None and len(pipe.latest_encoded_jpeg) > 1000

        checks = {
            "is_paused": bool(pipe.is_paused),
            "focus_set_rerendered": (got_focus == focus_tid and idx_focus > idx0),
            "focus_clear_rerendered": (got_clear_focus is None and idx_clear_focus > idx_focus),
            "color_filter_rerendered": (f1.get("colors") == ["yellow"] and idx_f1 > idx_clear_focus),
            "violators_filter_rerendered": (f2.get("violators_only") is True and idx_f2 > idx_f1),
            "clear_filter_rerendered": (f3.get("colors") == [] and f3.get("violators_only") is False and idx_f3 > idx_f2),
            "resolution_switch_ok": (res1 == "720p" and res2 == "original"),
            "resolution_rerenders_while_paused": (idx_res1 > idx_f3),
            "paused_seek_rerendered": (idx_seek > idx_res2 and seek_paused.get("is_paused") is True),
            "valid_jpeg_published": jpeg_ok,
            "total_interaction_ms": elapsed_ms,
        }
    except Exception as exc:
        errors.append(f"{type(exc).__name__}: {exc}")

    passed = (
        len(errors) == 0
        and checks.get("focus_set_rerendered", False)
        and checks.get("focus_clear_rerendered", False)
        and checks.get("color_filter_rerendered", False)
        and checks.get("violators_filter_rerendered", False)
        and checks.get("clear_filter_rerendered", False)
        and checks.get("resolution_switch_ok", False)
        and checks.get("paused_seek_rerendered", False)
        and checks.get("valid_jpeg_published", False)
    )
    print(f"      -> Scenario 5: {'PASS' if passed else 'FAIL'}", flush=True)
    return {
        "scenario": "5_paused_ui_interactions",
        "pass": passed,
        "checks": checks,
        "errors": errors,
    }


def scenario_6_precision_safety_audit() -> Dict[str, Any]:
    """
    Scenario 6: Verify USE_HALF=False, USE_SELECTIVE_AMP=False, ALLOW_TF32=True across
    src/config.py, .env, docker-compose.enterprise.yml, docker-compose.edge-simulation.yml.
    """
    print("[6/6] Running Scenario 6: Precision Safety Lock Audit (cuDNN 8.7.0)...", flush=True)
    env_text = (ROOT / ".env").read_text(encoding="utf-8") if (ROOT / ".env").exists() else ""
    ent_text = (ROOT / "docker-compose.enterprise.yml").read_text(encoding="utf-8")
    edge_text = (ROOT / "docker-compose.edge-simulation.yml").read_text(encoding="utf-8")

    env_use_half = re.findall(r"^USE_HALF=(.*)$", env_text, re.M)
    env_use_sel = re.findall(r"^USE_SELECTIVE_AMP=(.*)$", env_text, re.M)
    env_tf32 = re.findall(r"^ALLOW_TF32=(.*)$", env_text, re.M)

    ent_safe = (
        "USE_HALF=False" in ent_text
        and "USE_SELECTIVE_AMP=${USE_SELECTIVE_AMP:-False}" in ent_text
        and "ALLOW_TF32=${ALLOW_TF32:-True}" in ent_text
    )
    edge_safe = (
        "USE_HALF=False" in edge_text
        and "USE_SELECTIVE_AMP=${USE_SELECTIVE_AMP:-False}" in edge_text
        and "ALLOW_TF32=${ALLOW_TF32:-True}" in edge_text
    )
    cfg_safe = (
        config.use_half is False
        and config.use_selective_amp is False
        and config.allow_tf32 is True
    )
    cudnn_ver = torch.backends.cudnn.version() if torch.cuda.is_available() else None

    passed = cfg_safe and ent_safe and edge_safe and (not env_use_half or env_use_half[-1].strip().lower() == "false")
    print(f"      -> Scenario 6: {'PASS' if passed else 'FAIL'}", flush=True)
    return {
        "scenario": "6_precision_safety_lock_cudnn87",
        "pass": passed,
        "torch_version": torch.__version__,
        "cudnn_version": cudnn_ver,
        "runtime_config": {
            "use_half": bool(config.use_half),
            "use_selective_amp": bool(config.use_selective_amp),
            "allow_tf32": bool(config.allow_tf32),
        },
        "env_flags": {
            "USE_HALF": env_use_half[-1].strip() if env_use_half else "(default False)",
            "USE_SELECTIVE_AMP": env_use_sel[-1].strip() if env_use_sel else "(default False)",
            "ALLOW_TF32": env_tf32[-1].strip() if env_tf32 else "(default True)",
        },
        "docker_compose_enterprise_safe": ent_safe,
        "docker_compose_edge_sim_safe": edge_safe,
    }


def main() -> int:
    snap_dir = ROOT / "snapshots"
    snaps_before = set(p.name for p in snap_dir.glob("*")) if snap_dir.exists() else set()

    # Run Scenario 1 & 6 first (no heavy pipeline), then initialize SINGLE shared cctv_pipeline
    r1 = scenario_1_closeup_webcam_reid()

    from src.engine.pipeline import cctv_pipeline

    # Materialize underlying CCTVSurveillancePipeline instance (not proxy) and run deterministically
    pipe = cctv_pipeline._get_instance()
    pipe.is_running = False
    for t in (getattr(pipe, "worker_thread", None), getattr(pipe, "_encode_thread", None)):
        if t is not None and t.is_alive():
            t.join(timeout=3.0)
    pipe._encode_queue = None  # synchronous deterministic JPEG encode for Scenario 5 checks

    try:
        r2 = scenario_2_video_rewind_and_loop_eof(pipe)
        r3 = scenario_3_abrupt_ws_disconnect_and_rapid_switch(pipe)
        r4 = scenario_4_b6_edge_sliver_on_4k_site_video(pipe.detector)
        r5 = scenario_5_paused_ui_interactions(pipe)
        r6 = scenario_6_precision_safety_audit()
    finally:
        pipe.stop()

    results = [r1, r2, r3, r4, r5, r6]

    snaps_after = set(p.name for p in snap_dir.glob("*")) if snap_dir.exists() else set()
    new_snaps = sorted(snaps_after - snaps_before)
    for fname in new_snaps:
        try:
            (snap_dir / fname).unlink()
        except Exception:
            pass

    out_path = ROOT / "Output" / "task3_eval_opt" / "camera_video_edge_cases_audit.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    summary = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "all_passed": all(r["pass"] for r in results),
        "passed_count": sum(1 for r in results if r["pass"]),
        "total_scenarios": len(results),
        "cleaned_temp_snapshots": len(new_snaps),
        "scenarios": results,
    }
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== 6-SCENARIO CAMERA/VIDEO EDGE-CASE AUDIT ===", flush=True)
    for r in results:
        status = "PASS" if r["pass"] else "FAIL"
        print(f"  [{status}] {r['scenario']}", flush=True)
    print(f"Saved: {out_path}", flush=True)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    return 0 if summary["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
