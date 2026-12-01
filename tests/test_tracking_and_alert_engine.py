"""
tests/test_tracking_and_alert_engine.py
=======================================
Comprehensive unit and integration test suite for:
1. Kalman Filter & ByteTrack MOT Engine (Low-confidence association, ID persistence across occlusion).
2. Spatial Relational Safety Engine (Helmet color extraction, vest association, debouncing).
3. Telegram & Zalo Alert Dispatchers.
4. FastAPI CCTV Surveillance Endpoints.
"""

from __future__ import annotations
import pytest
import numpy as np
from pathlib import Path
from fastapi.testclient import TestClient

from src.engine.kalman_tracker import KalmanFilter
from src.engine.bytetrack import BYTETracker, STrack
from src.engine.spatial_safety import SpatialSafetyEngine, bbox_iou
from src.alerting.telegram_bot import TelegramAlertBot
from src.alerting.zalo_bot import ZaloAlertBot
from src.web.app import app


# ==============================================================================
# 1. Kalman Filter Tests
# ==============================================================================
def test_kalman_filter_init_predict_update():
    kf = KalmanFilter()
    measurement = np.array([100.0, 200.0, 0.5, 80.0], dtype=np.float32)
    mean, cov = kf.initiate(measurement)

    assert mean.shape == (8,)
    assert cov.shape == (8, 8)
    assert np.allclose(mean[:4], measurement)

    # Predict
    pred_mean, pred_cov = kf.predict(mean, cov)
    assert pred_mean.shape == (8,)
    assert np.all(np.diag(pred_cov) > 0)

    # Update with slightly shifted measurement (worker moved 2 pixels)
    meas2 = np.array([102.0, 201.0, 0.5, 80.0], dtype=np.float32)
    upd_mean, upd_cov = kf.update(pred_mean, pred_cov, meas2)
    assert upd_mean.shape == (8,)
    # Center should be shifted towards new measurement
    assert upd_mean[0] > 100.0


# ==============================================================================
# 2. ByteTrack MOT Tests (Persistent ID & Occlusion Handling)
# ==============================================================================
def test_bytetrack_id_persistence_and_occlusion():
    tracker = BYTETracker(track_thresh=0.45, track_low_thresh=0.15, track_buffer=30)
    tracker.reset()

    # Frame 1: Worker appears at [100, 100, 150, 250] with high score 0.90
    det_f1 = np.array([[100.0, 100.0, 150.0, 250.0, 0.90, 0]], dtype=np.float32)
    tracks_f1 = tracker.update(det_f1)
    assert len(tracks_f1) == 1
    worker_id = tracks_f1[0].track_id
    assert worker_id > 0

    # Frame 2: Worker moves slightly to [104, 102, 154, 252] with score 0.88
    det_f2 = np.array([[104.0, 102.0, 154.0, 252.0, 0.88, 0]], dtype=np.float32)
    tracks_f2 = tracker.update(det_f2)
    assert len(tracks_f2) == 1
    assert tracks_f2[0].track_id == worker_id  # SAME ID!

    # Frames 3..5: Simulated Occlusion (worker walks behind beam -> 0 detections)
    for _ in range(3):
        empty_tracks = tracker.update(np.empty((0, 6), dtype=np.float32))
        assert len(empty_tracks) == 0

    # Frame 6: Worker re-emerges near predicted location [116, 108, 166, 258]
    # Even with lower confidence (0.40, below track_thresh 0.45), ByteTrack second-stage association recovers it!
    det_f6 = np.array([[116.0, 108.0, 166.0, 258.0, 0.40, 0]], dtype=np.float32)
    tracks_f6 = tracker.update(det_f6)
    assert len(tracks_f6) == 1
    assert tracks_f6[0].track_id == worker_id  # EXACT SAME ID PERSISTED!


# ==============================================================================
# 3. Spatial Relational Safety Engine Tests
# ==============================================================================
def test_spatial_safety_compliance_and_debouncing():
    engine = SpatialSafetyEngine(consecutive_frames_thresh=3, cooldown_seconds=5.0)

    # Mock Tracklet at [100, 100, 200, 300] (w=100, h=200)
    # Head box: [100, 100, 200, 170]
    # Torso box: [100, 130, 200, 250]
    track = STrack(STrack.tlbr_to_tlwh(np.array([100.0, 100.0, 200.0, 300.0])), score=0.92, cls_id=0)
    track.track_id = 42
    track.is_activated = True

    dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)

    # Case A: Fully Compliant Worker (Has Blue Helmet & Vest)
    compliant_detections = [
        {"box": [120.0, 105.0, 180.0, 160.0], "cls": 2, "name": "blue_helmet", "conf": 0.89},  # Head box
        {"box": [110.0, 140.0, 190.0, 240.0], "cls": 1, "name": "safety_vest", "conf": 0.94},  # Torso box
    ]
    reports_a, alerts_a = engine.evaluate_frame([track], compliant_detections, dummy_frame)
    assert len(reports_a) == 1
    assert reports_a[0]["status"] == "COMPLIANT"
    assert reports_a[0]["has_helmet"] is True
    assert reports_a[0]["helmet_color"] == "blue"
    assert reports_a[0]["has_safety_vest"] is True
    assert len(alerts_a) == 0  # No alert

    # Case B: Violation - Missing Helmet & Vest (Frames 1..2 under debounce threshold)
    violation_detections: list = []  # No helmet, no vest
    reports_b1, alerts_b1 = engine.evaluate_frame([track], violation_detections, dummy_frame)
    assert reports_b1[0]["status"] == "VIOLATION"
    assert len(alerts_b1) == 0  # Streak is 1 < 3, NO alert yet (debounced!)

    reports_b2, alerts_b2 = engine.evaluate_frame([track], violation_detections, dummy_frame)
    assert len(alerts_b2) == 0  # Streak is 2 < 3, NO alert yet

    # Frame 3: Streak reaches 3 -> ALERT FIRES!
    reports_b3, alerts_b3 = engine.evaluate_frame([track], violation_detections, dummy_frame)
    assert len(alerts_b3) == 1
    alert = alerts_b3[0]
    assert alert["worker_id"] == 42
    assert "MISSING_SAFETY_HELMET" in alert["violations"]
    assert "MISSING_SAFETY_VEST" in alert["violations"]
    assert Path(alert["snapshot_path"]).exists()  # Snapshot was generated!
    assert Path(alert["crop_path"]).exists()      # Person crop was generated!

    # Frame 4: Next immediate frame within cooldown -> NO duplicate alert!
    reports_b4, alerts_b4 = engine.evaluate_frame([track], violation_detections, dummy_frame)
    assert len(alerts_b4) == 0  # Suppressed by cooldown!


def test_negative_labels_suppression_and_crossing_tracks():
    # 1. Test negative label suppression
    engine = SpatialSafetyEngine(consecutive_frames_thresh=1)
    track = STrack(STrack.tlbr_to_tlwh(np.array([100.0, 100.0, 200.0, 300.0])), score=0.90, cls_id=0)
    track.track_id = 77
    dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)

    # Detections include an explicit 'no_helmet' and 'no_vest'
    neg_detections = [
        {"box": [110.0, 105.0, 190.0, 160.0], "cls": 7, "name": "no_helmet", "conf": 0.88},
        {"box": [110.0, 140.0, 190.0, 240.0], "cls": 8, "name": "no_vest", "conf": 0.85},
    ]
    reports, alerts = engine.evaluate_frame([track], neg_detections, dummy_frame)
    assert len(reports) == 1
    assert reports[0]["status"] == "VIOLATION"
    assert reports[0]["has_helmet"] is False
    assert reports[0]["has_safety_vest"] is False
    assert "MISSING_SAFETY_HELMET" in reports[0]["violations"]
    assert "MISSING_SAFETY_VEST" in reports[0]["violations"]

    # 2. Test two workers crossing trajectories with realistic continuous movement
    tracker = BYTETracker(track_thresh=0.45, track_low_thresh=0.15, track_buffer=30)
    tracker.reset()

    # Track 1 moves left-to-right (100 -> 160). Track 2 moves right-to-left (160 -> 100)
    for step in range(11):
        x1 = 100.0 + step * 6.0
        x2 = 160.0 - step * 6.0
        frame_dets = np.array([
            [x1, 100.0, x1 + 50.0, 250.0, 0.90, 0],
            [x2, 100.0, x2 + 50.0, 250.0, 0.90, 0],
        ], dtype=np.float32)
        active_t = tracker.update(frame_dets)
        assert len(active_t) == 2
        ids = {tr.track_id for tr in active_t}
        assert ids == {1, 2}  # Both worker IDs persisted through the crossing!


# ==============================================================================
# 4. Telegram & Zalo Bot Dispatcher Tests
# ==============================================================================
def test_telegram_and_zalo_bot_connectivity(monkeypatch):
    class _FakeResp:
        def __init__(self, status_code, payload):
            self.status_code = status_code
            self._payload = payload

        def json(self):
            return self._payload

    def _fake_tg_get(url, timeout=5.0):
        assert url == "https://api.telegram.org/bottest_tg_token/getMe"
        return _FakeResp(200, {"ok": True, "result": {"username": "safety_helmet_cctv_bot"}})

    def _fake_zalo_post(url, timeout=5.0):
        assert url == "https://bot-api.zaloplatforms.com/bottest_zalo_token/getMe"
        return _FakeResp(200, {"ok": True, "result": {"display_name": "Bot safety helmet CCTV"}})

    # Test Telegram getMe ping (mocked to keep tests hermetic & secret-free)
    monkeypatch.setattr("src.alerting.telegram_bot.requests.get", _fake_tg_get)
    tg = TelegramAlertBot(token="test_tg_token")
    ok, res = tg.test_connection()
    assert ok is True
    assert res.get("username") == "safety_helmet_cctv_bot"

    # Test Zalo getMe ping (POST per Zalo Bot Platform API)
    monkeypatch.setattr("src.alerting.zalo_bot.requests.post", _fake_zalo_post)
    zalo = ZaloAlertBot(token="test_zalo_token")
    z_ok, z_res = zalo.test_connection()
    assert z_ok is True
    assert z_res.get("display_name") == "Bot safety helmet CCTV"

    # Verify HTTP failure handling
    monkeypatch.setattr(
        "src.alerting.telegram_bot.requests.get",
        lambda url, timeout=5.0: _FakeResp(401, {"ok": False, "description": "Unauthorized"}),
    )
    bad_ok, bad_res = tg.test_connection()
    assert bad_ok is False
    assert bad_res.get("code") == 401


# ==============================================================================
# 5. FastAPI Endpoints Integration Tests
# ==============================================================================
def test_fastapi_web_endpoints():
    client = TestClient(app)

    # 1. Dashboard Root
    r_root = client.get("/")
    assert r_root.status_code == 200
    assert "INDUSTRIAL CCTV SURVEILLANCE" in r_root.text

    # 2. System Status API
    r_status = client.get("/api/status")
    assert r_status.status_code == 200
    status_data = r_status.json()
    assert status_data["status"] == "online"
    assert "device" in status_data

    # 3. Telemetry Metrics API
    r_metrics = client.get("/api/metrics")
    assert r_metrics.status_code == 200
    metrics = r_metrics.json()
    assert "fps" in metrics
    assert "compliance_rate" in metrics
    assert "workers_count" in metrics

    # 4. Alerts API
    r_alerts = client.get("/api/alerts")
    assert r_alerts.status_code == 200
    assert isinstance(r_alerts.json(), list)

    # 5. Settings Update API
    r_set = client.post("/api/settings", json={"conf_threshold": 0.30, "consecutive_violation_frames": 10})
    assert r_set.status_code == 200
    assert r_set.json()["config"]["conf_threshold"] == 0.30

    # 6. Zalo Chat Discovery Endpoint
    r_zalo = client.get("/api/zalo/discover_chat_id")
    assert r_zalo.status_code == 200
    assert "found" in r_zalo.json()


def test_temporal_majority_voting_and_grace_period():
    # Test STrack majority voting
    track = STrack(np.array([100, 100, 50, 100], dtype=np.float32), score=0.90)
    assert track.stable_helmet_color is None

    # Simulate flickering colors: mostly white with occasional yellow/None noise
    colors = ["white", "white", "yellow", "white", None, "white", "white"]
    for c in colors:
        track.color_history.append(c)
    assert track.stable_helmet_color == "white"

    # Test unconfirmed track grace period
    tracker = BYTETracker(track_thresh=0.45, track_low_thresh=0.15, track_buffer=30)
    tracker.reset()

    # Frame 1: Worker appears
    det = np.array([[100.0, 100.0, 150.0, 250.0, 0.90, 0]], dtype=np.float32)
    tracks = tracker.update(det)
    assert len(tracks) == 1
    w_id = tracks[0].track_id

    # Frame 2: 1-frame dip (empty detections) - should not destroy unconfirmed track
    tracker.update(np.empty((0, 6), dtype=np.float32))

    # Frame 3: Worker re-appears at same location
    det3 = np.array([[101.0, 100.0, 151.0, 250.0, 0.90, 0]], dtype=np.float32)
    tracks3 = tracker.update(det3)
    assert len(tracks3) == 1
    assert tracks3[0].track_id == w_id


def test_spatial_centroid_debouncing():
    engine = SpatialSafetyEngine(consecutive_frames_thresh=1, cooldown_seconds=10.0)
    engine.reset()

    dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)

    # Worker A at (100, 100, 200, 300) violates safety
    track_a = STrack(STrack.tlbr_to_tlwh(np.array([100.0, 100.0, 200.0, 300.0])), score=0.90, cls_id=0)
    track_a.track_id = 10
    track_a.is_activated = True

    _, alerts_1 = engine.evaluate_frame([track_a], [], dummy_frame)
    assert len(alerts_1) == 1  # Alert fired

    # Track A drops, new Track B appears at almost the exact same location (102, 101, 202, 301)
    track_b = STrack(STrack.tlbr_to_tlwh(np.array([102.0, 101.0, 202.0, 301.0])), score=0.90, cls_id=0)
    track_b.track_id = 99  # New ID
    track_b.is_activated = True

    _, alerts_2 = engine.evaluate_frame([track_b], [], dummy_frame)
    assert len(alerts_2) == 0  # SUPPRESSED by spatial centroid debouncing!


def test_kalman_height_velocity_damping():
    kf = KalmanFilter()
    mean, cov = kf.initiate(np.array([500.0, 500.0, 0.4, 200.0], dtype=np.float32))

    # Simulate an abrupt measurement jump in height (e.g. from 200 to 400)
    meas_jump = np.array([500.0, 500.0, 0.2, 400.0], dtype=np.float32)
    upd_mean, upd_cov = kf.update(mean, cov, meas_jump)

    # Height velocity |v_h| (upd_mean[7]) must be damped to <= 0.15 * h
    h = max(1.0, float(upd_mean[3]))
    assert abs(upd_mean[7]) <= 0.15 * h + 1e-4

    # Predict step must also respect damping
    pred_mean, pred_cov = kf.predict(upd_mean, upd_cov)
    h_pred = max(1.0, float(pred_mean[3]))
    assert abs(pred_mean[7]) <= 0.15 * h_pred + 1e-4


def test_bytetrack_centroid_distance_fallback():
    tracker = BYTETracker(track_thresh=0.45, track_low_thresh=0.15, track_buffer=30)
    tracker.reset()

    # Frame 1: Worker standing upright
    det1 = np.array([[500.0, 300.0, 600.0, 600.0, 0.90, 0]], dtype=np.float32)
    tracks1 = tracker.update(det1)
    assert len(tracks1) == 1
    w_id = tracks1[0].track_id

    # Frame 2: Worker bends over (low full IoU distance > 0.70, but upper-body overlap >= 0.20 and small centroid shift)
    det2 = np.array([[510.0, 290.0, 610.0, 400.0, 0.88, 0]], dtype=np.float32)
    tracks2 = tracker.update(det2)
    assert len(tracks2) == 1
    assert tracks2[0].track_id == w_id  # ID PRESERVED via centroid fallback!


def test_tracklet_maturity_requirement():
    # With min_tracklet_len = 15, violation alerts must NOT trigger until tracklet is mature
    engine = SpatialSafetyEngine(consecutive_frames_thresh=3, cooldown_seconds=10.0, min_tracklet_len=15)
    dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)

    track = STrack(STrack.tlbr_to_tlwh(np.array([100.0, 100.0, 200.0, 300.0])), score=0.90, cls_id=0)
    track.track_id = 88
    track.is_activated = True
    track.tracklet_len = 5  # Immature tracklet (< 15)

    # 4 consecutive violation frames
    for _ in range(4):
        reports, alerts = engine.evaluate_frame([track], [], dummy_frame)
        assert len(alerts) == 0  # SUPPRESSED due to tracklet maturity requirement!

    # Now simulate mature tracklet
    track.tracklet_len = 16
    reports, alerts = engine.evaluate_frame([track], [], dummy_frame)
    assert len(alerts) == 1  # Fired once mature!


def test_bytetrack_grace_period_rendering():
    tracker = BYTETracker(track_thresh=0.45, track_low_thresh=0.15, track_buffer=30, grace_period=2)
    tracker.reset()

    # Frame 1: Worker detected
    det1 = np.array([[100.0, 100.0, 150.0, 250.0, 0.90, 0]], dtype=np.float32)
    tracks1 = tracker.update(det1)
    assert len(tracks1) == 1
    assert tracks1[0].is_predicted is False
    w_id = tracks1[0].track_id

    # Frame 2: 1-frame detection dip (empty)
    tracks2 = tracker.update(np.empty((0, 6), dtype=np.float32))
    assert len(tracks2) == 1
    assert tracks2[0].track_id == w_id
    assert tracks2[0].is_predicted is True  # Preserved in grace period!

    # Frame 3: 2nd frame dip
    tracks3 = tracker.update(np.empty((0, 6), dtype=np.float32))
    assert len(tracks3) == 1
    assert tracks3[0].track_id == w_id
    assert tracks3[0].is_predicted is True

    # Frame 4: 3rd frame dip (exceeds grace period of 2)
    tracks4 = tracker.update(np.empty((0, 6), dtype=np.float32))
    assert len(tracks4) == 0  # Dropped from active output


def test_api_switch_model_hot_swap():
    """Verify POST /api/switch_model dynamically hot-swaps models, alters taxonomy mode, and handles missing files."""
    client = TestClient(app)

    # 1. Test invalid model path returns 400
    res_bad = client.post("/api/switch_model", json={"model_path": "non_existent_weights.pt"})
    assert res_bad.status_code == 400
    assert "Failed to load model" in res_bad.json()["detail"]

    # 2. Hot-swap to GDUT 5-Class Helmet-Only Model (when local weights exist)
    gdut_path = "Output/GDUT_Bộ số 1_stage2-full-train-run-a6/deploy_weights/rep_yolo11s_gdut_a6_deploy.pt"
    chv7_path = "Output/kaggle_results/hannhu40022_warmstart_ablations/rep_yolo11s_chv7_best_deploy.pt"
    if Path(gdut_path).exists() and Path(chv7_path).exists():
        res_gdut = client.post("/api/switch_model", json={"model_path": gdut_path})
        assert res_gdut.status_code == 200
        data_gdut = res_gdut.json()
        assert data_gdut["status"] == "success"
        assert data_gdut["is_helmet_only"] is True
        assert "none" in data_gdut["classes"].values()

        # 3. Hot-swap back to Champion 7-Class Person + PPE Relational Model
        res_chv7 = client.post("/api/switch_model", json={"model_path": chv7_path})
        assert res_chv7.status_code == 200
        data_chv7 = res_chv7.json()
        assert data_chv7["status"] == "success"
        assert data_chv7["is_helmet_only"] is False
        assert "person" in data_chv7["classes"].values()


def test_zalo_discover_single_dict_webhook_recovery_and_fallback(monkeypatch, tmp_path):
    """Verify official Zalo Bot Platform single-dict getUpdates, webhook conflict retry, and sendPhoto->sendMessage fallback."""
    from src.config import config

    saved_env = {}
    monkeypatch.setattr("src.alerting.zalo_bot.update_env_file", lambda d: saved_env.update(d) or True)
    monkeypatch.setattr(config, "zalo_chat_id", "")
    monkeypatch.setattr(config, "zalo_webhook_url", "")

    class _FakeResp:
        def __init__(self, status_code, payload):
            self.status_code = status_code
            self._payload = payload
            self.content = b"{}"
            self.text = str(payload)

        def json(self):
            return self._payload

    calls = []

    def _fake_post_webhook_then_dict(url, json=None, data=None, files=None, timeout=5.0):
        calls.append((url, json))
        if url.endswith("/getUpdates") and len([c for c in calls if c[0].endswith("/getUpdates")]) == 1:
            return _FakeResp(200, {"ok": False, "error_code": 409, "description": "Conflict: webhook is active"})
        if url.endswith("/deleteWebhook"):
            return _FakeResp(200, {"ok": True, "result": True})
        if url.endswith("/getUpdates"):
            assert json == {"timeout": "2"}
            return _FakeResp(
                200,
                {
                    "ok": True,
                    "result": {
                        "event_name": "message.text.received",
                        "message": {
                            "chat": {"id": "6ede9afa66b88fe6d6a9", "chat_type": "PRIVATE"},
                            "from": {"id": "6ede9afa66b88fe6d6a9"},
                            "text": "hi",
                        },
                    },
                },
            )
        return _FakeResp(404, {"ok": False})

    monkeypatch.setattr("src.alerting.zalo_bot.requests.post", _fake_post_webhook_then_dict)
    bot = ZaloAlertBot(token="dummy_zalo_tok", chat_id="", webhook_url="")
    cid, msg = bot.discover_latest_chat_id_detailed(poll_timeout=2)
    assert cid == "6ede9afa66b88fe6d6a9"
    assert saved_env.get("ZALO_CHAT_ID") == "6ede9afa66b88fe6d6a9"
    assert any(u.endswith("/deleteWebhook") for u, _ in calls)
    assert "6ede9afa66b88fe6d6a9" in msg

    # Test 408 empty timeout guidance
    monkeypatch.setattr(
        "src.alerting.zalo_bot.requests.post",
        lambda url, json=None, timeout=5.0: _FakeResp(200, {"ok": False, "error_code": 408, "description": "Request timeout"}),
    )
    bot_empty = ZaloAlertBot(token="dummy_zalo_tok", chat_id="", webhook_url="")
    monkeypatch.setattr(config, "zalo_chat_id", "")
    cid_none, guide_msg = bot_empty.discover_latest_chat_id_detailed(poll_timeout=1)
    assert cid_none is None
    assert "Send 'hi' to Bot safety helmet CCTV" in guide_msg

    # Test Ping (allow_local_fallback=False) fails explicitly when chat_id is empty
    ok_ping, ping_msg = bot_empty.send_message("ping", allow_local_fallback=False)
    assert ok_ping is False
    assert "empty" in ping_msg.lower()

    # Test dispatch_alert falls back from sendPhoto failure to sendMessage text alert
    snap = tmp_path / "snap.jpg"
    snap.write_bytes(b"\xff\xd8\xff\xe0dummy")
    sent_endpoints = []

    def _fake_post_fallback(url, json=None, data=None, files=None, timeout=5.0):
        sent_endpoints.append(url.rsplit("/", 1)[-1])
        if url.endswith("/sendPhoto"):
            return _FakeResp(400, {"ok": False, "error_code": 400, "description": "Invalid photo URL"})
        if url.endswith("/sendMessage"):
            assert json["chat_id"] == "6ede9afa66b88fe6d6a9"
            assert "AEGIS-VMS ALERT" in json["text"]
            return _FakeResp(200, {"ok": True, "result": {"message_id": "m1"}})
        return _FakeResp(404, {"ok": False})

    monkeypatch.setattr("src.alerting.zalo_bot.requests.post", _fake_post_fallback)
    bot_live = ZaloAlertBot(token="dummy_zalo_tok", chat_id="6ede9afa66b88fe6d6a9", webhook_url="")
    ok_disp, disp_msg = bot_live.dispatch_alert(
        {
            "camera_id": "CAM-01",
            "timestamp": "2026-11-30 21:55:00",
            "worker_id": 1,
            "confidence": 0.91,
            "violations": ["MISSING_SAFETY_HELMET"],
            "has_helmet": False,
            "snapshot_path": str(snap),
            "violation_duration_frames": 10,
        }
    )
    assert ok_disp is True
    assert sent_endpoints == ["sendPhoto", "sendMessage"]
    assert "sent successfully" in disp_msg.lower()


def test_settings_alert_channels_masking_and_zalo_ui(monkeypatch):
    """Verify /api/settings, /api/status alert_channels masking, strict test-zalo failure, and clean webcam/Zalo UI."""
    from src.config import config
    from src.alerting.alert_manager import alert_manager

    monkeypatch.setattr(config, "zalo_chat_id", "")
    monkeypatch.setattr(config, "zalo_webhook_url", "")
    monkeypatch.setattr(alert_manager.zalo, "chat_id", "")
    monkeypatch.setattr(alert_manager.zalo, "webhook_url", "")
    monkeypatch.setattr(alert_manager.zalo, "discover_latest_chat_id", lambda poll_timeout=1: None)

    client = TestClient(app)

    r_cfg = client.get("/api/settings")
    assert r_cfg.status_code == 200
    body = r_cfg.json()
    assert "alert_channels" in body
    assert body["alert_channels"]["zalo_chat_id_set"] is False
    assert body["alert_channels"]["zalo_chat_id_masked"] == ""

    r_status = client.get("/api/status")
    assert r_status.status_code == 200
    assert "alert_channels" in r_status.json()

    r_ping = client.post("/api/alerts/test-zalo", json={})
    assert r_ping.status_code == 200
    assert r_ping.json()["success"] is False
    assert "empty" in r_ping.json()["message"].lower()

    html = Path("src/web/templates/dashboard.html").read_text(encoding="utf-8")
    # Reverted webcam dropdowns back to clean baseline (640x480, 1280x720, 1920x1080; 10-30 FPS)
    assert 'value="640x480"' in html
    assert 'value="1280x720"' in html
    assert 'value="1920x1080"' in html
    assert 'value="2560x1440"' not in html
    assert 'value="3840x2160"' not in html
    assert 'value="60">60 FPS' not in html
    assert "onWebcamResolutionChange()" not in html
    # Zalo Discover + Settings UI preserved 100%
    assert "discoverZaloChatId()" in html
    assert "discoverTelegramChatId()" in html
    assert "Not configured (empty)" in html
    assert "Configured in .env" not in html
    assert "const maxSide = 640;" in html
    assert "STATE.webcamReqSeq" in html
    assert "/api/zalo/discover_chat_id?timeout=${listenSec}" in html
    assert "Keep Webhook URL empty" in html


def test_zalo_live_listen_timeout_diagnostics_and_recursive_extraction(monkeypatch):
    """Verify recursive ID extraction, interactive timeout query param, background yield, and diagnostics."""
    from src.config import config
    from src.alerting.zalo_bot import _extract_chat_id_from_result, ZaloAlertBot
    from src.alerting.alert_manager import alert_manager

    monkeypatch.delenv("ZALO_CHAT_ID", raising=False)
    monkeypatch.delenv("ZALO_WEBHOOK_URL", raising=False)
    monkeypatch.setattr(config, "zalo_chat_id", "")
    monkeypatch.setattr(config, "zalo_webhook_url", "")

    # 1. Recursive fallback extracts sender/user/nested data IDs while ignoring message_id / bot_id
    assert _extract_chat_id_from_result({"message_id": "msg_999", "bot_id": "bot_1", "data": {"sender": {"id": "user_abc123"}}}) == "user_abc123"
    assert _extract_chat_id_from_result([{"event_name": "user_send_text", "user_id": "u_778899"}]) == "u_778899"
    assert _extract_chat_id_from_result({"message_id": "only_msg_id", "bot_id": "only_bot_id"}) is None

    # 2. Background discover yields immediately when interactive live-listen is active
    bot = ZaloAlertBot(token="dummy_tok", chat_id="", webhook_url="")
    bot._interactive_discover_event.set()
    assert bot.discover_latest_chat_id(poll_timeout=1) is None
    bot._interactive_discover_event.clear()

    # 3. FastAPI /api/zalo/discover_chat_id?timeout=15 passes clamped timeout + interactive=True and returns diagnostics
    seen_args = {}

    def _fake_discover(poll_timeout=2, interactive=False):
        seen_args["poll_timeout"] = poll_timeout
        seen_args["interactive"] = interactive
        alert_manager.zalo.last_discover_diagnostics = {
            "bot_name": "Bot safety helmet CCTV",
            "poll_timeout_sec": poll_timeout,
            "http_status": 200,
            "ok": False,
            "error_code": 408,
            "description": "Request timeout",
            "result_keys": [],
        }
        return None, "No message arrived during the 15s listen window. Click Discover FIRST, then Send 'hi' to Bot safety helmet CCTV on Zalo while listening."

    monkeypatch.setattr(alert_manager.zalo, "discover_latest_chat_id_detailed", _fake_discover)
    client = TestClient(app)
    r = client.get("/api/zalo/discover_chat_id?timeout=15")
    assert r.status_code == 200
    body = r.json()
    assert seen_args == {"poll_timeout": 15, "interactive": True}
    assert body["found"] is False
    assert body["diagnostics"]["bot_name"] == "Bot safety helmet CCTV"
    assert body["diagnostics"]["error_code"] == 408
    assert body["diagnostics"]["poll_timeout_sec"] == 15



