# UAT (User Acceptance Test) & SUS Protocol: AEGIS-CCTV Edge VMS v3.0

> **Field Trial Status:** **Pending Field Trial** (UAT questionnaire and System Usability Scale scores have not yet been collected from external safety officers; this document defines the evaluation protocol and scoring formula without synthetic scores).

## 1. System Usability Scale (SUS) Questionnaire (10 Items, 5-Point Likert)
Score each item from 1 (Strongly Disagree) to 5 (Strongly Agree):
1. I think that I would like to use the AEGIS-CCTV VMS Safety Suite frequently for site monitoring.
2. I found the system unnecessarily complex.
3. I thought the dashboard was easy to use.
4. I think that I would need the support of a technical person to be able to use this system.
5. I found the various functions (Live Stream, Image Audit, Solo Focus Lock, C960 Binary Webcam, Alert Feedback, Runtime & SLA) well integrated.
6. I thought there was too much inconsistency in this system.
7. I would imagine that most safety officers would learn to use this system very quickly.
8. I found the system very cumbersome to use.
9. I felt very confident using the system to verify helmet/color-role compliance.
10. I needed to learn a lot of things before I could get going with this system.

**SUS Calculation Formula:**
- Odd items ($1,3,5,7,9$): contribution $= \text{score} - 1$
- Even items ($2,4,6,8,10$): contribution $= 5 - \text{score}$
- Total SUS Score $= 2.5 \times \sum_{i=1}^{10} \text{contribution}_i \in [0, 100]$ (Industry acceptability threshold $\ge 68.0$; Excellent $\ge 80.3$; Status: **Pending Field Trial**).

## 2. Operational Evaluation Scenarios (Recommended $N \ge 10$ Evaluators)
- **Scenario A (GDUT-HWD 5-Class & Role Policy):** Switch input video clip or start the USB C960 Ultra Binary WebSocket stream, verify active personnel count, 4-color site role hierarchy (`white=PM/ENG`, `yellow=WORKER`, `blue=SUP/MEP`, `red=HSE`), and bare-head (`none`) violation alert within 10 seconds.
- **Scenario B (Head-Anchored Re-ID, Enroll & Solo Focus):** Click a tracked person directly on the live monitor (`getRenderedMediaRect` box) or press `[Focus]` / `[Enroll]` in the Personnel Registry, verify Solo Focus lock and exit/re-entry ID preservation after helmet removal (`Prior Helmet -> Bare Head`), and export records via `[Export CSV]`.
- **Scenario C (HITL Incident Audit & Evidence DB):** Inspect an Incident Evidence Snapshot, click `Confirm` / `False Pos` / `Edit Label` (5-class modal selector), and confirm persistence across restarts in PostgreSQL / SQLite.
- **Scenario D (Single-Image Audit & Runtime SLA):** Upload a site photo in `Image Audit` to inspect per-class detections and latency, and open `Runtime & SLA` to inspect all hardware and load benchmark tables.

## 3. System Implementation Checklist Summary
| # | Deliverable | Status | Project Artifact / Evidence |
|---|---|---|---|
| 1 | Industrial VMS UI/UX (Video/C960 Webcam, Solo Focus, Multi-Filter, Enroll, CSV Export, HITL Modal) | Complete | `src/web/templates/dashboard.html`, `src/web/app.py` (`/api/predict_image`, `/api/feedback`, `/api/tracking/*`) |
| 2 | Live Streaming & Transport Controls (MJPEG + Binary JPEG WebSocket `/ws/webcam` + `<canvas>` Vector HUD) | Complete | `process_external_frame(..., return_annotated=False)`, `GET /api/video/*`, Video <-> Webcam switching |
| 3 | Model Inference Optimization (RepConv Deploy Fusion, Vectorized BiFormer, TF32 FP32 Default, Guarded CUDA AMP FP16, Micro-Batching) | Complete | `custom_ablation_modules.py`, `src/engine/detector.py` (`143.7 FPS` isolated $N=4$ AMP, `65.7 FPS` paired 1080p VMS + MobileNetV3 Re-ID on RTX 3050; full 1,587-image test parity `-0.004 pp` TF32 FP32 with `0/30` instability spikes and runtime cuDNN 8.7.0 FP16 guard) |
| 4 | Hardware Latency, Memory & Multi-Stream Profiling (`gdut_vms_end2end_reid`, `multistream`, `optimization`) | Complete | `Output/task3_eval_opt/gdut_vms_end2end_reid_benchmark.json`, `GET /api/benchmark/summary` |
| 5 | Automated CI/CD Pipeline | Complete | `.github/workflows/ci.yml` (`ruff`, `compileall`, `pytest` stub suite, Docker Compose validation, `Dockerfile` BuildKit lint, Gateway build + import check, `requirements_docker.txt` dry-run) |
| 6 | 6-Microservice Docker Architecture (Circuit Breaker + PostgreSQL 16) | Complete | `Dockerfile`, `Dockerfile.gateway`, `deploy/nginx/nginx.conf`, `docker-compose.enterprise.yml` (`frontend-nginx`, `api-gateway`, `ai-inference`, `postgres`, `prometheus`, `grafana`) |
| 7 | Observability, Metrics & Live Monitoring Dashboards | Complete | `/metrics` (`aegis_cctv_*` + `aegis_gateway_*`), `monitoring/prometheus.yml`, `monitoring/grafana/dashboards/aegis_vms_overview.json` |
| 8 | Unit & Integration Tests (Local CPU & CI Stub Mode) | Complete | `pytest tests -q` (`151 passed` local CPU / `94 passed, 1 skipped` in GitHub Actions CI covering Confirm-Before-Mint Re-ID, Class-Agnostic NMS, `HALF_OPEN` Circuit Breaker, cuDNN FP16 runtime guard, DB persistence, and Prometheus metrics) |
| 9 | FastAPI Concurrent Load & Stress Test (`C=10..100`) | Complete | `scripts/load_test_api.py` (`446.7–501.1 RPS` in-process ASGI in `Output/load_test_results.json`; `225.2–260.8 RPS`, `p95=69.09–480.67 ms`, `0.0%` errors across `C=10..100` on 6-container Docker in `Output/load_test_enterprise_docker.json`) |
| 10 | UAT Protocol & SUS Evaluation Framework | Pending Field Trial | `docs/UAT_SURVEY_TEMPLATE_AND_SUS_PROTOCOL.md` (Questionnaire and scenarios finalized; site trial pending) |
| 11 | English Capstone Thesis Report (`Template_AIP491`, 66 pages) | Complete | `Capstone_Thesis_Report.pdf` & `Capstone_Thesis_Report.docx` |
