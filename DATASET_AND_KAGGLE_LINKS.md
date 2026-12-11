# Datasets, Kaggle Notebooks, and Source Code Links

This document lists the public datasets, Kaggle training and evaluation notebooks, auxiliary cross-domain experiments, deployment weights, and sample test video for Capstone Project **FA26AI16** (Group **GFA26AI17**, FPT University).

---

## 1. Public Datasets

| Dataset | Task / Split Summary | Public URL |
|---|---|---|
| **GDUT-HWD** *(Wu et al., 2019)* | Primary 5-class benchmark (`0: blue`, `1: white`, `2: yellow`, `3: red`, `4: none`). Clean deduplicated YOLO archive packaged in `Others/Dataset_GDUT_HWD_Clean.zip` (`3,168` clean images: `1,265` train / `316` val / `1,587` official test; `18,849` boxes after removing 6 pixel-identical cross-split duplicates from `trainval`). | https://github.com/wujixiu/Helmet-Detection *(DOI: https://doi.org/10.1016/j.autcon.2019.102894)* |
| **SHWD** *(Safety Helmet Wearing Dataset)* | Auxiliary 2-class binary dataset (`7,581` images; `hat`, `person`; `1,517` test images). | https://github.com/njvisionpower/Safety-Helmet-Wearing-Dataset |
| **HHW** *(Hard Hat Workers Dataset)* | Auxiliary zero-shot 2-class cross-domain test set (`7,063` images; `1,766` test images). | https://www.kaggle.com/datasets/andrewmvd/hard-hat-detection |

---

## 2. Primary Five-Class Kaggle Notebooks (`GDUT-HWD`: 15 Notebooks)

All 15 notebooks below are publicly accessible on Kaggle (authored by Nguyen Van Thanh, `nvthanh2004`) and use the same deduplicated GDUT-HWD split and matched Stage 2 hyperparameters. Copies of all 15 `.ipynb` notebooks and their raw CSV/JSON evaluation outputs are included in `Others/Source_Code.zip` under `notebooks/gdut_official_kaggle/`.

| # | Stage / Experiment | Public Kaggle URL |
|---:|---|---|
| 1 | GDUT-HWD Data Preparation & RGB Pixel Deduplication | https://www.kaggle.com/code/nvthanh2004/gdut-dataset-preparation |
| 2 | Stage 1 Pretraining: Stock YOLOv8s | https://www.kaggle.com/code/nvthanh2004/gdut-structural-re-parameterize-yolo-architecture1 |
| 3 | Stage 1 Pretraining: Stock YOLO11s | https://www.kaggle.com/code/nvthanh2004/gdut-structural-re-parameterize-yolo-architecture2 |
| 4 | Stage 2 Evaluation: A0 (Stage 1 Reference) | https://www.kaggle.com/code/nvthanh2004/gdut-stage2-ablation-setup-full-train-run-a0 |
| 5 | Stage 2 Training: A1 (Color-Safe HardAug + Mixup) | https://www.kaggle.com/code/nvthanh2004/gdut-stage2-ablation-setup-full-train-run-a1 |
| 6 | Stage 2 Training: A2 (+ CoordConv Stem) | https://www.kaggle.com/code/nvthanh2004/gdut-stage2-ablation-setup-full-train-run-a2 |
| 7 | Stage 2 Training: A3 (+ Stride-2 RepConv: 7× YOLO11s / 7× YOLOv8s) | https://www.kaggle.com/code/nvthanh2004/gdut-stage2-ablation-setup-full-train-run-a3 |
| 8 | Stage 2 Training: A4 (+ Focal-EIoU Loss) | https://www.kaggle.com/code/nvthanh2004/gdut-stage2-ablation-setup-full-train-run-a4 |
| 9 | Stage 2 Training: A5 (+ BiFormerBlockLite at P5) | https://www.kaggle.com/code/nvthanh2004/gdut-stage2-ablation-setup-full-train-run-a5 |
| 10 | Stage 2 Training: A6 (Full Architecture) | https://www.kaggle.com/code/nvthanh2004/gdut-stage2-ablation-setup-full-train-run-a6 |
| 11 | Official Test Evaluation (All 14 Checkpoints, 1,587 imgs) | https://www.kaggle.com/code/nvthanh2004/gdut-final-test-evaluation |
| 12 | Stage 1 Pretraining: Stock YOLO11n (for Baseline B1) | https://www.kaggle.com/code/nvthanh2004/gdut-stage1-yolo11n-for-dcrcf |
| 13 | Reproduced Baseline B2: YOLOv8s-DWR-ASPP-NWD | https://www.kaggle.com/code/nvthanh2004/gdut-baseline-yolov8-dwr-aspp-nwd-stage1-finetune |
| 14 | Reproduced Baseline B1: YOLO11n-DCRCF | https://www.kaggle.com/code/nvthanh2004/gdut-baseline-yolo11-dcrcf-stage1-finetune |
| 15 | Unified Protocol Comparator (B1 & B2 vs. V2 A6) | https://www.kaggle.com/code/nvthanh2004/gdut-baseline-and-a6-stage1-protocol-comparison |

---

## 3. Auxiliary Two-Class Experiments (`SHWD` & `HHW`, `SHWD_V1/`)

To keep the preliminary two-class study separate from the primary five-class GDUT-HWD benchmark, all four notebooks (3 random seeds `42, 1337, 2026` plus controlled YOLO baselines on SHWD Test `1,517` images and zero-shot HHW Test `1,766` images) and nine raw CSV result tables are packaged directly inside `Others/Source_Code.zip` under `SHWD_V1/` and in the GitHub repository:

- `SHWD_V1/notebooks/v1_shwd_controlled_ablation_seed42.ipynb`
- `SHWD_V1/notebooks/v1_shwd_controlled_ablation_seed1337.ipynb`
- `SHWD_V1/notebooks/v1_shwd_controlled_ablation_seed2026.ipynb`
- `SHWD_V1/notebooks/v1_shwd_controlled_baselines.ipynb`
- `SHWD_V1/outputs/*.csv` (9 raw CSV tables covering SHWD accuracy, T4 FP16 latency, and zero-shot HHW results)
- `SHWD_V1/README.md` (summary tables and paired $t$-test notes)

---

## 4. Supplementary Multi-Generation Backbone Comparisons

To support the six-generation Stage 1 stock backbone screening on GDUT-HWD (`YOLOv8s` through `YOLO26s`; Table VI.1 in the report) and the supplementary `YOLO26s` evaluation on SHWD and zero-shot HHW (Table VI.12), both public Kaggle notebooks and their exported CSV result tables are accessible online and archived inside `Others/Source_Code.zip` and the GitHub repository:

| Experiment | Public Kaggle URL | Archived Repository Path |
|---|---|---|
| Six-Generation GDUT-HWD Stage 1 Backbone Screening (`YOLOv8s`–`YOLO26s`) | https://www.kaggle.com/code/tundng111/sandbox-gdut-v2-stage1-latest-backbones | `notebooks/sandbox_backbone_comparison/sandbox_gdut_v2_stage1_latest_backbones.ipynb` |
| Supplementary `YOLO26s` Evaluation on SHWD & Zero-Shot HHW | https://www.kaggle.com/code/dngtrnphmtunse183674/sandbox-shwd-v1-latest-backbones | `notebooks/sandbox_backbone_comparison/sandbox_shwd_v1_latest_backbones.ipynb` |
| GDUT-HWD Six-Generation Comparison Table (CSV) | https://github.com/hannhu11/AI-Capstone/tree/main/Output/sandbox_backbone_comparison | `Output/sandbox_backbone_comparison/gdut_v2_stage1/sandbox_gdut_v2_stage1_comparison.csv` |
| SHWD & Zero-Shot HHW `YOLO26s` Tables (CSV) | https://github.com/hannhu11/AI-Capstone/tree/main/Output/sandbox_backbone_comparison | `Output/sandbox_backbone_comparison/shwd_v1_ext/sandbox_shwd_v1_with_yolo26s.csv` and `sandbox_shwd_v1_hhw_with_yolo26s.csv` |

---

## 5. Source Code, Model Weights, and Sample Test Video

- **Public GitHub Repository:** https://github.com/hannhu11/AI-Capstone
- **GitHub Release Assets (`v3.8.7`):** https://github.com/hannhu11/AI-Capstone/releases/tag/v3.8.7
- **Deployed Model Weights:** `Others/Model_Weights_RepYOLO11s_GDUT_A6.zip` (contains fused `rep_yolo11s_gdut_a6_deploy.pt` ready for `AEGIS-CCTV Edge VMS`).
- **Sample Construction Test Video:** `video_test/construction_site_workers_1080p.mp4` (`1920x1080`, `12.01 MB`, `4,548` frames) is included directly inside `Others/Source_Code.zip` and the GitHub repository so the VMS application can be run immediately after unpacking.
