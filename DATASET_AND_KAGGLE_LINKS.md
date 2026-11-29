# Datasets, Public Kaggle Notebooks, and Model Weights

This document indexes the datasets, public Kaggle training/evaluation notebooks, auxiliary cross-domain experiments, and deployment model weights for Capstone Project **FA26AI16** (Group **GFA26AI17**, FPT University).

---

## 1. Public Datasets & Included Clean Archive

### A. Primary Benchmark — GDUT-HWD (5-Class Safety Helmet & Color)
- **Original Source (Wu et al., 2019):** https://github.com/wujixiu/Helmet-Detection  
  *(Paper DOI: https://doi.org/10.1016/j.autcon.2019.102894)*
- **Classes (5):** `0: blue`, `1: white`, `2: yellow`, `3: red`, `4: none` (unprotected bare head).
- **Submitted Clean Dataset Archive (`Dataset_GDUT_HWD_Clean.zip`):**
  - Ready-to-use YOLO-format archive packaged in the `Others/` submission folder (`< 1 GB`).
  - Contains all **3,168 clean images** (`1,265` train / `316` val / `1,587` official test; `18,849` bounding boxes) after removing the **6 exact RGB pixel-identical cross-split duplicates** from `trainval` (`00286.jpg`, `00641.jpg`, `00676.jpg`, `00801.jpg`, `03087.jpg`, `03365.jpg`) while keeping all 1,587 official test images unchanged.
  - Includes `data.yaml`, `dataset_manifest.json` (canonical dataset fingerprint `ce2a883e0b5050edb96d494218e85a9d16ea04b9a19dc5723c572cb502edfe9c`), and `DATASET_README.md`.

### B. Auxiliary Cross-Domain Benchmarks — SHWD & HHW (2-Class Binary)
- **SHWD (Safety Helmet Wearing Dataset, 7,581 images; `hat`, `person`):**  
  https://github.com/njvisionpower/Safety-Helmet-Wearing-Dataset
- **HHW (Hard Hat Workers Dataset, 7,063 images; zero-shot test split: 1,766 images):**  
  https://www.kaggle.com/datasets/andrewmvd/hard-hat-detection

---

## 2. Official Public Kaggle Notebooks — Primary Five-Class Track (`GDUT-HWD`)

All 15 notebooks below are publicly accessible on Kaggle (authored by Nguyen Van Thanh, `nvthanh2004`) and share the exact same deduplicated dataset digest (`ce2a883e...`) and matched Stage 2 hyperparameters. Copies of all 15 `.ipynb` notebooks and their raw CSV/JSON evaluation outputs are also included under `notebooks/gdut_official_kaggle/`.

| # | Stage / Experiment | Public Kaggle URL |
|---:|---|---|
| 1 | GDUT-HWD Data Preparation & SHA-256 Deduplication | https://www.kaggle.com/code/nvthanh2004/gdut-dataset-preparation |
| 2 | Stage 1 Pretraining — Stock YOLOv8s | https://www.kaggle.com/code/nvthanh2004/gdut-structural-re-parameterize-yolo-architecture1 |
| 3 | Stage 1 Pretraining — Stock YOLO11s | https://www.kaggle.com/code/nvthanh2004/gdut-structural-re-parameterize-yolo-architecture2 |
| 4 | Stage 2 Evaluation — A0 (Stage 1 Reference) | https://www.kaggle.com/code/nvthanh2004/gdut-stage2-ablation-setup-full-train-run-a0 |
| 5 | Stage 2 Training — A1 (Color-Safe HardAug + Mixup) | https://www.kaggle.com/code/nvthanh2004/gdut-stage2-ablation-setup-full-train-run-a1 |
| 6 | Stage 2 Training — A2 (+ CoordConv Stem) | https://www.kaggle.com/code/nvthanh2004/gdut-stage2-ablation-setup-full-train-run-a2 |
| 7 | Stage 2 Training — A3 (+ 7× Stride-2 RepConv) | https://www.kaggle.com/code/nvthanh2004/gdut-stage2-ablation-setup-full-train-run-a3 |
| 8 | Stage 2 Training — A4 (+ Focal-EIoU Loss) | https://www.kaggle.com/code/nvthanh2004/gdut-stage2-ablation-setup-full-train-run-a4 |
| 9 | Stage 2 Training — A5 (+ BiFormerBlockLite at P5) | https://www.kaggle.com/code/nvthanh2004/gdut-stage2-ablation-setup-full-train-run-a5 |
| 10 | Stage 2 Training — A6 (Full Architecture) | https://www.kaggle.com/code/nvthanh2004/gdut-stage2-ablation-setup-full-train-run-a6 |
| 11 | Official Test Evaluation (All 14 Checkpoints, 1,587 imgs) | https://www.kaggle.com/code/nvthanh2004/gdut-final-test-evaluation |
| 12 | Stage 1 Pretraining — Stock YOLO11n (for Baseline B1) | https://www.kaggle.com/code/nvthanh2004/gdut-stage1-yolo11n-for-dcrcf |
| 13 | Reproduced Baseline B2 — YOLOv8s-DWR-ASPP-NWD | https://www.kaggle.com/code/nvthanh2004/gdut-baseline-yolov8-dwr-aspp-nwd-stage1-finetune |
| 14 | Reproduced Baseline B1 — YOLO11n-DCRCF | https://www.kaggle.com/code/nvthanh2004/gdut-baseline-yolo11-dcrcf-stage1-finetune |
| 15 | Unified Protocol Comparator (B1 & B2 vs. V2 A6) | https://www.kaggle.com/code/nvthanh2004/gdut-baseline-and-a6-stage1-protocol-comparison |

---

## 3. Auxiliary Two-Class Cross-Domain Study (`SHWD_V1/`)

To keep the two-class preliminary study separate from the five-class GDUT-HWD benchmark, all four notebooks and nine raw CSV result tables for **Proposed V1** (3 random seeds `42, 1337, 2026` on SHWD Test `1,517` images and zero-shot HHW Test `1,766` images) are packaged directly inside `SHWD_V1/` in `Source_Code.zip` and in our GitHub repository:

- `SHWD_V1/notebooks/v1_shwd_controlled_ablation_seed42.ipynb`
- `SHWD_V1/notebooks/v1_shwd_controlled_ablation_seed1337.ipynb`
- `SHWD_V1/notebooks/v1_shwd_controlled_ablation_seed2026.ipynb`
- `SHWD_V1/notebooks/v1_shwd_controlled_baselines.ipynb`
- `SHWD_V1/outputs/*.csv` (9 raw CSV tables covering SHWD accuracy, T4 FP16 latency, and zero-shot HHW results)
- `SHWD_V1/README.md` (summary tables and paired $t$-test notes)

---

## 4. Source Repository & Deployment Model Weights

- **Public GitHub Repository:** https://github.com/hannhu11/AI-Capstone
- **GitHub Release Assets (`v3.5.0`):** https://github.com/hannhu11/AI-Capstone/releases/tag/v3.5.0
- **Source Kaggle Run A6 `best.pt` (`19,881,365 B`):**  
  `SHA-256: 21866da3396e36a408236b1c3717bff0ed5b99f2e59e9cbbbce96ea6bdb68233`
- **Deployed Fused Weight (`rep_yolo11s_gdut_a6_deploy.pt`, `38,330,403 B`, inside `Model_Weights_RepYOLO11s_GDUT_A6.zip`):**  
  `SHA-256: d422dd1d826c3bc2292d4074dba8bc52db2a7115baef0fd74310a25a3050b100`
