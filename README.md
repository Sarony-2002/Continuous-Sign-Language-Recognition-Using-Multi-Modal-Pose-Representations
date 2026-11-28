# Continuous Sign Language Recognition Using Multi-Modal Pose Representations

Final course project for **Computer Vision** course implementing a Conformer-based Continuous Sign Language Recognition (CSLR) model trained on multi-modal 2D pose keypoints for the MSLR 2026 Task-2 benchmark (`Isharah-2000` Saudi Sign Language dataset).

## Overview

Continuous Sign Language Recognition translates unsegmented sign sequences into ordered gloss sequences without explicit sign boundaries. Rather than relying on raw RGB frames—which are sensitive to lighting, background clutter, clothing, and camera viewpoint—this project models structured 2D skeletal and facial motion across **86 keypoints per frame** (172 features: `x, y` coordinates):

- **Body pose:** 33 landmarks (indices `0–32`)
- **Left hand:** 21 landmarks (indices `33–53`)
- **Right hand:** 21 landmarks (indices `54–74`)
- **Face / Lips:** 11 landmarks (indices `75–85`)

The sequence model (`CSLRConformer`, **9,852,120** parameters) combines a 1D temporal convolutional encoder, sinusoidal positional encoding, and **6 stacked Conformer blocks** (Feed-Forward with Swish activation, 8-head Multi-Head Self-Attention with padding masks, depthwise separable Convolution with kernel size `31`, residual connections, and Stochastic Depth), trained end-to-end with **CTC loss** and evaluated with **Word Error Rate (WER)** using both greedy and beam search decoding (width `10`).


## Dataset & Annotations

- **Pose Data:** `pose_data_isharah2000_hands_lips_body_phase1_SI.pkl` (`21,450` total samples: `19,500` train, `1,950` dev).
- **Annotations:** Downloaded automatically from `https://raw.githubusercontent.com/gufranSabri/Pose86K-CSLR-Isharah/main/annotations_v2/isharah2000/SI/{train,dev}.csv` (pipe-separated `|` with `id` and `gloss` columns).
- **Vocabulary:** Built from `train.csv` and `dev.csv` (`1,111` unique glosses + `<blank>` at index `0` = `1,112` total classes; `13` singleton glosses / `1.2%` in training annotations).

## Results

Trained for 50 epochs (batch size `32`, seed `42`) on an NVIDIA Tesla T4 GPU:

| Metric / Decoding Strategy | CTC Loss | WER |
| :--- | :---: | :---: |
| Validation (Greedy Decoding, Best @ Epoch 48) | — | **20.92%** |
| Validation / Final Eval (Beam Search, `width = 10`) | **1.5988** | **20.59%** |


## Setup & Usage

1. **Dependencies:** Python 3.12+ with `numpy`, `pandas`, `torch`, `tqdm`, and `matplotlib`.
2. **Dataset Path:** Update `Config.DATA_PATH` to point to your local copy of `pose_data_isharah2000_hands_lips_body_phase1_SI.pkl` (default: `/kaggle/input/mslr-task1/pose_data_isharah2000_hands_lips_body_phase1_SI.pkl`) and ensure internet access to fetch `train.csv` and `dev.csv`.
