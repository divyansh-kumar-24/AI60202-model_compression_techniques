# Model Compression Techniques

Course project for **AI60202: Advanced Learning Paradigms for AI**, IIT Kharagpur (November 2026).

**Team:** Divyansh Singh (24BT10022) · Siddhant Sarang Kodolkar (24BT10061) · Shatadru Roy (24BT10057) · Saksham Pal (24BT10055)

## Overview

This project compares four compression techniques for convolutional neural networks on CIFAR-10 image classification. A ResNet-34 baseline is compressed and the resulting models are compared on accuracy, size and inference latency. Two further experiments then test whether compression changes **robustness to image corruption** and **confidence calibration**.

## Objectives

- Compare a ResNet-34 baseline with compressed and smaller student models on CIFAR-10.
- Evaluate knowledge distillation, pruning, quantization and low-rank approximation.
- Measure the trade-off between accuracy and efficiency: test accuracy, parameter count, model size and latency.
- Test whether compression changes robustness to common image corruptions.
- Evaluate the confidence calibration of the baseline and the compressed models.

## Dataset

**CIFAR-10:** 50,000 training and 10,000 test images (32×32 RGB, 10 classes). The experiment notebook downloads it automatically with `torchvision`. It uses a seeded 45,000/5,000 train/validation split, and the official test set is used only for evaluation.

## Models and compression techniques

All networks are CIFAR-adapted ResNets: a 3×3 stride-1 stem, no initial max-pooling and a 10-class head.

| Model | Technique | Configuration in the experiments |
|---|---|---|
| M1 | Baseline ResNet-34 | FP32, trained from scratch |
| M2 | Knowledge distillation | ResNet-18 student, ResNet-34 teacher, T = 4, α = 0.9 |
| M3 | Pruning | Global L1-magnitude pruning, 80 % sparsity, iterative with fine-tuning |
| M4 | Quantization | INT4 weights, per-channel, post-training (weight-only) |
| M5 | Low-rank approximation | Tucker-2 decomposition, 50 % parameter reduction, fine-tuned |

The first phase of the project also evaluated:

- pruning at 50 %, 80 % and 95 % sparsity;
- INT8 and INT4 quantization;
- spatial, SVD and Tucker factorization at 25 % and 50 % compression.

## Experiments

1. **Robustness to image corruption.** The five models are evaluated on the clean test set and on 20 corrupted copies of it: Gaussian noise, Gaussian blur, brightness and contrast, each at 5 severities using CIFAR-10-C parameters. Each corrupted copy is generated once and fed to every model. Reported metrics:
   - accuracy and degradation;
   - mCE and relative mCE (corruption error relative to the baseline);
   - paired bootstrap 95 % confidence intervals against the baseline.
2. **Confidence calibration.** Measured on the clean test set:
   - ECE (15 bins), NLL and Brier score;
   - reliability diagrams;
   - temperature scaling fitted on the held-out validation split, comparing calibration before and after.

## Technologies

Python, PyTorch, torchvision, NumPy, pandas, Matplotlib and scikit-learn, run in Google Colab on a GPU. This list is taken from the imports in `Model_Compression_Experiments.ipynb`. Dependencies of the per-technique code are **to be confirmed**.

## Repository structure

> **To be confirmed.** The repository had no files when this README was written (30 Nov 2026). The layout below lists the project files that exist so far. Paths for the individual compression implementations must be filled in once they are pushed.

```
.
├── Model_Compression_Experiments.ipynb   # Experiments 1 and 2 (builds all five models, runs both experiments)
├── results/                              # written by the notebook
│   ├── clean_test_metrics.csv
│   ├── efficiency_profile.csv
│   ├── exp1_accuracy_all_conditions.csv
│   ├── exp1_summary.csv
│   ├── exp1_bootstrap_vs_baseline.csv
│   ├── exp1_corrupted_set_fingerprints.csv
│   ├── exp1_logits.npz
│   ├── exp2_calibration.csv
│   ├── exp2_diff_vs_baseline.csv
│   ├── supp_calibration_under_corruption.csv
│   ├── final_consolidated_comparison.csv
│   ├── split_indices.npz
│   ├── config.json
│   └── figures/                          # 13 PNG figures
├── Project_Report.pdf
└── <per-technique code: knowledge distillation, pruning, quantization, low-rank>   # TO BE CONFIRMED
```

## Installation

**Google Colab (recommended):** no installation is needed, because Colab already provides every library the notebook imports.

**Local run:** requires Python 3 and, preferably, a CUDA GPU.

```bash
pip install torch torchvision numpy pandas matplotlib scikit-learn jupyter
```

## Running the experiments

1. Open `Model_Compression_Experiments.ipynb` in Google Colab.
2. Select **Runtime → Change runtime type → GPU**.
3. Select **Runtime → Run all**.

The notebook then:

- downloads CIFAR-10;
- trains M1 and M2, and derives M3, M4 and M5 from M1;
- runs both experiments;
- writes all tables and figures to `results/` and bundles them in `model_compression_results.zip`.

Configuration and reruns:

- All hyper-parameters are in the **configuration cell**.
- Checkpoints are saved in `checkpoints/` and reused on reruns while the configuration is unchanged.
- Set `USE_GOOGLE_DRIVE = True` to keep checkpoints and results in Google Drive between sessions.
- Setting the environment variable `MC_SMOKE_TEST=1` runs a short self-check on synthetic data. It only tests the code and does not produce results.

A full run on a Colab T4 GPU takes roughly 1–1.5 hours, most of it training.

## Key results

Results from the experiment notebook, all on the same 10,000 CIFAR-10 test images:

| Model | Clean acc. (%) | Storage (MB) | Mean corrupted acc. (%) | Relative mCE | ECE before → after TS (%) |
|---|---|---|---|---|---|
| M1 Baseline ResNet-34 | 94.49 | 85.26 | 70.60 | 100.0 | 3.36 → 0.88 |
| M2 KD ResNet-18 | 94.06 | 44.77 | 70.80 | 90.6 | 4.32 → 1.33 |
| M3 Pruned 80 % | 94.39 | 19.89 | 70.70 | 97.4 | 3.74 → 0.85 |
| M4 INT4 | 93.78 | 10.88 | 65.72 | 125.2 | 3.73 → 1.06 |
| M5 Tucker 50 % | 94.14 | 42.79 | 70.61 | 99.7 | 3.75 → 1.00 |

- The INT4 model loses 4.17 points more accuracy under corruption than the baseline; the other compressed models do not lose more.
- All models are over-confident before temperature scaling.

See `Project_Report.pdf` for the method, the first-phase results and the full analysis.

## Authors and contributions

| Author | Technique | Experiment |
|---|---|---|
| Divyansh Singh (24BT10022) | Pruning at three sparsity levels | Experiment 1 (Checking for Robustness), with Shatadru Roy |
| Shatadru Roy (24BT10057) | Three low-rank approximation techniques at two compression levels | Experiment 1 (Checking for Robustness), with Divyansh Singh |
| Siddhant Sarang Kodolkar (24BT10061) | Knowledge distillation with a ResNet-18 student | Experiment 2 (Confidence Calibration), with Saksham Pal |
| Saksham Pal (24BT10055) | Quantization at two precision levels | Experiment 2 (Confidence Calibration), with Siddhant Sarang Kodolkar |
