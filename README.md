# Model Compression Techniques

Course project for **AI60202: Advanced Learning Paradigms for AI**, IIT Kharagpur (November 2026).

**Team:** Divyansh Singh (24BT10022) · Siddhant Sarang Kodolkar (24BT10061) · Shatadru Roy (24BT10057) · Saksham Pal (24BT10055)

## Overview

Deep CNNs such as ResNet-34 are accurate but large: about 21 M parameters and 1.16 G multiply–accumulates per image. This project compresses a CIFAR-10 ResNet-34 with four techniques:

- knowledge distillation
- pruning
- quantization
- low-rank approximation

Each technique is compared with the uncompressed baseline on **accuracy, model size and inference latency**. Two follow-up experiments then test whether compression affects **robustness to image corruption** and **confidence calibration**.

## Repository structure

```
.
├── Knowledge Distillation/
│   └── Copy_of_KD_final.ipynb             # ResNet-34 teacher → ResNet-18 student, KD vs normal training
├── pruning/
│   └── pruning.ipynb                      # global magnitude pruning at 50 / 80 / 95 % sparsity
├── quantization/
│   ├── quantize_resnet34_3levels.py       # packed INT8 / INT4 / INT2 weight quantization
│   └── precision_results.csv              # results per precision
├── low_rank_approx/
│   ├── lowrank_approx.py                  # spatial, SVD and Tucker factorization
│   ├── lowrank_25pct_vs_baseline.csv      # results at rank = 25 % of channels
│   └── lowrank_50pct_vs_baseline.csv      # results at rank = 50 % of channels
├── Experiments/
│   └── Experiments.ipynb                  # Experiment 1 (robustness) and Experiment 2 (calibration)
└── README.md
```

## Common setup

- **Dataset:** CIFAR-10, with 50,000 training and 10,000 test images (32×32 RGB, 10 classes). It is downloaded automatically with `torchvision`.
- **Splits:** the training images are split 45,000 / 5,000 into train / validation. The official test set is used only for final evaluation.
- **Baseline:** a CIFAR-adapted ResNet-34 with a 3×3 stride-1 stem, no max-pooling and a 10-class head, trained with SGD (Nesterov) and a cosine learning-rate schedule.

## The four compression techniques

Each technique was compared against its own ResNet-34 baseline, measured under the same conditions. Latencies are therefore comparable *within* a technique but not across techniques.

### 1. Knowledge distillation (`Knowledge Distillation/Copy_of_KD_final.ipynb`)

**Method:**
- The trained ResNet-34 (`resnet34_cifar10_teacher.pth`) is frozen and used as the teacher.
- A CIFAR-adapted **ResNet-18 student** (11.17 M parameters, 47.5 % fewer than the teacher) is trained from scratch to match the teacher's softened outputs as well as the true labels:
  `L = α·T²·KL(softmax(z_t/T) ‖ softmax(z_s/T)) + (1−α)·CE(z_s, y)`, with **T = 4** and **α = 0.7**.
- For comparison, an identical ResNet-18 is trained **without** distillation, using cross-entropy only.
- Both students use the same settings: 30 epochs, SGD (lr 0.1, momentum 0.9, weight decay 5e-4), cosine annealing and batch size 128. The data split is a stratified 45,000 / 5,000 train / validation split (seed 42). The best epoch is chosen by validation accuracy.

**Evaluation:**
- test accuracy and test loss on the 10,000-image test set;
- parameter count and checkpoint size;
- average training time per epoch;
- inference latency per image, on a Tesla T4 GPU, averaged over the test set at batch 128 with CUDA synchronization.

| Model | Test acc. (%) | Latency (ms/image) | Params (M) |
|---|---|---|---|
| ResNet-34 teacher | 94.61 | 0.554 | 21.28 |
| ResNet-18, normal training | 92.57 | 0.286 | 11.17 |
| ResNet-18, knowledge distillation | **93.19** | 0.275 | 11.17 |

- **Accuracy:** distillation improves the ResNet-18 by **+0.62 pp** over normal training. The student is 1.42 pp below the teacher, with about half the parameters and half the latency.
- **Size:** both student checkpoints are 42.7 MB.
- **Cost:** a distillation epoch takes about 71 s against 46 s for normal training, because each batch also passes through the teacher.

### 2. Pruning (`pruning/pruning.ipynb`)

**Method:**
- **Global unstructured L1-magnitude pruning** over all Conv2d and Linear weights; BatchNorm and biases are not pruned.
- Three independent copies of the same baseline checkpoint are pruned to **50 %, 80 % and 95 %** sparsity.
- Each copy follows a two-step schedule: half the target, then the full target.
- Each copy gets 12 fine-tuning epochs (3 + 9), with the learning rate chosen on validation data.

**Evaluation:**
- clean test accuracy and macro P/R/F1;
- achieved sparsity;
- dense checkpoint size and estimated CSR (sparse) storage;
- MACs;
- CPU/GPU latency, throughput and peak GPU memory.

| Model | Sparsity | Test acc. (%) | Δ (pp) | GPU latency (ms/image) |
|---|---|---|---|---|
| Original ResNet-34 | 0 % | 95.25 | — | 5.1568 |
| Pruned 1 | 50 % | 95.44 | +0.19 | 5.2859 |
| Pruned 2 | 80 % | **95.40** | +0.15 | 5.0073 |
| Pruned 3 | 95 % | 92.97 | −2.28 | 4.9516 |

Accuracy holds up to 80 % sparsity and drops at 95 %. Latency does not change, because dense kernels still multiply the zero weights.

### 3. Quantization (`quantization/quantize_resnet34_3levels.py`)

**Method:**
- **Post-training, weight-only quantization** of every Conv2d and Linear layer (37 tensors).
- Symmetric, with one scale per output channel (`scale = max|w| / q_max`).
- Weights are stored **packed** at the target bit width and unpacked to FP32 at load time. Activations, BatchNorm and residual operations stay FP32.
- No calibration data is needed, because the scales come from the weights.

**Evaluation:**
- test accuracy;
- serialized model size;
- weight reconstruction error and logit agreement with FP32;
- CPU latency at batch sizes 1 and 128 (3 repeats over 2,048 images).

| Precision | Test acc. (%) | Δ vs FP32 (pp) | Model size (MB) | Size reduction | Batch-1 latency (ms/image) |
|---|---|---|---|---|---|
| FP32 | 94.61 | — | 85.27 | — | 7.1377 |
| INT8 | 94.62 | +0.01 | 21.53 | 74.7 % | 7.0395 |
| INT4 | 94.39 | −0.22 | 10.90 | 87.2 % | 6.9251 |

INT8 is lossless and INT4 costs 0.22 pp, while the model becomes 4–8× smaller. The script also evaluates INT2, which collapses to 10 % accuracy (it predicts a single class), so the project reports INT8 and INT4. Latency barely changes, because no native INT4 kernel was available and the convolutions run in FP32 after unpacking.

### 4. Low-rank approximation (`low_rank_approx/lowrank_approx.py`)

**Method.** Every 3×3 convolution (except the stem) is factorized with one of three schemes:

| Scheme | Factorization |
|---|---|
| **SVD** (channel) | k×k conv (C_in→R) + 1×1 conv (R→C_out) |
| **Spatial** (Jaderberg et al.) | k×1 conv (C_in→R) + 1×k conv (R→C_out) |
| **Tucker-2** (HOSVD init + HOOI refinement) | 1×1 (C_in→R_in) + k×k core (R_in→R_out) + 1×1 (R_out→C_out) |

- 1×1 shortcut convolutions are factorized with plain SVD.
- The rank is **25 % or 50 % of each layer's channels**, rounded up to a multiple of 8.
- After factorization, BatchNorm statistics are re-estimated.
- The network is then fine-tuned for 20 epochs with distillation from the baseline (T = 4, α = 0.9), keeping the best epoch by validation accuracy.

**Evaluation:** test accuracy, Δ vs baseline, GPU latency at batch 1 and batch 256. The script also reports parameters, model size and MACs.

| Technique | Rank 25 %: acc. (%) | Δ (pp) | GPU b1 / b256 (ms) | Rank 50 %: acc. (%) | Δ (pp) | GPU b1 / b256 (ms) |
|---|---|---|---|---|---|---|
| Baseline | 94.62 | — | 4.69 / 136.05 | 94.62 | — | 4.69 / 136.05 |
| Spatial | 94.66 | +0.04 | 6.31 / 61.71 | **95.04** | +0.42 | 4.94 / 80.93 |
| SVD | 94.56 | −0.06 | 5.52 / 76.31 | 94.90 | +0.28 | 6.03 / 106.97 |
| Tucker | 94.23 | −0.39 | 6.29 / 55.13 | 94.69 | +0.07 | 6.72 / 87.14 |

All six models stay within 0.42 pp of the baseline. At batch 256 every factorized model is faster than the baseline, by up to 2.5× (Tucker at rank 25 %). At batch 1 all of them are slower, because each layer becomes two or three sequential convolutions.

## Follow-up experiments (`Experiments/Experiments.ipynb`)

The notebook builds five representative models with one shared split, training pipeline and evaluation code:

| Model | Description |
|---|---|
| M1 | Baseline ResNet-34 |
| M2 | Distilled ResNet-18 (T = 4, α = 0.9 in this notebook) |
| M3 | 80 % pruned |
| M4 | INT4 (weight-only, per-channel) |
| M5 | Tucker-2 with 50 % fewer parameters |

These models were retrained for the experiments, so their accuracies differ slightly from the tables above.

**Experiment 1 — Robustness to image corruption.**
- **Setup:** 4 corruptions at 5 severities each (CIFAR-10-C parameters): Gaussian noise, Gaussian blur, brightness and contrast. Every corrupted copy of the test set is generated once and fed to all five models.
- **Metrics:** accuracy drop vs clean accuracy, relative mCE, and paired bootstrap 95 % confidence intervals against the baseline.

**Experiment 2 — Confidence calibration.**
- **Metrics:** ECE (15 bins), NLL and Brier score on the clean test set, plus reliability diagrams.
- **Temperature scaling:** fitted on the 5,000-image validation split; calibration is compared before and after.

| Model | Clean acc. (%) | Mean corrupted acc. (%) | Relative mCE | ECE before → after TS (%) |
|---|---|---|---|---|
| M1 Baseline | 94.49 | 70.60 | 100.0 | 3.36 → 0.88 |
| M2 KD ResNet-18 | 94.06 | 70.80 | 90.6 | 4.32 → 1.33 |
| M3 Pruned 80 % | 94.39 | 70.70 | 97.4 | 3.74 → 0.85 |
| M4 INT4 | 93.78 | 65.72 | 125.2 | 3.73 → 1.06 |
| M5 Tucker 50 % | 94.14 | 70.61 | 99.7 | 3.75 → 1.00 |

- **Robustness:** INT4 loses 4.17 pp more accuracy under corruption than the baseline. The distilled, pruned and Tucker models degrade no more than the baseline.
- **Calibration:** all models are over-confident, and temperature scaling brings ECE to ≤ 1.33 %.

## How to run

All code uses **Python 3, PyTorch and torchvision**. The notebooks also use NumPy, pandas, Matplotlib and scikit-learn. Google Colab with a GPU runtime provides all of these. To run locally:

```bash
pip install torch torchvision numpy pandas matplotlib scikit-learn jupyter
```

| Component | How to run |
|---|---|
| Knowledge distillation | Upload `Knowledge Distillation/Copy_of_KD_final.ipynb` and the teacher checkpoint `resnet34_cifar10_teacher.pth` to Colab (the notebook loads it from `/content/`) → GPU runtime → **Run all**. It writes student checkpoints, training histories and `final_comparison_results.csv` to `/content/cifar10_kd_results/`. |
| Pruning | Open `pruning/pruning.ipynb` in Colab → **Runtime → Change runtime type → GPU** → **Run all**. It trains its own baseline and writes results to `/content/pruning_experiment/`. |
| Quantization | `python quantization/quantize_resnet34_3levels.py --checkpoint <trained_resnet34>.pth`. Results go to `./precision_results/`. |
| Low-rank | `python low_rank_approx/lowrank_approx.py --baseline-ckpt <trained_resnet34>.pth`. Add `--train-baseline` to train a baseline instead, or `--self-test` for correctness checks only. Results go to `./runs/lowrank/`. |
| Experiments 1 & 2 | Open `Experiments/Experiments.ipynb` in Colab with a GPU → **Run all**. It trains and builds all five models and writes CSV tables and figures to `results/`. |

The knowledge-distillation notebook, the quantization script and the low-rank script all need a trained ResNet-34 checkpoint, which is not included in the repository.

## Authors and contributions

| Author | Compression technique | Experiment |
|---|---|---|
| Divyansh Singh (24BT10022) | Pruning at three sparsity levels | Experiment 1 (Checking for Robustness), with Shatadru Roy |
| Shatadru Roy (24BT10057) | Three low-rank approximation techniques at two compression levels | Experiment 1 (Checking for Robustness), with Divyansh Singh |
| Siddhant Sarang Kodolkar (24BT10061) | Knowledge distillation with a ResNet-18 student | Experiment 2 (Confidence Calibration), with Saksham Pal |
| Saksham Pal (24BT10055) | Quantization at two precision levels | Experiment 2 (Confidence Calibration), with Siddhant Sarang Kodolkar |
