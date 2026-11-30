#!/usr/bin/env python3
"""
Low-rank approximation of a CIFAR-10 ResNet-34  (Team 14, Part D: Low-rank approximation)
=========================================================================================

What this script does
---------------------
1.  Loads (or trains) the CIFAR-10 ResNet-34 baseline described in the proposal
    (3x3 stride-1 stem, no max-pool, 10-class head).
2.  Factorises convolutional layers with one of three low-rank schemes:
      * svd     - channel SVD:  kxk conv (C_in -> R)  +  1x1 conv (R -> C_out)
      * spatial - Jaderberg et al. (2014) "scheme 2": kx1 conv (C_in -> R) + 1xk conv (R -> C_out),
                  computed in closed form by an SVD of the re-arranged kernel
      * tucker  - Tucker-2 tensor decomposition (HOSVD init + HOOI refinement):
                  1x1 (C_in -> R_in) + kxk core (R_in -> R_out) + 1x1 (R_out -> C_out)
    1x1 shortcut convs are always factorised with plain SVD. The stem conv and the
    classifier are left dense (they hold <0.1 % of the parameters).
3.  Picks every layer's rank automatically: one spectral-energy threshold tau is shared
    by all layers and binary-searched so the whole network hits a target compression
    ratio (by parameters or by MACs). Ranks are rounded up to multiples of 8 (GPU-friendly)
    and a layer is left dense whenever factorising it would not save enough.
4.  Re-estimates BatchNorm statistics after decomposition (cheap, recovers a lot of accuracy).
5.  Fine-tunes the compressed network with knowledge distillation from the uncompressed
    baseline (KL on softened logits + cross-entropy), keeping the best epoch by validation
    accuracy (the test set is never used for any choice).
6.  Reports, for every model: test/val accuracy, NLL, ECE, Brier score, parameter count,
    serialised size, MACs and measured latency (CPU batch 1, GPU batch 1 and 256),
    and saves CSV/JSON results, plots and re-loadable checkpoints.

How to run on Google Colab (Runtime -> Change runtime type -> T4 GPU):
    1. Upload this file and the teacher checkpoint "resnet34_cifar10_teacher.pth".
    2. In a cell:   !python lowrank_resnet34.py
       CIFAR-10 is downloaded automatically into ./data on the first run.

    Data split: the same 45,000 / 5,000 train/validation split the teacher was trained with. The script
    identifies it automatically (it must reproduce the teacher's recorded validation accuracy, else it stops),
    or pass the teacher's validation indices with --val-indices. The chosen split is saved to split_indices.json.
    The official 10,000-image test set is never used for training, BN re-estimation, epoch or model selection;
    it is only evaluated to report results.

    What runs by default - a comparison of 2 ranks for all three methods (6 models):
      * rank 25 % and rank 50 % of each layer's channels, each factorised, BN re-estimated and fine-tuned
        with distillation (20 epochs each). Results for every model are reported before and after fine-tuning.

    Useful options:
      --rank-fracs 0.25 0.5           which ranks to fine-tune (fraction of channels)
      --sweep-rank-fracs 0.125 0.75   extra ranks evaluated without fine-tuning (cheap)
      --ratios 4 8                    also fine-tune models with *automatic* per-layer ranks for x4 / x8 compression
      --methods tucker                run a single method
      --ft-epochs 10                  shorter fine-tuning
      --out-dir /content/drive/MyDrive/lowrank   save results to Google Drive

    Other modes:
      python lowrank_resnet34.py --self-test                      correctness tests (no data / GPU needed)
      python lowrank_resnet34.py --train-baseline                 train the ResNet-34 baseline here instead

Loading a compressed model elsewhere (robustness / calibration parts):
    from lowrank_resnet34 import load_lowrank_model
    model = load_lowrank_model("runs/lowrank/lowrank_tucker_x4.pt")
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import csv
import io
import json
import math
import os
import platform
import random
import sys
import time
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2470, 0.2435, 0.2616)
SKIP_LAYERS = {"conv1"}            # stem conv: 3 input channels, ~1.7k params - not worth factorising
METHODS = ("svd", "spatial", "tucker")


# =============================================================================
# Logging / misc
# =============================================================================
class Logger:
    def __init__(self):
        self.f = None

    def open(self, path):
        self.f = open(path, "a", encoding="utf-8")

    def __call__(self, *args):
        s = " ".join(str(a) for a in args)
        print(s, flush=True)
        if self.f:
            self.f.write(s + "\n")
            self.f.flush()


log = Logger()


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_submodule_parent(model: nn.Module, name: str):
    parent_name, _, child = name.rpartition(".")
    parent = model.get_submodule(parent_name) if parent_name else model
    return parent, child


# =============================================================================
# Model
# =============================================================================
def resnet34_cifar(num_classes: int = 10) -> nn.Module:
    """ResNet-34 adapted to 32x32 inputs: 3x3 stride-1 stem, no max-pool, 10-way head."""
    m = torchvision.models.resnet34(weights=None, num_classes=num_classes, zero_init_residual=True)
    m.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    nn.init.kaiming_normal_(m.conv1.weight, mode="fan_out", nonlinearity="relu")
    m.maxpool = nn.Identity()
    return m


def _normalise_keys(sd: dict) -> dict:
    """Accept checkpoints from DataParallel / torch.compile / kuangliu-style ResNets."""
    out = {}
    for k, v in sd.items():
        changed = True
        while changed:
            changed = False
            for p in ("module.", "_orig_mod.", "model."):
                if k.startswith(p):
                    k, changed = k[len(p):], True
        k = k.replace(".shortcut.", ".downsample.")
        if k.startswith("linear."):
            k = "fc." + k[len("linear."):]
        out[k] = v
    return out


def _extract_state_dict(obj):
    if isinstance(obj, nn.Module):
        return obj.state_dict()
    if isinstance(obj, dict):
        for key in ("state_dict", "model_state_dict", "model", "net", "weights"):
            if key in obj and isinstance(obj[key], (dict, nn.Module)):
                return _extract_state_dict(obj[key])
        return obj
    raise ValueError(f"Unrecognised checkpoint type {type(obj)}")


def checkpoint_meta(path: str) -> dict:
    obj = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(obj, dict):
        return {}
    return {k: v for k, v in obj.items() if not isinstance(v, (dict, nn.Module, torch.Tensor)) or k == "normalization"}


def load_baseline(path: str) -> nn.Module:
    model = resnet34_cifar()
    sd = _normalise_keys(_extract_state_dict(torch.load(path, map_location="cpu", weights_only=False)))
    try:
        model.load_state_dict(sd, strict=True)
    except RuntimeError as e:
        raise RuntimeError(
            f"Could not load '{path}' into the CIFAR ResNet-34 used here "
            f"(torchvision resnet34 + 3x3 stem + no maxpool). Make sure the baseline uses the same "
            f"architecture.\n{e}") from None
    return model


# =============================================================================
# Data: whole CIFAR-10 held on the device, augmentation done on the device
# =============================================================================
def load_cifar10(root: str, fake: bool = False):
    """Official CIFAR-10: full 50k training set (split later) and the untouched 10k test set."""
    if fake:  # pipeline test only
        g = torch.Generator().manual_seed(0)
        mk = lambda n: (torch.randint(0, 256, (n, 3, 32, 32), dtype=torch.uint8, generator=g),
                        torch.randint(0, 10, (n,), generator=g))
        return {"train_full": mk(1000), "test": mk(256)}
    tr = torchvision.datasets.CIFAR10(root, train=True, download=True)
    te = torchvision.datasets.CIFAR10(root, train=False, download=True)
    to_t = lambda d: torch.from_numpy(d.data).permute(0, 3, 1, 2).contiguous()
    return {"train_full": (to_t(tr), torch.tensor(tr.targets, dtype=torch.long)),
            "test": (to_t(te), torch.tensor(te.targets, dtype=torch.long))}


def split_candidates(y_full: torch.Tensor, val_size: int, seed: int):
    """The common ways a seeded 45k/5k train/validation split is made in PyTorch code.
    Each entry: name -> (train_indices, val_indices)."""
    n = len(y_full)
    n_tr = n - val_size
    c = {}
    p = torch.randperm(n, generator=torch.Generator().manual_seed(seed))
    # torch.utils.data.random_split(train_set, [45000, 5000], generator=torch.Generator().manual_seed(seed))
    # (also what you get after torch.manual_seed(seed) + random_split without a generator)
    c["torch_random_split"] = (p[:n_tr], p[n_tr:])
    c["torch_randperm_val_first"] = (p[val_size:], p[:val_size])
    q = torch.from_numpy(np.random.RandomState(seed).permutation(n))   # == np.random.seed(seed); np.random.permutation(n)
    c["numpy_permutation"] = (q[:n_tr], q[n_tr:])
    c["numpy_permutation_val_first"] = (q[val_size:], q[:val_size])
    try:
        from sklearn.model_selection import train_test_split
        idx = np.arange(n)
        for name, strat in (("sklearn_stratified", y_full.numpy()), ("sklearn", None)):
            ti, vi = train_test_split(idx, test_size=val_size, random_state=seed, stratify=strat)
            c[name] = (torch.from_numpy(ti), torch.from_numpy(vi))
    except ImportError:
        pass
    return c


def load_val_indices(path: str, n: int):
    if path.endswith(".npy"):
        vi = np.load(path)
    elif path.endswith(".json"):
        obj = json.load(open(path))
        vi = obj["val_indices"] if isinstance(obj, dict) else obj
    else:
        obj = torch.load(path, map_location="cpu", weights_only=False)
        vi = obj["val_indices"] if isinstance(obj, dict) else obj
    vi = torch.as_tensor(np.asarray(vi), dtype=torch.long)
    mask = torch.ones(n, dtype=torch.bool)
    mask[vi] = False
    return torch.nonzero(mask).squeeze(1), vi


class DeviceLoader:
    """Minimal, fast loader: uint8 images live on the device; crop+flip are vectorised."""

    def __init__(self, x, y, batch_size, device, train=False, channels_last=False, seed=0):
        self.x, self.y = x.to(device), y.to(device)
        self.bs, self.device, self.train = batch_size, device, train
        self.channels_last = channels_last
        self.mean = torch.tensor(CIFAR_MEAN, device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(CIFAR_STD, device=device).view(1, 3, 1, 1)
        self.gen = torch.Generator(device=device).manual_seed(seed)

    def __len__(self):
        n = len(self.x)
        return n // self.bs if self.train else math.ceil(n / self.bs)

    def _augment(self, x, pad=4):
        B, C, H, W = x.shape
        xp = F.pad(x, (pad, pad, pad, pad))
        i = torch.randint(0, 2 * pad + 1, (B,), device=self.device, generator=self.gen)
        j = torch.randint(0, 2 * pad + 1, (B,), device=self.device, generator=self.gen)
        rows = (i[:, None] + torch.arange(H, device=self.device)).view(B, 1, H, 1).expand(B, C, H, W + 2 * pad)
        x = xp.gather(2, rows)
        cols = (j[:, None] + torch.arange(W, device=self.device)).view(B, 1, 1, W).expand(B, C, H, W)
        x = x.gather(3, cols)
        flip = torch.rand(B, device=self.device, generator=self.gen) < 0.5
        return torch.where(flip.view(B, 1, 1, 1), x.flip(3), x)

    def __iter__(self):
        n = len(self.x)
        idx = (torch.randperm(n, device=self.device, generator=self.gen) if self.train
               else torch.arange(n, device=self.device))
        for s in range(0, n, self.bs):
            b = idx[s:s + self.bs]
            if self.train and len(b) < self.bs:
                break
            xb = self.x[b].float().div_(255.0)
            if self.train:
                xb = self._augment(xb)
            xb = (xb - self.mean) / self.std
            if self.channels_last:
                xb = xb.contiguous(memory_format=torch.channels_last)
            yield xb, self.y[b]


# =============================================================================
# Training / evaluation
# =============================================================================
def autocast_ctx(device, enabled):
    if device.type == "cuda" and enabled:
        bf16 = torch.cuda.get_device_capability()[0] >= 8   # T4/V100: fp16; A100/H100/L4: bf16
        return torch.autocast("cuda", dtype=torch.bfloat16 if bf16 else torch.float16)
    return contextlib.nullcontext()


def needs_grad_scaler(device, enabled):
    return device.type == "cuda" and enabled and torch.cuda.get_device_capability()[0] < 8


def kd_loss(student_logits, teacher_logits, y, T, alpha, label_smoothing):
    ce = F.cross_entropy(student_logits, y, label_smoothing=label_smoothing)
    kl = F.kl_div(F.log_softmax(student_logits.float() / T, 1), F.log_softmax(teacher_logits.float() / T, 1),
                  reduction="batchmean", log_target=True) * (T * T)
    return alpha * kl + (1.0 - alpha) * ce


def train_model(model, train_loader, val_loader, device, *, epochs, lr, wd, teacher=None, kd_T=4.0,
                kd_alpha=0.9, label_smoothing=0.0, warmup_epochs=0, amp=True, max_steps=None, tag=""):
    """SGD + Nesterov, linear warm-up + cosine decay (per step), best-val checkpoint selection."""
    decay, no_decay = [], []
    for p in model.parameters():
        if p.requires_grad:
            (no_decay if p.ndim <= 1 else decay).append(p)
    opt = torch.optim.SGD([{"params": decay, "weight_decay": wd}, {"params": no_decay, "weight_decay": 0.0}],
                          lr=lr, momentum=0.9, nesterov=True)
    spe = len(train_loader) if max_steps is None else min(max_steps, len(train_loader))
    total, warm = max(1, epochs * spe), warmup_epochs * spe

    def lr_lambda(step):
        if step < warm:
            return (step + 1) / warm
        return 0.5 * (1.0 + math.cos(math.pi * (step - warm) / max(1, total - warm)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=needs_grad_scaler(device, amp))
    if teacher is not None:
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad_(False)

    best_acc, best_state = -1.0, None
    for ep in range(epochs):
        model.train()
        t0 = time.time()
        loss_sum = torch.zeros((), device=device)
        correct = torch.zeros((), device=device)
        seen = 0
        for it, (x, y) in enumerate(train_loader):
            if it >= spe:
                break
            with autocast_ctx(device, amp):
                out = model(x)
                if teacher is not None:
                    with torch.no_grad():
                        t_out = teacher(x)
                    loss = kd_loss(out, t_out, y, kd_T, kd_alpha, label_smoothing)
                else:
                    loss = F.cross_entropy(out, y, label_smoothing=label_smoothing)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            loss_sum += loss.detach() * len(y)
            correct += (out.argmax(1) == y).sum()
            seen += len(y)
        val_acc = evaluate(model, val_loader, device, amp)["acc"]
        if val_acc > best_acc:
            best_acc = val_acc
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        log(f"  [{tag}] epoch {ep + 1:3d}/{epochs}  loss {loss_sum.item() / max(1, seen):.4f}  "
            f"train-acc {100 * correct.item() / max(1, seen):6.2f}  val-acc {100 * val_acc:6.2f}  "
            f"best {100 * best_acc:6.2f}  lr {sched.get_last_lr()[0]:.4f}  ({time.time() - t0:.1f}s)")
    if best_state is not None:
        model.load_state_dict(best_state)
    return best_acc


@torch.inference_mode()
def predict(model, loader, device, amp=True):
    model.eval()
    logits, labels = [], []
    for x, y in loader:
        with autocast_ctx(device, amp):
            out = model(x)
        logits.append(out.float())
        labels.append(y)
    return torch.cat(logits), torch.cat(labels)


def calibration_metrics(logits, labels, n_bins=15):
    probs = logits.softmax(1)
    conf, pred = probs.max(1)
    correct = (pred == labels).float()
    ece = torch.zeros((), device=logits.device)
    edges = torch.linspace(0, 1, n_bins + 1, device=logits.device)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.float().mean() * (correct[m].mean() - conf[m].mean()).abs()
    onehot = F.one_hot(labels, logits.shape[1]).float()
    return {
        "acc": correct.mean().item(),
        "nll": F.cross_entropy(logits, labels).item(),
        "ece": ece.item(),
        "brier": ((probs - onehot) ** 2).sum(1).mean().item(),
    }


def evaluate(model, loader, device, amp=True):
    return calibration_metrics(*predict(model, loader, device, amp))


@torch.no_grad()
def recalibrate_bn(model, loader, device, num_batches=60, amp=True):
    """Re-estimate BN running statistics (cumulative average) on un-augmented training data."""
    bns = [m for m in model.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    momenta = [bn.momentum for bn in bns]
    for bn in bns:
        bn.reset_running_stats()
        bn.momentum = None
    model.train()
    for i, (x, _) in enumerate(loader):
        if i >= num_batches:
            break
        with autocast_ctx(device, amp):
            model(x)
    for bn, mom in zip(bns, momenta):
        bn.momentum = mom
    model.eval()


# =============================================================================
# Cost measurement
# =============================================================================
def count_params(model):
    return sum(p.numel() for p in model.parameters())


def serialized_size_mb(model):
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.tell() / 1e6


@torch.no_grad()
def profile_layers(model):
    """Per-layer input/output spatial sizes and MACs for a single 3x32x32 image."""
    model = copy.deepcopy(model).cpu().float().eval()
    info, hooks = {}, []

    def hook(name):
        def fn(mod, inp, out):
            x = inp[0]
            if isinstance(mod, nn.Conv2d):
                macs = out[0].numel() * (mod.in_channels // mod.groups) * mod.kernel_size[0] * mod.kernel_size[1]
                info[name] = {"in_hw": tuple(x.shape[-2:]), "out_hw": tuple(out.shape[-2:]), "macs": macs}
            else:
                info[name] = {"macs": mod.in_features * mod.out_features}
        return fn

    for name, m in model.named_modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            hooks.append(m.register_forward_hook(hook(name)))
    model(torch.zeros(1, 3, 32, 32))
    for h in hooks:
        h.remove()
    return info


def count_macs(model):
    return sum(v["macs"] for v in profile_layers(model).values())


@torch.inference_mode()
def measure_latency_ms(model, device, batch_size, runs, warmup, channels_last=False):
    model.eval()
    x = torch.randn(batch_size, 3, 32, 32, device=device)
    if channels_last:
        x = x.contiguous(memory_format=torch.channels_last)
    for _ in range(warmup):
        model(x)
    times = []
    for _ in range(runs):
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1e3)
    return float(np.median(times))


def latency_report(model, device, args):
    res = {}
    cpu_model = copy.deepcopy(model).cpu().float().to(memory_format=torch.contiguous_format).eval()
    res["lat_cpu_b1_ms"] = measure_latency_ms(cpu_model, torch.device("cpu"), 1, args.lat_runs, 10)
    del cpu_model
    if device.type == "cuda":  # fp32 on GPU for a like-for-like comparison with the baseline
        res["lat_gpu_b1_ms"] = measure_latency_ms(model, device, 1, args.lat_runs * 2, 20, args.channels_last)
        res["lat_gpu_b256_ms"] = measure_latency_ms(model, device, 256, args.lat_runs, 10, args.channels_last)
    return res


# =============================================================================
# Low-rank factorisation
# =============================================================================
class LowRankConv2d(nn.Sequential):
    """A conv replaced by a chain of thinner convs (plain Sequential: works with pruning/quantisation tools)."""

    def __init__(self, *mods, method="svd", ranks=()):
        super().__init__(*mods)
        self.lr_method, self.lr_ranks = method, tuple(int(r) for r in ranks)

    def extra_repr(self):
        return f"method={self.lr_method}, ranks={self.lr_ranks}"


def effective_method(conv: nn.Conv2d, method: str) -> str:
    kh, kw = conv.kernel_size
    if (kh, kw) == (1, 1) or (method == "spatial" and (kh == 1 or kw == 1)):
        return "svd"
    return method


def _weight_matrix(W, method):
    O, I, kh, kw = W.shape
    if method == "svd":      # rows: output channels, cols: (in, kh, kw)
        return W.reshape(O, I * kh * kw)
    if method == "spatial":  # rows: (in, kh), cols: (out, kw)   [Jaderberg scheme 2]
        return W.permute(1, 2, 0, 3).reshape(I * kh, O * kw)
    raise ValueError(method)


def _leading_left_vectors(M, r):
    """Top-r left singular vectors of M via the (small) Gram matrix."""
    evals, evecs = torch.linalg.eigh(M @ M.T)
    return evecs[:, torch.argsort(evals, descending=True)[:r]]


def tucker2(W, r_out, r_in, iters=10):
    """Tucker-2 on modes (out, in) of a 4-D kernel: HOSVD initialisation + HOOI iterations."""
    O, I, kh, kw = W.shape
    U_out = _leading_left_vectors(W.reshape(O, -1), r_out)
    U_in = _leading_left_vectors(W.permute(1, 0, 2, 3).reshape(I, -1), r_in)
    for _ in range(iters):
        Y = torch.einsum("oikl,or->rikl", W, U_out)
        U_in = _leading_left_vectors(Y.permute(1, 0, 2, 3).reshape(I, -1), r_in)
        Y = torch.einsum("oikl,is->oskl", W, U_in)
        U_out = _leading_left_vectors(Y.reshape(O, -1), r_out)
    core = torch.einsum("oikl,or,is->rskl", W, U_out, U_in)
    return U_out, U_in, core


def build_lowrank(conv: nn.Conv2d, method: str, ranks) -> LowRankConv2d:
    """Create the factorised structure (weights uninitialised)."""
    assert conv.groups == 1 and conv.padding_mode == "zeros" and isinstance(conv.padding, tuple)
    I, O = conv.in_channels, conv.out_channels
    (kh, kw), (sh, sw), (ph, pw), (dh, dw) = conv.kernel_size, conv.stride, conv.padding, conv.dilation
    bias = conv.bias is not None
    if method == "svd":
        r = ranks[0]
        mods = [nn.Conv2d(I, r, (kh, kw), (sh, sw), (ph, pw), (dh, dw), bias=False),
                nn.Conv2d(r, O, 1, bias=bias)]
    elif method == "spatial":
        r = ranks[0]
        mods = [nn.Conv2d(I, r, (kh, 1), (sh, 1), (ph, 0), (dh, 1), bias=False),
                nn.Conv2d(r, O, (1, kw), (1, sw), (0, pw), (1, dw), bias=bias)]
    elif method == "tucker":
        r_out, r_in = ranks
        mods = [nn.Conv2d(I, r_in, 1, bias=False),
                nn.Conv2d(r_in, r_out, (kh, kw), (sh, sw), (ph, pw), (dh, dw), bias=False),
                nn.Conv2d(r_out, O, 1, bias=bias)]
    else:
        raise ValueError(method)
    return LowRankConv2d(*mods, method=method, ranks=ranks)


@torch.no_grad()
def init_lowrank(lr: LowRankConv2d, conv: nn.Conv2d, hooi_iters=10):
    """Closed-form optimal (or HOOI) factors of the original kernel."""
    W = conv.weight.detach().double().cpu()
    O, I, kh, kw = W.shape
    method, ranks = lr.lr_method, lr.lr_ranks
    if method in ("svd", "spatial"):
        r = ranks[0]
        U, S, Vh = torch.linalg.svd(_weight_matrix(W, method), full_matrices=False)
        sq = S[:r].sqrt()
        A, B = U[:, :r] * sq, sq[:, None] * Vh[:r]      # M ~= A @ B
        if method == "svd":
            ws = [B.reshape(r, I, kh, kw), A.reshape(O, r, 1, 1)]
        else:
            ws = [A.T.reshape(r, I, kh, 1), B.reshape(r, O, kw).permute(1, 0, 2).reshape(O, r, 1, kw)]
    else:
        r_out, r_in = ranks
        U_out, U_in, core = tucker2(W, r_out, r_in, hooi_iters)
        ws = [U_in.T.reshape(r_in, I, 1, 1), core, U_out.reshape(O, r_out, 1, 1)]
    ref = conv.weight
    for mod, w in zip(lr, ws):
        mod.weight.copy_(w.to(dtype=ref.dtype, device=ref.device))
    if conv.bias is not None:
        lr[-1].bias.copy_(conv.bias)
    lr.to(device=ref.device, dtype=ref.dtype)
    return lr


# ---------------------------- rank selection ---------------------------------
@dataclass
class LayerInfo:
    name: str
    method: str
    shape: tuple            # (O, I, kh, kw)
    in_hw: tuple
    out_hw: tuple
    energies: list          # cumulative normalised spectral energy, one array per factor mode
    max_ranks: tuple
    spectrum: np.ndarray = field(default=None, repr=False)


def lowrank_cost(info: LayerInfo, ranks):
    O, I, kh, kw = info.shape
    (Hi, Wi), (Ho, Wo) = info.in_hw, info.out_hw
    if info.method == "svd":
        r = ranks[0]
        return r * (I * kh * kw + O), r * I * kh * kw * Ho * Wo + O * r * Ho * Wo
    if info.method == "spatial":
        r = ranks[0]
        return r * (I * kh + O * kw), r * I * kh * Ho * Wi + O * r * kw * Ho * Wo
    r_out, r_in = ranks
    return (I * r_in + r_in * r_out * kh * kw + r_out * O,
            I * r_in * Hi * Wi + r_in * r_out * kh * kw * Ho * Wo + r_out * O * Ho * Wo)


def dense_cost(info: LayerInfo):
    O, I, kh, kw = info.shape
    Ho, Wo = info.out_hw
    return O * I * kh * kw, O * I * kh * kw * Ho * Wo


@torch.no_grad()
def analyse_layers(model, method, include_1x1=True):
    prof = profile_layers(model)
    infos = []
    for name, m in model.named_modules():
        if not isinstance(m, nn.Conv2d) or name in SKIP_LAYERS or m.groups != 1:
            continue
        if m.kernel_size == (1, 1) and not include_1x1:
            continue
        eff = effective_method(m, method)
        W = m.weight.detach().double().cpu()
        O, I, kh, kw = W.shape
        cum = lambda s: (torch.cumsum(s ** 2, 0) / (s ** 2).sum()).numpy()
        if eff in ("svd", "spatial"):
            s = torch.linalg.svdvals(_weight_matrix(W, eff))
            energies, max_ranks, spec = [cum(s)], (len(s),), s.numpy()
        else:
            s_out = torch.linalg.svdvals(W.reshape(O, -1))
            s_in = torch.linalg.svdvals(W.permute(1, 0, 2, 3).reshape(I, -1))
            energies, max_ranks, spec = [cum(s_out), cum(s_in)], (O, I), s_out.numpy()
        infos.append(LayerInfo(name, eff, (O, I, kh, kw), prof[name]["in_hw"], prof[name]["out_hw"],
                               energies, max_ranks, spec))
    return infos


def rank_for_energy(cum, tau, multiple, max_rank):
    r = int(np.searchsorted(cum, tau - 1e-12) + 1)
    r = int(math.ceil(r / multiple) * multiple)
    return max(1, min(r, max_rank))


def plan_for_tau(infos, tau, multiple, keep_frac, metric):
    plan = {}
    for info in infos:
        ranks = tuple(rank_for_energy(e, tau, multiple, mr) for e, mr in zip(info.energies, info.max_ranks))
        (p, m), (op, om) = lowrank_cost(info, ranks), dense_cost(info)
        c, oc, other, o_other = (p, op, m, om) if metric == "params" else (m, om, p, op)
        plan[info.name] = None if (c > keep_frac * oc or other > o_other) else (info.method, ranks)
    return plan


def plan_for_rank_frac(infos, frac, multiple, keep_frac, metric):
    """Uniform rank: every layer gets rank = frac x its channel count (Tucker: frac x C_out and frac x C_in),
    rounded up to `multiple`. Layers where this saves nothing stay dense."""
    plan = {}
    rnd = lambda c, mx: max(1, min(mx, int(math.ceil(frac * c / multiple) * multiple)))
    for info in infos:
        O, I = info.shape[:2]
        ranks = (rnd(O, info.max_ranks[0]),) if info.method != "tucker" else (rnd(O, O), rnd(I, I))
        (p, m), (op, om) = lowrank_cost(info, ranks), dense_cost(info)
        c, oc, other, o_other = (p, op, m, om) if metric == "params" else (m, om, p, op)
        plan[info.name] = None if (c > keep_frac * oc or other > o_other) else (info.method, ranks)
    return plan


def plan_cost(infos, plan, base_params, base_macs):
    params, macs = base_params, base_macs
    for info in infos:
        if plan.get(info.name):
            (p, m), (op, om) = lowrank_cost(info, plan[info.name][1]), dense_cost(info)
            params += p - op
            macs += m - om
    return params, macs


def search_plan(infos, base_params, base_macs, ratio, multiple, keep_frac, metric):
    """Largest shared energy threshold tau whose plan meets the target compression ratio."""
    idx = 0 if metric == "params" else 1
    budget = (base_params, base_macs)[idx] / ratio
    lo, hi = 0.0, 1.0
    if plan_cost(infos, plan_for_tau(infos, 0.0, multiple, keep_frac, metric), base_params, base_macs)[idx] > budget:
        log(f"  ! target x{ratio} not reachable with rank multiple {multiple}; using the smallest ranks")
        return 0.0, plan_for_tau(infos, 0.0, multiple, keep_frac, metric)
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        cost = plan_cost(infos, plan_for_tau(infos, mid, multiple, keep_frac, metric), base_params, base_macs)[idx]
        lo, hi = (mid, hi) if cost <= budget else (lo, mid)
    return lo, plan_for_tau(infos, lo, multiple, keep_frac, metric)


def apply_plan(model, plan, init=True, hooi_iters=10):
    """Replace convs in-place. plan: {layer_name: (method, ranks) or None}."""
    for name, spec in plan.items():
        if not spec:
            continue
        method, ranks = spec
        parent, child = get_submodule_parent(model, name)
        conv = getattr(parent, child)
        lr = build_lowrank(conv, method, tuple(ranks)).to(conv.weight.device)
        if init:
            init_lowrank(lr, conv, hooi_iters)
        setattr(parent, child, lr)
    return model


def load_lowrank_model(path, map_location="cpu"):
    """Rebuild a compressed model saved by this script (for robustness / calibration / quantisation)."""
    ckpt = torch.load(path, map_location=map_location, weights_only=False)
    model = apply_plan(resnet34_cifar(), {k: tuple(v) if v else None for k, v in ckpt["plan"].items()}, init=False)
    model.load_state_dict(ckpt["state_dict"])
    return model.eval()


# =============================================================================
# Plots
# =============================================================================
COLORS = {"svd": "#2a78d6", "spatial": "#eb6834", "tucker": "#1baf7a"}
LABELS = {"svd": "Channel SVD", "spatial": "Spatial SVD (Jaderberg)", "tucker": "Tucker-2"}


def make_plots(rows, base_row, spectra, out_dir):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        log("matplotlib not installed - skipping plots")
        return
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.alpha": 0.25, "font.size": 10})
    STAGES = (("bn_recal", "--", "o", "no fine-tuning"), ("finetuned", "-", "s", "fine-tuned (KD)"))
    SCHEME_TXT = {"rank": "uniform rank", "ratio": "auto rank"}
    base_acc = 100 * base_row["test_acc"]

    def series(meth, scheme, stage, xkey):
        return sorted((r[xkey], 100 * r["test_acc"]) for r in rows
                      if r["method"] == meth and r["scheme"] == scheme and r["stage"] == stage)

    schemes = [s for s in ("rank", "ratio") if any(r["scheme"] == s for r in rows)]

    # 1) accuracy vs rank (the main rank comparison)
    if "rank" in schemes:
        fig, ax = plt.subplots(figsize=(7.5, 4.6))
        ax.axhline(base_acc, color="#555", lw=1.2, ls=":", label=f"ResNet-34 baseline ({base_acc:.2f}%)")
        for meth in METHODS:
            for stage, ls, mk, txt in STAGES:
                pts = series(meth, "rank", stage, "level")
                if pts:
                    xs, ys = zip(*pts)
                    ax.plot([100 * x for x in xs], ys, ls=ls, marker=mk, ms=6 if stage == "finetuned" else 4, lw=2,
                            color=COLORS[meth], label=f"{LABELS[meth]} - {txt}")
        ax.set_xlabel("Rank kept (% of each layer's channels)")
        ax.set_ylabel("CIFAR-10 test accuracy (%)")
        ax.set_title("Low-rank ResNet-34: accuracy vs rank")
        ax.legend(fontsize=8, frameon=False)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "acc_vs_rank.png"), dpi=160)
        plt.close(fig)

    # 2) accuracy vs actual compression (fair across methods)
    for xkey, xlabel, fname in (("params_ratio", "Parameter compression (x, log scale)", "acc_vs_params.png"),
                                ("macs_ratio", "MAC reduction (x, log scale)", "acc_vs_macs.png")):
        fig, ax = plt.subplots(figsize=(7.5, 4.6))
        ax.axhline(base_acc, color="#555", lw=1.2, ls=":", label=f"ResNet-34 baseline ({base_acc:.2f}%)")
        for meth in METHODS:
            for scheme in schemes:
                for stage, ls, mk, txt in STAGES:
                    pts = series(meth, scheme, stage, xkey)
                    if pts:
                        xs, ys = zip(*pts)
                        if scheme == "ratio":
                            mk = "^" if stage == "finetuned" else "v"
                        ax.plot(xs, ys, ls=ls, marker=mk, ms=6 if stage == "finetuned" else 4, lw=2,
                                color=COLORS[meth], alpha=1.0 if scheme == "rank" else 0.6,
                                label=f"{LABELS[meth]} - {txt}" + (f" ({SCHEME_TXT[scheme]})" if len(schemes) > 1 else ""))
        ax.set_xscale("log")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("CIFAR-10 test accuracy (%)")
        ax.set_title("Low-rank ResNet-34: accuracy vs compression")
        ax.legend(fontsize=7, frameon=False)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, fname), dpi=160)
        plt.close(fig)

    # 3) singular-value spectra of the baseline
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    n = len(spectra)
    cmap = plt.get_cmap("Blues")
    for k, (name, s) in enumerate(spectra.items()):
        ax.plot(np.arange(1, len(s) + 1) / len(s), s / s[0], lw=1, color=cmap(0.35 + 0.65 * k / max(1, n - 1)))
    ax.set_yscale("log")
    ax.set_xlabel("Normalised rank index (light = early layers, dark = late layers)")
    ax.set_ylabel("Singular value / largest")
    ax.set_title("Singular-value spectra of the baseline conv kernels")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "spectra.png"), dpi=160)
    plt.close(fig)

    # 4) per-layer parameter share kept, fine-tuned models
    ft = [r for r in rows if r["stage"] == "finetuned"]
    if ft:
        layer_names = list(ft[0]["layer_keep"].keys())
        fig, axes = plt.subplots(len(METHODS), 1, figsize=(10, 2.4 * len(METHODS)), sharex=True, squeeze=False)
        for ax, meth in zip(axes[:, 0], METHODS):
            sel = sorted([r for r in ft if r["method"] == meth], key=lambda r: (r["scheme"], r["level"]))
            for j, r in enumerate(sel):
                lab = f"rank {100 * r['level']:g}%" if r["scheme"] == "rank" else f"auto x{r['level']:g}"
                ax.plot(range(len(layer_names)), [100 * r["layer_keep"].get(n, 1.0) for n in layer_names],
                        marker="o", ms=3, lw=1.5, color=COLORS[meth], alpha=0.35 + 0.65 * (j + 1) / len(sel),
                        ls="-" if r["scheme"] == "rank" else "--", label=lab)
            ax.set_ylabel("params kept (%)")
            ax.set_title(LABELS[meth], fontsize=9, loc="left")
            if sel:
                ax.legend(fontsize=7, frameon=False, ncol=len(sel))
        axes[-1, 0].set_xticks(range(len(layer_names)))
        axes[-1, 0].set_xticklabels(layer_names, rotation=90, fontsize=6)
        fig.suptitle("Per-layer parameter share kept after factorisation (100% = layer left dense)")
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "rank_allocation.png"), dpi=160)
        plt.close(fig)


# =============================================================================
# Self-test
# =============================================================================
def self_test():
    torch.manual_seed(0)
    ok = True
    for (I, O, k, s) in [(64, 64, 3, 1), (64, 128, 3, 2), (128, 256, 1, 2), (32, 48, 5, 2)]:
        conv = nn.Conv2d(I, O, k, s, k // 2, bias=True).double()
        x = torch.randn(2, I, 16, 16, dtype=torch.float64)
        for method in METHODS:
            eff = effective_method(conv, method)
            full = ((min(O, I * k * k),) if eff == "svd" else (min(I * k, O * k),) if eff == "spatial" else (O, I))
            lr = init_lowrank(build_lowrank(conv, eff, full).double(), conv)
            err = (lr(x) - conv(x)).abs().max().item()
            good = err < 1e-8
            ok &= good
            print(f"  full-rank {eff:8s} conv{k}x{k} {I}->{O} s{s}: max|diff| = {err:.2e}  {'OK' if good else 'FAIL'}")
    # truncation must equal the Eckart-Young optimum for svd/spatial
    conv = nn.Conv2d(64, 64, 3, 1, 1, bias=False).double()
    for method in ("svd", "spatial"):
        M = _weight_matrix(conv.weight.detach(), method)
        s = torch.linalg.svdvals(M)
        lr = init_lowrank(build_lowrank(conv, method, (16,)).double(), conv)
        if method == "svd":
            W_hat = torch.einsum("or,rikl->oikl", lr[1].weight[:, :, 0, 0], lr[0].weight)
        else:
            W_hat = torch.einsum("orl,rik->oikl", lr[1].weight[:, :, 0, :], lr[0].weight[:, :, :, 0])
        err = (_weight_matrix(W_hat, method) - M).norm().item()
        opt = s[16:].norm().item()
        good = abs(err - opt) < 1e-8
        ok &= good
        print(f"  rank-16 {method:8s} weight error {err:.6f} vs Eckart-Young optimum {opt:.6f}  {'OK' if good else 'FAIL'}")
    # HOOI should not be worse than HOSVD
    W = conv.weight.detach()
    errs = []
    for it in (0, 10):
        U_o, U_i, G = tucker2(W, 16, 16, it)
        errs.append((torch.einsum("rskl,or,is->oikl", G, U_o, U_i) - W).norm().item())
    good = errs[1] <= errs[0] + 1e-12
    ok &= good
    print(f"  Tucker-2 rank (16,16): HOSVD err {errs[0]:.5f}, HOOI err {errs[1]:.5f}  {'OK' if good else 'FAIL'}")
    # rank search hits the requested ratio on ResNet-34
    model = resnet34_cifar()
    bp, bm = count_params(model), count_macs(model)
    for method in METHODS:
        infos = analyse_layers(model, method)
        for ratio in (2, 4):
            tau, plan = search_plan(infos, bp, bm, ratio, 8, 0.9, "params")
            m2 = apply_plan(copy.deepcopy(model), plan, init=False)
            got = bp / count_params(m2)
            good = got >= ratio * 0.999 and model(torch.zeros(1, 3, 32, 32)).shape == m2(torch.zeros(1, 3, 32, 32)).shape
            ok &= good
            print(f"  {method:8s} target x{ratio}: achieved x{got:.2f} (tau={tau:.4f})  {'OK' if good else 'FAIL'}")
        plan = plan_for_rank_frac(infos, 0.25, 8, 0.9, "params")
        m2 = apply_plan(copy.deepcopy(model), plan, init=True, hooi_iters=1)
        good = m2(torch.zeros(1, 3, 32, 32)).shape == (1, 10)
        ok &= good
        print(f"  {method:8s} uniform rank 25%: {sum(1 for v in plan.values() if v)} layers factorised, "
              f"x{bp / count_params(m2):.2f} fewer params  {'OK' if good else 'FAIL'}")
    print("SELF-TEST", "PASSED" if ok else "FAILED")
    return ok


# =============================================================================
# Main experiment
# =============================================================================
def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", default="./data")
    p.add_argument("--out-dir", default="./runs/lowrank")
    p.add_argument("--baseline-ckpt", default="resnet34_cifar10_teacher.pth",
                   help="trained ResNet-34 checkpoint (the team's teacher)")
    p.add_argument("--train-baseline", action="store_true", help="ignore --baseline-ckpt and train a baseline here")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--val-size", type=int, default=5000, help="45,000 train / 5,000 validation")
    p.add_argument("--split", default="auto",
                   choices=["auto", "torch_random_split", "torch_randperm_val_first", "numpy_permutation",
                            "numpy_permutation_val_first", "sklearn_stratified", "sklearn"],
                   help="how the 45k/5k split is made. 'auto' finds the split the teacher was trained with by "
                        "matching the checkpoint's recorded best_val_accuracy")
    p.add_argument("--split-seed", type=int, default=None, help="default: the 'seed' stored in the checkpoint, else 42")
    p.add_argument("--val-indices", default=None,
                   help="file with the exact validation indices (.npy / .json / .pt) - overrides --split")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--eval-batch-size", type=int, default=1000)
    # baseline training (only used without --baseline-ckpt)
    p.add_argument("--baseline-epochs", type=int, default=100)
    p.add_argument("--baseline-lr", type=float, default=0.1)
    # low-rank
    p.add_argument("--methods", nargs="+", default=list(METHODS), choices=METHODS)
    p.add_argument("--rank-fracs", nargs="*", type=float, default=[0.25, 0.5],
                   help="uniform ranks (fraction of each layer's channels) that are fine-tuned")
    p.add_argument("--sweep-rank-fracs", nargs="*", type=float,
                   default=[],
                   help="uniform ranks evaluated without fine-tuning (cheap accuracy-vs-rank curve)")
    p.add_argument("--ratios", nargs="*", type=float, default=[],
                   help="compression targets with automatic (energy-based) per-layer ranks, fine-tuned")
    p.add_argument("--sweep-ratios", nargs="*", type=float, default=[],
                   help="compression targets with automatic ranks, evaluated without fine-tuning")
    p.add_argument("--budget", choices=("params", "macs"), default="params", help="what the ratio refers to")
    p.add_argument("--rank-multiple", type=int, default=8)
    p.add_argument("--keep-frac", type=float, default=0.9,
                   help="leave a layer dense unless factorising it costs <= keep_frac x the dense layer")
    p.add_argument("--no-1x1", action="store_true", help="do not factorise 1x1 shortcut convs")
    p.add_argument("--hooi-iters", type=int, default=10)
    p.add_argument("--bn-batches", type=int, default=60)
    # fine-tuning
    p.add_argument("--ft-epochs", type=int, default=20)
    p.add_argument("--ft-lr", type=float, default=0.01)
    p.add_argument("--wd", type=float, default=5e-4)
    p.add_argument("--kd-alpha", type=float, default=0.9, help="0 = plain cross-entropy fine-tuning")
    p.add_argument("--kd-T", type=float, default=4.0)
    p.add_argument("--label-smoothing", type=float, default=0.0)
    # runtime
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--no-channels-last", action="store_true")
    p.add_argument("--lat-runs", type=int, default=50)
    p.add_argument("--max-steps", type=int, default=None, help="cap steps/epoch (debugging)")
    p.add_argument("--fake-data", action="store_true", help="random tensors instead of CIFAR-10 (pipeline test)")
    p.add_argument("--self-test", action="store_true")
    args, _unknown = p.parse_known_args()   # ignore Jupyter/Colab kernel args when run inside a notebook cell
    return args


def main():
    args = parse_args()
    if args.self_test:
        sys.exit(0 if self_test() else 1)

    os.makedirs(args.out_dir, exist_ok=True)
    log.open(os.path.join(args.out_dir, "log.txt"))
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = not args.no_amp and device.type == "cuda"
    args.channels_last = device.type == "cuda" and not args.no_channels_last
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    env = {"torch": torch.__version__, "device": torch.cuda.get_device_name() if device.type == "cuda" else "cpu",
           "cpu": platform.processor() or platform.machine(), "cpu_threads": torch.get_num_threads(),
           "amp": amp, "channels_last": args.channels_last}
    log("Environment:", json.dumps(env))
    log("Arguments:", json.dumps(vars(args)))
    if device.type == "cpu":
        log("! No GPU found - training/fine-tuning ResNet-34 on CPU will be very slow.")

    # ---------------- data (official test set is only used for final reporting) ----------------
    data = load_cifar10(args.data_dir, fake=args.fake_data)
    x_full, y_full = data["train_full"]
    cl = args.channels_last
    val_size = args.val_size if not args.fake_data else 200

    def to_dev(m):
        m = m.to(device)
        return m.to(memory_format=torch.channels_last) if cl else m

    # ---------------- baseline ----------------
    meta = {}
    if not args.train_baseline:
        if not os.path.isfile(args.baseline_ckpt):
            sys.exit(f"Baseline checkpoint '{args.baseline_ckpt}' not found. Upload it next to this script, pass "
                     f"--baseline-ckpt /path/to/file.pth, or use --train-baseline to train one here.")
        baseline = to_dev(load_baseline(args.baseline_ckpt)).eval()
        meta = checkpoint_meta(args.baseline_ckpt)
        log(f"Loaded baseline from {args.baseline_ckpt}  "
            f"(epoch {meta.get('epoch', '?')}, recorded best val acc {meta.get('best_val_accuracy', '?')}, "
            f"seed {meta.get('seed', '?')})")
        norm = meta.get("normalization")
        if isinstance(norm, dict) and not (np.allclose(norm.get("mean", CIFAR_MEAN), CIFAR_MEAN, atol=1e-3) and
                                           np.allclose(norm.get("std", CIFAR_STD), CIFAR_STD, atol=1e-3)):
            sys.exit(f"Checkpoint normalisation {norm} differs from this script's {CIFAR_MEAN}/{CIFAR_STD}.")

    # ---------------- 45k / 5k train-validation split (same as the teacher) ----------------
    split_seed = args.split_seed if args.split_seed is not None else int(meta.get("seed", 42))
    if args.val_indices:
        tr_idx, va_idx = load_val_indices(args.val_indices, len(y_full))
        split_name = f"indices from {args.val_indices}"
    else:
        cands = split_candidates(y_full, val_size, split_seed)
        if args.split != "auto":
            split_name = args.split
        elif args.train_baseline or "best_val_accuracy" not in meta:
            split_name = "torch_random_split"
        else:
            target = float(meta["best_val_accuracy"])
            target = target / 100 if target > 1 else target
            found = {}
            for name, (ti, vi) in cands.items():
                acc = evaluate(baseline, DeviceLoader(x_full[vi], y_full[vi], args.eval_batch_size, device,
                                                      channels_last=cl), device, amp)["acc"]
                found[name] = acc
                log(f"  split '{name}' (seed {split_seed}): teacher val acc {100 * acc:.2f}%")
            split_name = min(found, key=lambda k: abs(found[k] - target))
            if abs(found[split_name] - target) > 0.0015 and not args.fake_data:
                sys.exit(
                    f"None of the standard splits reproduces the teacher's recorded validation accuracy "
                    f"({100 * target:.2f}%), so the teacher's 45k/5k split could not be identified.\n"
                    f"Ask the teammate who trained it for the split code or the validation indices, then pass "
                    f"--split <name> / --split-seed <seed> or --val-indices <file>.")
            log(f"  -> using split '{split_name}': it reproduces the teacher's validation accuracy "
                f"({100 * found[split_name]:.2f}% vs recorded {100 * target:.2f}%)")
        tr_idx, va_idx = cands[split_name]
    assert len(set(tr_idx.tolist()) & set(va_idx.tolist())) == 0, "train/val overlap"
    with open(os.path.join(args.out_dir, "split_indices.json"), "w") as f:
        json.dump({"split": split_name, "seed": split_seed, "train_indices": sorted(tr_idx.tolist()),
                   "val_indices": sorted(va_idx.tolist())}, f)
    log(f"Data: train {len(tr_idx)}, val {len(va_idx)} (split: {split_name}, seed {split_seed}), "
        f"test {len(data['test'][0])} (official test set - never used for training or any selection)")

    train_loader = DeviceLoader(x_full[tr_idx], y_full[tr_idx], args.batch_size, device, train=True,
                                channels_last=cl, seed=args.seed)
    bn_loader = DeviceLoader(x_full[tr_idx], y_full[tr_idx], 256, device, train=False, channels_last=cl)
    val_loader = DeviceLoader(x_full[va_idx], y_full[va_idx], args.eval_batch_size, device, channels_last=cl)
    test_loader = DeviceLoader(*data["test"], args.eval_batch_size, device, channels_last=cl)

    if args.train_baseline:
        log(f"Training ResNet-34 baseline for {args.baseline_epochs} epochs")
        baseline = to_dev(resnet34_cifar())
        train_model(baseline, train_loader, val_loader, device, epochs=args.baseline_epochs, lr=args.baseline_lr,
                    wd=args.wd, warmup_epochs=2, amp=amp, max_steps=args.max_steps, tag="baseline")
        path = os.path.join(args.out_dir, "resnet34_baseline.pt")
        torch.save({"state_dict": baseline.state_dict(), "arch": "resnet34_cifar", "seed": split_seed}, path)
        log(f"Saved baseline to {path}")
    baseline.eval()
    base_params, base_macs = count_params(baseline), count_macs(baseline)

    rows = []
    infos_by_method = {}

    def record(model, name, method, scheme, level, stage, plan=None, tau=None, latency=None):
        te, va = evaluate(model, test_loader, device, amp), evaluate(model, val_loader, device, amp)
        params, macs = count_params(model), count_macs(model)
        row = {"model": name, "method": method, "scheme": scheme, "level": level, "stage": stage,
               "test_acc": te["acc"], "val_acc": va["acc"], "nll": te["nll"], "ece": te["ece"], "brier": te["brier"],
               "params": params, "params_ratio": base_params / params, "size_mb": serialized_size_mb(model),
               "macs": macs, "macs_ratio": base_macs / macs, "tau": tau,
               "n_factorised": sum(1 for v in (plan or {}).values() if v)}
        row.update(latency or {})
        if plan is not None:
            row["layer_keep"], row["layer_ranks"] = {}, {}
            for info in infos_by_method[method]:
                spec = plan.get(info.name)
                row["layer_keep"][info.name] = (lowrank_cost(info, spec[1])[0] / dense_cost(info)[0]) if spec else 1.0
                row["layer_ranks"][info.name] = list(spec[1]) if spec else "dense"
        rows.append(row)
        log(f"  -> {name:26s} {stage:10s} test {100 * te['acc']:6.2f}%  val {100 * va['acc']:6.2f}%  "
            f"params {params / 1e6:6.2f}M (x{row['params_ratio']:.2f})  MACs {macs / 1e6:7.1f}M "
            f"(x{row['macs_ratio']:.2f})  ECE {te['ece']:.4f}" +
            "".join(f"  {k[4:]} {v:.2f}ms" for k, v in (latency or {}).items()))
        return row

    log("\n=== Baseline ===")
    base_row = record(baseline, "resnet34_baseline", "baseline", "baseline", 1.0, "baseline",
                      latency=latency_report(baseline, device, args))

    # spectra of baseline kernels (for the report)
    spectra = {i.name: i.spectrum for i in analyse_layers(baseline, "svd", include_1x1=False)}

    # experiment list: (scheme, level, fine-tune?)
    configs = []
    for scheme, ft_levels, sweep_levels in (("rank", args.rank_fracs, args.sweep_rank_fracs),
                                            ("ratio", args.ratios, args.sweep_ratios)):
        for lvl in sorted(set(ft_levels) | set(sweep_levels)):
            configs.append((scheme, lvl, lvl in ft_levels and args.ft_epochs > 0))
    n_ft = sum(len(args.methods) for c in configs if c[2])
    log(f"\n{len(configs) * len(args.methods)} low-rank models to evaluate, {n_ft} of them fine-tuned "
        f"for {args.ft_epochs} epochs each")

    # ---------------- low-rank experiments ----------------
    for method in args.methods:
        log(f"\n=== Method: {LABELS[method]} ===")
        t0 = time.time()
        infos = analyse_layers(baseline, method, include_1x1=not args.no_1x1)
        infos_by_method[method] = infos
        log(f"  analysed {len(infos)} conv layers in {time.time() - t0:.1f}s")

        for scheme, level, finetune in configs:
            if scheme == "rank":
                tau = None
                plan = plan_for_rank_frac(infos, level, args.rank_multiple, args.keep_frac, args.budget)
                name = f"lowrank_{method}_rank{100 * level:g}pct"
                desc = f"uniform rank = {100 * level:g}% of channels"
            else:
                tau, plan = search_plan(infos, base_params, base_macs, level, args.rank_multiple, args.keep_frac,
                                        args.budget)
                name = f"lowrank_{method}_x{level:g}"
                desc = f"automatic ranks for x{level:g} compression (energy threshold tau = {tau:.5f})"
            n_fact = sum(1 for v in plan.values() if v)
            log(f"\n  {name}: {desc}, {n_fact}/{len(plan)} layers factorised")
            if n_fact == 0:
                log("  (no layer is cheaper when factorised at this rank - skipped)")
                continue
            model = apply_plan(copy.deepcopy(baseline).float(), plan, init=True, hooi_iters=args.hooi_iters)
            model = to_dev(model)
            if finetune:
                record(model, name, method, scheme, level, "decomposed", plan, tau)
            recalibrate_bn(model, bn_loader, device, args.bn_batches, amp)
            record(model, name, method, scheme, level, "bn_recal", plan, tau)
            if not finetune:
                del model
                continue
            train_model(model, train_loader, val_loader, device, epochs=args.ft_epochs, lr=args.ft_lr, wd=args.wd,
                        teacher=baseline if args.kd_alpha > 0 else None, kd_T=args.kd_T, kd_alpha=args.kd_alpha,
                        label_smoothing=args.label_smoothing, amp=amp, max_steps=args.max_steps, tag=name)
            row = record(model, name, method, scheme, level, "finetuned", plan, tau,
                         latency=latency_report(model, device, args))
            ckpt_path = os.path.join(args.out_dir, f"{name}.pt")
            torch.save({"state_dict": model.state_dict(),
                        "plan": {k: (v[0], list(v[1])) if v else None for k, v in plan.items()},
                        "method": method, "scheme": scheme, "level": level, "tau": tau, "arch": "resnet34_cifar",
                        "metrics": {k: v for k, v in row.items() if k not in ("layer_keep", "layer_ranks")}},
                       ckpt_path)
            log(f"  saved {ckpt_path}")
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()
            write_outputs(args, env, base_row, rows, spectra)   # keep results on disk if the session dies

    write_outputs(args, env, base_row, rows, spectra)
    print_summary(base_row, rows)
    log(f"\nResults, plots and checkpoints written to {os.path.abspath(args.out_dir)}")


def write_outputs(args, env, base_row, rows, spectra):
    all_rows = [base_row] + [r for r in rows if r is not base_row]
    cols = ["model", "method", "scheme", "level", "stage", "test_acc", "val_acc", "nll", "ece", "brier", "params",
            "params_ratio", "size_mb", "macs", "macs_ratio", "lat_cpu_b1_ms", "lat_gpu_b1_ms", "lat_gpu_b256_ms",
            "tau", "n_factorised"]
    with open(os.path.join(args.out_dir, "results.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(all_rows)
    with open(os.path.join(args.out_dir, "results.json"), "w") as f:
        json.dump({"environment": env, "args": vars(args), "rows": all_rows}, f, indent=2, default=float)
    make_plots([r for r in rows if r is not base_row], base_row, spectra, args.out_dir)


def print_summary(base_row, rows):
    log("\n=== Summary: fine-tuned models vs baseline (CIFAR-10 test set) ===")
    hdr = (f"{'model':28s} {'acc %':>7s} {'d-acc':>6s} {'params M':>9s} {'x':>5s} {'MACs M':>8s} {'x':>5s} "
           f"{'MB':>6s} {'ECE':>6s} {'CPU b1 ms':>9s} {'GPU b1':>7s} {'GPU b256':>8s}")
    log(hdr)
    log("-" * len(hdr))
    nan = float("nan")
    for r in [base_row] + sorted([r for r in rows if r["stage"] == "finetuned"],
                                 key=lambda r: (r["method"], r["scheme"], r["level"])):
        log(f"{r['model']:28s} {100 * r['test_acc']:7.2f} {100 * (r['test_acc'] - base_row['test_acc']):+6.2f} "
            f"{r['params'] / 1e6:9.2f} {r['params_ratio']:5.2f} {r['macs'] / 1e6:8.1f} {r['macs_ratio']:5.2f} "
            f"{r['size_mb']:6.1f} {r['ece']:6.4f} {r.get('lat_cpu_b1_ms', nan):9.2f} "
            f"{r.get('lat_gpu_b1_ms', nan):7.2f} {r.get('lat_gpu_b256_ms', nan):8.2f}")


if __name__ == "__main__":
    main()
