#!/usr/bin/env python3
"""Compare packed W8/W4/W2 post-training weight quantization for CIFAR-10 ResNet-34.

The model stores signed, symmetric, per-output-channel weights at the requested
bit width. Activations, BatchNorm, and residual operations remain FP32. This
script packs low-bit weights on disk and materializes them as FP32 weights at
load time because this Apple Silicon QNNPACK environment has no native INT4/2
ResNet convolution kernel. Reported steady-state latency is therefore for the
unpacked FP32 convolution path; weight-unpack time is reported separately.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import platform
import statistics
import sys
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms


PRECISIONS = (8, 4, 2)
WRAPPER_KEYS = ("state_dict", "model_state_dict", "model", "net", "weights")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True, type=Path)
    p.add_argument("--data-dir", type=Path, default=Path("./data"))
    p.add_argument("--output-dir", type=Path, default=Path("./precision_results"))
    p.add_argument("--eval-batch-size", type=int, default=128)
    p.add_argument("--latency-images", type=int, default=2048)
    p.add_argument("--latency-batch-sizes", type=int, nargs="+", default=(1, 128))
    p.add_argument("--warmup-batches", type=int, default=10)
    p.add_argument("--latency-repeats", type=int, default=3)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--seed", type=int, default=2026)
    return p.parse_args()


def find_state_dict(obj: Any) -> tuple[Mapping[str, torch.Tensor], str]:
    if (isinstance(obj, Mapping) and obj and
            all(isinstance(k, str) and torch.is_tensor(v) for k, v in obj.items())):
        return obj, "root"
    if isinstance(obj, Mapping):
        for key in WRAPPER_KEYS:
            if key in obj:
                nested = obj[key]
                if (isinstance(nested, Mapping) and nested and
                        all(isinstance(k, str) and torch.is_tensor(v) for k, v in nested.items())):
                    return nested, f"root.{key}"
    raise ValueError("Checkpoint must contain a tensor state_dict (raw or under model_state_dict).")


def build_teacher() -> nn.Module:
    model = models.resnet34(weights=None)
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    model.fc = nn.Linear(512, 10)
    return model


def pack_signed(q: torch.Tensor, bits: int) -> torch.Tensor:
    """Pack signed two's-complement integers into bytes, low-order value first."""
    values_per_byte = 8 // bits
    mask = (1 << bits) - 1
    values = q.reshape(-1).to(torch.int16).bitwise_and(mask)
    pad = (-values.numel()) % values_per_byte
    if pad:
        values = F.pad(values, (0, pad))
    shifts = torch.arange(values_per_byte, dtype=torch.int16) * bits
    packed = (values.reshape(-1, values_per_byte) << shifts).sum(dim=1)
    return packed.to(torch.uint8).contiguous()


def unpack_signed(packed: torch.Tensor, bits: int, count: int) -> torch.Tensor:
    values_per_byte = 8 // bits
    mask = (1 << bits) - 1
    shifts = torch.arange(values_per_byte, dtype=torch.int16)
    shifts = shifts * bits
    codes = (packed.to(torch.int16).reshape(-1, 1) >> shifts.reshape(1, -1)) & mask
    codes = codes.reshape(-1)[:count]
    sign = 1 << (bits - 1)
    return torch.where(codes >= sign, codes - (1 << bits), codes).to(torch.int8)


def quantize_and_pack(weight: torch.Tensor, bits: int) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
    """Symmetric per-output-channel quantization and packed storage."""
    original = weight.detach().cpu().to(torch.float32).contiguous()
    rows = original.reshape(original.shape[0], -1)
    qmax = (1 << (bits - 1)) - 1
    scales = rows.abs().amax(dim=1).div(qmax).clamp_min(1e-12)
    q = torch.round(rows / scales[:, None]).clamp(-qmax, qmax).to(torch.int8)
    reconstructed = q.to(torch.float32) * scales[:, None]
    diff = reconstructed - rows
    stats = {
        "weight_mae": diff.abs().mean().item(),
        "weight_rmse": diff.square().mean().sqrt().item(),
        "weight_max_abs_error": diff.abs().max().item(),
        "weight_relative_l2_error_percent":
            (diff.norm() / rows.norm().clamp_min(1e-12)).item() * 100.0,
        "weight_original_l2_squared": rows.square().sum().item(),
        "weight_values": rows.numel(),
    }
    return pack_signed(q.reshape_as(original), bits), scales, stats


class PackedWeightModule(nn.Module):
    def __init__(self, source: nn.Module, bits: int):
        super().__init__()
        self.bits = int(bits)
        self.weight_shape = tuple(source.weight.shape)
        packed, scales, stats = quantize_and_pack(source.weight, self.bits)
        self.register_buffer("packed_weight", packed)
        self.register_buffer("weight_scales", scales)
        self.register_buffer("weight_shape_tensor", torch.tensor(self.weight_shape, dtype=torch.int64))
        bias = None if source.bias is None else source.bias.detach().cpu().clone()
        self.register_buffer("bias", bias)
        self._materialized_weight: torch.Tensor | None = None
        self.quantization_stats = stats

    def materialize(self) -> float:
        start = time.perf_counter()
        q = unpack_signed(self.packed_weight, self.bits, int(torch.tensor(self.weight_shape).prod()))
        q = q.reshape(self.weight_shape).to(torch.float32)
        scale_shape = (self.weight_shape[0],) + (1,) * (len(self.weight_shape) - 1)
        self._materialized_weight = q * self.weight_scales.reshape(scale_shape)
        return time.perf_counter() - start

    @property
    def materialized_weight_bytes(self) -> int:
        return 0 if self._materialized_weight is None else self._materialized_weight.numel() * 4


class PackedConv2d(PackedWeightModule):
    def __init__(self, source: nn.Conv2d, bits: int):
        super().__init__(source, bits)
        self.stride = source.stride
        self.padding = source.padding
        self.dilation = source.dilation
        self.groups = source.groups
        self.padding_mode = source.padding_mode
        self._reversed_padding_repeated_twice = source._reversed_padding_repeated_twice

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self._materialized_weight
        if weight is None:
            self.materialize()
            weight = self._materialized_weight
        if self.padding_mode != "zeros":
            x = F.pad(x, self._reversed_padding_repeated_twice, mode=self.padding_mode)
            padding = (0, 0)
        else:
            padding = self.padding
        return F.conv2d(x, weight, self.bias, self.stride, padding, self.dilation, self.groups)


class PackedLinear(PackedWeightModule):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self._materialized_weight
        if weight is None:
            self.materialize()
            weight = self._materialized_weight
        return F.linear(x, weight, self.bias)


def replace_with_packed_weights(module: nn.Module, bits: int, stats: list[dict[str, float]]) -> None:
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Conv2d):
            packed = PackedConv2d(child, bits)
            stats.append(packed.quantization_stats)
            setattr(module, name, packed)
        elif isinstance(child, nn.Linear):
            packed = PackedLinear(child, bits)
            stats.append(packed.quantization_stats)
            setattr(module, name, packed)
        else:
            replace_with_packed_weights(child, bits, stats)


def estimate_complexity(model: nn.Module) -> dict[str, int | float]:
    counts = {"macs": 0}

    def hook(module: nn.Module, _inputs: tuple[Any, ...], output: torch.Tensor) -> None:
        if isinstance(module, nn.Conv2d):
            kh, kw = module.kernel_size
            counts["macs"] += output.numel() * (module.in_channels // module.groups) * kh * kw
        elif isinstance(module, nn.Linear):
            counts["macs"] += output.numel() * module.in_features

    handles = [m.register_forward_hook(hook) for m in model.modules()
               if isinstance(m, (nn.Conv2d, nn.Linear))]
    try:
        with torch.inference_mode():
            model(torch.zeros(1, 3, 32, 32))
    finally:
        for handle in handles:
            handle.remove()
    macs = int(counts["macs"])
    return {"parameter_count": sum(p.numel() for p in model.parameters()),
            "estimated_macs_per_image": macs, "estimated_flops_per_image": 2 * macs}


def materialize_all(model: nn.Module) -> tuple[float, int]:
    total_seconds = 0.0
    materialized_bytes = 0
    for module in model.modules():
        if isinstance(module, PackedWeightModule):
            total_seconds += module.materialize()
            materialized_bytes += module.materialized_weight_bytes
    return total_seconds, materialized_bytes


def evaluate(model: nn.Module, batches: list[tuple[torch.Tensor, torch.Tensor]],
             class_names: list[str], reference_logits: torch.Tensor | None = None
             ) -> tuple[dict[str, Any], torch.Tensor, float]:
    model.eval()
    correct = total = 0
    loss_sum = 0.0
    class_correct = [0] * len(class_names)
    class_total = [0] * len(class_names)
    logits_parts = []
    abs_sum = sq_sum = ref_sq_sum = cosine_sum = 0.0
    max_abs = 0.0
    offset = 0
    start = time.perf_counter()
    with torch.inference_mode():
        for images, labels in batches:
            logits = model(images)
            predictions = logits.argmax(1)
            loss_sum += F.cross_entropy(logits, labels, reduction="sum").item()
            correct += (predictions == labels).sum().item()
            total += labels.numel()
            for class_id in range(len(class_names)):
                mask = labels == class_id
                class_total[class_id] += mask.sum().item()
                class_correct[class_id] += ((predictions == labels) & mask).sum().item()
            cpu_logits = logits.detach().cpu()
            logits_parts.append(cpu_logits)
            if reference_logits is not None:
                reference = reference_logits[offset:offset + labels.numel()]
                difference = cpu_logits - reference
                abs_sum += difference.abs().sum().item()
                sq_sum += difference.square().sum().item()
                ref_sq_sum += reference.square().sum().item()
                max_abs = max(max_abs, difference.abs().max().item())
                cosine_sum += F.cosine_similarity(cpu_logits, reference, dim=1).sum().item()
            offset += labels.numel()
    elapsed = time.perf_counter() - start
    all_logits = torch.cat(logits_parts)
    metrics: dict[str, Any] = {
        "accuracy_percent": 100.0 * correct / total,
        "cross_entropy_loss": loss_sum / total,
        "evaluated_images": total,
        "full_test_inference_seconds": elapsed,
        "per_class_accuracy_percent": {
            class_names[i]: (100.0 * class_correct[i] / class_total[i]) if class_total[i] else None
            for i in range(len(class_names))
        },
    }
    if reference_logits is not None:
        n = all_logits.numel()
        metrics.update({
            "logit_mae_vs_fp32": abs_sum / n,
            "logit_rmse_vs_fp32": (sq_sum / n) ** 0.5,
            "max_abs_logit_difference_vs_fp32": max_abs,
            "relative_logit_l2_error_percent_vs_fp32":
                ((sq_sum / ref_sq_sum) ** 0.5 * 100.0) if ref_sq_sum else 0.0,
            "mean_logit_cosine_similarity_vs_fp32": cosine_sum / total,
        })
    return metrics, all_logits, elapsed


def benchmark(model: nn.Module, images: torch.Tensor, batch_size: int,
              warmup_batches: int, repeats: int) -> dict[str, Any]:
    model.eval()
    batches = [images[i:i + batch_size] for i in range(0, len(images), batch_size)]
    with torch.inference_mode():
        for batch in batches[:warmup_batches]:
            model(batch)
        durations = []
        for _ in range(repeats):
            start = time.perf_counter()
            for batch in batches:
                model(batch)
            durations.append(time.perf_counter() - start)
    mean_s = statistics.mean(durations)
    std_s = statistics.stdev(durations) if len(durations) > 1 else 0.0
    n = len(images)
    return {
        "batch_size": batch_size,
        "timed_images": n,
        "mean_inference_seconds_for_timed_subset": mean_s,
        "std_inference_seconds_for_timed_subset": std_s,
        "latency_ms_per_image": mean_s * 1000.0 / n,
        "latency_std_ms_per_image": std_s * 1000.0 / n,
        "latency_cv_percent": std_s * 100.0 / mean_s if mean_s else 0.0,
        "images_per_second": n / mean_s,
        "repeat_seconds": durations,
    }


def save_weights(model: nn.Module, path: Path) -> int:
    torch.save(model.state_dict(), path)
    return path.stat().st_size


def aggregate_weight_error(stats: list[dict[str, float]]) -> dict[str, float]:
    total = sum(int(x["weight_values"]) for x in stats)
    # Each module's RMSE and MAE are combined by their respective element counts.
    abs_sum = sum(x["weight_mae"] * x["weight_values"] for x in stats)
    sq_sum = sum((x["weight_rmse"] ** 2) * x["weight_values"] for x in stats)
    original_sq = sum(x["weight_original_l2_squared"] for x in stats)
    return {
        "quantized_weight_tensors": len(stats),
        "quantized_weight_values": total,
        "weight_mae": abs_sum / total,
        "weight_rmse": (sq_sum / total) ** 0.5,
        "weight_max_abs_error": max(x["weight_max_abs_error"] for x in stats),
        "weight_relative_l2_error_percent": (sq_sum / original_sq) ** 0.5 * 100.0,
    }


def state_tensor_bytes(state: Mapping[str, torch.Tensor]) -> int:
    return sum(t.numel() * t.element_size() for t in state.values() if torch.is_tensor(t))


def quantized_payload_bytes(model: nn.Module) -> int:
    total = 0
    for module in model.modules():
        if isinstance(module, PackedWeightModule):
            total += module.packed_weight.numel() * module.packed_weight.element_size()
            total += module.weight_scales.numel() * module.weight_scales.element_size()
    return total


def load_packed_model(path: str | Path, bits: int) -> nn.Module:
    """Rebuild a packed model saved by this script and materialize it for FP32 execution."""
    model = build_teacher()
    replace_with_packed_weights(model, bits, [])
    packed_state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(packed_state, strict=True)
    model.eval()
    materialize_all(model)
    return model


def main() -> int:
    args = parse_args()
    if min(args.eval_batch_size, args.latency_images, args.threads, args.latency_repeats) < 1:
        raise ValueError("Batch sizes, latency images, threads, and repeats must be positive")
    if not args.latency_batch_sizes or any(x < 1 for x in args.latency_batch_sizes):
        raise ValueError("Latency batch sizes must be positive")
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    obj = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    state, location = find_state_dict(obj)
    metadata = {k: v for k, v in obj.items() if k not in WRAPPER_KEYS} if isinstance(obj, Mapping) else {}
    teacher = build_teacher()
    teacher.load_state_dict(state, strict=True)
    teacher.eval()
    complexity = estimate_complexity(teacher)
    print(f"Checkpoint: {args.checkpoint}")
    print(f"State dict: {location}; strict load passed; architecture: CIFAR ResNet-34")
    print(f"PyTorch {torch.__version__}; torchvision {__import__('torchvision').__version__}; "
          f"machine {platform.machine()}; CPU threads {torch.get_num_threads()}")

    normalization = metadata.get("normalization", {})
    mean = tuple(normalization.get("mean", (0.4914, 0.4822, 0.4465)))
    std = tuple(normalization.get("std", (0.2470, 0.2435, 0.2616)))
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean, std)])
    test_ds = datasets.CIFAR10(str(args.data_dir), train=False, download=True, transform=transform)
    test_loader = DataLoader(test_ds, batch_size=args.eval_batch_size, shuffle=False,
                             num_workers=args.workers)
    test_batches = list(test_loader)
    all_test_images = torch.cat([x for x, _ in test_batches])
    timing_images = all_test_images[:min(args.latency_images, len(all_test_images))]

    fp32_file = args.output_dir / "fp32_state_dict.pth"
    fp32_size = save_weights(teacher, fp32_file)
    fp32_state_bytes = state_tensor_bytes(teacher.state_dict())
    fp32_quantizable_weight_bytes = sum(
        module.weight.numel() * module.weight.element_size()
        for module in teacher.modules() if isinstance(module, (nn.Conv2d, nn.Linear)))
    fp32_metrics, reference_logits, _ = evaluate(teacher, test_batches, test_ds.classes)
    fp32_latency = {str(bs): benchmark(teacher, timing_images, bs, args.warmup_batches,
                                       args.latency_repeats)
                    for bs in args.latency_batch_sizes}
    results: list[dict[str, Any]] = [{
        "model": "FP32", "precision_bits": 32, "precision_label": "baseline",
        "quantization_scheme": "none", "calibration_images": None,
        **fp32_metrics, **complexity, "serialized_state_dict_bytes": fp32_size,
        "size_reduction_percent": 0.0,
        "weight_unpack_seconds": 0.0,
        "packed_quantized_weight_payload_bytes": fp32_quantizable_weight_bytes,
        "materialized_weight_bytes": fp32_quantizable_weight_bytes,
        "state_tensor_bytes": fp32_state_bytes,
        "estimated_resident_tensor_bytes_after_unpack": fp32_state_bytes,
        "latency_by_batch_size": fp32_latency,
    }]
    print(f"FP32 accuracy={fp32_metrics['accuracy_percent']:.4f}% "
          f"loss={fp32_metrics['cross_entropy_loss']:.6f} size={fp32_size} bytes")

    for bits, label in ((8, "high_precision"), (4, "medium_precision"), (2, "low_precision")):
        model = build_teacher()
        model.load_state_dict(state, strict=True)
        model.eval()
        weight_stats: list[dict[str, float]] = []
        start_convert = time.perf_counter()
        replace_with_packed_weights(model, bits, weight_stats)
        conversion_seconds = time.perf_counter() - start_convert
        size = save_weights(model, args.output_dir / f"int{bits}_packed_state_dict.pth")
        unpack_seconds, materialized_bytes = materialize_all(model)
        metrics, _logits, _ = evaluate(model, test_batches, test_ds.classes, reference_logits)
        latency = {str(bs): benchmark(model, timing_images, bs, args.warmup_batches,
                                      args.latency_repeats)
                   for bs in args.latency_batch_sizes}
        for key, item in latency.items():
            baseline_ms = fp32_latency[key]["latency_ms_per_image"]
            item["speed_ratio_vs_fp32"] = baseline_ms / item["latency_ms_per_image"]
            item["latency_change_percent_vs_fp32"] = (item["latency_ms_per_image"] / baseline_ms - 1) * 100
        weight_error = aggregate_weight_error(weight_stats)
        row = {
            "model": f"INT{bits}", "precision_bits": bits, "precision_label": label,
            "quantization_scheme": "weight-only; symmetric per-output-channel; FP32 activations",
            "calibration_images": 0,
            "calibration_note": "Not applicable: weight-only quantization; scales come from weights.",
            "conversion_seconds": conversion_seconds,
            "weight_unpack_seconds": unpack_seconds,
            "materialized_weight_bytes": materialized_bytes,
            "packed_quantized_weight_payload_bytes": quantized_payload_bytes(model),
            "state_tensor_bytes": state_tensor_bytes(model.state_dict()),
            "estimated_resident_tensor_bytes_after_unpack":
                state_tensor_bytes(model.state_dict()) + materialized_bytes,
            **metrics, **complexity, **weight_error,
            "accuracy_change_vs_fp32_percentage_points":
                metrics["accuracy_percent"] - fp32_metrics["accuracy_percent"],
            "loss_change_vs_fp32": metrics["cross_entropy_loss"] - fp32_metrics["cross_entropy_loss"],
            "serialized_state_dict_bytes": size,
            "size_reduction_percent": 100.0 * (1.0 - size / fp32_size),
            "latency_by_batch_size": latency,
        }
        results.append(row)
        print(f"INT{bits} accuracy={metrics['accuracy_percent']:.4f}% "
              f"loss={metrics['cross_entropy_loss']:.6f} size={size} bytes "
              f"weight_RMSE={weight_error['weight_rmse']:.6g} "
              + " ".join(f"B{bs}={latency[str(bs)]['latency_ms_per_image']:.4f}ms/img"
                         for bs in args.latency_batch_sizes))
        del model

    report = {
        "experiment": {
            "checkpoint": str(args.checkpoint.resolve()),
            "checkpoint_top_level_type": type(obj).__name__,
            "state_dict_location": location,
            "checkpoint_metadata": metadata,
            "torch_version": torch.__version__,
            "torchvision_version": __import__("torchvision").__version__,
            "platform": platform.platform(),
            "machine": platform.machine(),
            "compute_backend": "PyTorch CPU FP32 convolution after packed-weight materialization",
            "integer_inference_backend": "None for INT4/INT2 convolution in this environment",
            "cpu_threads": torch.get_num_threads(),
            "normalization_mean": list(mean),
            "normalization_std": list(std),
            "test_images": len(test_ds),
            "evaluation_batch_size": args.eval_batch_size,
            "latency_images": len(timing_images),
            "latency_batch_sizes": list(args.latency_batch_sizes),
            "latency_repeats": args.latency_repeats,
            "latency_warmup_batches": args.warmup_batches,
            "model_complexity": complexity,
        },
        "results": results,
        "notes": [
            "INT8/INT4/INT2 refer to weight bit width; activations and BatchNorm remain FP32.",
            "The labels high (W8), medium (W4), and low (W2) are convenient experiment labels, not standardized names; lower bit width usually increases weight error, but measured accuracy/error is reported without assuming monotonic behavior.",
            "Weights use symmetric per-output-channel scales. INT2 uses signed values {-1, 0, 1}; the -2 code is unused.",
            "Calibration images are not used by this weight-only method; zero is reported and marked not applicable.",
            "Packed files store low-bit weights. The script unpacks and dequantizes weights to FP32 before inference because this environment has no native low-bit ResNet convolution kernel.",
            "Therefore size reduction is real for the saved packed state_dict, but runtime memory expands to FP32 weights and latency is not native INT8/INT4/INT2 kernel latency.",
            "The latency timer excludes the separately reported one-time weight-unpacking step. estimated_resident_tensor_bytes_after_unpack includes serialized model tensors plus the newly materialized FP32 convolution/linear weights; it is an estimate of tensor storage, not total process RSS.",
            "Weight MAE/RMSE compare original and quantized-dequantized Conv2d/Linear weights. Logit drift compares end-to-end outputs with FP32.",
            "Estimated MAC/FLOP count includes Conv2d and Linear only; two FLOPs per MAC; excludes bias, BatchNorm, activations, pooling, and residual additions.",
            "FP32 and all quantized candidates use the same 10,000-image CIFAR-10 test set and normalization.",
        ],
    }
    json_path = args.output_dir / "precision_results.json"
    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    flat_rows = []
    for row in results:
        flat = {k: v for k, v in row.items() if k != "latency_by_batch_size"}
        for batch_key, timing in row["latency_by_batch_size"].items():
            for key, value in timing.items():
                flat[f"batch{batch_key}_{key}"] = value
        flat_rows.append(flat)
    csv_path = args.output_dir / "precision_results.csv"
    fields = sorted({key for row in flat_rows for key in row})
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(flat_rows)
    inspection = {
        "checkpoint": str(args.checkpoint.resolve()),
        "top_level_type": type(obj).__name__,
        "state_dict_location": location,
        "wrapper_metadata": metadata,
        "entry_count": len(state),
        "keys_and_tensors": {k: {"shape": list(v.shape), "dtype": str(v.dtype)} for k, v in state.items()},
    }
    (args.output_dir / "checkpoint_inspection.json").write_text(
        json.dumps(inspection, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {json_path}, {csv_path}, packed state_dicts, and checkpoint inspection.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise
