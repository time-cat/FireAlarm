"""
evaluate_firealarm_c.py
=======================

Evaluate the exported int8 FireAlarm C model against the original PyTorch
checkpoint, and estimate the embedded resource footprint of the generated C
code.

This script does three things:
  1. Reports model memory estimates from the exporter (weights + activations)
  2. Builds the generated C source into a DLL with the local GCC toolchain
  3. Runs the DLL through ctypes and compares it with PyTorch on fused samples

Example:
  python evaluate_firealarm_c.py \
    --checkpoint checkpoints/best_model.pth \
    --c-file firealarm_model.c \
    --dll-file firealarm_model.dll \
    --data-root dataset_fused

The script expects the generated C file to keep the same inference interface:
  - int firealarm_infer(const float input[INPUT_C * INPUT_H * INPUT_W], float logits[NUM_CLASSES])
  - firealarm_prediction_t / firealarm_predict remain compatible with the header
"""

from __future__ import annotations

import argparse
import ctypes
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import torch

from dataset import FireAlarmFusedDataset
from firealarm_c_exporter import (
    CLASS_NAMES,
    INPUT_C,
    INPUT_H,
    INPUT_W,
    NUM_CLASSES,
    FireAlarmCNN,
    _infer_model_dims,
    _load_folded_params,
    _model_buffer_bytes,
)


_DLL_DIR_HANDLES: List[object] = []


@dataclass
class SampleResult:
    path: Path
    label: int
    torch_pred: int
    c_pred: int
    torch_logits: np.ndarray
    c_logits: np.ndarray


def collect_samples(root_dir: Path) -> List[Tuple[Path, int]]:
    samples: List[Tuple[Path, int]] = []
    for label, cls_name in enumerate(CLASS_NAMES):
        cls_dir = root_dir / cls_name
        if not cls_dir.is_dir():
            print(f"[WARN] Missing class directory: {cls_dir}")
            continue
        for path in sorted(cls_dir.glob("*.npy")):
            samples.append((path, label))
    if not samples:
        raise RuntimeError(f"No .npy samples found under {root_dir}")
    return samples


def load_sample(path: Path) -> np.ndarray:
    arr = np.load(path)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D sample from {path}, got {arr.shape}")
    if arr.shape == (INPUT_H, INPUT_W, INPUT_C):
        arr = np.transpose(arr, (2, 0, 1))
    elif arr.shape != (INPUT_C, INPUT_H, INPUT_W):
        raise ValueError(
            f"Unsupported sample shape {arr.shape} from {path}; expected (64, 48, 4) or (4, 64, 48)."
        )
    return arr.astype(np.float32, copy=False)


def build_dll(gcc_path: Path, c_file: Path, dll_file: Path) -> None:
    cmd = [
        str(gcc_path),
        "-std=c11",
        "-shared",
        "-O2",
        "-o",
        str(dll_file),
        str(c_file),
        "-lm",
    ]
    print(f"[INFO] Building DLL: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)


def load_c_library(dll_file: Path, runtime_dir: Path | None = None) -> ctypes.CDLL:
    dll_file = dll_file.resolve()
    if runtime_dir is not None and hasattr(os, "add_dll_directory"):
        _DLL_DIR_HANDLES.append(os.add_dll_directory(str(runtime_dir.resolve())))
    if hasattr(os, "add_dll_directory"):
        _DLL_DIR_HANDLES.append(os.add_dll_directory(str(dll_file.parent)))
    lib = ctypes.CDLL(str(dll_file))
    lib.firealarm_infer.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.firealarm_infer.restype = ctypes.c_int
    return lib


def infer_c(lib: ctypes.CDLL, sample: np.ndarray) -> Tuple[int, np.ndarray]:
    input_arr = np.ascontiguousarray(sample, dtype=np.float32)
    output_arr = np.zeros((NUM_CLASSES,), dtype=np.float32)
    in_buf = (ctypes.c_float * input_arr.size)(*input_arr.reshape(-1))
    out_buf = (ctypes.c_float * NUM_CLASSES)()
    class_id = int(lib.firealarm_infer(in_buf, out_buf))
    for i in range(NUM_CLASSES):
        output_arr[i] = float(out_buf[i])
    return class_id, output_arr


@torch.no_grad()
def infer_torch(model: torch.nn.Module, sample: np.ndarray, device: torch.device) -> Tuple[int, np.ndarray]:
    x = torch.from_numpy(sample).unsqueeze(0).to(device=device, dtype=torch.float32)
    logits = model(x).detach().cpu().numpy().reshape(-1).astype(np.float32)
    return int(np.argmax(logits)), logits


def confusion_matrix(num_classes: int = NUM_CLASSES) -> np.ndarray:
    return np.zeros((num_classes, num_classes), dtype=np.int64)


def print_resource_estimate(c_file: Path, h_file: Path, dll_file: Path | None, dims: Dict[str, int]) -> None:
    sizes = _model_buffer_bytes(dims)
    print("[INFO] Embedded resource estimate")
    print(f"[INFO]   weights + scales + biases : {sizes['weights_bytes']} B")
    print(f"[INFO]   peak activation buffers   : {sizes['peak_activation_bytes']} B")
    print(f"[INFO]   total model data          : {sizes['total_bytes']} B")

    if c_file.exists():
        print(f"[INFO]   C source size             : {c_file.stat().st_size} B")
    if h_file.exists():
        print(f"[INFO]   header size               : {h_file.stat().st_size} B")
    if dll_file is not None and dll_file.exists():
        print(f"[INFO]   host DLL size             : {dll_file.stat().st_size} B")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the exported FireAlarm int8 C model.")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/best_model.pth")
    parser.add_argument("--data-root", type=str, default="dataset_fused")
    parser.add_argument("--c-file", type=str, default="firealarm_model.c")
    parser.add_argument("--h-file", type=str, default="firealarm_model.h")
    parser.add_argument("--dll-file", type=str, default="firealarm_model.dll")
    parser.add_argument("--gcc", type=str, default=r"D:\msys64\ucrt64\bin\gcc.exe")
    parser.add_argument("--build-dll", action="store_true", help="Force rebuilding the DLL before evaluation.")
    parser.add_argument("--max-samples", type=int, default=0, help="Optional cap on the number of samples.")
    args = parser.parse_args()

    checkpoint_path = Path(args.checkpoint)
    data_root = Path(args.data_root)
    c_file = Path(args.c_file)
    h_file = Path(args.h_file)
    dll_file = Path(args.dll_file)
    gcc_path = Path(args.gcc)
    gcc_runtime_dir = gcc_path.parent

    params = _load_folded_params(checkpoint_path)
    dims = _infer_model_dims(params)

    print_resource_estimate(c_file, h_file, dll_file if dll_file.exists() else None, dims)

    if args.build_dll or not dll_file.exists():
        build_dll(gcc_path, c_file, dll_file)

    dll_file = dll_file.resolve()
    lib = load_c_library(dll_file, runtime_dir=gcc_runtime_dir)

    model = FireAlarmCNN(in_channels=INPUT_C, num_classes=NUM_CLASSES)
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    model.load_state_dict(state, strict=True)
    model.eval()

    samples = collect_samples(data_root)
    if args.max_samples and args.max_samples > 0:
        samples = samples[: args.max_samples]

    print(f"[INFO] Evaluating {len(samples)} samples from {data_root}")

    torch_cm = confusion_matrix()
    c_cm = confusion_matrix()
    agreement = 0
    torch_correct = 0
    c_correct = 0
    max_logit_diff = 0.0
    mean_logit_diff_sum = 0.0
    max_prob_diff = 0.0
    mean_prob_diff_sum = 0.0
    confidence_diff_sum = 0.0
    results: List[SampleResult] = []

    for path, label in samples:
        sample = load_sample(path)
        torch_pred, torch_logits = infer_torch(model, sample, torch.device("cpu"))
        c_pred, c_logits = infer_c(lib, sample)

        torch_prob = np.exp(torch_logits - np.max(torch_logits))
        torch_prob = (torch_prob / np.sum(torch_prob)).astype(np.float32)
        c_prob = np.exp(c_logits - np.max(c_logits))
        c_prob = (c_prob / np.sum(c_prob)).astype(np.float32)

        logit_diff = np.abs(torch_logits - c_logits)
        prob_diff = np.abs(torch_prob - c_prob)
        max_logit_diff = max(max_logit_diff, float(np.max(logit_diff)))
        max_prob_diff = max(max_prob_diff, float(np.max(prob_diff)))
        mean_logit_diff_sum += float(np.mean(logit_diff))
        mean_prob_diff_sum += float(np.mean(prob_diff))
        confidence_diff_sum += float(abs(torch_prob[torch_pred] - c_prob[c_pred]))

        torch_cm[label, torch_pred] += 1
        c_cm[label, c_pred] += 1
        torch_correct += int(torch_pred == label)
        c_correct += int(c_pred == label)
        agreement += int(torch_pred == c_pred)

        results.append(
            SampleResult(
                path=path,
                label=label,
                torch_pred=torch_pred,
                c_pred=c_pred,
                torch_logits=torch_logits,
                c_logits=c_logits,
            )
        )

    total = len(samples)
    torch_acc = 100.0 * torch_correct / total
    c_acc = 100.0 * c_correct / total
    agreement_rate = 100.0 * agreement / total

    print("\n[RESULT] Accuracy comparison")
    print(f"[RESULT]   PyTorch accuracy : {torch_acc:.2f}%")
    print(f"[RESULT]   int8 C accuracy  : {c_acc:.2f}%")
    print(f"[RESULT]   Accuracy delta   : {c_acc - torch_acc:+.2f} points")
    print(f"[RESULT]   Prediction agree : {agreement_rate:.2f}%")
    print(f"[RESULT]   Mean logit diff  : {mean_logit_diff_sum / total:.6f}")
    print(f"[RESULT]   Max  logit diff  : {max_logit_diff:.6f}")
    print(f"[RESULT]   Mean prob diff   : {mean_prob_diff_sum / total:.6f}")
    print(f"[RESULT]   Max  prob diff   : {max_prob_diff:.6f}")
    print(f"[RESULT]   Mean confidence Δ : {confidence_diff_sum / total:.6f}")

    print("\n[RESULT] Per-class accuracy")
    for idx, name in enumerate(CLASS_NAMES):
        torch_total = int(torch_cm[idx].sum())
        c_total = int(c_cm[idx].sum())
        torch_cls_acc = 100.0 * torch_cm[idx, idx] / torch_total if torch_total else 0.0
        c_cls_acc = 100.0 * c_cm[idx, idx] / c_total if c_total else 0.0
        print(
            f"[RESULT]   {name:<7} | PyTorch={torch_cls_acc:6.2f}% | int8 C={c_cls_acc:6.2f}% | delta={c_cls_acc - torch_cls_acc:+6.2f}"
        )

    print("\n[RESULT] Confusion matrix - PyTorch")
    print(torch_cm)
    print("[RESULT] Confusion matrix - int8 C")
    print(c_cm)

    if results:
        worst = sorted(results, key=lambda r: float(np.max(np.abs(r.torch_logits - r.c_logits))), reverse=True)[:5]
        print("\n[RESULT] Top 5 largest logit deviations")
        for item in worst:
            label_name = CLASS_NAMES[item.label]
            torch_name = CLASS_NAMES[item.torch_pred]
            c_name = CLASS_NAMES[item.c_pred]
            delta = float(np.max(np.abs(item.torch_logits - item.c_logits)))
            print(
                f"[RESULT]   {item.path.name} | label={label_name} | torch={torch_name} | c={c_name} | max|Δlogit|={delta:.6f}"
            )


if __name__ == "__main__":
    main()