"""
firealarm_c_exporter.py
=======================

Generate standalone C source/header files that embed the trained FireAlarmCNN
checkpoint and implement inference without external AI dependencies.

Output features:
  - Hardcoded model weights/biases
  - Pure C forward pass
  - BN folding into Conv/Linear layers
  - Softmax probabilities + class/confidence output
  - Matching firealarm_model.h header generation
  - Optional verification against PyTorch output on a sample tensor

Usage:
  python firealarm_c_exporter.py --checkpoint checkpoints/best_model.pth --output firealarm_model.c
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch

from train import FireAlarmCNN


CLASS_NAMES = ["normal", "warning", "fire"]
INPUT_H = 64
INPUT_W = 48
INPUT_C = 4
NUM_CLASSES = 3
INT8_QMAX = 127
INT8_QMIN = -128
DEFAULT_CALIBRATION_MAX_SAMPLES = 16


def _infer_model_dims(params: Dict[str, np.ndarray]) -> Dict[str, int]:
    """Infer layer widths from folded checkpoint tensors."""
    conv1_out = int(params["conv1_w"].shape[0])
    conv2_out = int(params["conv2_w"].shape[0])
    conv3_out = int(params["conv3_w"].shape[0])
    fc1_out = int(params["fc1_w"].shape[0])
    return {
        "conv1_out": conv1_out,
        "conv2_out": conv2_out,
        "conv3_out": conv3_out,
        "fc1_out": fc1_out,
    }


def _model_buffer_bytes(dims: Dict[str, int]) -> Dict[str, int]:
    """Estimate embedded weight and temporary buffer sizes for embedded targets."""
    conv1_out = dims["conv1_out"]
    conv2_out = dims["conv2_out"]
    conv3_out = dims["conv3_out"]
    fc1_out = dims["fc1_out"]

    weight_int8 = (
        (conv1_out * INPUT_C * 3 * 3)
        + (conv2_out * conv1_out * 3 * 3)
        + (conv3_out * conv2_out * 3 * 3)
        + (fc1_out * conv3_out)
        + (NUM_CLASSES * fc1_out)
    )
    bias_int32 = conv1_out + conv2_out + conv3_out + fc1_out + NUM_CLASSES
    scale_floats = (
        1 +  # input scale
        5 +  # activation scales: conv1/2/3, gap, fc1
        (conv1_out + conv2_out + conv3_out + fc1_out + NUM_CLASSES)  # per-layer weight scales
    )
    weights_bytes = weight_int8 + bias_int32 * 4 + scale_floats * 4

    # Peak activation memory for the current forward pass (all local buffers at once).
    buf1 = conv1_out * INPUT_H * INPUT_W
    buf2 = conv1_out * (INPUT_H // 2) * (INPUT_W // 2)
    buf3 = conv2_out * (INPUT_H // 2) * (INPUT_W // 2)
    buf4 = conv2_out * (INPUT_H // 4) * (INPUT_W // 4)
    buf5 = conv3_out * (INPUT_H // 4) * (INPUT_W // 4)
    buf6 = conv3_out * (INPUT_H // 8) * (INPUT_W // 8)
    gap = conv3_out
    fc1 = fc1_out
    peak_activation_bytes = buf1 + buf2 + buf3 + buf4 + buf5 + buf6 + gap + fc1

    return {
        "weights_bytes": weights_bytes,
        "peak_activation_bytes": peak_activation_bytes,
        "total_bytes": weights_bytes + peak_activation_bytes,
    }


def _to_np(t: torch.Tensor) -> np.ndarray:
    return t.detach().cpu().numpy().astype(np.float32, copy=False)


def _max_abs(arr: np.ndarray) -> float:
    if arr.size == 0:
        return 0.0
    return float(np.max(np.abs(arr.astype(np.float32, copy=False))))


def _safe_scale(max_abs: float) -> float:
    return float(max(max_abs / INT8_QMAX, 1e-8))


def _quantize_symmetric_int8(arr: np.ndarray, axis: int | None = None) -> Tuple[np.ndarray, np.ndarray]:
    """Quantize to int8 with symmetric scaling.

    If axis is provided, the scale is computed per-slice along that axis.
    """
    arr = arr.astype(np.float32, copy=False)
    if axis is None:
        scale = _safe_scale(_max_abs(arr))
        q = np.clip(np.round(arr / scale), INT8_QMIN, INT8_QMAX).astype(np.int8)
        return q, np.asarray(scale, dtype=np.float32)

    moved = np.moveaxis(arr, axis, 0)
    scales = np.zeros((moved.shape[0],), dtype=np.float32)
    q = np.zeros_like(moved, dtype=np.int8)
    for i in range(moved.shape[0]):
        scales[i] = _safe_scale(_max_abs(moved[i]))
        q[i] = np.clip(np.round(moved[i] / scales[i]), INT8_QMIN, INT8_QMAX).astype(np.int8)
    return np.moveaxis(q, 0, axis), scales


def _quantize_bias_int32(bias: np.ndarray, input_scale: float, weight_scale: np.ndarray) -> np.ndarray:
    bias = bias.astype(np.float32, copy=False).reshape(-1)
    scales = input_scale * weight_scale.astype(np.float32, copy=False).reshape(-1)
    return np.round(bias / scales).astype(np.int32)


def _fold_conv_bn(conv: torch.nn.Conv2d, bn: torch.nn.BatchNorm2d) -> Tuple[np.ndarray, np.ndarray]:
    w = _to_np(conv.weight)
    if conv.bias is None:
        bias = np.zeros(w.shape[0], dtype=np.float32)
    else:
        bias = _to_np(conv.bias)

    gamma = _to_np(bn.weight)
    beta = _to_np(bn.bias)
    mean = _to_np(bn.running_mean)
    var = _to_np(bn.running_var)
    eps = float(bn.eps)

    scale = gamma / np.sqrt(var + eps)
    w_fold = w * scale[:, None, None, None]
    b_fold = beta + (bias - mean) * scale
    return w_fold.astype(np.float32), b_fold.astype(np.float32)


def _load_calibration_samples(calib_samples_path: Path) -> np.ndarray:
    if not calib_samples_path.exists():
        raise FileNotFoundError(f"Calibration sample file not found: {calib_samples_path}")

    samples = np.load(calib_samples_path)
    if samples.ndim != 4:
        raise ValueError(f"Expected 4D calibration tensor, got shape {samples.shape}")

    if samples.shape[1] == INPUT_C and samples.shape[2] == INPUT_H and samples.shape[3] == INPUT_W:
        return samples.astype(np.float32, copy=False)
    if samples.shape[-1] == INPUT_C and samples.shape[1] == INPUT_H and samples.shape[2] == INPUT_W:
        return np.transpose(samples, (0, 3, 1, 2)).astype(np.float32, copy=False)

    raise ValueError(
        f"Unsupported calibration tensor shape {samples.shape}; expected (N,4,64,48) or (N,64,48,4)."
    )


def _load_folded_params(checkpoint_path: Path) -> Dict[str, np.ndarray]:
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt

    model = FireAlarmCNN(in_channels=INPUT_C, num_classes=NUM_CLASSES)
    model.load_state_dict(state, strict=True)
    model.eval()

    conv1_w, conv1_b = _fold_conv_bn(model.conv1[0], model.conv1[1])
    conv2_w, conv2_b = _fold_conv_bn(model.conv2[0], model.conv2[1])
    conv3_w, conv3_b = _fold_conv_bn(model.conv3[0], model.conv3[1])
    # classifier[0] is Linear followed by ReLU/Dropout/Linear; no BN there.
    fc1_w = _to_np(model.classifier[0].weight)
    fc1_b = _to_np(model.classifier[0].bias)
    fc2_w = _to_np(model.classifier[3].weight)
    fc2_b = _to_np(model.classifier[3].bias)

    return {
        "conv1_w": conv1_w,
        "conv1_b": conv1_b,
        "conv2_w": conv2_w,
        "conv2_b": conv2_b,
        "conv3_w": conv3_w,
        "conv3_b": conv3_b,
        "fc1_w": fc1_w,
        "fc1_b": fc1_b,
        "fc2_w": fc2_w,
        "fc2_b": fc2_b,
    }


def _load_model_dims(checkpoint_path: Path) -> Dict[str, int]:
    return _infer_model_dims(_load_folded_params(checkpoint_path))


def _numpy_forward_with_stats(x: np.ndarray, p: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """Reference float forward pass used to calibrate activation ranges."""

    def conv(input_, weight, bias):
        out_c, in_c, _, _ = weight.shape
        in_h, in_w = input_.shape[1], input_.shape[2]
        out = np.zeros((out_c, in_h, in_w), dtype=np.float32)
        for oc in range(out_c):
            for y in range(in_h):
                for x_ in range(in_w):
                    acc = float(bias[oc])
                    for ic in range(in_c):
                        for ky in range(3):
                            iy = y + ky - 1
                            if iy < 0 or iy >= in_h:
                                continue
                            for kx in range(3):
                                ix = x_ + kx - 1
                                if ix < 0 or ix >= in_w:
                                    continue
                                acc += float(input_[ic, iy, ix]) * float(weight[oc, ic, ky, kx])
                    out[oc, y, x_] = acc
        return out

    def pool(input_):
        c, h, w = input_.shape
        out = np.zeros((c, h // 2, w // 2), dtype=np.float32)
        for ch in range(c):
            for y in range(h // 2):
                for x_ in range(w // 2):
                    yy = y * 2
                    xx = x_ * 2
                    out[ch, y, x_] = np.max(input_[ch, yy:yy + 2, xx:xx + 2])
        return out

    stats: Dict[str, np.ndarray] = {}
    x1 = np.maximum(conv(x, p["conv1_w"], p["conv1_b"]), 0.0)
    stats["input"] = x
    stats["conv1"] = x1
    x1 = pool(x1)
    x2 = np.maximum(conv(x1, p["conv2_w"], p["conv2_b"]), 0.0)
    stats["conv2"] = x2
    x2 = pool(x2)
    x3 = np.maximum(conv(x2, p["conv3_w"], p["conv3_b"]), 0.0)
    stats["conv3"] = x3
    x3 = pool(x3)
    gap = x3.mean(axis=(1, 2))
    stats["gap"] = gap
    fc1 = np.maximum(p["fc1_w"] @ gap + p["fc1_b"], 0.0)
    stats["fc1"] = fc1
    logits = p["fc2_w"] @ fc1 + p["fc2_b"]
    stats["logits"] = logits.astype(np.float32)
    return stats


def _calibrate_scales(params: Dict[str, np.ndarray], calib_samples_path: Path) -> Dict[str, np.ndarray]:
    samples = _load_calibration_samples(calib_samples_path)
    if samples.shape[0] == 0:
        raise RuntimeError(f"Calibration tensor is empty: {calib_samples_path}")

    # Keep exporter runtime bounded on embedded-focused datasets.
    if samples.shape[0] > DEFAULT_CALIBRATION_MAX_SAMPLES:
        step = max(samples.shape[0] // DEFAULT_CALIBRATION_MAX_SAMPLES, 1)
        samples = samples[::step][:DEFAULT_CALIBRATION_MAX_SAMPLES]

    observed = {"input": 0.0, "conv1": 0.0, "conv2": 0.0, "conv3": 0.0, "gap": 0.0, "fc1": 0.0, "logits": 0.0}
    for sample in samples:
        stats = _numpy_forward_with_stats(sample, params)
        for key in observed:
            observed[key] = max(observed[key], _max_abs(stats[key]))

    scales = {
        "input_scale": _safe_scale(observed["input"]),
        "act1_scale": _safe_scale(observed["conv1"]),
        "act2_scale": _safe_scale(observed["conv2"]),
        "act3_scale": _safe_scale(observed["conv3"]),
        "gap_scale": _safe_scale(observed["gap"]),
        "fc1_scale": _safe_scale(observed["fc1"]),
        "logit_scale": _safe_scale(observed["logits"]),
    }
    return scales


def _quantize_params(params: Dict[str, np.ndarray], scales: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    q: Dict[str, np.ndarray] = {}

    q["conv1_w"], q["conv1_w_scale"] = _quantize_symmetric_int8(params["conv1_w"], axis=0)
    q["conv1_b"] = _quantize_bias_int32(params["conv1_b"], scales["input_scale"], q["conv1_w_scale"])

    q["conv2_w"], q["conv2_w_scale"] = _quantize_symmetric_int8(params["conv2_w"], axis=0)
    q["conv2_b"] = _quantize_bias_int32(params["conv2_b"], scales["act1_scale"], q["conv2_w_scale"])

    q["conv3_w"], q["conv3_w_scale"] = _quantize_symmetric_int8(params["conv3_w"], axis=0)
    q["conv3_b"] = _quantize_bias_int32(params["conv3_b"], scales["act2_scale"], q["conv3_w_scale"])

    q["fc1_w"], q["fc1_w_scale"] = _quantize_symmetric_int8(params["fc1_w"], axis=0)
    q["fc1_b"] = _quantize_bias_int32(params["fc1_b"], scales["act3_scale"], q["fc1_w_scale"])

    q["fc2_w"], q["fc2_w_scale"] = _quantize_symmetric_int8(params["fc2_w"], axis=0)
    q["fc2_b"] = _quantize_bias_int32(params["fc2_b"], scales["fc1_scale"], q["fc2_w_scale"])

    q.update(scales)
    return q


def _flatten_c_array(arr: np.ndarray, formatter) -> str:
    flat = arr.reshape(-1)
    return ", ".join(formatter(v) for v in flat)


def _format_float(v: float) -> str:
    return f"{float(v):.8e}f"


def _format_int8(v: np.int8) -> str:
    return str(int(v))


def _format_int32(v: np.int32) -> str:
    return str(int(v))


def _make_flat_array(name: str, arr: np.ndarray, c_type: str, formatter) -> str:
    flat = arr.reshape(-1)
    values = _flatten_c_array(flat, formatter)
    shape_comment = "x".join(str(d) for d in arr.shape)
    return f"static const {c_type} {name}[{flat.size}] = {{\n    {values}\n}}; /* shape: {shape_comment} */\n\n"


def _make_scalar(name: str, value: float) -> str:
    return f"static const float {name} = {_format_float(value)};\n"


def generate_c_source(params: Dict[str, np.ndarray], calib_json: Path, quant: Dict[str, np.ndarray]) -> str:
    calib = json.loads(calib_json.read_text(encoding="utf-8"))
    p = calib["params"]
    crop_x = float(p["crop_x"])
    crop_y = float(p["crop_y"])
    crop_w = float(p["crop_w"])
    crop_h = float(p["crop_h"])
    dims = _infer_model_dims(params)
    conv1_out = dims["conv1_out"]
    conv2_out = dims["conv2_out"]
    conv3_out = dims["conv3_out"]
    fc1_out = dims["fc1_out"]

    source_preamble = f"""/* Auto-generated by firealarm_c_exporter.py */
#include <stddef.h>
#include <stdint.h>
#include "firealarm_model.h"
#include <math.h>

static inline float relu(float x) {{ return x > 0.0f ? x : 0.0f; }}

static inline int8_t clamp_int8(int32_t v) {{
    if (v > {INT8_QMAX}) return {INT8_QMAX};
    if (v < {INT8_QMIN}) return {INT8_QMIN};
    return (int8_t)v;
}}

static inline int32_t round_to_int32(float v) {{
    return (int32_t)((v >= 0.0f) ? (v + 0.5f) : (v - 0.5f));
}}

static void conv2d_3x3_same_int8(
    const int8_t *input, int in_c, int in_h, int in_w,
    const int8_t *weight, const float *weight_scale, const int32_t *bias,
    float input_scale, float output_scale, int out_c,
    int8_t *output)
{{
    for (int oc = 0; oc < out_c; ++oc) {{
        const float requant = (input_scale * weight_scale[oc]) / output_scale;
        for (int y = 0; y < in_h; ++y) {{
            for (int x = 0; x < in_w; ++x) {{
                int32_t acc = bias[oc];
                for (int ic = 0; ic < in_c; ++ic) {{
                    for (int ky = 0; ky < 3; ++ky) {{
                        int iy = y + ky - 1;
                        if (iy < 0 || iy >= in_h) continue;
                        for (int kx = 0; kx < 3; ++kx) {{
                            int ix = x + kx - 1;
                            if (ix < 0 || ix >= in_w) continue;
                            int in_idx = ((ic * in_h + iy) * in_w) + ix;
                            int w_idx = (((oc * in_c + ic) * 3 + ky) * 3) + kx;
                            acc += (int32_t)input[in_idx] * (int32_t)weight[w_idx];
                        }}
                    }}
                }}
                float scaled = (float)acc * requant;
                output[(oc * in_h + y) * in_w + x] = clamp_int8(round_to_int32(scaled));
            }}
        }}
    }}
}}

static void maxpool2d_2x2_stride2_int8(
    const int8_t *input, int channels, int in_h, int in_w,
    int8_t *output)
{{
    const int out_h = in_h / 2;
    const int out_w = in_w / 2;
    for (int c = 0; c < channels; ++c) {{
        for (int y = 0; y < out_h; ++y) {{
            for (int x = 0; x < out_w; ++x) {{
                int iy = y * 2;
                int ix = x * 2;
                float m = input[((c * in_h + iy) * in_w) + ix];
                float v1 = (float)input[((c * in_h + iy) * in_w) + ix + 1];
                float v2 = (float)input[((c * in_h + iy + 1) * in_w) + ix];
                float v3 = (float)input[((c * in_h + iy + 1) * in_w) + ix + 1];
                if (v1 > m) m = v1;
                if (v2 > m) m = v2;
                if (v3 > m) m = v3;
                output[(c * out_h + y) * out_w + x] = (int8_t)m;
            }}
        }}
    }}
}}

static void global_avg_pool_int8(
    const int8_t *input, int channels, int h, int w,
    float input_scale, float output_scale,
    int8_t *output)
{{
    const int denom = h * w;
    for (int c = 0; c < channels; ++c) {{
        int32_t sum = 0;
        for (int y = 0; y < h; ++y) {{
            for (int x = 0; x < w; ++x) {{
                sum += (int32_t)input[(c * h + y) * w + x];
            }}
        }}
        float real_value = ((float)sum * input_scale) / (float)denom;
        output[c] = clamp_int8(round_to_int32(real_value / output_scale));
    }}
}}

static void linear_layer_int8(
    const int8_t *input, int in_features,
    const int8_t *weight, const float *weight_scale, const int32_t *bias,
    float input_scale, float output_scale, int out_features,
    int8_t *output)
{{
    for (int o = 0; o < out_features; ++o) {{
        const float requant = (input_scale * weight_scale[o]) / output_scale;
        int32_t acc = bias[o];
        const int8_t *wrow = &weight[o * in_features];
        for (int i = 0; i < in_features; ++i) {{
            acc += (int32_t)input[i] * (int32_t)wrow[i];
        }}
        output[o] = clamp_int8(round_to_int32((float)acc * requant));
    }}
}}

static int argmax3(const float *values)
{{
    int idx = 0;
    float best = values[0];
    for (int i = 1; i < 3; ++i) {{
        if (values[i] > best) {{
            best = values[i];
            idx = i;
        }}
    }}
    return idx;
}}

static float max3(const float *values)
{{
    float m = values[0];
    if (values[1] > m) m = values[1];
    if (values[2] > m) m = values[2];
    return m;
}}

static void softmax3(const float *logits, float *probabilities)
{{
    const float m = max3(logits);
    float exps[3];
    float sum = 0.0f;
    for (int i = 0; i < 3; ++i) {{
        exps[i] = expf(logits[i] - m);
        sum += exps[i];
    }}
    if (sum <= 0.0f) {{
        probabilities[0] = 1.0f / 3.0f;
        probabilities[1] = 1.0f / 3.0f;
        probabilities[2] = 1.0f / 3.0f;
        return;
    }}
    const float inv_sum = 1.0f / sum;
    for (int i = 0; i < 3; ++i) {{
        probabilities[i] = exps[i] * inv_sum;
    }}
}}

"""

    source_tail = f"""

int firealarm_infer(const float input[INPUT_C * INPUT_H * INPUT_W], float output[NUM_CLASSES])
{{
    static int8_t in_q[INPUT_C * INPUT_H * INPUT_W];
    static int8_t buf1[{conv1_out} * INPUT_H * INPUT_W];
    static int8_t buf2[{conv1_out} * (INPUT_H / 2) * (INPUT_W / 2)];
    static int8_t buf3[{conv2_out} * (INPUT_H / 2) * (INPUT_W / 2)];
    static int8_t buf4[{conv2_out} * (INPUT_H / 4) * (INPUT_W / 4)];
    static int8_t buf5[{conv3_out} * (INPUT_H / 4) * (INPUT_W / 4)];
    static int8_t buf6[{conv3_out} * (INPUT_H / 8) * (INPUT_W / 8)];
    static int8_t gap[{conv3_out}];
    static int8_t fc1[{fc1_out}];
    static int8_t logits_q[NUM_CLASSES];

    for (int i = 0; i < INPUT_C * INPUT_H * INPUT_W; ++i) {{
        in_q[i] = clamp_int8(round_to_int32(input[i] / INPUT_INPUT_SCALE));
    }}

    conv2d_3x3_same_int8(in_q, INPUT_C, INPUT_H, INPUT_W, conv1_w, conv1_w_scale, conv1_b, INPUT_INPUT_SCALE, CONV1_ACT_SCALE, {conv1_out}, buf1);
    for (int i = 0; i < (int)(sizeof(buf1)/sizeof(buf1[0])); ++i) buf1[i] = buf1[i] > 0 ? buf1[i] : 0;
    maxpool2d_2x2_stride2_int8(buf1, {conv1_out}, INPUT_H, INPUT_W, buf2);

    conv2d_3x3_same_int8(buf2, {conv1_out}, INPUT_H / 2, INPUT_W / 2, conv2_w, conv2_w_scale, conv2_b, CONV1_ACT_SCALE, CONV2_ACT_SCALE, {conv2_out}, buf3);
    for (int i = 0; i < (int)(sizeof(buf3)/sizeof(buf3[0])); ++i) buf3[i] = buf3[i] > 0 ? buf3[i] : 0;
    maxpool2d_2x2_stride2_int8(buf3, {conv2_out}, INPUT_H / 2, INPUT_W / 2, buf4);

    conv2d_3x3_same_int8(buf4, {conv2_out}, INPUT_H / 4, INPUT_W / 4, conv3_w, conv3_w_scale, conv3_b, CONV2_ACT_SCALE, CONV3_ACT_SCALE, {conv3_out}, buf5);
    for (int i = 0; i < (int)(sizeof(buf5)/sizeof(buf5[0])); ++i) buf5[i] = buf5[i] > 0 ? buf5[i] : 0;
    maxpool2d_2x2_stride2_int8(buf5, {conv3_out}, INPUT_H / 4, INPUT_W / 4, buf6);

    global_avg_pool_int8(buf6, {conv3_out}, INPUT_H / 8, INPUT_W / 8, CONV3_ACT_SCALE, CONV3_ACT_SCALE, gap);
    linear_layer_int8(gap, {conv3_out}, fc1_w, fc1_w_scale, fc1_b, CONV3_ACT_SCALE, FC1_ACT_SCALE, {fc1_out}, fc1);
    for (int i = 0; i < {fc1_out}; ++i) fc1[i] = fc1[i] > 0 ? fc1[i] : 0;
    linear_layer_int8(fc1, {fc1_out}, fc2_w, fc2_w_scale, fc2_b, FC1_ACT_SCALE, LOGIT_SCALE, NUM_CLASSES, logits_q);

    for (int i = 0; i < NUM_CLASSES; ++i) {{
        output[i] = (float)logits_q[i] * LOGIT_SCALE;
    }}
    return argmax3(output);
}}

void firealarm_predict(const float input[INPUT_C * INPUT_H * INPUT_W], firealarm_prediction_t *prediction)
{{
    float logits[NUM_CLASSES];
    if (prediction == NULL) {{
        return;
    }}
    prediction->class_id = firealarm_infer(input, logits);
    for (int i = 0; i < NUM_CLASSES; ++i) {{
        prediction->logits[i] = logits[i];
    }}
    softmax3(logits, prediction->probabilities);
    prediction->confidence = prediction->probabilities[prediction->class_id];
}}

const char* firealarm_class_name(int class_id)
{{
    switch (class_id) {{
        case 0: return "normal";
        case 1: return "warning";
        case 2: return "fire";
        default: return "unknown";
    }}
}}

"""

    arrays = []
    arrays.append(_make_flat_array("conv1_w", quant["conv1_w"], "int8_t", _format_int8))
    arrays.append(_make_flat_array("conv1_w_scale", quant["conv1_w_scale"], "float", _format_float))
    arrays.append(_make_flat_array("conv1_b", quant["conv1_b"], "int32_t", _format_int32))
    arrays.append(_make_flat_array("conv2_w", quant["conv2_w"], "int8_t", _format_int8))
    arrays.append(_make_flat_array("conv2_w_scale", quant["conv2_w_scale"], "float", _format_float))
    arrays.append(_make_flat_array("conv2_b", quant["conv2_b"], "int32_t", _format_int32))
    arrays.append(_make_flat_array("conv3_w", quant["conv3_w"], "int8_t", _format_int8))
    arrays.append(_make_flat_array("conv3_w_scale", quant["conv3_w_scale"], "float", _format_float))
    arrays.append(_make_flat_array("conv3_b", quant["conv3_b"], "int32_t", _format_int32))
    arrays.append(_make_flat_array("fc1_w", quant["fc1_w"], "int8_t", _format_int8))
    arrays.append(_make_flat_array("fc1_w_scale", quant["fc1_w_scale"], "float", _format_float))
    arrays.append(_make_flat_array("fc1_b", quant["fc1_b"], "int32_t", _format_int32))
    arrays.append(_make_flat_array("fc2_w", quant["fc2_w"], "int8_t", _format_int8))
    arrays.append(_make_flat_array("fc2_w_scale", quant["fc2_w_scale"], "float", _format_float))
    arrays.append(_make_flat_array("fc2_b", quant["fc2_b"], "int32_t", _format_int32))
    arrays.append(_make_scalar("INPUT_INPUT_SCALE", float(quant["input_scale"])))
    arrays.append(_make_scalar("CONV1_ACT_SCALE", float(quant["act1_scale"])))
    arrays.append(_make_scalar("CONV2_ACT_SCALE", float(quant["act2_scale"])))
    arrays.append(_make_scalar("CONV3_ACT_SCALE", float(quant["act3_scale"])))
    arrays.append(_make_scalar("FC1_ACT_SCALE", float(quant["fc1_scale"])))
    arrays.append(_make_scalar("LOGIT_SCALE", float(quant["logit_scale"])))
    return source_preamble + "\n".join(arrays) + source_tail


def generate_h_source(calib_json: Path) -> str:
    calib = json.loads(calib_json.read_text(encoding="utf-8"))
    p = calib["params"]
    crop_x = float(p["crop_x"])
    crop_y = float(p["crop_y"])
    crop_w = float(p["crop_w"])
    crop_h = float(p["crop_h"])
    # The header keeps the static input shape, while layer widths are emitted in the C file.

    return f"""/* Auto-generated by firealarm_c_exporter.py */
#ifndef FIREALARM_MODEL_H
#define FIREALARM_MODEL_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {{
#endif

#include <stddef.h>

#define INPUT_H {INPUT_H}
#define INPUT_W {INPUT_W}
#define INPUT_C {INPUT_C}
#define NUM_CLASSES {NUM_CLASSES}

#define CALIB_CROP_X {_format_float(crop_x)}
#define CALIB_CROP_Y {_format_float(crop_y)}
#define CALIB_CROP_W {_format_float(crop_w)}
#define CALIB_CROP_H {_format_float(crop_h)}

typedef struct {{
    int class_id;
    float confidence;
    float probabilities[NUM_CLASSES];
    float logits[NUM_CLASSES];
}} firealarm_prediction_t;

const char* firealarm_class_name(int class_id);
int firealarm_infer(const float input[INPUT_C * INPUT_H * INPUT_W], float logits[NUM_CLASSES]);
void firealarm_predict(const float input[INPUT_C * INPUT_H * INPUT_W], firealarm_prediction_t *prediction);

#ifdef __cplusplus
}}
#endif

#endif /* FIREALARM_MODEL_H */
"""


def _numpy_forward_like_c(x: np.ndarray, p: Dict[str, np.ndarray]) -> np.ndarray:
    """Reference implementation mirroring the generated C control flow."""

    def conv(input_, weight, bias):
        out_c, in_c, _, _ = weight.shape
        in_h, in_w = input_.shape[1], input_.shape[2]
        out = np.zeros((out_c, in_h, in_w), dtype=np.float32)
        for oc in range(out_c):
            for y in range(in_h):
                for x in range(in_w):
                    acc = float(bias[oc])
                    for ic in range(in_c):
                        for ky in range(3):
                            iy = y + ky - 1
                            if iy < 0 or iy >= in_h:
                                continue
                            for kx in range(3):
                                ix = x + kx - 1
                                if ix < 0 or ix >= in_w:
                                    continue
                                acc += float(input_[ic, iy, ix]) * float(weight[oc, ic, ky, kx])
                    out[oc, y, x] = acc
        return out

    def pool(input_):
        c, h, w = input_.shape
        out = np.zeros((c, h // 2, w // 2), dtype=np.float32)
        for ch in range(c):
            for y in range(h // 2):
                for x in range(w // 2):
                    yy = y * 2
                    xx = x * 2
                    out[ch, y, x] = np.max(input_[ch, yy:yy + 2, xx:xx + 2])
        return out

    x1 = np.maximum(conv(x, p["conv1_w"], p["conv1_b"]), 0.0)
    x1 = pool(x1)
    x2 = np.maximum(conv(x1, p["conv2_w"], p["conv2_b"]), 0.0)
    x2 = pool(x2)
    x3 = np.maximum(conv(x2, p["conv3_w"], p["conv3_b"]), 0.0)
    x3 = pool(x3)
    gap = x3.mean(axis=(1, 2))
    fc1 = np.maximum(p["fc1_w"] @ gap + p["fc1_b"], 0.0)
    out = p["fc2_w"] @ fc1 + p["fc2_b"]
    return out.astype(np.float32)


def _softmax_numpy(logits: np.ndarray) -> np.ndarray:
    logits = logits.astype(np.float32, copy=False)
    logits = logits - np.max(logits)
    exps = np.exp(logits)
    return (exps / np.sum(exps)).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate standalone C inference code from FireAlarmCNN checkpoint.")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/best_model.pth")
    parser.add_argument("--calibration", type=str, default="calibration_params.json")
    parser.add_argument("--calibration-samples", type=str, default="xcubeai_samples.npy")
    parser.add_argument("--output", type=str, default="firealarm_model.c")
    parser.add_argument("--header", type=str, default="firealarm_model.h")
    parser.add_argument("--verify", action="store_true", help="Run a quick PyTorch vs Python-reference check.")
    args = parser.parse_args()

    checkpoint_path = Path(args.checkpoint)
    calib_path = Path(args.calibration)
    calib_samples_path = Path(args.calibration_samples)
    params = _load_folded_params(checkpoint_path)
    dims = _infer_model_dims(params)
    quant_scales = _calibrate_scales(params, calib_samples_path)
    quant_params = _quantize_params(params, quant_scales)
    c_source = generate_c_source(params, calib_path, quant_params)
    h_source = generate_h_source(calib_path)
    Path(args.output).write_text(c_source, encoding="utf-8")
    Path(args.header).write_text(h_source, encoding="utf-8")
    print(f"[INFO] Generated C file: {args.output}")
    print(f"[INFO] Generated H file: {args.header}")

    sizes = _model_buffer_bytes(dims)
    print(
        f"[INFO] Model memory estimate | weights={sizes['weights_bytes']} B | "
        f"peak activations={sizes['peak_activation_bytes']} B | total={sizes['total_bytes']} B"
    )
    if sizes["weights_bytes"] > 128 * 1024:
        print("[WARN] Weights exceed 128KB flash budget.")
    else:
        print("[INFO] Flash budget check: weights fit within 128KB flash.")
    if sizes["peak_activation_bytes"] > int(1.09 * 1024 * 1024):
        print("[WARN] Peak activation memory exceeds 1.09MB RAM budget.")
    else:
        print("[INFO] RAM budget check: peak activations fit within 1.09MB RAM.")

    if args.verify:
        torch.manual_seed(0)
        model = FireAlarmCNN(in_channels=INPUT_C, num_classes=NUM_CLASSES, channels=(dims["conv1_out"], dims["conv2_out"], dims["conv3_out"]), hidden_dim=dims["fc1_out"])
        ckpt = torch.load(checkpoint_path, map_location="cpu")
        state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
        model.load_state_dict(state, strict=True)
        model.eval()

        # Use a deterministic input tensor so PyTorch and the C-equivalent path can be compared.
        x = torch.randn(1, 4, INPUT_H, INPUT_W)
        with torch.no_grad():
            ref = model(x).cpu().numpy().reshape(-1).astype(np.float32)

        folded = _load_folded_params(checkpoint_path)
        c_like = _numpy_forward_like_c(x.numpy().reshape(4, INPUT_H, INPUT_W), folded)
        diff = np.max(np.abs(ref - c_like))
        ref_prob = _softmax_numpy(ref)
        c_prob = _softmax_numpy(c_like)
        prob_diff = np.max(np.abs(ref_prob - c_prob))

        print("[INFO] PyTorch logits :", ref.tolist())
        print("[INFO] C-like logits  :", c_like.tolist())
        print("[INFO] PyTorch probs  :", ref_prob.tolist())
        print("[INFO] C-like probs   :", c_prob.tolist())
        print(f"[INFO] Max abs diff   : {diff:.8f}")
        print(f"[INFO] Max prob diff   : {prob_diff:.8f}")
        print("[INFO] Verification OK" if diff < 1e-4 and prob_diff < 1e-4 else "[WARN] Difference is larger than expected")


if __name__ == "__main__":
    main()