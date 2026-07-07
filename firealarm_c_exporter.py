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
CONV1_OUT_C = 8
CONV2_OUT_C = 16
CONV3_OUT_C = 32
FC1_OUT = 16


def _model_buffer_bytes() -> Dict[str, int]:
    """Estimate embedded weight and temporary buffer sizes for embedded targets."""
    weight_floats = (
        (CONV1_OUT_C * INPUT_C * 3 * 3)
        + (CONV2_OUT_C * CONV1_OUT_C * 3 * 3)
        + (CONV3_OUT_C * CONV2_OUT_C * 3 * 3)
        + (FC1_OUT * CONV3_OUT_C)
        + (NUM_CLASSES * FC1_OUT)
    )
    bias_floats = CONV1_OUT_C + CONV2_OUT_C + CONV3_OUT_C + FC1_OUT + NUM_CLASSES
    weights_bytes = (weight_floats + bias_floats) * 4

    # Peak activation memory for the current forward pass (all local buffers at once).
    buf1 = CONV1_OUT_C * INPUT_H * INPUT_W
    buf2 = CONV1_OUT_C * (INPUT_H // 2) * (INPUT_W // 2)
    buf3 = CONV2_OUT_C * (INPUT_H // 2) * (INPUT_W // 2)
    buf4 = CONV2_OUT_C * (INPUT_H // 4) * (INPUT_W // 4)
    buf5 = CONV3_OUT_C * (INPUT_H // 4) * (INPUT_W // 4)
    buf6 = CONV3_OUT_C * (INPUT_H // 8) * (INPUT_W // 8)
    gap = CONV3_OUT_C
    fc1 = FC1_OUT
    peak_activation_floats = buf1 + buf2 + buf3 + buf4 + buf5 + buf6 + gap + fc1
    peak_activation_bytes = peak_activation_floats * 4

    return {
        "weights_bytes": weights_bytes,
        "peak_activation_bytes": peak_activation_bytes,
        "total_bytes": weights_bytes + peak_activation_bytes,
    }


def _to_np(t: torch.Tensor) -> np.ndarray:
    return t.detach().cpu().numpy().astype(np.float32, copy=False)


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


def _flatten_c_array(arr: np.ndarray) -> str:
    flat = arr.astype(np.float32, copy=False).reshape(-1)
    return ", ".join(f"{float(v):.8e}f" for v in flat)


def _emit_array(name: str, arr: np.ndarray, const: bool = True) -> str:
    shape_comment = "x".join(str(d) for d in arr.shape)
    prefix = "static const float" if const else "static float"
    return f"{prefix} {name}[{arr.size}] = {{\n    {_flatten_c_array(arr)}\n}}; /* shape: {shape_comment} */\n\n"


def _format_float(v: float) -> str:
    return f"{float(v):.8e}f"


def _make_flat_array(name: str, arr: np.ndarray) -> str:
    flat = arr.astype(np.float32, copy=False).reshape(-1)
    values = ", ".join(_format_float(v) for v in flat)
    shape_comment = "x".join(str(d) for d in arr.shape)
    return f"static const float {name}[{flat.size}] = {{\n    {values}\n}}; /* shape: {shape_comment} */\n\n"


def generate_c_source(params: Dict[str, np.ndarray], calib_json: Path) -> str:
    calib = json.loads(calib_json.read_text(encoding="utf-8"))
    p = calib["params"]
    crop_x = float(p["crop_x"])
    crop_y = float(p["crop_y"])
    crop_w = float(p["crop_w"])
    crop_h = float(p["crop_h"])

    source = f"""/* Auto-generated by firealarm_c_exporter.py */
#include "firealarm_model.h"
#include <math.h>

static inline float relu(float x) {{ return x > 0.0f ? x : 0.0f; }}

static void conv2d_3x3_same(
    const float *input, int in_c, int in_h, int in_w,
    const float *weight, const float *bias, int out_c,
    float *output)
{{
    for (int oc = 0; oc < out_c; ++oc) {{
        for (int y = 0; y < in_h; ++y) {{
            for (int x = 0; x < in_w; ++x) {{
                float acc = bias[oc];
                for (int ic = 0; ic < in_c; ++ic) {{
                    for (int ky = 0; ky < 3; ++ky) {{
                        int iy = y + ky - 1;
                        if (iy < 0 || iy >= in_h) continue;
                        for (int kx = 0; kx < 3; ++kx) {{
                            int ix = x + kx - 1;
                            if (ix < 0 || ix >= in_w) continue;
                            int in_idx = ((ic * in_h + iy) * in_w) + ix;
                            int w_idx = (((oc * in_c + ic) * 3 + ky) * 3) + kx;
                            acc += input[in_idx] * weight[w_idx];
                        }}
                    }}
                }}
                output[(oc * in_h + y) * in_w + x] = acc;
            }}
        }}
    }}
}}

static void maxpool2d_2x2_stride2(
    const float *input, int channels, int in_h, int in_w,
    float *output)
{{
    const int out_h = in_h / 2;
    const int out_w = in_w / 2;
    for (int c = 0; c < channels; ++c) {{
        for (int y = 0; y < out_h; ++y) {{
            for (int x = 0; x < out_w; ++x) {{
                int iy = y * 2;
                int ix = x * 2;
                float m = input[((c * in_h + iy) * in_w) + ix];
                float v1 = input[((c * in_h + iy) * in_w) + ix + 1];
                float v2 = input[((c * in_h + iy + 1) * in_w) + ix];
                float v3 = input[((c * in_h + iy + 1) * in_w) + ix + 1];
                if (v1 > m) m = v1;
                if (v2 > m) m = v2;
                if (v3 > m) m = v3;
                output[(c * out_h + y) * out_w + x] = m;
            }}
        }}
    }}
}}

static void global_avg_pool(
    const float *input, int channels, int h, int w, float *output)
{{
    const float inv = 1.0f / (float)(h * w);
    for (int c = 0; c < channels; ++c) {{
        float sum = 0.0f;
        for (int y = 0; y < h; ++y) {{
            for (int x = 0; x < w; ++x) {{
                sum += input[(c * h + y) * w + x];
            }}
        }}
        output[c] = sum * inv;
    }}
}}

static void linear_layer(
    const float *input, int in_features,
    const float *weight, const float *bias, int out_features,
    float *output)
{{
    for (int o = 0; o < out_features; ++o) {{
        float acc = bias[o];
        const float *wrow = &weight[o * in_features];
        for (int i = 0; i < in_features; ++i) {{
            acc += input[i] * wrow[i];
        }}
        output[o] = acc;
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

int firealarm_infer(const float input[INPUT_C * INPUT_H * INPUT_W], float output[NUM_CLASSES])
{{
    float buf1[CONV1_OUT_C * INPUT_H * INPUT_W];
    float buf2[CONV1_OUT_C * (INPUT_H / 2) * (INPUT_W / 2)];
    float buf3[CONV2_OUT_C * (INPUT_H / 2) * (INPUT_W / 2)];
    float buf4[CONV2_OUT_C * (INPUT_H / 4) * (INPUT_W / 4)];
    float buf5[CONV3_OUT_C * (INPUT_H / 4) * (INPUT_W / 4)];
    float buf6[CONV3_OUT_C * (INPUT_H / 8) * (INPUT_W / 8)];
    float gap[CONV3_OUT_C];
    float fc1[FC1_OUT];

    conv2d_3x3_same(input, INPUT_C, INPUT_H, INPUT_W, conv1_w, conv1_b, CONV1_OUT_C, buf1);
    for (int i = 0; i < (int)(sizeof(buf1)/sizeof(buf1[0])); ++i) buf1[i] = relu(buf1[i]);
    maxpool2d_2x2_stride2(buf1, CONV1_OUT_C, INPUT_H, INPUT_W, buf2);

    conv2d_3x3_same(buf2, CONV1_OUT_C, INPUT_H / 2, INPUT_W / 2, conv2_w, conv2_b, CONV2_OUT_C, buf3);
    for (int i = 0; i < (int)(sizeof(buf3)/sizeof(buf3[0])); ++i) buf3[i] = relu(buf3[i]);
    maxpool2d_2x2_stride2(buf3, CONV2_OUT_C, INPUT_H / 2, INPUT_W / 2, buf4);

    conv2d_3x3_same(buf4, CONV2_OUT_C, INPUT_H / 4, INPUT_W / 4, conv3_w, conv3_b, CONV3_OUT_C, buf5);
    for (int i = 0; i < (int)(sizeof(buf5)/sizeof(buf5[0])); ++i) buf5[i] = relu(buf5[i]);
    maxpool2d_2x2_stride2(buf5, CONV3_OUT_C, INPUT_H / 4, INPUT_W / 4, buf6);

    global_avg_pool(buf6, CONV3_OUT_C, INPUT_H / 8, INPUT_W / 8, gap);
    linear_layer(gap, CONV3_OUT_C, fc1_w, fc1_b, FC1_OUT, fc1);
    for (int i = 0; i < FC1_OUT; ++i) fc1[i] = relu(fc1[i]);
    linear_layer(fc1, FC1_OUT, fc2_w, fc2_b, NUM_CLASSES, output);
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
    for name in ["conv1_w", "conv1_b", "conv2_w", "conv2_b", "conv3_w", "conv3_b", "fc1_w", "fc1_b", "fc2_w", "fc2_b"]:
        arrays.append(_make_flat_array(name, params[name]))
    return "\n".join(arrays + [source])


def generate_h_source(calib_json: Path) -> str:
    calib = json.loads(calib_json.read_text(encoding="utf-8"))
    p = calib["params"]
    crop_x = float(p["crop_x"])
    crop_y = float(p["crop_y"])
    crop_w = float(p["crop_w"])
    crop_h = float(p["crop_h"])

    return f"""/* Auto-generated by firealarm_c_exporter.py */
#ifndef FIREALARM_MODEL_H
#define FIREALARM_MODEL_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {{
#endif

#define INPUT_H {INPUT_H}
#define INPUT_W {INPUT_W}
#define INPUT_C {INPUT_C}
#define CONV1_OUT_C {CONV1_OUT_C}
#define CONV2_OUT_C {CONV2_OUT_C}
#define CONV3_OUT_C {CONV3_OUT_C}
#define FC1_OUT {FC1_OUT}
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
    parser.add_argument("--output", type=str, default="firealarm_model.c")
    parser.add_argument("--header", type=str, default="firealarm_model.h")
    parser.add_argument("--verify", action="store_true", help="Run a quick PyTorch vs Python-reference check.")
    args = parser.parse_args()

    checkpoint_path = Path(args.checkpoint)
    calib_path = Path(args.calibration)
    params = _load_folded_params(checkpoint_path)
    c_source = generate_c_source(params, calib_path)
    h_source = generate_h_source(calib_path)
    Path(args.output).write_text(c_source, encoding="utf-8")
    Path(args.header).write_text(h_source, encoding="utf-8")
    print(f"[INFO] Generated C file: {args.output}")
    print(f"[INFO] Generated H file: {args.header}")

    sizes = _model_buffer_bytes()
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
        model = FireAlarmCNN(in_channels=INPUT_C, num_classes=NUM_CLASSES)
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