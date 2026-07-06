/*
 * stm32_firealarm_inference.cpp
 *
 * Standalone preprocessing + inference skeleton for STM32H7 + X-CUBE-AI.
 *
 * Pipeline:
 *   1) Input RGB image buffer
 *   2) Input thermal map buffer
 *   3) Rotate RGB clockwise 90° and resize to 64x48
 *   4) Crop thermal with calibration params and resize to 64x48
 *   5) Fuse into 4 channels: [R, G, B, Thermal_norm]
 *   6) Run X-CUBE-AI model (placeholder)
 *   7) Print the predicted class (placeholder)
 *
 * Expected model input shape:
 *   float32 tensor with shape (1, 4, 64, 48)
 *
 * Notes:
 *   - This file is intentionally self-contained so you can copy/paste it into
 *     your STM32 project and adapt the image acquisition / AI API calls.
 *   - Replace the X-CUBE-AI placeholder section with the generated network API
 *     from your project (for example: ai_network_run / ai_input / ai_output).
 */

#include <stdint.h>
#include <stdio.h>
#include <string.h>

/* ============================== CONFIG ============================== */

#define RGB_INPUT_H   240
#define RGB_INPUT_W   240

#define THERMAL_H     24
#define THERMAL_W     32

#define TARGET_H      64
#define TARGET_W      48

#define NUM_CHANNELS  4
#define NUM_CLASSES   3

/* Calibration parameters from calibration_params.json */
#define CALIB_CROP_X  8.946246f
#define CALIB_CROP_Y  3.340240f
#define CALIB_CROP_W  15.481001f
#define CALIB_CROP_H  15.572519f

/* Thermal normalization range used in preprocess.py */
#define THERMAL_MIN_C  5.0f
#define THERMAL_MAX_C  85.0f

/* ============================== TYPES ============================== */

typedef struct
{
    float crop_x;
    float crop_y;
    float crop_w;
    float crop_h;
} CalibrationParams;

typedef struct
{
    float r;
    float g;
    float b;
    float thermal;
} FusedPixel;

/* ============================== HELPERS ============================== */

static inline float clampf(float value, float low, float high)
{
    if (value < low) return low;
    if (value > high) return high;
    return value;
}

static inline uint8_t clamp_u8(int value)
{
    if (value < 0) return 0;
    if (value > 255) return 255;
    return (uint8_t)value;
}

static inline float lerpf(float a, float b, float t)
{
    return a + (b - a) * t;
}

/* ============================== RGB PROCESSING ============================== */

/*
 * Rotate clockwise 90 degrees:
 *   dst(x, y) = src(y, H - 1 - x)
 * Input : src[RGB_INPUT_H][RGB_INPUT_W][3]
 * Output: rotated[RGB_INPUT_W][RGB_INPUT_H][3]
 */
static void rotate_rgb_clockwise_90(const uint8_t *src_rgb, uint8_t *rotated_rgb)
{
    for (int y = 0; y < RGB_INPUT_H; ++y)
    {
        for (int x = 0; x < RGB_INPUT_W; ++x)
        {
            int rotated_x = RGB_INPUT_H - 1 - y;
            int rotated_y = x;

            const int src_index = (y * RGB_INPUT_W + x) * 3;
            const int dst_index = (rotated_y * RGB_INPUT_H + rotated_x) * 3;

            rotated_rgb[dst_index + 0] = src_rgb[src_index + 0];
            rotated_rgb[dst_index + 1] = src_rgb[src_index + 1];
            rotated_rgb[dst_index + 2] = src_rgb[src_index + 2];
        }
    }
}

/* Bilinear resize for an RGB image. */
static void resize_rgb_bilinear(
    const uint8_t *src_rgb,
    int src_h,
    int src_w,
    uint8_t *dst_rgb,
    int dst_h,
    int dst_w)
{
    const float scale_y = (src_h > 1 && dst_h > 1) ? (float)(src_h - 1) / (float)(dst_h - 1) : 0.0f;
    const float scale_x = (src_w > 1 && dst_w > 1) ? (float)(src_w - 1) / (float)(dst_w - 1) : 0.0f;

    for (int dy = 0; dy < dst_h; ++dy)
    {
        float sy = scale_y * dy;
        int y0 = (int)sy;
        int y1 = (y0 + 1 < src_h) ? (y0 + 1) : y0;
        float fy = sy - (float)y0;

        for (int dx = 0; dx < dst_w; ++dx)
        {
            float sx = scale_x * dx;
            int x0 = (int)sx;
            int x1 = (x0 + 1 < src_w) ? (x0 + 1) : x0;
            float fx = sx - (float)x0;

            int idx00 = (y0 * src_w + x0) * 3;
            int idx01 = (y0 * src_w + x1) * 3;
            int idx10 = (y1 * src_w + x0) * 3;
            int idx11 = (y1 * src_w + x1) * 3;

            for (int c = 0; c < 3; ++c)
            {
                float top = lerpf((float)src_rgb[idx00 + c], (float)src_rgb[idx01 + c], fx);
                float bottom = lerpf((float)src_rgb[idx10 + c], (float)src_rgb[idx11 + c], fx);
                float value = lerpf(top, bottom, fy);
                dst_rgb[(dy * dst_w + dx) * 3 + c] = clamp_u8((int)(value + 0.5f));
            }
        }
    }
}

/* ============================== THERMAL PROCESSING ============================== */

static void crop_thermal_region(
    const float *thermal_src,
    float *thermal_crop,
    int crop_h,
    int crop_w,
    const CalibrationParams *params)
{
    int x0 = (int)clampf((float)(int)params->crop_x, 0.0f, (float)(THERMAL_W - 1));
    int y0 = (int)clampf((float)(int)params->crop_y, 0.0f, (float)(THERMAL_H - 1));

    int x1 = (int)clampf((float)((int)(params->crop_x + params->crop_w + 0.999f)), (float)(x0 + 1), (float)THERMAL_W);
    int y1 = (int)clampf((float)((int)(params->crop_y + params->crop_h + 0.999f)), (float)(y0 + 1), (float)THERMAL_H);

    int src_crop_w = x1 - x0;
    int src_crop_h = y1 - y0;

    for (int y = 0; y < crop_h; ++y)
    {
        int sy = y0 + (src_crop_h > 1 ? (y * (src_crop_h - 1)) / (crop_h - 1) : 0);
        for (int x = 0; x < crop_w; ++x)
        {
            int sx = x0 + (src_crop_w > 1 ? (x * (src_crop_w - 1)) / (crop_w - 1) : 0);
            thermal_crop[y * crop_w + x] = thermal_src[sy * THERMAL_W + sx];
        }
    }
}

/* Bilinear resize for a single-channel thermal image. */
static void resize_thermal_bilinear(
    const float *src,
    int src_h,
    int src_w,
    float *dst,
    int dst_h,
    int dst_w)
{
    const float scale_y = (src_h > 1 && dst_h > 1) ? (float)(src_h - 1) / (float)(dst_h - 1) : 0.0f;
    const float scale_x = (src_w > 1 && dst_w > 1) ? (float)(src_w - 1) / (float)(dst_w - 1) : 0.0f;

    for (int dy = 0; dy < dst_h; ++dy)
    {
        float sy = scale_y * dy;
        int y0 = (int)sy;
        int y1 = (y0 + 1 < src_h) ? (y0 + 1) : y0;
        float fy = sy - (float)y0;

        for (int dx = 0; dx < dst_w; ++dx)
        {
            float sx = scale_x * dx;
            int x0 = (int)sx;
            int x1 = (x0 + 1 < src_w) ? (x0 + 1) : x0;
            float fx = sx - (float)x0;

            float top = lerpf(src[y0 * src_w + x0], src[y0 * src_w + x1], fx);
            float bottom = lerpf(src[y1 * src_w + x0], src[y1 * src_w + x1], fx);
            dst[dy * dst_w + dx] = lerpf(top, bottom, fy);
        }
    }
}

static float normalize_thermal(float temperature_c)
{
    float normalized = (temperature_c - THERMAL_MIN_C) / (THERMAL_MAX_C - THERMAL_MIN_C);
    return clampf(normalized, 0.0f, 1.0f);
}

/* ============================== FUSION ============================== */

/*
 * Build a fused tensor in CHW layout expected by the model:
 *   output[0 * H * W + y * W + x] = R
 *   output[1 * H * W + y * W + x] = G
 *   output[2 * H * W + y * W + x] = B
 *   output[3 * H * W + y * W + x] = Thermal_norm
 */
static void build_fused_tensor(
    const uint8_t *rgb_input,
    const float *thermal_input,
    float *model_input,
    const CalibrationParams *params)
{
    uint8_t rgb_rotated[RGB_INPUT_H * RGB_INPUT_W * 3];
    uint8_t rgb_resized[TARGET_H * TARGET_W * 3];

    float thermal_crop[THERMAL_H * THERMAL_W];
    float thermal_resized[TARGET_H * TARGET_W];

    rotate_rgb_clockwise_90(rgb_input, rgb_rotated);
    resize_rgb_bilinear(rgb_rotated, RGB_INPUT_W, RGB_INPUT_H, rgb_resized, TARGET_H, TARGET_W);

    crop_thermal_region(thermal_input, thermal_crop, THERMAL_H, THERMAL_W, params);
    resize_thermal_bilinear(thermal_crop, THERMAL_H, THERMAL_W, thermal_resized, TARGET_H, TARGET_W);

    const int plane_size = TARGET_H * TARGET_W;
    for (int y = 0; y < TARGET_H; ++y)
    {
        for (int x = 0; x < TARGET_W; ++x)
        {
            int src_rgb_index = (y * TARGET_W + x) * 3;
            int dst_index = y * TARGET_W + x;

            model_input[0 * plane_size + dst_index] = (float)rgb_resized[src_rgb_index + 0] / 255.0f;
            model_input[1 * plane_size + dst_index] = (float)rgb_resized[src_rgb_index + 1] / 255.0f;
            model_input[2 * plane_size + dst_index] = (float)rgb_resized[src_rgb_index + 2] / 255.0f;
            model_input[3 * plane_size + dst_index] = normalize_thermal(thermal_resized[dst_index]);
        }
    }
}

/* ============================== X-CUBE-AI PLACEHOLDER ============================== */

/*
 * Replace these declarations with the generated X-CUBE-AI headers/functions.
 * Typical generated names look similar to:
 *   - ai_handle network
 *   - ai_buffer ai_input[AI_NETWORK_IN_NUM]
 *   - ai_buffer ai_output[AI_NETWORK_OUT_NUM]
 *   - ai_network_create_and_init(...)
 *   - ai_network_run(...)
 */
typedef void* ai_handle;

static int run_xcubeai_model(const float *input_tensor, float *output_tensor)
{
    (void)input_tensor;
    (void)output_tensor;

    /*
     * TODO:
     *   1. Copy `input_tensor` into the X-CUBE-AI input buffer.
     *   2. Call the generated `*_run()` function.
     *   3. Read the 3-class output probabilities/logits from the output buffer.
     */

    /* Temporary placeholder output: uniform probabilities. */
    output_tensor[0] = 0.33f;
    output_tensor[1] = 0.33f;
    output_tensor[2] = 0.34f;

    return 0;
}

static int argmax3(const float *values)
{
    int best_index = 0;
    float best_value = values[0];

    for (int i = 1; i < 3; ++i)
    {
        if (values[i] > best_value)
        {
            best_value = values[i];
            best_index = i;
        }
    }

    return best_index;
}

static const char *class_name_from_id(int class_id)
{
    switch (class_id)
    {
        case 0: return "normal";
        case 1: return "warning";
        case 2: return "fire";
        default: return "unknown";
    }
}

/* ============================== DEMO ENTRY ============================== */

/*
 * Example entry point.
 *
 * Replace the demo buffers below with real camera / sensor data buffers.
 * If your RGB image is already stored as RGB888, pass it directly.
 * If your thermal frame is already float Celsius values, pass it directly.
 */
void fire_alarm_inference_demo(void)
{
    static CalibrationParams calib = {
        CALIB_CROP_X,
        CALIB_CROP_Y,
        CALIB_CROP_W,
        CALIB_CROP_H,
    };

    /* Demo input buffers: replace with real data. */
    static uint8_t rgb_frame[RGB_INPUT_H * RGB_INPUT_W * 3];
    static float thermal_frame[THERMAL_H * THERMAL_W];
    static float model_input[NUM_CHANNELS * TARGET_H * TARGET_W];
    static float model_output[NUM_CLASSES];

    /* Optional: clear buffers for a deterministic placeholder demo. */
    memset(rgb_frame, 0, sizeof(rgb_frame));
    memset(thermal_frame, 0, sizeof(thermal_frame));

    /* Build the 4-channel tensor expected by the trained network. */
    build_fused_tensor(rgb_frame, thermal_frame, model_input, &calib);

    /* Run X-CUBE-AI network (placeholder wrapper). */
    if (run_xcubeai_model(model_input, model_output) != 0)
    {
        printf("[ERROR] AI inference failed\r\n");
        return;
    }

    /* Convert output to class label. */
    int class_id = argmax3(model_output);
    const char *label = class_name_from_id(class_id);

    /* Placeholder print; replace with UART/SEGGER/ITM logging as needed. */
    printf("[RESULT] class_id=%d label=%s scores=[%.3f, %.3f, %.3f]\r\n",
           class_id,
           label,
           model_output[0],
           model_output[1],
           model_output[2]);
}

/* ============================== OPTIONAL SELF-TEST ============================== */

/*
 * If you want a quick host-side sanity check, build with:
 *   -DFIREALARM_STANDALONE_DEMO
 *
 * On STM32, leave that macro undefined and call `fire_alarm_inference_demo()`
 * from your application code instead.
 */
#ifdef FIREALARM_STANDALONE_DEMO
int main(void)
{
    fire_alarm_inference_demo();
    return 0;
}
#endif
