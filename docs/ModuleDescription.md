 # 火灾识别软件设计说明

 ## 1. 软件整体介绍

 本项目是一套面向 **RGB + 热成像双模态火灾识别** 的完整软件链路，覆盖了从标定、数据预处理、模型训练、模型导出、C 端部署到嵌入式端推理验证的全流程。

 ### 1.1 设计目标

 - 利用 RGB 图像与热成像信息进行三分类识别：`normal / warning / fire`
 - 训练一个适合嵌入式部署的轻量 CNN 模型
 - 将训练好的 PyTorch 模型导出为 ONNX，并进一步导出为纯 C 推理代码
 - 在 STM32H7 + X-CUBE-AI 或纯 C 环境中完成端侧推理
 - 保证 Python 端与 C 端推理结果尽可能一致

 ### 1.2 数据与输出约定

 - 原始 RGB 数据：`dataset/<class>/rgb/*.bmp`
 - 原始热成像数据：`dataset/<class>/thermal/*.npy`
 - 标定参数：`calibration_params.json`
 - 融合后训练样本：`dataset_fused/<class>/*.npy`
 - 模型输入：`(4, 64, 48)`，通道顺序为 `[R, G, B, Thermal_norm]`
 - 模型输出：3 类 logits / 概率

 ### 1.3 总体处理流程

 ```mermaid
 flowchart TD
     A[原始采集数据\nRGB + Thermal] --> B[标定优化 test_calibration.py]
     B --> C[calibration_params.json]
     C --> D[预处理 preprocess.py]
     D --> E[dataset_fused/*.npy]
     E --> F[dataset.py 数据集加载]
     F --> G[train.py 模型训练]
     G --> H[checkpoints/best_model.pth]
     G --> I[checkpoints/best_model.onnx]
     H --> J[firealarm_c_exporter.py]
     C --> J
     K[xcubeai_samples.npy] --> J
     J --> L[firealarm_model.c / firealarm_model.h]
     L --> M[evaluate_firealarm_c.py]
     M --> N[DLL / C 端精度验证]
     L --> O[stm32_firealarm_inference.cpp\n嵌入式部署骨架]
 ```

 ### 1.4 模块划分

 | 模块 | 文件 | 作用 |
 |---|---|---|
 | 标定模块 | `test_calibration.py` | 计算 RGB 与热成像的裁剪/对齐参数 |
 | 预处理模块 | `preprocess.py` | 将原始双模态数据转换为统一的 4 通道训练样本 |
 | 数据集模块 | `dataset.py` | 封装 PyTorch Dataset 与 DataLoader |
 | 训练模块 | `train.py` | 定义 CNN 并完成训练、验证、ONNX 导出 |
 | 校准样本导出模块 | `export_xcubeai_int8_calibration.py` | 导出 X-CUBE-AI int8 校准张量 |
 | C 代码导出模块 | `firealarm_c_exporter.py` | 生成纯 C 推理文件并完成量化参数嵌入 |
 | C 端评估模块 | `evaluate_firealarm_c.py` | 比较 PyTorch 与 C 推理结果，估算资源占用 |
 | STM32 推理骨架 | `stm32_firealarm_inference.cpp` | 描述端侧预处理与推理接入流程 |

 ---

 ## 2. 软件各模块介绍

 ### 2.1 标定优化模块：`test_calibration.py`

 #### 2.1.1 模块功能

 该模块用于求解热成像区域的裁剪参数 `crop_x / crop_y / crop_w / crop_h`，使 RGB 标定点和热成像标定点在统一训练画布上对齐。

 处理策略为：

 1. RGB 图像顺时针旋转 90°
 2. 热成像图像按裁剪框截取 ROI
 3. 两者分别 resize 到训练画布 `64×48`
 4. 通过优化算法最小化标定点投影误差

 #### 2.1.2 函数级设计

 ##### 2.1.2.1 `load_calibration_points(path)`

 **功能**：读取 `calibration_points.json` 中的 RGB 点和热成像点。

 **输入**：
- `path`：标定点 JSON 文件路径

 **输出**：
- `rgb_pts`：`(N, 2)` 的 RGB 点坐标
- `thermal_pts`：`(N, 2)` 的热成像点坐标

 **流程**：

 ```mermaid
 flowchart TD
     A[读取 JSON 文件] --> B[解析 rgb_pts / thermal_pts]
     B --> C[转换为 numpy array]
     C --> D[返回两个点集]
 ```

 ##### 2.1.2.2 `rotate_point_clockwise_90(pt, img_h, img_w)`

 **功能**：计算点在顺时针旋转 90°后的新坐标。

 **输入**：
- `pt`：原始点坐标 `(x, y)`
- `img_h`, `img_w`：原图高宽

 **输出**：
- 旋转后的坐标 `(x', y')`

 **关键变量**：
- `x' = img_h - 1 - y`
- `y' = x`

 ##### 2.1.2.3 `transform_rgb_to_canvas(rgb_pts, img_h, img_w, output_shape)`

 **功能**：将 RGB 点旋转后映射到训练画布坐标系。

 **输入**：
- `rgb_pts`：RGB 标定点
- `img_h`, `img_w`：RGB 图像尺寸
- `output_shape`：训练画布大小 `(64, 48)`

 **输出**：
- `projected_pts`：映射到训练画布后的 RGB 点坐标

 **流程**：

 ```mermaid
 flowchart TD
     A[RGB 点集] --> B[逐点顺时针旋转 90°]
     B --> C[按画布尺寸比例缩放]
     C --> D[输出投影点]
 ```

 ##### 2.1.2.4 `transform_thermal_to_canvas(thermal_pts, params, thermal_shape, output_shape)`

 **功能**：将热成像标定点按照裁剪参数映射到训练画布。

 **输入**：
- `thermal_pts`：热成像标定点
- `params`：`[crop_x, crop_y, crop_w, crop_h]`
- `thermal_shape`：原始热图尺寸，默认 `(24, 32)`
- `output_shape`：训练画布尺寸，默认 `(64, 48)`

 **输出**：
- `projected`：热成像点在训练画布上的坐标

 **关键变量**：
- `tx = (x - crop_x) * out_w / crop_w`
- `ty = (y - crop_y) * out_h / crop_h`

 ##### 2.1.2.5 `compute_loss(params, rgb_pts, thermal_pts, img_h, img_w)`

 **功能**：计算当前裁剪参数下的 RMSE，并加入越界惩罚项。

 **输入**：
- `params`：待优化裁剪参数
- `rgb_pts` / `thermal_pts`：标定点集合
- `img_h`, `img_w`：RGB 图像尺寸

 **输出**：
- `loss`：RMSE + 约束惩罚

 **流程**：

 ```mermaid
 flowchart TD
     A[输入 crop 参数] --> B[检查是否超出热图边界]
     B --> C[计算 RGB 投影点]
     C --> D[计算 Thermal 投影点]
     D --> E[求点间误差 RMSE]
     E --> F[RMSE + penalty]
     F --> G[返回损失]
 ```

 ##### 2.1.2.6 `optimize_params(rgb_pts, thermal_pts, img_h, img_w)`

 **功能**：通过 L-BFGS-B 优化裁剪参数。

 **输入**：
- `rgb_pts`, `thermal_pts`
- `img_h`, `img_w`

 **输出**：
- `best_params`：最优裁剪参数

 **关键变量**：
- `x0`：初始参数
- `bounds`：优化边界
- `result.fun`：最终损失

 ##### 2.1.2.7 `visualize_calibration(...)`

 **功能**：保存标定效果可视化图，辅助人工检查。

 **输入**：
- 标定点、最优参数、RGB 图像尺寸

 **输出**：
- 图像文件 `calibration/test_calibration_result.png`

 ##### 2.1.2.8 `main()`

 **功能**：串联读取、优化、可视化、保存结果。

 **输出文件**：
- `calibration_params.json`

 ---

 ### 2.2 预处理模块：`preprocess.py`

 #### 2.2.1 模块功能

 将原始 RGB 图像和热成像数据对齐、融合，并输出适合训练的 4 通道 `.npy` 样本。

 预处理结果固定为：

 - 尺寸：`64×48`
 - 通道：`[R, G, B, Thermal_norm]`
 - 数据类型：`float32`
 - 数值范围：`[0, 1]`

 #### 2.2.2 函数级设计

 ##### 2.2.2.1 `load_calibration_params(path)`

 **功能**：加载标定结果并返回裁剪参数。

 **输入**：
- `path`：`calibration_params.json`

 **输出**：
- `{"crop_x", "crop_y", "crop_w", "crop_h"}`

 ##### 2.2.2.2 `load_thermal(path)`

 **功能**：加载热成像数据。

 **输入**：
- `.npy` 文件路径

 **输出**：
- `thermal`：形状 `(24, 32)` 的 `float32` 数组

 ##### 2.2.2.3 `load_rgb(path)`

 **功能**：读取 RGB 图像并将 OpenCV 的 BGR 转为 RGB。

 **输入**：
- RGB 图片路径

 **输出**：
- `rgb_img`：`(H, W, 3)` 的 RGB 图像

 ##### 2.2.2.4 `align_rgb_to_region(rgb_img, calib_params, output_shape)`

 **功能**：RGB 图像顺时针旋转 90°，再 resize 到训练画布。

 **输入**：
- `rgb_img`：原始 RGB 图像
- `calib_params`：标定参数（当前实现中用于流程一致性）
- `output_shape`：默认 `(64, 48)`

 **输出**：
- `rgb_aligned`：对齐后的 RGB 图像

 ##### 2.2.2.5 `align_thermal_to_region(thermal, calib_params, output_shape)`

 **功能**：根据标定参数裁剪热成像区域并 resize 到训练画布。

 **输入**：
- `thermal`：原始热图 `(24, 32)`
- `calib_params`：裁剪参数

 **输出**：
- `thermal_crop`：对齐后的热成像图

 **关键变量**：
- `x0, y0, x1, y1`：裁剪边界
- `thermal_crop`：裁剪后区域

 ##### 2.2.2.6 `align_modalities(rgb_img, thermal, calib_params, output_h, output_w)`

 **功能**：统一完成 RGB 与 Thermal 的对齐。

 **输出**：
- `rgb_aligned`
- `thermal_crop`

 ##### 2.2.2.7 `fuse_channels(rgb_resized, thermal_resized, thermal_min, thermal_max)`

 **功能**：把 RGB 与热成像拼接成 4 通道融合张量。

 **输入**：
- `rgb_resized`：`(H, W, 3)`
- `thermal_resized`：`(H, W)`

 **输出**：
- `fused`：`(H, W, 4)`

 **关键变量**：
- `rgb_float = rgb / 255.0`
- `thermal_norm = clip((thermal - min)/(max - min), 0, 1)`

 ##### 2.2.2.8 `process_class(class_name, calib_params)`

 **功能**：处理单一类别目录下所有样本。

 **输入**：
- `class_name`：`normal / warning / fire`
- `calib_params`：标定参数

 **输出**：
- 保存到 `dataset_fused/<class_name>/*.npy`

 ##### 2.2.2.9 `main()`

 **功能**：依次处理三个类别并生成融合数据集。

 **输出**：
- `dataset_fused/normal/*.npy`
- `dataset_fused/warning/*.npy`
- `dataset_fused/fire/*.npy`

 ---

 ### 2.3 数据集封装模块：`dataset.py`

 #### 2.3.1 模块功能

 将 `dataset_fused` 下的 4 通道 `.npy` 文件封装为 PyTorch `Dataset` 和 `DataLoader`，供训练使用。

 #### 2.3.2 函数级设计

 ##### 2.3.2.1 `FireAlarmFusedDataset.__init__(root_dir, transform, augment)`

 **功能**：扫描三类子目录并建立样本索引。

 **输入**：
- `root_dir`：默认 `dataset_fused`
- `transform`：后处理变换
- `augment`：数据增强

 **输出**：
- `self.samples`：`[(file_path, label), ...]`

 **标签映射**：
- `0 -> normal`
- `1 -> warning`
- `2 -> fire`

 ##### 2.3.2.2 `__len__()`

 **功能**：返回样本总数。

 **输出**：
- 样本数量

 ##### 2.3.2.3 `__getitem__(idx)`

 **功能**：读取单样本并转换为 PyTorch 格式。

 **输入**：
- `idx`：样本索引

 **输出**：
- `tensor`：`(4, H, W)`
- `label`：类别索引

 **关键流程**：

 ```mermaid
 flowchart TD
     A[读取 .npy] --> B[得到 (H,W,4)]
     B --> C[转为 (4,H,W)]
     C --> D[可选增强]
     D --> E[可选 transform]
     E --> F[返回 tensor, label]
 ```

 ##### 2.3.2.4 `get_dataloaders(...)`

 **功能**：按比例划分训练/验证/测试集并构造 DataLoader。

 **输入**：
- `batch_size`
- `train_split / val_split / test_split`
- `seed`

 **输出**：
- `train_loader`
- `val_loader`
- `test_loader`

 ---

 ### 2.4 训练模块：`train.py`

 #### 2.4.1 模块功能

 定义并训练面向嵌入式部署的 CNN 分类器，保存最佳权重并导出 ONNX。

 #### 2.4.2 模型结构：`FireAlarmCNN`

 模型为三段卷积骨干 + 全局平均池化 + 两层全连接分类头：

 - `Conv2d + BN + ReLU + MaxPool`
 - `Conv2d + BN + ReLU + MaxPool`
 - `Conv2d + BN + ReLU + MaxPool`
 - `AdaptiveAvgPool2d(1)`
 - `Linear + ReLU + Dropout + Linear`

 ##### 2.4.2.1 `FireAlarmCNN.__init__(...)`

 **输入**：
- `in_channels=4`
- `num_classes=3`
- `channels=(16, 32, 64)`
- `hidden_dim=64`

 **输出**：
- 初始化网络结构

 **关键变量**：
- `conv1/conv2/conv3`
- `gap`
- `classifier`

 ##### 2.4.2.2 `FireAlarmCNN.forward(x)`

 **输入**：
- `x`：`(B, 4, 64, 48)`

 **输出**：
- `logits`：`(B, 3)`

 **流程**：

 ```mermaid
 flowchart TD
     A[输入 x(B,4,64,48)] --> B[conv1]
     B --> C[conv2]
     C --> D[conv3]
     D --> E[Global Avg Pooling]
     E --> F[Flatten]
     F --> G[Classifier]
     G --> H[输出 logits(B,3)]
 ```

 ##### 2.4.2.3 `_init_weights()`

 **功能**：对卷积层和 BN 层进行初始化。

 **输出变量**：
- 卷积权重使用 Kaiming 初始化
- BN 权重置 1，偏置置 0

 #### 2.4.3 训练辅助函数

 ##### 2.4.3.1 `export_model_to_onnx(model, onnx_path, device, opset_version)`

 **功能**：导出 ONNX 供 X-CUBE-AI 导入。

 **输入**：
- `model`
- `onnx_path`
- `device`

 **输出**：
- `best_model.onnx`

 ##### 2.4.3.2 `AverageMeter`

 **功能**：统计损失和准确率均值。

 **关键变量**：
- `val`、`sum`、`count`、`avg`

 ##### 2.4.3.3 `CSVWriter`

 **功能**：在 TensorBoard 不可用时记录训练指标。

 **输出**：
- `metrics.csv`

 ##### 2.4.3.4 `accuracy(output, target, topk)`

 **功能**：计算 Top-K 准确率。

 **输入**：
- `output`：模型输出
- `target`：真实标签

 **输出**：
- 准确率列表

 ##### 2.4.3.5 `train_one_epoch(...)`

 **功能**：执行单轮训练。

 **输入**：
- `model`, `loader`, `criterion`, `optimizer`, `device`, `epoch`

 **输出**：
- `train_loss`, `train_acc`

 ##### 2.4.3.6 `validate(...)`

 **功能**：验证集评估。

 **输入**：
- `model`, `loader`, `criterion`, `device`, `epoch`

 **输出**：
- `val_loss`, `val_acc`

 #### 2.4.4 `main(args)`

 **功能**：
 1. 构造数据加载器
 2. 初始化模型和优化器
 3. 进行多轮训练
 4. 保存最佳模型 `best_model.pth`
 5. 在测试集上评估
 6. 导出 `best_model.onnx`

 **关键输入**：
- `args.data_dir`
- `args.save_dir`
- `args.epochs`
- `args.batch_size`

 **关键输出**：
- `checkpoints/best_model.pth`
- `checkpoints/best_model.onnx`
- `checkpoints/logs/metrics.csv`

 ---

 ### 2.5 X-CUBE-AI 校准样本导出模块：`export_xcubeai_int8_calibration.py`

 #### 2.5.1 模块功能

 将 `dataset_fused` 中所有融合样本堆叠为一个 4 维张量，用于 X-CUBE-AI int8 量化校准。

 #### 2.5.2 函数级设计

 ##### 2.5.2.1 `collect_npy_files(root_dir)`

 **输入**：
- `dataset_fused` 根目录

 **输出**：
- `[(Path, label), ...]`

 ##### 2.5.2.2 `load_sample(path)`

 **功能**：读取单个样本并转换为 `CHW`。

 **输入**：
- `.npy` 文件路径

 **输出**：
- `(4, 64, 48)` 的 `float32` 数组

 ##### 2.5.2.3 `stack_all_samples(samples)`

 **功能**：将所有样本沿 batch 维堆叠。

 **输出**：
- `stacked`：`(N, 4, 64, 48)`
- `label_array`：`(N,)`

 ##### 2.5.2.4 `main()`

 **输出文件**：
- 默认：`xcubeai_samples.npy`
- 可选：`calibration_labels.npy`

 ---

 ### 2.6 C 代码导出模块：`firealarm_c_exporter.py`

 #### 2.6.1 模块功能

 该模块负责：

 - 从 PyTorch checkpoint 中读取模型参数
 - 融合 BN 参数到卷积层
 - 基于校准样本估算激活范围
 - 进行 int8 量化
 - 生成纯 C 推理代码与头文件

 #### 2.6.2 主要常量

 - `INPUT_H = 64`
 - `INPUT_W = 48`
 - `INPUT_C = 4`
 - `NUM_CLASSES = 3`
 - `INT8_QMAX = 127`
 - `INT8_QMIN = -128`

 #### 2.6.3 函数级设计

 ##### 2.6.3.1 `_infer_model_dims(params)`

 **功能**：从已融合参数张量中推断网络宽度。

 **输出**：
- `conv1_out`, `conv2_out`, `conv3_out`, `fc1_out`

 ##### 2.6.3.2 `_model_buffer_bytes(dims)`

 **功能**：估算权重、偏置、量化参数和激活缓存占用。

 **输出**：
- `weights_bytes`
- `peak_activation_bytes`
- `total_bytes`

 ##### 2.6.3.3 `_quantize_symmetric_int8(arr, axis)`

 **功能**：对权重进行对称 int8 量化。

 **输入**：
- `arr`：浮点权重
- `axis`：按输出通道逐通道量化

 **输出**：
- `q`：int8 权重
- `scale`：量化尺度

 ##### 2.6.3.4 `_quantize_bias_int32(bias, input_scale, weight_scale)`

 **功能**：将 bias 按输入尺度与权重尺度转换为 int32。

 **输出**：
- `int32` bias

 ##### 2.6.3.5 `_fold_conv_bn(conv, bn)`

 **功能**：将 BatchNorm 融合到 Conv 权重和偏置中。

 **输出**：
- `w_fold`
- `b_fold`

 ##### 2.6.3.6 `_load_calibration_samples(calib_samples_path)`

 **功能**：读取 X-CUBE-AI 校准样本。

 **输入**：
- `xcubeai_samples.npy`

 **输出**：
- 统一格式的 `NCHW` 数组

 ##### 2.6.3.7 `_load_folded_params(checkpoint_path)`

 **功能**：加载 checkpoint 并得到 BN 融合后的参数集合。

 **输出变量**：
- `conv1_w / conv1_b`
- `conv2_w / conv2_b`
- `conv3_w / conv3_b`
- `fc1_w / fc1_b`
- `fc2_w / fc2_b`

 ##### 2.6.3.8 `_numpy_forward_with_stats(x, p)`

 **功能**：使用 numpy 实现浮点参考前向，并统计各层输出峰值。

 **输出**：
- `input / conv1 / conv2 / conv3 / gap / fc1 / logits` 的统计结果

 ##### 2.6.3.9 `_calibrate_scales(params, calib_samples_path)`

 **功能**：遍历校准样本，统计每一层激活最大绝对值并生成量化尺度。

 **输出**：
- `input_scale`
- `act1_scale`
- `act2_scale`
- `act3_scale`
- `fc1_scale`
- `logit_scale`

 ##### 2.6.3.10 `_quantize_params(params, scales)`

 **功能**：量化所有权重、偏置和尺度参数。

 **输出**：
- `quant` 字典

 ##### 2.6.3.11 `generate_c_source(params, calib_json, quant)`

 **功能**：生成 `firealarm_model.c`。

 **核心内容**：
- int8 卷积、池化、GAP、全连接、softmax
- `firealarm_infer()`
- `firealarm_predict()`
- `firealarm_class_name()`

 ##### 2.6.3.12 `generate_h_source(calib_json)`

 **功能**：生成 `firealarm_model.h`。

 **输出内容**：
- 输入尺寸宏定义
- `firealarm_prediction_t` 结构体
- 推理函数声明

 ##### 2.6.3.13 `main()`

 **功能**：
 1. 读取 checkpoint
 2. 计算量化尺度
 3. 量化参数
 4. 生成 C/H 文件
 5. 打印内存预算
 6. 可选执行 PyTorch 与 C-like 参考验证

 **输出文件**：
- `firealarm_model.c`
- `firealarm_model.h`

 ---

 ### 2.7 C 端评估模块：`evaluate_firealarm_c.py`

 #### 2.7.1 模块功能

 该模块用于验证导出的 int8 C 模型在宿主机上的行为，检查其与 PyTorch 模型的一致性，并评估资源占用。

 #### 2.7.2 函数级设计

 ##### 2.7.2.1 `collect_samples(root_dir)`

 **功能**：收集 `dataset_fused` 下的所有样本及其标签。

 ##### 2.7.2.2 `load_sample(path)`

 **功能**：读取单样本并确保形状为 `CHW`。

 ##### 2.7.2.3 `build_dll(gcc_path, c_file, dll_file)`

 **功能**：使用 GCC 将 `firealarm_model.c` 编译为 DLL。

 **输出**：
- `firealarm_model.dll`

 ##### 2.7.2.4 `load_c_library(dll_file, runtime_dir)`

 **功能**：通过 `ctypes` 加载 DLL，并绑定 `firealarm_infer` 接口。

 ##### 2.7.2.5 `infer_c(lib, sample)`

 **输入**：
- `sample`：`(4,64,48)` 的浮点输入

 **输出**：
- `class_id`
- `logits`

 ##### 2.7.2.6 `infer_torch(model, sample, device)`

 **功能**：执行 PyTorch 端推理作为对照。

 ##### 2.7.2.7 `print_resource_estimate(c_file, h_file, dll_file, dims)`

 **功能**：打印权重、激活、源码大小等资源估算结果。

 ##### 2.7.2.8 `main()`

 **流程**：

 ```mermaid
 flowchart TD
     A[读取 checkpoint / C 文件 / 数据集] --> B[估算资源占用]
     B --> C[可选编译 DLL]
     C --> D[加载 C 库]
     D --> E[加载 PyTorch 模型]
     E --> F[逐样本推理比较]
     F --> G[输出准确率、混淆矩阵、差异统计]
 ```

 **输出**：
- PyTorch accuracy
- int8 C accuracy
- 预测一致率
- 混淆矩阵
- 最大/平均 logit 差异

 ---

 ### 2.8 STM32 部署骨架：`stm32_firealarm_inference.cpp`

 #### 2.8.1 模块功能

 该文件是 STM32 端的自包含推理骨架，展示了端侧图像预处理、模态融合、模型调用与结果打印的完整流程。当前 X-CUBE-AI 推理部分为占位实现，用户需要替换为实际生成的网络 API。

 #### 2.8.2 函数级设计

 ##### 2.8.2.1 `rotate_rgb_clockwise_90(src_rgb, rotated_rgb)`

 **输入**：
- `src_rgb`：`240×240×3` RGB888

 **输出**：
- 旋转后的 RGB 缓冲区

 ##### 2.8.2.2 `resize_rgb_bilinear(src_rgb, src_h, src_w, dst_rgb, dst_h, dst_w)`

 **功能**：对 RGB 图像进行双线性缩放。

 ##### 2.8.2.3 `crop_thermal_region(thermal_src, thermal_crop, crop_h, crop_w, params)`

 **功能**：根据标定参数裁剪热成像 ROI。

 ##### 2.8.2.4 `resize_thermal_bilinear(src, src_h, src_w, dst, dst_h, dst_w)`

 **功能**：对单通道热成像图进行双线性缩放。

 ##### 2.8.2.5 `normalize_thermal(temperature_c)`

 **功能**：把热成像温度归一化到 `[0, 1]`。

 **关键变量**：
- `THERMAL_MIN_C = 5.0`
- `THERMAL_MAX_C = 85.0`

 ##### 2.8.2.6 `build_fused_tensor(rgb_input, thermal_input, model_input, params)`

 **功能**：构建模型输入张量，输出 CHW 布局的 4 通道数据。

 **输入**：
- `rgb_input`：RGB888 图像
- `thermal_input`：热成像温度矩阵
- `params`：标定参数

 **输出**：
- `model_input`：`(4, 64, 48)` 的模型输入

 **流程**：

 ```mermaid
 flowchart TD
     A[RGB 原始帧] --> B[顺时针旋转90°]
     B --> C[双线性 resize 到 64x48]
     D[热成像原始帧] --> E[按标定参数裁剪]
     E --> F[双线性 resize 到 64x48]
     C --> G[写入 R/G/B 通道]
     F --> H[归一化后写入 Thermal 通道]
     G --> I[输出 4 通道 CHW 张量]
     H --> I
 ```

 ##### 2.8.2.7 `run_xcubeai_model(input_tensor, output_tensor)`

 **功能**：X-CUBE-AI 推理占位接口。

 **输入**：
- `input_tensor`：模型输入

 **输出**：
- `output_tensor`：3 类输出

 **当前状态**：
- 仍返回均匀概率占位值，需替换为实际 AI 网络调用。

 ##### 2.8.2.8 `argmax3(values)` / `class_name_from_id(class_id)`

 **功能**：
- `argmax3`：求最大类别索引
- `class_name_from_id`：把类别 ID 转为字符串标签

 ##### 2.8.2.9 `fire_alarm_inference_demo()`

 **功能**：端侧演示入口，串联数据构建、AI 推理和结果输出。

 **输出**：
- `class_id`
- `label`
- `scores[3]`

 ---

 ## 3. 关键数据流说明

 ### 3.1 训练数据流

 1. `test_calibration.py` 生成 `calibration_params.json`
 2. `preprocess.py` 将原始数据处理成 `dataset_fused`
 3. `dataset.py` 读取融合数据并构造训练集
 4. `train.py` 训练模型并保存 `best_model.pth`
 5. `train.py` 额外导出 `best_model.onnx`

 ### 3.2 部署数据流

 1. `export_xcubeai_int8_calibration.py` 导出 `xcubeai_samples.npy`
 2. `firealarm_c_exporter.py` 生成 `firealarm_model.c/.h`
 3. `evaluate_firealarm_c.py` 在宿主机上验证精度与资源占用
 4. `stm32_firealarm_inference.cpp` 在 STM32 工程中接入实际传感器与 X-CUBE-AI

 ---

 ## 4. 关键输入输出变量汇总

 | 模块 | 关键输入变量 | 关键输出变量 |
 |---|---|---|
 | 标定 | `rgb_pts`, `thermal_pts`, `params` | `best_params`, `calibration_params.json` |
 | 预处理 | `rgb_img`, `thermal`, `calib_params` | `fused (H,W,4)` |
 | 数据集 | `dataset_fused/*/*.npy` | `tensor (4,H,W)`, `label` |
 | 训练 | `inputs`, `targets`, `args` | `best_model.pth`, `best_model.onnx` |
 | 校准导出 | `dataset_fused` | `xcubeai_samples.npy` |
 | C 导出 | `checkpoint`, `calibration_params.json`, `xcubeai_samples.npy` | `firealarm_model.c`, `firealarm_model.h` |
 | C 评估 | `firealarm_model.c`, `best_model.pth`, `dataset_fused` | 精度报告、混淆矩阵、资源估计 |
 | STM32 骨架 | RGB 帧、热成像帧、标定参数 | `model_input`, `class_id`, `label` |

 ---

 ## 5. 结语

 本项目的软件结构清晰地划分为“**标定 → 预处理 → 训练 → 导出 → 评估 → 端侧部署**”六个阶段，既能支持离线模型训练与验证，也能支持嵌入式端的高效推理落地。整体设计重点包括：

 - 统一输入尺寸与通道定义
 - 保持 Python 与 C 端推理一致性
 - 兼顾训练精度与嵌入式资源限制
 - 使用标定参数保证双模态对齐

 若后续需要，我还可以继续补充：

 - 更正式的“系统总体框图”版本
 - 每个函数的伪代码版流程图
 - 适合论文/说明书的“模块设计说明”排版格式
