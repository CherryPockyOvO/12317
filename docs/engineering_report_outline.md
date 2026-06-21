# RK3588 Hyper Compression Workbench 技术路线与工程报告大纲

## 1. 工程定位

本工程是一个面向 RK3588 NPU 的端到端图像压缩演示与部署工作台。系统把图像压缩链路拆分为三部分：

- RK3588 板端：执行轻量化分析变换、超先验编码侧推理、潜变量量化和无损打包。
- PC 端：执行 PyTorch 解码、图像重建、大图 tile 拼接和结果回传。
- 本地 Web 端：负责文件上传、任务调度、状态中继、板端监控、历史结果浏览和演示交互。

当前仓库更偏向“部署与演示工程”。模型结构、PC 解码、板端 C++ 推理和 Web 调度链路都在仓库中；训练脚本和 RKNN 转换脚本不在当前工程目录内，需要在报告中作为前置训练/转换流程进行说明，并把当前工程消费的产物列为 `best.pt`、`encode.rknn` 和 `encode.json`/`hyper_ms_nano_qat8_full_entropy_params.json`。

## 2. 端到端技术路线

整体流程可以概括为：

```text
浏览器选择文件夹
  -> FastAPI 保存 source，并按 batch 建立任务队列
  -> RK3588 worker 轮询 /board/claim 领取任务
  -> RK3588 下载原图并调用 C++ RKNN 压缩器
  -> C++ 压缩器完成 tile 切分、NPU 推理、y/z 符号量化、zlib 无损编码
  -> RK3588 生成 .hms 或 .tar.gz HMS 包并上传到 FastAPI
  -> FastAPI 广播 cnz_uploaded/HMS ready 事件
  -> PC 解码监听器通过 WebSocket 收到事件并下载 HMS 包
  -> PC 用 best.pt 重建 z_hat、means_y、y_hat、x_hat
  -> PC 对大图结果做 tile 融合，上传 restored image
  -> FastAPI 保存结果，前端实时展示 Current/History/Logs
```

其中“CNZ”命名主要是历史兼容。当前主链路实际使用的是 HMS 格式，即 mean-scale hyperprior 的 y/z 潜变量包。

## 3. 工程目录和模块职责

| 模块 | 关键文件 | 职责 |
| --- | --- | --- |
| 本地启动器 | `local_web/start_workbench.py` | 设置默认环境变量，启动 Web 服务和 PC 解码监听器，提示板端密码。 |
| Web 服务端 | `local_web/server/main.py` | FastAPI 任务队列、文件保存、WebSocket 广播、板端 SSH 控制、History 管理和图像质量指标计算。 |
| Web 前端 | `local_web/server/static/index.html`、`app.js`、`style.css` | 文件夹上传、实时任务卡片、板端监控图表、History 分包浏览、质量对比指标、Logs 展示。 |
| PC 解码监听 | `local_web/pc_decoder/pc_client_hyper.py` | 监听 WebSocket，下载 HMS 包，调用单图/大图解码脚本，上传 restored 结果。 |
| PC 解码器 | `local_web/pc_decoder/decode_hyper_ms_npz.py` | 读取 HMS/NPZ，解包 y/z symbols，执行 PyTorch hyper 解码与图像生成。 |
| 大图解码拼接 | `local_web/pc_decoder/decoders/decode_hms_large_image.py` | 批量解码 tiles，羽化融合，输出完整图像。 |
| 模型定义 | `local_web/pc_decoder/compressai_nano/models.py` | 定义 nano/factorized 和 hyper mean-scale 模型结构、QAT fake quant 接口。 |
| 板端 worker | `board_hyper/rk3588_hyper_client.py` | 领取任务、下载原图、调用板端 C++ 程序、打包上传、上报系统指标。 |
| 板端 C++ 压缩器 | `board_hyper/board/src/rknn_hyper_ms_compress.cpp` | OpenCV 预处理、RKNN 推理、潜变量量化、HMS 写入、tile pipeline。 |
| 无损编码工具 | `board_hyper/board/src/cnz_codec.cpp`、`include/cnz_codec.h` | int8/int16/int32/varint/delta-varint 打包，zlib 压缩，历史 CNZ 工具。 |
| 板端构建 | `board_hyper/board/CMakeLists.txt` | 链接 RKNN Runtime、OpenCV、ZLIB，生成 `rknn_hyper_ms_compress`。 |

## 4. 模型架构与训练路线

### 4.1 当前使用的模型路线

当前有效路线是 mean-scale hyperprior 图像压缩模型，核心类为 `NanoHyperMeanScaleQ`。模型由以下子模块组成：

- `g_a` / `encoder`：分析变换，把 RGB 图像映射到主潜变量 `y`。
- `h_a` / `hyper_encoder`：把 `y` 映射到超先验潜变量 `z`。
- `entropy_bottleneck_z`：对 `z` 建模并量化为 `z_symbols`。
- `h_s` / `hyper_decoder`：从 `z_hat` 预测 `scales_y` 和 `means_y`。
- `conditional_entropy_y`：基于 `scales_y`、`means_y` 对 `y` 量化，得到 `y_symbols`。
- `g_s` / `decoder`：PC 侧合成变换，从 `y_hat` 重建 `x_hat`。

模型配置中包含两个 mean-scale 变体：

- `nano_hyper_ms_q`：`N=160, M=256, Z=160, quant_step=0.35, decoder_channels=320`。
- `nano_hyper_ms_q_nano`：`N=128, M=192, Z=128, quant_step=0.38, decoder_channels=256`。

运行时会从 checkpoint 中读取 `model_variant`，自动选择对应模型结构。

### 4.2 训练目标建议写法

报告中可以把训练目标写成标准率失真优化：

```text
L = D(x, x_hat) + lambda * R(y, z)
```

其中：

- `D` 是图像重建失真，可使用 MSE、MS-SSIM 或两者组合。
- `R(y, z)` 由 `y_likelihoods` 和 `z_likelihoods` 估计码率。
- 训练阶段对潜变量加入均匀噪声或 fake quant，推理阶段改为 round 量化。
- QAT 阶段引入激活、权重、latent、z、scale 的 fake quant，以降低转换到 RKNN 后的数值偏差。

当前仓库提供了模型结构、likelihood 输出和 QAT fake quant 设置，但没有保存完整训练脚本。因此报告中应明确：训练流程是前置流程，当前工程使用训练后的 `best.pt` 作为 PC 端解码权重。

### 4.3 模型端侧拆分

工程采用“编码侧上板、解码侧留 PC”的拆分方式：

- 上板部分：`g_a + h_a + h_s` 中编码所需路径，RKNN 输出 `y`、`z`、`means_y` 等潜变量信息。
- 板端 CPU 后处理：根据 `means_y`、`quant_step_y`、`z_medians`、`quant_step_z` 量化 `y/z`，并打包成 HMS。
- PC 部分：加载 `best.pt`，用 `z_symbols -> z_hat -> h_s -> means_y/scales_y -> y_hat -> g_s -> x_hat` 完成最终图像重建。

这种拆分的好处是：板端只承担 NPU 友好的编码侧推理和轻量后处理，复杂的高质量 decoder 留在 PC GPU/CPU 上执行，便于演示更高质量的重建结果。

## 5. 模型转换与量化路线

### 5.1 转换输入与输出

报告中建议把模型转换阶段写成以下产物链：

```text
PyTorch checkpoint best.pt
  -> 导出编码侧 ONNX
  -> RKNN Toolkit 转换/量化/混合精度配置
  -> encode.rknn
  -> entropy params JSON
```

板端运行时会自动查找以下模型文件：

- RKNN 模型：`encode.rknn` 或 `analysis_hyper_ms_nano_qat8_full_512x512_fp16.rknn`。
- 熵参数：`encode.json` 或 `hyper_ms_nano_qat8_full_entropy_params.json`。
- C++ 可执行文件：`rknn_hyper_ms_compress`。

### 5.2 量化设计要点

模型结构为 RKNN 部署做了几类准备：

- 编码器使用 quant-friendly residual encoder，减少不易量化的算子。
- 激活函数优先使用 `relu6`，配合 activation clipping。
- `latent_clip`、`z_clip`、`scale_min/scale_max` 限制中间值范围。
- `QATSettings` 支持 latent、z、scale、内部激活、内部权重 fake quant。
- 板端 C++ 使用 FP32 输入和输出读取，避免在 C++ 后处理阶段重复处理 RKNN 内部量化细节。

### 5.3 报告中需要补充的实验信息

由于当前仓库没有转换脚本，报告中需要补充以下实验记录：

- 训练数据集、裁剪尺寸、batch size、学习率、lambda 取值。
- checkpoint 的 `model_variant`、epoch、验证集指标。
- ONNX 导出输入输出名称和 shape。
- RKNN 转换使用的 target platform、量化方式、校准集规模。
- RKNN 与 PyTorch 对齐误差，包括 `y/z/means_y` 的最大误差、平均误差和最终重建图像误差。

## 6. 板端部署与压缩流程

### 6.1 部署方式

本地 Web 服务通过 SSH 管理板端 worker：

- `Update`：上传当前 Python/C++ 板端源码，并在板端执行增量 CMake build。
- `Restart`：重启板端 worker 和持久化 C++ compressor。
- `Stop`：停止 worker 进程树，并把活跃任务标记为错误或中断。

板端 C++ 依赖：

- RKNN Runtime：`rknn_api.h`、`librknnrt`。
- OpenCV：图像读取、缩放、颜色转换、tile 裁剪。
- ZLIB：潜变量 symbols 无损压缩。

### 6.2 板端 worker 任务流

`rk3588_hyper_client.py` 负责板端长期运行：

1. 定期向 `/metrics/board` 上报 CPU、内存、温度、NPU 频率、NPU core load。
2. 后台预取线程轮询 `/board/claim`，领取 queued/retry 任务。
3. 下载 `/download/source/{task_id}` 原图到板端工作目录。
4. 调用 `rknn_hyper_ms_compress` 进行 HMS 编码。
5. 将单图 `.hms` 或大图 `.tar.gz` 上传到 `/upload/cnz`。
6. 上传完成后清理临时工作目录，保留服务端 pending payload 用于 PC 解码失败重试。

### 6.3 C++ 压缩器内部流程

`rknn_hyper_ms_compress.cpp` 的核心流程：

```text
OpenCV 读图
  -> 按 512x512 tile 切分，overlap 默认 4
  -> crop worker 预处理 tile
  -> NPU worker 使用多个 RKNN context 分配到 core0/core1/core2
  -> RKNN 输出 y、z、means_y
  -> CPU entropy worker 量化 y/z
  -> scales_y 构建分块条件高斯 CDF，rANS 编码 y_symbols
  -> z_symbols 自动选择 int8/int16/int32/zigzag-varint/delta-zigzag-varint
  -> zlib 压缩 z raw symbols
  -> 写出 .hms 文件和 manifest.json
```

当前默认调度参数：

- `BOARD_CORE_MASKS=0,1,2`
- `BOARD_WORKERS_PER_CORE=4`
- `BOARD_IMAGE_WORKERS=2`
- `BOARD_QUEUE_DEPTH=128`
- `BOARD_TILE_OVERLAP=4`
- `BOARD_CROP_WORKERS=4`
- `BOARD_ENTROPY_WORKERS=6`
- `BOARD_ZLIB_LEVEL=6`
- `BOARD_ENTROPY_EFFORT=balanced`
- `BOARD_PACKAGE_GZIP_LEVEL=3`
- `BOARD_UPLOAD_WORKERS=1`

这套配置的目标是让 NPU 三个核心保持高负载，同时把 CPU 无损编码、打包和上传与下一张图的 NPU 推理重叠起来。

### 6.4 HMS 文件格式

当前 HMS 文件以 `HMS1` magic 开头，包含：

- 版本号和 header JSON 长度。
- codec 类型，当前主用 `zlib`。
- y/z 的 dtype 编码。
- y/z raw size 和 payload size。
- JSON header：`model_variant`、`source_h/source_w`、`orig_h/orig_w`、`y_shape`、`z_shape`、`quant_step_y`、`quant_step_z`、dtype、payload size 等。
- y payload 和 z payload。

大图模式下，一个 `.tar.gz` 包含多个 tile 的 `.hms` 文件和 `manifest.json`，PC 解码器根据 manifest 完成 tile 定位、融合和输出。

## 7. PC 端解码处理

### 7.1 解码监听器

`pc_client_hyper.py` 连接 FastAPI WebSocket：

- 首次连接收到 snapshot 后恢复 `cnz_ready` 或 `decoding` 状态任务。
- 收到 `cnz_uploaded` 事件后加入本地 decode queue。
- 收到 `decode_control` cancel 事件后终止对应 subprocess。
- 解码完成后把图片文件上传到 `/upload/result`。

### 7.2 单图解码

单图默认调用：

```text
pc_decoder/decoders/decode_hms.py
  -> pc_decoder/decode_hyper_ms_npz.py
```

解码步骤：

1. 读取 HMS header，解压 y/z payload。
2. 根据 dtype 还原 int symbols，包括 int8/int16/int32、zigzag-varint、delta-zigzag-varint。
3. 加载 `best.pt`，根据 checkpoint 里的 `model_variant` 初始化模型。
4. `z_symbols` 反量化为 `z_hat`。
5. `hyper_decoder(z_hat)` 得到 `scales_y` 和 `means_y`。
6. `y_symbols` 结合 `means_y` 反量化为 `y_hat`。
7. `decoder(y_hat)` 得到 `x_hat`。
8. crop 到编码尺寸，再按 `source_h/source_w` resize 回原图大小。
9. 保存 PNG/JPEG 结果并上传服务端。

### 7.3 大图解码

大图默认调用：

```text
pc_decoder/decoders/decode_hms_large_image.py
```

特点：

- 从 `manifest.json` 读取 tile 坐标、tile 尺寸、overlap 和每个 tile 的 HMS 路径。
- 按 batch 解码多个 tile，默认 `HYPER_TILE_DECODE_BATCH_SIZE=8`。
- 使用 overlap feather mask 对 tile 边缘进行羽化融合，减少接缝。
- 已移除低频参考 PNG 旁路，解码结果不再依赖额外原图参考信息。
- 输出完整 restored image 后由 `pc_client_hyper.py` 上传。

## 8. PC 与板端互通机制

系统没有让 PC 和板端直接互连，而是用 FastAPI 作为中继中心：

| 方向 | 接口/事件 | 作用 |
| --- | --- | --- |
| 浏览器 -> Web | `POST /upload/source-folder` | 上传文件夹，生成 batch 和 tasks。 |
| 板端 -> Web | `POST /board/claim` | 领取待压缩任务。 |
| 板端 -> Web | `POST /status` | 上报 assigned/compressing/transmitting 等状态。 |
| 板端 -> Web | `POST /metrics/board` | 上报 CPU、内存、温度、NPU core load、NPU freq。 |
| 板端 -> Web | `POST /upload/cnz` | 上传 HMS 或 HMS tar.gz 包。 |
| Web -> PC | WebSocket `cnz_uploaded` | 通知 PC 解码器下载 HMS。 |
| PC -> Web | `GET /download/cnz-task/{task_id}/{filename}` | 下载 pending HMS 包，同时切换到 decoding 状态。 |
| PC -> Web | `POST /upload/result` | 上传 restored image，任务完成。 |
| 浏览器 -> Web | `GET /api/history/{history_id}/quality` | 点击按钮后按原始分辨率计算单张历史结果的原图/还原图质量与压缩指标。 |
| 浏览器 -> Web/PC | WebSocket `decode_control` | 取消 PC 解码。 |
| 浏览器 -> Web/板端 | `/board/restart-worker`、`/board/update-worker`、`/board/stop-worker` | 通过 SSH 控制板端 worker。 |

任务状态主线：

```text
queued
  -> assigned
  -> compressing
  -> transmitting_cnz
  -> cnz_ready
  -> decoding
  -> completed
```

异常和人工控制状态包括：`error`、`retry`、`cancel_requested`、`decode_stopped`、`stopped`、`deleted`。

## 9. 前端 Web 展示

前端是一个面向演示的工作台，而不是纯 API 面板，主要分为三个视图：

### 9.1 Current

- 选择文件夹上传，保留文件夹 batch 信息。
- 展示 selected、queued、errors、completed、folder。
- 每个任务卡片展示原图、恢复图、encode time、decode time、payload size。
- 支持单个任务删除、单个 PC decode 停止、Stop All 一键停止所有活跃任务。
- 右侧显示板端系统监控：CPU、内存、NPU 三核负载、温度、NPU 频率。
- 提供 Restart、Update、Stop 板端 worker 控制。

### 9.2 History

- 从 `local_web/files/restored` 扫描 restored images。
- 按 batch/package 分组浏览。
- 支持删除单张历史图，也支持删除整个文件包。
- 原图和恢复图均以内联图片方式打开，避免浏览器误下载。
- 每张历史结果默认不自动计算质量指标，用户点击 `Calculate Metrics` 按钮后才发起服务端计算。
- 质量指标由服务端基于 Pillow/numpy 按原始分辨率计算，包括 SSIM、Color Diff %、MSE、PSNR 和 BPP。
- 如果 restored 与 source 尺寸不一致，仅将 restored 对齐到 source 尺寸用于公平比较；不再做最大边 512 的预览下采样。
- 指标仅用于 Web 演示和快速主观/客观对照，最终论文或报告中的正式实验仍建议使用固定测试集、固定脚本和完整分辨率重新统计。

### 9.3 History 质量指标计算公式

设原图为 \(I\)，还原图为 \(\hat I\)，像素值范围为 \([0, 255]\)，像素位置为 \(p\)，颜色通道为 \(c \in \{R,G,B\}\)，总像素数为 \(N\)。当前 Web 端不再自动计算 resize 后的快速指标；用户点击 `Calculate Metrics` 后按原始分辨率计算，\(N\) 取原图全分辨率像素数量。如果 restored 输出尺寸与 source 不一致，仅将 restored 对齐到 source 尺寸后再比较。

- MSE，均方误差，越低越好：

```text
MSE = (1 / (3N)) * sum_p sum_c (I_hat[p,c] - I[p,c])^2
```

- Color Diff，平均 RGB 欧氏色差，越低越好。Web 页面展示的是归一化后的 Color Diff %：

```text
ColorDiff = (1 / N) * sum_p sqrt(
    (I_hat[p,R] - I[p,R])^2
  + (I_hat[p,G] - I[p,G])^2
  + (I_hat[p,B] - I[p,B])^2
)
```

若需要显示百分比，可使用：

```text
ColorDiffPercent = ColorDiff / sqrt(3 * 255^2) * 100%
```

- PSNR，峰值信噪比，越高越好：

```text
PSNR = 10 * log10(255^2 / MSE)
     = 20 * log10(255 / sqrt(MSE))
```

当 \(MSE = 0\) 时，理论上 PSNR 为无穷大；Web 演示中会显示为接近满分的上限值。

- SSIM，结构相似度，越接近 1 越好。当前 Web 实现使用全局灰度 SSIM，而不是滑窗 MS-SSIM。灰度值按下式转换：

```text
Y = 0.299R + 0.587G + 0.114B
```

设原图灰度均值为 \(\mu_x\)，还原图灰度均值为 \(\mu_y\)，方差为 \(\sigma_x^2\)、\(\sigma_y^2\)，协方差为 \(\sigma_{xy}\)，则：

```text
SSIM = ((2 * mu_x * mu_y + C1) * (2 * sigma_xy + C2))
     / ((mu_x^2 + mu_y^2 + C1) * (sigma_x^2 + sigma_y^2 + C2))
```

其中：

```text
C1 = (0.01 * 255)^2
C2 = (0.03 * 255)^2
```

- BPP，bits per pixel，表示压缩载荷平均到每个原图像素上的比特数，越低表示码率越小；需要结合 SSIM、PSNR 等质量指标一起判断：

```text
BPP = compressed_payload_bytes * 8 / (source_width * source_height)
```

其中 `compressed_payload_bytes` 优先取板端上传的 HMS 或 HMS tar.gz 载荷文件大小；如果中间载荷已清理，则使用任务记录中的 `payload_size_kb` 进行换算。

SSIM 更关注亮度、对比度和结构一致性；MSE 更关注逐像素平方误差；Color Diff % 更直观反映相对颜色偏移；PSNR 常用于压缩重建质量的传统客观评价。

### 9.4 Logs

- 通过 SSH tail 板端 `rk3588_worker.log`。
- 展示 tile 级别耗时：`crop_ms`、`pre_ms`、`rknn_ms`、`copy_ms`、`encode_ms`、`total_ms`。
- 可用于演示 NPU 利用率、CPU 熵编码和流水线优化效果。

## 10. 工程报告建议大纲

### 第一章 项目背景与目标

- 图像压缩在边缘设备上的需求。
- RK3588 NPU 的算力特点和限制。
- 为什么采用“板端编码 + PC 解码 + Web 演示”的系统架构。
- 目标指标：压缩体积、重建质量、编码速度、NPU 利用率、可演示性。

### 第二章 系统总体架构

- 三端架构：Web 中继、RK3588 编码端、PC 解码端。
- 任务状态机和数据流。
- 文件生命周期：source、pending HMS、restored result、history。
- REST + WebSocket + SSH 的混合控制方案。

### 第三章 神经图像压缩模型设计

- Mean-scale hyperprior 原理。
- `g_a/h_a/h_s/g_s` 模块拆分。
- y/z 潜变量、means/scales、conditional entropy 的作用。
- 量化步长、latent clipping、QAT fake quant。
- 训练目标和指标。

### 第四章 模型转换与 RKNN 量化

- PyTorch checkpoint 到 ONNX/RKNN 的转换流程。
- 编码侧模型上板的原因。
- RKNN 输入输出设计：输入图像，输出 y/z/means_y。
- 校准集、混合精度、量化误差对齐。
- 转换产物：`encode.rknn`、熵参数 JSON、PC `best.pt`。

### 第五章 RK3588 板端部署与优化

- CMake 构建和依赖。
- Python worker 与 C++ compressor 的职责划分。
- 持久化 RKNN context，避免每张图重复初始化。
- 三核 NPU 调度：core masks、workers per core、queue depth。
- tile pipeline：crop worker、NPU worker、entropy worker。
- zlib、varint、delta-varint 的无损编码策略。
- 指标采集：CPU、NPU、温度、频率、tile stage timing。

### 第六章 PC 端解码与图像重建

- WebSocket 监听和任务恢复。
- HMS 解包、symbols 反量化。
- PyTorch 解码：`z -> h_s -> means_y/scales_y -> y_hat -> g_s -> x_hat`。
- 大图 tile batch 解码和羽化融合。
- 解码取消、错误恢复、结果上传。

### 第七章 Web 前端与演示系统

- Current/History/Logs 三个视图。
- 批量文件夹上传和 batch 管理。
- 实时状态卡片、压缩/解码耗时、payload size。
- 板端监控图表和 worker 控制。
- History 按文件包浏览和删除，并展示 SSIM、色差百分比、MSE、PSNR 等快速质量对比。

### 第八章 实验结果与分析

- 不同图片尺寸和类型的压缩结果。
- payload size、bpp、压缩率。
- 重建质量：PSNR、MS-SSIM、SSIM、MSE、Color Diff %、主观对比图。
- Web History 页面可作为演示端按需展示原始分辨率质量指标和 BPP；正式实验表格应使用离线脚本统一计算，保证指标口径一致。
- 编码耗时拆分：下载、NPU、entropy、package、upload。
- PC 解码耗时拆分：load、decode、stitch、save、upload。
- NPU 三核利用率、CPU 占用、内存占用、温度曲线。
- 不同 `entropy_effort`、`zlib_level`、`workers_per_core` 的对比。

### 第九章 问题、优化与展望

- 当前使用 zlib/varint 作为工程可运行的无损编码，后续可替换为更接近概率模型的 rANS/arithmetic coder。
- 训练和 RKNN 转换流程可纳入仓库，形成完整 reproducible pipeline。
- 可增加多板端任务调度。
- 可增加质量/码率可调参数。
- 可将 PC 解码迁移到 GPU 服务或边缘服务器，提高并发。

## 11. 演示流程建议

### 11.1 演示前准备

1. 确认 PC 和 RK3588 网络互通，默认板端 IP 为 `192.168.137.3`。
2. 确认板端存在 `rknn_hyper_ms_compress`、`encode.rknn`、熵参数 JSON。
3. 在 PC 端启动：

```powershell
cd C:\Users\86182\Desktop\work\rk3588_workbench
python local_web\start_workbench.py
```

4. 打开 `http://127.0.0.1:8000`。
5. 点击 `Update` 或 `Restart`，确认板端 worker online。

### 11.2 标准演示脚本

1. 在 Current 页面选择一个图片文件夹。
2. 点击 Upload Queue，说明 batch/task 的生成。
3. 观察任务状态从 queued 到 compressing。
4. 展示右侧 NPU 三核负载，说明板端 NPU pipeline。
5. 切换 Logs，展示 tile 级 timing：crop、pre、rknn、copy、encode。
6. 回到 Current，等待 restored image 出现。
7. 对比原图和恢复图，讲解 payload size、encode/decode time。
8. 切到 History，展示按 batch 分包浏览。
9. 点击单张图的 `Calculate Metrics` 按钮，演示按需原始分辨率计算 SSIM、Color Diff %、MSE、PSNR 和 BPP。
10. 演示删除单张结果或删除整个文件包。
11. 演示 Stop All 或 Stop Decode，说明任务控制和异常恢复。

### 11.3 建议展示图表

- 系统架构图：Browser / FastAPI / RK3588 / PC Decoder。
- 模型结构图：`x -> g_a -> y -> h_a -> z -> h_s -> means/scales -> g_s`。
- 板端流水线图：prefetch / crop / NPU / entropy / package / upload。
- HMS 文件结构图：header + y payload + z payload。
- 任务状态机图。
- 性能折线图：NPU core load、CPU、memory、temperature。
- 压缩效果表：原图大小、HMS payload、压缩率、SSIM、PSNR/MS-SSIM、MSE、Color Diff %、编码/解码耗时。

## 12. 可直接写入报告的技术亮点

- 采用 mean-scale hyperprior 神经图像压缩模型，将编码侧部署到 RK3588 NPU，解码侧保留在 PC 端，兼顾边缘端实时性和重建质量。
- 基于 FastAPI 和 WebSocket 构建任务中继，使浏览器、板端和 PC 解码端解耦。
- 板端 C++ 实现 persistent RKNN context，避免频繁初始化模型。
- 通过 tile 切分和 overlap 羽化支持大尺寸图像，避免额外原图参考信息进入最终恢复结果。
- 使用 crop/NPU/entropy 多级流水线和 inter-image pipeline 提高 NPU 利用率。
- 对潜变量 symbols 自动选择 int8/int16/int32/zigzag-varint/delta-varint，并结合 zlib 进行无损压缩。
- 前端提供实时任务状态、板端硬件监控、日志追踪、历史结果分包管理和原图/还原图质量指标对比，适合工程演示和调试。

## 13. 需要补充或确认的材料

为了形成最终工程报告，建议继续补充：

- 训练数据集和训练超参数。
- `best.pt` 的来源、epoch、验证指标。
- RKNN 转换命令、量化校准集和转换日志。
- RKNN 与 PyTorch 输出对齐误差。
- 多组测试图像的压缩率、bpp、PSNR、MS-SSIM、SSIM、MSE、Color Diff %。
- 演示截图：Current、History、Logs、NPU 三核负载、原图/恢复图对比、History 质量指标区域。
- 板端部署截图：Update/Restart 成功日志、CMake build 输出。
