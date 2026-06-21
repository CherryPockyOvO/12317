# 当前压缩/解压网络框架

当前实际使用的 checkpoint 变体是 `nano_hyper_ms_q_nano`，属于 Mean-Scale Hyperprior 图像压缩网络。

## 核心参数

| 参数 | 当前值 |
| --- | --- |
| `N` | 128 |
| `M`（主潜变量通道） | 192 |
| `Z`（超先验潜变量通道） | 128 |
| `quant_step_y` | 0.38 |
| `quant_step_z` | 1.0 |
| 默认输入 tile | 512 × 512 |
| 默认 tile overlap | 4 px |
| 主潜变量 `y` | 1 × 192 × 32 × 32 |
| 超先验潜变量 `z` | 1 × 128 × 8 × 8 |

## 1. RK3588 编码侧

### 主分析变换 `g_a`

```text
RGB tile [3,512,512]
  -> DSRB(3 -> 128, stride=2) + QRB(128)       -> [128,256,256]
  -> DSRB(128 -> 128, stride=2) + QRB(128)     -> [128,128,128]
  -> DSRB(128 -> 128, stride=2) + QRB(128)     -> [128,64,64]
  -> DSRB(128 -> 192, stride=2, no final ReLU) -> y [192,32,32]
  -> tanh clip to approximately [-6, 6]
```

`DSRB` 的主分支为 `Conv3×3/s2 -> ReLU6 -> Conv3×3`，捷径分支为
`Conv1×1/s2`。`QRB` 为 `Conv3×3 -> ReLU6 -> Conv3×3 -> Add -> ReLU6`。

### 超先验编码器 `h_a`

```text
y [192,32,32]
  -> Conv3×3/s1, 192 -> 128 + ReLU6
  -> Conv3×3/s2, 128 -> 128 + ReLU6
  -> Conv3×3/s2, 128 -> 128
  -> z [128,8,8]
  -> tanh clip to approximately [-6, 6]
```

### 超先验解码头 `h_s`

```text
z_hat [128,8,8]
  -> Deconv3×3/s2, 128 -> 128 + ReLU6
  -> Deconv3×3/s2, 128 -> 128 + ReLU6
  -> Conv3×3, 128 -> 384
  -> split
       scales_y [192,32,32]
       means_y  [192,32,32]
```

RKNN 导出模型实际提供 `y、z、scales_y、means_y` 四路输出。板端 C++ 当前读取
`y、z、means_y` 完成符号量化；`scales_y` 属于概率模型输出，但不写入当前 zlib
原始符号码流。

## 2. 板端量化和 HMS 码流

```text
y_symbols = round((y - means_y) / 0.38)
z_symbols = round((z - z_medians) / 1.0)
```

`y_symbols` 使用 `scales_y` 构建分块条件高斯 CDF，并通过 rANS 编码；
`z_symbols` 继续自动尝试
`int8/int16/int32/zigzag-varint/delta-zigzag-varint`，选择体积最小者后进行
zlib 压缩。最终文件为：

```text
HMS1 header + JSON metadata + Gaussian-rANS y stream + zlib z stream
```

## 3. PC 解码侧

```text
HMS1
  -> y_symbols, z_symbols
  -> z_hat = z_symbols * 1.0 + z_medians
  -> h_s(z_hat) -> scales_y, means_y
  -> y_hat = y_symbols * 0.38 + means_y
  -> g_s(y_hat)
  -> reconstructed RGB tile
```

当前部署解码脚本会计算 `scales_y`，但在基于 zlib 原始符号的重建路径中只使用
`means_y` 对 `y_symbols` 反量化。

### 合成变换 `g_s`

```text
y_hat [192,32,32]
  -> Stem: Conv3×3 192 -> 256 + LeakyReLU + ResidualBlock ×4
  -> Up1: Deconv5×5/s2 256 -> 256 + ResidualBlock ×4  -> [256,64,64]
  -> Up2: Deconv5×5/s2 256 -> 128 + ResidualBlock ×4  -> [128,128,128]
  -> Up3: Deconv5×5/s2 128 -> 64  + ResidualBlock ×4  -> [64,256,256]
  -> Up4: Deconv5×5/s2 64  -> 64  + ResidualBlock ×6  -> [64,512,512]
  -> Conv3×3 + LeakyReLU + ResidualBlock ×6 + Conv3×3 64 -> 3
  -> Sigmoid
  -> x_hat [3,512,512]
```

PC 解码残差块为 `Conv3×3 -> LeakyReLU(0.1) -> Conv3×3`，残差缩放系数为 `0.1`。
大图在 tile 解码后使用 overlap 区域的 cosine feather 权重进行融合。

## 结构图

矢量图文件：`current_network_framework.svg`。上方主流程采用整体模块图标：
`ERB、DSRB、HAE、HSD、QY/QZ、DQY/DQZ、PACK、UNPACK、UPB`。下方不是独立
图例，而是这些主流程模块的一一对应展开，并保持相同缩写、边框颜色和图标外形。

其中 `ERB = DSRB + QRB`，`UPB = Deconv + RB`；其余模块分别展开超先验变换、
量化/反量化和符号打包过程。特征张量继续使用不同颜色和叠层厚度表示。

SVG 中各模块均按独立 `<g>` 分组，可使用 PowerPoint、Inkscape 或 Illustrator
修改文字、颜色、尺寸和连线。Word/WPS 更适合直接插图，不适合逐元素编辑。

PC 解码部分另提供独立可编辑图 `decoder_network_detail.svg`，包含 HMS 双流解包、
Gaussian-rANS/zlib 解码、`h_s` 详细结构、DQY 和 `g_s` 四级上采样流程。
