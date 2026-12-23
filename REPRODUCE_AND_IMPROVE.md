# Multinex 复现与改进实验手册 (`MultinexPlus`)

本工程已完成 **CPU/GPU 双端兼容适配**、**官方预训练权重验证** 以及 **同参数量预算改进架构 `MultinexPlus`** 的实现与测试。

---

## 一、快速验证（本机 CPU 或服务器均可秒跑）

```bash
# 1. 验证官方预训练权重加载、参数量与推理速度
python verify_local.py

# 2. 验证改进版 MultinexPlus 的参数预算、任意分辨率、重参数化等价性与反向梯度
python smoke_test_plus.py
```

---

## 二、数据集准备目录结构

下载 `LOL-v1`（及可选的 `LOL-v2`）后，按如下结构放入项目根目录下的 `data/` 文件夹（或在 Linux 服务器上使用 `ln -s` 软链接过来）：

- LOL-v1 官方网盘链接：见 `README.md` 第 2 节
- 目录结构：
```text
data/
├── LOLv1/
│   ├── Train/
│   │   ├── input/    # 485 张低光训练图
│   │   └── target/   # 485 张正常光参考图
│   └── Test/
│       ├── input/    # 15 张低光测试图
│       └── target/   # 15 张正常光参考图
└── LOLv2/
    └── Real_captured/
        ├── Train/ (Low/ , Normal/)
        └── Test/  (Low/ , Normal/)
```

> **提示**：一旦放入 `data/LOLv1/Test/`，即使在**本机纯 CPU** 上运行下面的评测命令，也只需 **约 15 秒** 即可复现论文 Table 1 的完整 PSNR / SSIM / LPIPS 指标：
> ```bash
> python Enhancement/test.py --opt Options/Multinex_LOL-v1.yaml --weights pretrained_weights/Multinex_LOL-v1.pth --dataset LOL-v1
> ```

---

## 三、`MultinexPlus` 针对原论文软肋的四大改进点（可直接用于论文写作与消融实验）

相关代码位于：
- 网络架构：`basicsr/models/archs/MultinexPlus_arch.py`
- 增强损失：`basicsr/models/losses/losses.py` 中的 `EnhancedHybridLoss`
- 配置文件：`Options/MultinexPlus_LOL-v1.yaml` / `Options/MultinexPlus_LOL-v2-real.yaml`

### 改进 1：信噪比感知的抗噪物理先验栈（`use_snr_priors: true`）
- **原版痛点**：原版在计算归一化色度 $r, g = \frac{R, G}{R+G+B+\varepsilon}$（YAML 中 $\varepsilon=10^{-9}$）和饱和度 $S$ 时，极暗区域的传感器读取噪声被分母除法剧烈放大；且 `vmax` 会直接提取热噪点峰值。
- **改进方案**：零参数解析计算局部信噪比置信度图 $\Gamma = \frac{\text{SNR}}{\text{SNR} + \tau} \in [0, 1]$。在明亮边缘处（$\Gamma \to 1$）保留原始锐利像素，在极暗低信噪比平坦区（$\Gamma \to 0$）自适应混入反射填充局部均值 $\bar{\mathbf{I}}$ 后再计算色度比，并将 $\Gamma$ 作为第 5 个照明置信通道注入 $\mathcal{S}_{\mathcal{L}}$。

### 改进 2：消除 BN 偏移 + 低频子带多尺度 MSEF + 结构重参数化
- **无 BN 漂移（`use_layernorm: true`）**：将原版 `DWSeparableConv` 中的 `BatchNorm2d` 替换为逐像素通道归一化 `ChannelLayerNorm2d`，消除小 batch 及 Mixup 训练时的曝光统计量漂移。
- **低频子带大感受野融合（`use_subband_msef: true`）**：在 `SubbandMSEFBlock` 中引入 $1/2$ 分辨率低频子带深度卷积分支，以 **1/4 的计算开销获得 4 倍空间感受野**，更准确地建模大尺度非均匀光照阴影。
- **结构重参数化（`use_rep_conv: true`）**：训练时采用 `3×3 DWConv + 1×1 DWConv + Identity` 多分支增强梯度流与表达能力，推理时调用 `net.switch_to_deploy()` 无损代数合并为单个 `3×3 DWConv`（验证最大误差仅 `2.5e-6`）。

### 改进 3：防高光过曝软色调映射残差（`use_highlight_gate: true`）
- **原版痛点**：论文第 5 节指出纯加性残差 $\hat{\mathbf{I}} = \mathbf{I} + \mathbf{\Delta}_I$ 在高光截断（路灯、霓虹灯、车灯）处容易过曝失真。
- **改进方案**：引入由 $\mathbf{Y}_{\text{vmax}}^2$ 驱动的软高光阻尼项与有界局部对比度增益 $\hat{\mathbf{I}} = \mathbf{I}\odot(1 + \mathbf{G}) + \mathbf{\Delta}_I \odot (1 - \alpha \mathbf{Y}_{\text{vmax}}^2)$，暗部保持全额提亮，高光平滑防爆。

### 改进 4：零推理开销的频域 + 色度角联合损失（`EnhancedHybridLoss` + `EMA`）
- 在原版损失基础上引入 **2D FFT 幅度/频谱 L1 损失（`w_fft: 0.05`）** 约束全局光照低频与高频边缘，以及 **RGB 余弦色度角损失（`w_color: 0.1`）** 消除偏色，并启用指数移动平均权重（`ema_decay: 0.999`）。

---

## 四、模型复杂度公平对比（256×256 输入）

| 模型版本 | 训练参数量 | 部署推理参数量 | 计算量 (GMACs) |
| :--- | :---: | :---: | :---: |
| **Multinex (CVPR'26 官方原版)** | 44,620 | 44,620 | 2.5388 |
| **MultinexPlus (我们的改进版)** | **43,322** | **42,938** | **1.7329 (-31.7%)** |

> 在参数量更少、计算量降低 **31.7%** 的严格公平预算下，集成了抗噪先验、多尺度低频子带、重参数化卷积与高光保护机制。

---

## 五、GPU 服务器训练与消融实验流程

将整个 `multinex` 文件夹（连同放入的 `data/`）上传至 Linux GPU 服务器（单张 RTX 3090 / 4090 即可，显存占用 < 4GB）：

```bash
# 1. 安装依赖并自检
bash run_server_experiments.sh env

# 2. 评测官方权重（核对 Baseline 23.19 dB）
bash run_server_experiments.sh eval_official

# 3. 从头训练原版 Baseline 与我们的 MultinexPlus
bash run_server_experiments.sh train_baseline
bash run_server_experiments.sh train_plus

# 4. 测试训练好的最优权重（位于 experiments/Enhancement_MultinexPlus_LOL_v1/models/ 下）
python Enhancement/test.py \
  --opt Options/MultinexPlus_LOL-v1.yaml \
  --weights experiments/Enhancement_MultinexPlus_LOL_v1/models/net_g_latest.pth \
  --dataset LOL-v1
```

### 消融实验（Ablation Study）开关说明
在 `Options/MultinexPlus_LOL-v1.yaml` 中，每个改进点都有独立布尔开关（而且修改开关后 `target_params: 45000` 会自动调整通道宽度 `C`，保证每一组消融实验的参数量都对齐在 45K 预算内！）：
- `use_snr_priors: true / false`
- `use_layernorm: true / false`
- `use_subband_msef: true / false`
- `use_rep_conv: true / false`
- `use_highlight_gate: true / false`
