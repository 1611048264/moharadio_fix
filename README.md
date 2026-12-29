# MohaRadio Fix (V4.3)

**VVVF 牵引逆变器电磁录音 / 车厢声学录音 AI 波形还原、复频域传递函数维纳反卷积与偶发污染斜线预测修补工具**

将受交流耦合高通失真、金属车体涡流低通衰减、第三相（`±120°`）过零空间串扰及环境噪声污染的 VVVF 电磁拾音（或低信噪比声学录音），还原为**无交流耦合漂移的模拟线电压**、**干净三电平数字线电压 (`{-1, 0, +1}`)** 以及**三相桥臂门极开关量 (`Sa, Sb, Sc`)**。

同时支持 **本地无独显 CPU 电脑** 与 **远端 NVIDIA GPU 服务器（CUDA TensorCore 混合精度 AMP + 多进程实时合成数据流）** 部署，并内置交互式数字示波器与远程训练 **WebUI**。

---

## 核心特性

1. **斜脊线引导 2D 时频去噪 + 三相空间串扰解混 (`moharadio/spectral_denoise.py`)**
   - 自动追踪 VVVF 异步/准同步 V 形载波边带扇（含固定采样周期随机相位调制）与同步谐波斜线，剔除辅助电源工频梳状干扰、受电弓电弧脉冲与机械低频隆隆声。
   - **酉矩阵三相空间解混 + `±120°` 双回波抑制**：消除非对称电磁拾音角（$\Delta\psi \ne 0^\circ$）导致的宽脉冲平台中央第三相换相尖刺（如西门子 SIBAS32 `W5` 脉冲中央毛刺）。
2. **前后频谱斜线引导的偶发噪声/掉线波形预测修补（V4 Burst Waveform Inpainting）**
   - 针对未发生调制模式突变但中途被偶发强干扰（轨缝撞击、人声咳嗽、播音提示音、受电弓持续电弧轰鸣）或拾音器短暂掉线污染的区段：
   - **第一阶段（时频物理层）**：自动校验前后洁净锚点的连续斜线斜率与模态一致性，对同步调制采用**整数周期解缠绕三次 Hermite 锁相相位弯曲双侧周期插值**，对异步载波 V 扇调制采用**斜脊相位声码器相干延续**。
   - **第二阶段（`EMRestoreNet V4` 神经网络层）**：内置 `1.5 kHz` 帧率突发污染检测头、2D 斜脊时序空洞补全模块、**污染跳连抑制门控（阻断 U-Net 底层噪声跳连直通）**与基于双向 `BiGRU + Self-Attention` 的 **Chebyshev 正交奇次谐波（`1/3/5/7` 次）48 kHz 相位振荡合成器**，从前后连续频谱斜线直接预测并重构被遮挡区间的三电平开关脉冲。
3. **物理先验 + 2D 时频脊线双流神经网络 (`moharadio/model.py`)**
   - `EMRestoreNet V4`（默认 `base_ch=28`，约 `1.23M` 参数）：STFT / RFFT 节点内置 `FP32` 安全护栏，在 NVIDIA GPU 开启 `BF16 / FP16` 混合精度（`AMP`）时不会触发 cuFFT 非 2 次幂尺寸限制。
3. **内置全制式物理合成训练集 (`moharadio/synth_dataset.py`)**
   - 自带独立打包的 `assets/angle_lut.bin`（`CHM3..15`、`SHE5..15` 最优开关角表），无需依赖任何嵌入式工程。
   - 覆盖异步正弦/SVPWM/`1/4 THI`、日立固定采样周期随机相位 + 中间 60° 钳位 `9P/5P/3P/1P`、西门子 `W7/W5/W3` 同步调制及 DSC 六边形直接自控磁链轨迹。
4. **交互式数字示波器与远程训练 WebUI (`webui/`)**
   - **4 通道交互示波器**：鼠标滚轮微秒级缩放、拖拽平移，同屏对比原始拾音、AI 去漂移模拟线电压、三电平数字线电压与三相 `Sa/Sb/Sc` 逻辑分析仪。
   - **4 路同步试听切换**：一键无缝同时间轴切换试听 `Raw` / `Analog` / `Digital` / `3-Phase Gates`。
   - **远程 GPU 实时训练控制台**：在浏览器中直接启动/停止远端 N 卡机器上的模型训练或大通道模型（`base_ch=44`）扩容训练，实时查看 Mild / Extreme 脉冲 F1 曲线。

---

## 目录结构

```text
moharadio_fix/
├── assets/
│   └── angle_lut.bin              # 独立内置 CHM / SHE 开关角查找表
├── checkpoints/
│   └── em_restore_net.pt          # 预训练 V3 权重（开箱即用，支持 CPU / CUDA）
├── moharadio/
│   ├── device_utils.py            # CUDA / BF16 / FP16 / TF32 自动检测与配置
│   ├── audio_io.py                # 跨平台 WAV / FLAC / MP3 / M4A / MP4 音频解码
│   ├── spectral_denoise.py        # 斜脊线 STFT 去噪与三相空间串扰解混
│   ├── synth_dataset.py           # VVVF 调制配方与电磁传递函数在线合成器
│   ├── model.py                   # EMRestoreNet V3 神经网络架构
│   ├── infer.py                   # 流式重叠相加 CUDA/CPU 推理与回波尖刺消除
│   ├── gate_reconstruct.py        # 三相门极开关量重构与 CSV 脉冲序列导出
│   ├── train.py                   # 多进程 DataLoader + CUDA AMP 混合精度训练器
│   └── analytic_restore.py        # 传统盲反卷积解析基线工具
├── webui/
│   ├── server.py                  # aiohttp 异步后端与高速字节偏移波形切片接口
│   └── static/index.html          # 数字示波器 + 试听台 + 远程训练前端界面
├── cli.py                         # 统一命令行入口
├── start_webui.bat                # Windows 一键启动 WebUI
└── start_webui.sh                 # Linux / 远端 GPU 服务器启动脚本
```

---

## 快速开始

### 1. 本地 Windows 电脑（CPU 或本地 N 卡）

```powershell
pip install -r requirements.txt
# 若本机尚未安装 PyTorch（仅 CPU）：
pip install torch
```

双击运行 `start_webui.bat`，或执行：

```powershell
python cli.py webui --open-browser
```

浏览器将自动打开 `http://127.0.0.1:7860`。

---

### 2. 远端 NVIDIA GPU 服务器部署（Linux / Windows）

在远端带有 NVIDIA 显卡的机器上克隆本仓库并安装 CUDA 版 PyTorch + `ffmpeg`：

```bash
git clone <your-repo-url> moharadio_fix
cd moharadio_fix

# 1. 安装 CUDA 版 PyTorch（以 CUDA 12.4 为例，按远端驱动选择 cu118 / cu121 / cu124）
pip install torch --index-url https://download.pytorch.org/whl/cu124

# 2. 安装其余依赖与 ffmpeg（用于解码 m4a/mp3/mp4 等压缩格式）
pip install -r requirements.txt
# Ubuntu/Debian 可选: sudo apt-get install -y ffmpeg

# 3. 验证 GPU / TensorCore / BF16 检测状态
python3 cli.py hw

# 4. 启动 WebUI 服务（默认监听 0.0.0.0:7860）
./start_webui.sh
```

#### 从本地浏览器访问远端 GPU WebUI

- **局域网直连**：在本地浏览器打开 `http://<远端服务器IP>:7860`
- **公网 / SSH 端口转发（推荐，无需开放防火墙端口）**：
  在本地电脑终端执行：
  ```bash
  ssh -L 7860:127.0.0.1:7860 <user>@<remote-gpu-host>
  ```
  随后在本地浏览器访问 `http://127.0.0.1:7860`，即可直接在本地网页拖拽上传录音，由远端 N 卡秒级完成推理或高步数训练，并在本地浏览器示波器中实时缩放查看与试听下载。

---

## 命令行（CLI）用法

```bash
# 查看硬件与 CUDA AMP 状态
python cli.py hw

# 还原单条录音（自动优先使用 CUDA，无 N 卡自动回退多线程 CPU）
python cli.py restore "input_recording.wav" -o outputs/my_run --device auto

# 在远端 N 卡上高吞吐继续微调或扩容训练（自动启用 AMP + 多进程合成）
python cli.py train --device cuda --steps 2000 --batch-size 32 --workers 6

# 从零训练更大容量的 GPU 模型（base_ch=44, 约 2.9M 参数）
python cli.py train --device cuda --from-scratch --base-ch 44 --steps 4000 --batch-size 32 --out-ckpt checkpoints/em_restore_large.pt
```

### 输出文件说明

每次还原在输出目录生成以下文件：
- `*_analog_line.wav`：去除交流耦合斜坡漂移与串扰后的**模拟线电压修复音频**
- `*_digital_line.wav`：纯净 `{-1, 0, +1}` **三电平数字线电压音频**
- `*_line_restored.wav`：双声道对比 WAV（**左声道 = 模拟线电压，右声道 = 数字线电压**，便于导入 Audition 对照）
- `*_3phase_gates.wav`：4 声道门极与线电压逻辑电平 WAV（`Ch1=Sa, Ch2=Sb, Ch3=Sc, Ch4=Qab`）
- `*_switching_edges.csv`：每个电平跳变沿的精确时间戳、三相开关状态与瞬时基波频率 `f1`
- `*_diagnostic.png`：五联时频谱 + 局部波形放大诊断总览图
- `*_report.json`：去噪、空间偏角 $\Delta\psi$ 解混与有源平台 RMSE 定量报告
