# MAGI-2 图生视频 / 多参考素材（R2V）CLI（平铺源码 · 上游独立目录 · 三级内存）

独立 Python 命令行程序：读取 `models/magi-2` 中的 MAGI-2 开源权重，支持 I2V、R2V 多参考素材、LoRA、自定义参考音频，以及显存 / 内存 / NVMe 三级权重分层；**不启动、不调用 ComfyUI 服务或节点 API**。

目录布局：

- **本项目源码全部平铺在项目根目录**：`cli_alisson.py`、`cli_atomic.py`、`cli_feihou.py`、`cli_mamad.py`、`bench_upstreams.py`、`runner.py`、`tiering.py`、`assets.py`、`media.py`、`compat.py`、`upstream.py`；
- **上游项目源码完整放在 `ComfyUI/custom_nodes/MAGI-2-ComfyUI/`**（`alisson-anjos/MAGI-2-ComfyUI` 提交 `ff1651b`，200 个文件，**零改动**，SHA-256 基线见 `upstream_baseline.json`）；`ComfyUI/custom_nodes/WF-MAGI2/` 以 `git subtree` 引入 [`Work-Fisher/WF-MAGI2`](https://github.com/Work-Fisher/WF-MAGI2)（提交 `d9bd40f0`）、`ComfyUI/custom_nodes/ComfyUI-MAGI2-Mamad/` 以 `git subtree` 引入 [`mamad8c/ComfyUI-MAGI2-Mamad`](https://github.com/mamad8c/ComfyUI-MAGI2-Mamad)（提交 `3d935c91`）、`ComfyUI/custom_nodes/ComfyUI-MAGI2-Atomic/` 以 `git subtree` 引入 [`AtomicBot-ai/ComfyUI-MAGI2-Atomic`](https://github.com/AtomicBot-ai/ComfyUI-MAGI2-Atomic)（提交 `b0d7d29b`）、`ComfyUI/custom_nodes/ComfyUI-FeiHou-Easy-MAGI2/` 以 `git subtree` 引入 [`FX-FeiHou/ComfyUI-FeiHou-Easy-MAGI2`](https://github.com/FX-FeiHou/ComfyUI-FeiHou-Easy-MAGI2)（提交 `a7ca4f5b`）、`ComfyUI/custom_nodes/Magi2-ComfyUI-HmAI/` 以 `git subtree` 引入 [`Hearmeman24/Magi2-ComfyUI-HmAI`](https://github.com/Hearmeman24/Magi2-ComfyUI-HmAI)（提交 `09e91e2a`）、`ComfyUI/custom_nodes/ComfyUI-MAGI2Wrapper/` 以 `git subtree` 引入 [`mesmerlord/ComfyUI-MAGI2Wrapper`](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper)（提交 `5021c24d`）作为参考源码（`ComfyUI/custom_nodes/MAGI-2-ComfyUI/` 供 `cli_alisson.py` 直接 import，`ComfyUI/custom_nodes/ComfyUI-MAGI2-Atomic/` 供 `cli_atomic.py` 直接 import，其余仅作参考）；`ComfyUI/` 以 `git subtree` 引入 [`Comfy-Org/ComfyUI`](https://github.com/Comfy-Org/ComfyUI)（提交 `507b5830`）作为本地 ComfyUI 核心运行时（不使用其服务 API）；
- 模型文件位于 `models/magi-2/` 下的实际子目录，`check` 返回 **0 / 全部就绪**。

> 仅限非商业用途，遵循 MAGI Model Community License。详见 `ComfyUI/custom_nodes/MAGI-2-ComfyUI/LICENSE`、`ComfyUI/custom_nodes/MAGI-2-ComfyUI/NOTICE` 与文末“许可与来源”。

---

## 1. 模型目录与项目布局

```text
magi-2/
├── cli_alisson.py / runner.py / tiering.py / assets.py / media.py / compat.py / upstream.py   # 主 CLI（MAGI-2-ComfyUI）
├── cli_atomic.py / cli_feihou.py / cli_mamad.py / bench_upstreams.py   # Atomic、FeiHou、Mamad 独立 CLI / 多上游基准脚本
├── upstream_baseline.json          # 上游 200 个文件的 SHA-256 基线
├── ComfyUI/                        # ComfyUI 核心运行时（Comfy-Org/ComfyUI，subtree 引入；不使用服务 API）
│   └── custom_nodes/
│       ├── MAGI-2-ComfyUI/         # 上游项目完整源码（未改动；backend/ 供 CLI 直接 import）
│       ├── WF-MAGI2/               # 参考上游项目（Work-Fisher/WF-MAGI2，subtree 引入，CLI 不依赖）
│       ├── ComfyUI-MAGI2-Mamad/    # 参考上游项目（mamad8c/ComfyUI-MAGI2-Mamad，subtree 引入，CLI 不依赖）
│       ├── ComfyUI-MAGI2-Atomic/   # 上游项目（AtomicBot-ai/ComfyUI-MAGI2-Atomic，subtree 引入，cli_atomic.py 直接调用）
│       ├── ComfyUI-FeiHou-Easy-MAGI2/  # 上游项目（FX-FeiHou/ComfyUI-FeiHou-Easy-MAGI2，subtree 引入，cli_feihou.py 经 ComfyUI 核心调用）
│       ├── Magi2-ComfyUI-HmAI/     # 参考上游项目（Hearmeman24/Magi2-ComfyUI-HmAI，subtree 引入，CLI 不依赖）
│       └── ComfyUI-MAGI2Wrapper/   # 参考上游项目（mesmerlord/ComfyUI-MAGI2Wrapper，subtree 引入，CLI 不依赖）
├── models/magi-2/
│   ├── magi2_qtip_2bit.safetensors              137.3 GB  主扩散模型（QTIP 2-bit 专家 + W4A8 稠密层）
│   ├── qwen3.5_27b_int8_convrot.safetensors      27.9 GB  Qwen3.5-27B INT8 ConvRot 文本编码器
│   ├── qwen_tokenizer/                           22.9 MB  Qwen3.5-27B 分词器与 config（9 个文件）
│   ├── turbo_vae/                               428.5 MB  TurboVAED 视频解码器（config.json + model.safetensors）
│   ├── wan2.2_vae.safetensors                     1.4 GB  Wan2.2 VAE（首帧与 R2V 图像/视频参考编码）
│   ├── ear_vae/ear_vae_44k.pyt                    0.6 GB  εar-VAE 44.1 kHz 音频编解码器
│   ├── audio_latent_stats.safetensors             672 B   音频 latent 均值/方差
│   └── magi2_dmd2_v3_4-6step_WIP_g0042.safetensors 113 MB 可选 LoRA（DMD2 v3，6 步版）
├── outputs/                        # 生成产物（不纳入版本控制）
├── tests/                          # 41 个 unittest
├── requirements.txt / pyproject.toml
├── magi2-video.cmd / .sh           # 包装脚本：调用 ./python 与根目录 cli_alisson.py
├── python -> …                     # 项目 Python 3.12 环境
└── README.md
```

版本控制：`ComfyUI/` 与 `ComfyUI/custom_nodes/` 下的 7 个上游项目均以上游 `git subtree` 引入（保留完整上游提交历史）；`models/`、`outputs/`、`python`、`tools/` 不纳入仓库（见 `.gitignore`）。

资产扫描顺序（`assets.py`）优先匹配实际目录，同时保留兼容回退：

- 分词器：`qwen_tokenizer/` → `qwen3.5-27b-tokenizer/` → `Qwen3.5-27B/` 等；
- 音频解码器：`ear_vae/ear_vae_44k.pyt` → `ear_vae/pretrained_weight/ear_vae_44k.pyt` → 根目录 `ear_vae_44k.pyt` 等；
- TurboVAED：`turbo_vae/` → `turbo_vaed/` → `vae/turbo_vae/`；
- LoRA：`--lora` 可写全路径，也可只写文件名，自动在 `models/magi-2/` 与其 `loras/` 下查找；`check` 会列出识别到的可选 LoRA。

自检命令：

```bash
./python/python.exe cli_alisson.py check
# 状态: 全部就绪，可以运行 generate。  （退出码 0）
```

环境若需重建，只安装非 torch 依赖（**不要把 PyPI 的 CPU 版 torch 装进项目环境**）：

```bash
./python/python.exe -m pip install --cache-dir .pip-cache -i https://mirrors.aliyun.com/pypi/simple/ -r requirements.txt
```

---

## 2. 快速开始

在项目根执行；Git Bash 用 `./python/python.exe cli_alisson.py`，cmd/PowerShell 可用 `python\python.exe cli_alisson.py` 或包装脚本 `magi2-video.cmd`（Git Bash 也可 `./magi2-video.sh`）。

```bash
# 环境与权重自检（应全部 OK）
./python/python.exe cli_alisson.py check

# 只做三级内存规划，不加载权重
./python/python.exe cli_alisson.py plan --preset 352p --seconds 5 --steps 8

# 1) I2V：首帧图生成带声音视频（默认 540p、5s、8 步）
./python/python.exe cli_alisson.py generate \
  --image D:/pics/ref.png \
  --prompt "A red fox runs across fresh snow at sunrise, cinematic wide shot, natural light, crisp stereo snow ambience." \
  --output outputs/fox_i2v.mp4 --report-json outputs/fox_i2v_report.json

# 2) R2V：多参考素材（顺序即槽位顺序 ref_1、ref_2、ref_3...）
./python/python.exe cli_alisson.py generate \
  --prompt "ref_1 and ref_2 walk through a misty pine forest at sunrise. ref_2 speaks calmly; ref_3 is soft background music. Natural stereo wind and footsteps." \
  --ref-image refs/hero.png --ref-image refs/outfit.png \
  --ref-video refs/scene_clip.mp4 \
  --ref-video-audio refs/voice.mp4 refs/voice.wav \
  --ref-audio refs/music.wav \
  --preset 352p --seconds 5 --steps 8 \
  --output outputs/r2v_demo.mp4 --report-json outputs/r2v_demo_report.json

# 3) 自定义参考音频（前缀保持原声，画面动作跟随该声音；wav/flac/ogg）
./python/python.exe cli_alisson.py generate \
  --image refs/ref.png --prompt "A drummer performs on stage, cinematic lighting, tight sync to the hits." \
  --guide-audio refs/drum_hits.wav --output outputs/guide_demo.mp4

# 4) LoRA：直接写模型目录里的文件名即可（也可写全路径；可重复叠加）
./python/python.exe cli_alisson.py generate \
  --image refs/ref.png --prompt "A red fox runs across fresh snow at sunrise." \
  --lora magi2_dmd2_v3_4-6step_WIP_g0042.safetensors 1.0 auto 1 0 \
  --sampler euler --steps 8 --output outputs/fox_lora.mp4

# 5) 首帧 + R2V 参考同时使用
./python/python.exe cli_alisson.py generate --image refs/first_frame.png \
  --ref-image refs/character.png --ref-image refs/prop.png \
  --prompt "The character from ref_1 enters from the first frame holding ref_2; ..." \
  --preset 352p --seconds 5 --output outputs/i2v_plus_r2v.mp4
```

### 通用参数（默认值即推荐起点）

| 参数 | 默认 | 说明 |
|---|---|---|
| `--image` | 可省略 | 视频**首帧**（I2V）；不提供时至少给一个 R2V 参考素材；可与 R2V 同时用 |
| `--prompt` / `--prompt-file` | 必填其一 | 提示词；R2V 用 `ref_N` / `figure_N` / `video_N` / `audio_N`，也支持 `@Image1/@Video1/@Audio1/@Ref1` 自动规范化 |
| `--output` | 必填 | 输出 `.mp4`（H.264 + AAC 44.1 kHz 立体声） |
| `--preset` / `--aspect-ratio` | `540p` / `16:9` | `352p`: 640×352，`540p`: 896×512，`720p`: 1280×720；另有 `9:16`、`4:3`、`3:4`、`1:1`、`21:9` |
| `--width` / `--height` | 无 | 自定义尺寸，必须同时给出且均为 16 的倍数 |
| `--fps` | `12.5` | `12.5` 或 `25` |
| `--seconds` | `5.0` | (0, 30] |
| `--steps` | `8` | 官方建议 8 或 16；不建议 4 步（易重影） |
| `--sampler` | `unipc2_bh2_logsnr` | 可选 `unipc2_bh2_shifted`、`euler`；scheduler 固定 `magi2_shifted`，shift=7/3 |
| `--attention-backend` | `Auto` | RTX 30/40/50、A100/H100 等用 `Mamad Attention`，否则 `Default`；也可指定 `Kitchen Attention` / `Spark` / `Similar` |
| `--cache-mode` | `Off (Exact)` | `Fast (1.5x)` / `Turbo (1.9x)` 更快但可能损失快速运动细节 |
| `--seed` / `--tile-size` | `42` / `-1`（自动） | 随机种子 / TurboVAED 解码分块（显存紧时可设 256/512） |
| `--report-json` | 无 | 写出模式、参考摘要、LoRA、规划、耗时、峰值显存、三级缓存命中、OOM 重试次数等 |

### 三级内存参数

| 参数 | 默认 | 说明 |
|---|---|---|
| `--vram-gb` | 自动 | 显存权重缓存预算；上限 = 可用显存 − 激活工作集估算 − 1.5 GiB，超出自动收敛 |
| `--ram-gb` | 自动 | 内存权重缓存预算；上限 = 可用内存 − max(20 GiB, 22% 总内存) |
| `--experts-per-batch` / `--token-chunk` | 自动 | 每次计算的专家数 / token 分块（≥28 GiB 空闲显存默认 128 / 1024） |
| `--nvme-gbps` | `6.0` | 仅用于 `plan` 的 I/O 时间下界估算，不是实测值 |
| `--no-prefetch` / `--no-triton` / `--no-direct-io` | 关闭 | 调试用，会明显变慢 |

---

## 3. R2V 多参考素材 / 自定义参考音频 / LoRA

### 3.1 R2V 参考素材参数

所有 `--ref-*` 参数可重复，**按命令行出现顺序**分配全局槽位 `ref_1, ref_2, ...`（各模态内另行编号 `figure_N`、`video_N`、`audio_N`）：

| 参数 | 语义 |
|---|---|
| `--ref-image PATH` | 追加一张参考图（最多 50 张）；与首帧 `--image` 是不同概念 |
| `--ref-video PATH` | 追加一段参考视频（单段 2–30 秒，最多 10 段，该类总时长 ≤60 秒）；**默认带入视频自带音轨**（静音自动忽略） |
| `--ref-video-audio VIDEO AUDIO` | 追加「参考视频 + 显式配对参考音频」槽位 |
| `--ref-audio PATH` | 追加一条独立参考音频（单段 2–30 秒，最多 10 条，该类总时长 ≤60 秒） |
| `--no-ref-video-audio` | 所有 `--ref-video` 不带入视频自带音轨 |

- 限制由上游统一校验，超限会给出明确错误。
- 文本编码器会读取参考图/视频帧（Qwen 视觉塔在 GPU 上处理，约几秒）；参考素材编码走 Wan2.2 VAE 与 εar-VAE。
- 提示词直接用 `ref_N` 引用槽位；同时给 `--image` 与 `--ref-*` 时首帧占第 0 帧，参考素材仍从 `ref_1` 起。

### 3.2 自定义参考音频（`--guide-audio`）

- 上游 `encode_guide_audio` + `guide_audio` latents：前缀保持原声，**画面动作跟随该声音**。
- 支持 `soundfile` 可解码格式（wav/flac/ogg 等）；单声道自动复制为双声道、多声道取前两路、自动重采样到 44.1 kHz 立体声、最长 31 秒；mp3/m4a 若读不了请先转 wav。
- 与 `--ref-audio` 不同：`--ref-audio` 是 R2V 参考槽位；`--guide-audio` 是要跟随的声轨（前缀原声 + 画面卡点）。两者可同时使用。

### 3.3 LoRA

```text
--lora PATH [STRENGTH [SKIP_LAYERS [FIRST_STEP [LAST_STEP]]]]
```

- `PATH`：可写全路径，也可只写 `models/magi-2/` 或 `models/magi-2/loras/` 下的文件名（目录内现有 `magi2_dmd2_v3_4-6step_WIP_g0042.safetensors`）。
- `STRENGTH` 默认 `1.0`；`SKIP_LAYERS` 默认 `auto`（对 DMD2 v3/v4 自动跳过 0/1/38/39 层），也可 `none` 或 `0,1,38-39`；`FIRST_STEP`/`LAST_STEP` 默认 `1`/`0`（0=到最后一步）。
- `--lora` 可重复以叠加多个 LoRA。示例：`--lora magi2_dmd2_v3_4-6step_WIP_g0042.safetensors 1.0 auto 1 0 --sampler euler`。
- 上游文档对 DMD2 LoRA 的采样器推荐略有差异（`docs/NODES.md` 推荐 `euler`，HF README 示例用 `unipc2_bh2_logsnr` + 8 步）；CLI 不强行覆盖默认值，请按所用 LoRA 的说明选择；DMD2 通常用 6–8 步。

---

## 4. 三级内存设计与本机实测

模型 127.84 GiB 权重中，36 个 MoE 层各含 **3.258 GiB 专家包**（共 117.28 GiB），稠密/适配器/嵌入仅 10.56 GiB。每个扩散步都按 layer 0→39 访问全部层：

```text
显存 VRAM（热）   适配器 + 尽量多的稠密层；剩余放完整 MoE 专家层（GPU 直接算）
内存 RAM（温）    放不显存的专家层，整层常驻，每步经 PCIe 预取到显存
NVMe（冷）        两级都放不下的专家层：每步直接从 safetensors 流式读
                  12 线程无缓冲直读（O_DIRECT / FILE_FLAG_NO_BUFFERING）+ pinned 缓冲 + 预取
```

与 LLM 的 Strata/Basalt 同理：容量交给 RAM/NVMe、显存只放最热权重与工作集、冷层异步流式读；差异在于视频扩散没有“每 token 只激活少数层”的稀疏性——**每步都访问全部 36 个 MoE 层**，所以分层粒度是“完整 MoE 层”，热层在首次遍历时按预算静态确定，不做逐 token 动态 LRU。`tiering.py` 按以下公式推导并模拟运行时的分层顺序：

- 激活工作集：`3.5 + tokens/1000 × 0.21` GiB；`tokens ≈ 视频 latent 数 × (H/16) × (W/16) + 音频 latent 数 + 提示词 token 数`；
- 显存缓存 ≤ 可用显存 − 激活工作集 − 1.5 GiB；
- 内存缓存 ≤ 可用内存 − `max(20 GiB, 22% 总内存)`（运行时再用“可用内存 − 8 GiB”兜底）；
- 显式 `--vram-gb` / `--ram-gb` 超限自动收敛并提示；生成时若仍 OOM，`runner.py` 会把 `vram_cache` 与 `experts_per_batch` 减半重试（最多 2 次）。

### 默认路径实测（RTX 4090 48 GB / 256 GB RAM / CUDA 13.0 / Windows）

以下三次烟测均使用 `models/magi-2/` 目录与默认资产解析（未传任何 `--qwen-tokenizer`/`--turbo-vae`/`--vae`/`--ear-vae` 覆盖），规格 352p、1 秒、2 步，输入为合成素材；用于覆盖各能力链路，**不是质量样例，也不是 8 步/5 秒基准**。产物与报告在 `outputs/`。

| 烟测 | 规划分层（显存/内存/NVMe 专家层） | 运行时三级统计 | 耗时（报告数据） |
|---|---|---|---|
| **I2V + DMD2 v3 LoRA + 自定义参考音频**（LoRA 直接写模型目录文件名，euler，144 模块；2.4s guide） | 8 / 28 / 0 | 命中：显存 8、内存 28、NVMe 0；峰值显存 42.31 GiB | 文本 30.2s；首帧 2.0s；guide 2.9s；去噪 106.2s（首步 81.0 / 热步 19.2）；解码 11.4s；总 157.2s |
| **R2V 多参考素材**（2 图 + 1 视频显式配对音频 + 1 独立音频） | 8 / 28 / 0 | 命中：显存 8、内存 28、NVMe 0；峰值显存 43.76 GiB | 文本 30.0s（含视觉塔）；参考编码 6.1s；去噪 115.4s（首步 83.2 / 热步 26.3）；解码 11.6s；总 167.6s |
| **I2V + `--ram-gb 24`**（强制走 NVMe 冷层） | 8 / 7 / 21（冷层 68.41 GiB/步） | 显存命中 8、内存命中 7、NVMe 流式 42 次（21 层×2 步），累计 136.83 GiB；峰值显存 42.30 GiB | 文本 26.9s；首帧 2.1s；去噪 108.2s（首步 68.9 / 热步 36.0）；解码 10.6s；总 152.6s |

- 该机器 256 GB 内存下自动规划会把全部权重放进显存+内存（0 个 NVMe 冷层）；720p/5s 自动规划约 4 个专家层在显存、32 个在内存、0 个在 NVMe。
- 文本编码首次约 27–30s（逐层解量化 27.9 GB Qwen 权重）。
- R2V 参考视频的两种音频配对方式均受支持（`--ref-video` 自带音轨 / `--ref-video-audio` 显式配对），上表为显式配对。

**未验证范围**：12/16/24 GB 显存、32/48/64/128 GB 内存、Linux、AMD ROCm、25 fps、`Fast/Turbo` 缓存模式、`720p` 完整 8 步、R2V/LoRA 的 6–8 步成片质量、接近 30s 的长参考视频未在本机完整跑过。建议先 `plan`，再用 `--preset 352p --seconds 1 --steps 2` 烟测。

---

## 5. 上游源码零改动与兼容层

- **上游基线**：`ComfyUI/custom_nodes/MAGI-2-ComfyUI/` 是上游提交 `ff1651ba0ff699a66b2719bc91eee39fe4ee9bf3`（2027-01-01）的**完整源码树**，共 200 个文件（`backend/`、`nodes.py`、`docs/`、`examples/`、`web/`、许可文件等）；逐文件 SHA-256 记录在根目录 `upstream_baseline.json`，`tests/test_upstream_pristine.py` 强制校验（200/200 一致）。
- `upstream.py` 在运行时把 `ComfyUI/custom_nodes/MAGI-2-ComfyUI/` 加入 `sys.path`，CLI 通过 `from backend import ...` 直接 import 上游代码；同时关闭字节码写入（`sys.dont_write_bytecode = True`），避免往上游目录写 `__pycache__`。可用环境变量 `MAGI2_UPSTREAM_ROOT` 指定其他上游位置。
- **所有适配都在根目录 `compat.py` 运行时完成**（不写回上游文件）：
  1. **Qwen INT8 ConvRot**：替换 `W4A8JointTextEncoder._load_submodule_keys`（仅 INT8 分支读 `convrot_groupsize`，其他格式走原逻辑）并绑定 `(x @ H) @ W_rot.T`；
  2. **单文件 `ear_vae/ear_vae_44k.pyt`**：`AudioFileAdapter` 让上游 `audio_dir` 推导把 `.pyt` 路径原样传递，`AudioVAE.__init__` 运行时补丁只在参数为文件时直读；
  3. **Wan2.2 VAE `.safetensors`**：运行时替换 `native.vae2_2._video_vae`，仅对 `.safetensors` 用 `safetensors.torch.load_file`；
  4. **三级缓存观测**：`TieredStreamingMagi2Wrapper` 继承上游 wrapper，只读统计命中/装入/流式次数与字节，并回填 `w4a8_ops` 与 `pipeline` 中的类引用；
  5. **OOM 重试**：在 `runner.py` 捕获 CUDA OOM 后减半缓存与批大小重试。
- **直接使用的上游能力**：`build_reference_spec` / `encode_references` / `encode_text(reference_groups=...)` / `encode_guide_audio` / `encode_first_frame` / `sample_latents(ref_latents=, guide_audio=, loras=)` / `decode_samples`、`lora.py`、`native/references.py`、Mamad/Kitchen 注意力、TurboVAED 等。

---

## 6. 测试

```bash
./python/python.exe -m unittest discover -s tests -v
```

41 项测试全部通过：上游完整源码树 200 文件 SHA-256 零改动校验；上游 backend 在平铺布局下可 import；`models/magi-2` 目录完整性（分词器、TurboVAED、`ear_vae/`、LoRA 发现）；Qwen ConvRot 数值一致性；三级规划器；R2V 参数顺序/配对解析；LoRA 文件名解析与校验；guide audio 重采样；兼容层 wrapper 回填；资产兼容布局与缺失清单；`cli_atomic.py` 选项/默认路径/本地权重格式判定；`bench_upstreams.py` 报告归一化、排序汇总与受阻项目跳过；`cli_feihou.py` 选项/默认路径与基准注册；`cli_mamad.py` 选项/默认路径与基准注册。

---

## 7. 已知限制

- CLI 支持 I2V、R2V（图/视频/音频）、`--guide-audio`、LoRA、三级内存与采样/注意力/缓存参数；未接入的高级节点能力：多提示词批量、Refiner 超分、Experts Profile、EntroPack/渐进专家、Grow/步间重用、mHC Cache、自动 prompt enhancement。
- 参考素材限制由上游决定：图片 ≤50 张；参考视频/独立参考音频单段 2–30 秒、各 ≤10 段、各自总时长 ≤60 秒。
- `--guide-audio` 直接支持 `soundfile` 可解码格式；mp3/m4a 等请先转 wav。
- 三次烟测为 2 步/1 秒/352p 的链路验证（输入为合成素材），不代表 8 步/5 秒成片质量；8 步 R2V/LoRA/guide 成片尚未在本机运行。
- 仅在本机 Windows + RTX 4090 48 GB + 256 GB RAM + 项目 Python 3.12 环境实测；其他硬件请先 `plan` 再小烟测。
- 文本编码器支持 `qwen3.5_27b_int8_convrot.safetensors` 与上游 W4A8 权重；BF16 原版 Qwen 目录未接入。

---

## 8. 多上游命令行与生成速度对比

### 8.1 命令行接口

| 上游项目 | CLI | 本地状态 |
|---|---|---|
| `MAGI-2-ComfyUI`（Alisson） | `cli_alisson.py`（完整功能：I2V/R2V/LoRA/guide/三级内存） | 可运行 |
| `ComfyUI-MAGI2-Atomic` | `cli_atomic.py`（I2V、640×352 等任意尺寸、2 步/多步；自带 ConvRot/Wan VAE/单文件 ear_vae 运行期适配） | 可运行 |
| `ComfyUI-MAGI2Wrapper` | — | 不支持本地主权重格式：仅支持 INT4/NVFP4/W4A8/INT8/SN-QTIP-LDLQ，本地为 QTIP TCQ 2-bit |
| `WF-MAGI2` | — | 不支持本地主权重格式：仅支持 BF16/INT4 ConvRot/NVFP4/W4A8/INT8 Tensorwise |
| `Magi2-ComfyUI-HmAI` | — | 仅支持 INT4-ConvRot 权重 |
| `ComfyUI-MAGI2-Mamad` | `cli_mamad.py`（I2V/T2V；`folder_paths` 映射 `models/magi-2`，按需建 `ear_vae.pyt` 链接，自动分层；进程内调用 Mamad 节点类，不使用服务进程/API） | 可运行 |
| `ComfyUI-FeiHou-Easy-MAGI2` | `cli_feihou.py`（I2V、tiering=自动、euler/simple；在进程内导入 `ComfyUI/` 核心，不使用服务进程/API） | 可运行 |

> ComfyUI 核心源码已作为 `ComfyUI/` 子树放入本仓库；`cli_feihou.py` 与 `cli_mamad.py` 均在当前进程内 import 使用它（不启动 ComfyUI 服务、不调用服务 API）。

`bench_upstreams.py` 用同一份提示词/首帧/尺寸/步数/缓存预算驱动已实现 CLI，并汇总报告（`--compare-only` 可从已有报告生成摘要）：

```bash
./python/python.exe bench_upstreams.py --projects alisson,atomic --image ref.png \
  --width 640 --height 352 --seconds 1 --steps 2 --seed 42 --vram-gb 28 --ram-gb 150
```

### 8.2 本机实测（RTX 4090 48 GB / 256 GB RAM / Windows / 项目 Python 3.12）

统一设置：640×352、12.5 fps、1 秒、2 步、seed 42、euler + magi2_shifted、同一首帧图与提示词、`vram_cache=28 GiB`、`ram_cache=150 GiB`、`cache_mode=Off (Exact)`。

| 项目 | 文本 | 首帧 | 去噪（首步 / 热步） | 解码 | 总耗时 | 峰值显存 |
|---|---|---|---|---|---|---|
| **ComfyUI-MAGI2-Mamad**（`cli_mamad.py`，自动分层，输出 15 帧/1.20s） | 15.1s | 0.0s | 94.5s | 4.7s | **117.6s** | 41.5 GiB |
| `MAGI-2-ComfyUI`（`cli_alisson.py`，默认 Auto→Mamad Attention） | 26.8s | 2.0s | 107.0s（80.9 / 19.7） | 11.1s | **151.8s** | 29.3 GiB |
| `MAGI-2-ComfyUI`（`cli_alisson.py`，`--attention-backend Default`） | 26.2s | 2.1s | 109.3s（80.6 / 21.7） | 11.1s | 153.1s | 29.3 GiB |
| `ComfyUI-MAGI2-Atomic`（`cli_atomic.py`，默认 Default，`--vram-gb 28 --ram-gb 150`） | 25.4s | 2.2s | 133.8s（102.2 / 26.8） | 12.3s | 174.1s | 32.4 GiB |
| `ComfyUI-FeiHou-Easy-MAGI2`（`cli_feihou.py`，默认自动分层，euler/simple，无显式缓存上限参数） | 35.4s | 5.0s | 116.2s（96.4 / 12.6 估计） | 6.7s | 163.8s | 41.2 GiB |

结论：本机本地权重下 **`ComfyUI-MAGI2-Mamad` 总耗时最短（117.6s）**——其文本编码 15.1s、去噪 94.5s、解码 4.7s 均快，但输出为 15 帧/1.20s（其余为 13 帧/1.04s），且走 Mamad 自动分层；`MAGI-2-ComfyUI`（Alisson）151.8s，`ComfyUI-FeiHou-Easy-MAGI2` 163.8s，`ComfyUI-MAGI2-Atomic` 174.1s。相比 Atomic fork：Alisson 总耗时快约 13%，同为 `Default` 注意力时热步快约 19%（21.7s vs 26.8s）；Atomic 的差异来自其快照较旧（`7ffebb5`）且未包含后者的“公共权重常驻显存”缓存策略，Atomic 的 C++/CUDA 原生采样器只针对其自有的 Q3/Q4 权重量化路径，不适用于本地 QTIP 2-bit 权重。`cli_atomic.py` 对本地权重的适配还包含 Qwen `int8_tensorwise` + ConvRot 的运行时补丁；数值上与 `cli_alisson.py` 文本特征余弦 0.9995。产物与原始 JSON 报告在 `outputs/bench/`。

---

## 9. 许可与来源

- 模型权重与 MAGI-2 推理代码：**MAGI Model Community License Agreement v1.0**（仅限个人学习、非营利教学、学术研究与非营利开源项目；商业使用需另行授权）。见 `ComfyUI/custom_nodes/MAGI-2-ComfyUI/LICENSE` 与 `ComfyUI/custom_nodes/MAGI-2-ComfyUI/NOTICE`。
- 上游推理后端与节点代码来自 [`alisson-anjos/MAGI-2-ComfyUI`](https://github.com/alisson-anjos/MAGI-2-ComfyUI)（提交 `ff1651b`），完整保存在 `ComfyUI/custom_nodes/MAGI-2-ComfyUI/` 并保留原版权声明；量化格式与 ConvRot 定义参考 [`alisson-anjos/LatentFlow`](https://github.com/alisson-anjos/LatentFlow)。上游 `backend/native/licenses/` 内保留了 Apache-2.0 等第三方声明。
- Qwen3.5-27B 分词器/config 来自 `Qwen/Qwen3.5-27B`（Apache-2.0）；TurboVAED 来自 `sand-ai/MAGI-2-TurboVAED`；εar-VAE 来自 `earlab/EAR_VAE`；DMD2 LoRA 来自 `Alissonerdx/MAGI-2-ComfyUI`（位于 `models/magi-2/`，可选）。
- 本项目是独立命令行封装、兼容层与三级内存规划层，与 Sand.ai、ComfyUI 官方无隶属关系。
