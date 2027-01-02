# MAGI-2 图生视频 / 多参考素材（R2V）CLI（平铺源码 · 上游独立目录 · 三级内存）

独立 Python 命令行程序：读取 `models/magi-2` 中的 MAGI-2 开源权重，支持 I2V、R2V 多参考素材、LoRA、自定义参考音频，以及上游自动的显存 / 内存 / NVMe 三级权重分层；**不启动、不调用 ComfyUI 服务或节点 API**。

目录布局：

- **本项目源码全部平铺在项目根目录**：四个单文件 CLI（`cli_alisson.py`、`cli_atomic.py`、`cli_feihou.py`、`cli_mamad.py`）、四者共用的 `assets.py`（资产自动发现 / 多布局回退 / LoRA 自动识别）、`common.py`（统一完整参数集 / 校验 / 不支持选项告警忽略 / 报告骨架）、`resolution.py`（分辨率预设与画幅）、`media.py`（MP4 封装）与 `r2v.py`（R2V 参考素材参数），以及 `cli_alisson.py` / `cli_atomic.py` 共用的 `compat.py`（上游运行期补丁）；测试与基准脚本位于 `tests/`；
- **上游项目源码完整放在 `ComfyUI/custom_nodes/MAGI-2-ComfyUI/`**（`alisson-anjos/MAGI-2-ComfyUI` 提交 `ff1651b`）；`ComfyUI/custom_nodes/WF-MAGI2/` 以 `git subtree` 引入 [`Work-Fisher/WF-MAGI2`](https://github.com/Work-Fisher/WF-MAGI2)（提交 `d9bd40f0`）、`ComfyUI/custom_nodes/ComfyUI-MAGI2-Mamad/` 以 `git subtree` 引入 [`mamad8c/ComfyUI-MAGI2-Mamad`](https://github.com/mamad8c/ComfyUI-MAGI2-Mamad)（提交 `3d935c91`）、`ComfyUI/custom_nodes/ComfyUI-MAGI2-Atomic/` 以 `git subtree` 引入 [`AtomicBot-ai/ComfyUI-MAGI2-Atomic`](https://github.com/AtomicBot-ai/ComfyUI-MAGI2-Atomic)（提交 `b0d7d29b`）、`ComfyUI/custom_nodes/ComfyUI-FeiHou-Easy-MAGI2/` 以 `git subtree` 引入 [`FX-FeiHou/ComfyUI-FeiHou-Easy-MAGI2`](https://github.com/FX-FeiHou/ComfyUI-FeiHou-Easy-MAGI2)（提交 `a7ca4f5b`）、`ComfyUI/custom_nodes/Magi2-ComfyUI-HmAI/` 以 `git subtree` 引入 [`Hearmeman24/Magi2-ComfyUI-HmAI`](https://github.com/Hearmeman24/Magi2-ComfyUI-HmAI)（提交 `09e91e2a`）、`ComfyUI/custom_nodes/ComfyUI-MAGI2Wrapper/` 以 `git subtree` 引入 [`mesmerlord/ComfyUI-MAGI2Wrapper`](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper)（提交 `5021c24d`）；其中 `ComfyUI/custom_nodes/MAGI-2-ComfyUI/` 供 `cli_alisson.py` 直接 import，`ComfyUI/custom_nodes/ComfyUI-MAGI2-Atomic/` 供 `cli_atomic.py` 直接 import，`ComfyUI/custom_nodes/ComfyUI-FeiHou-Easy-MAGI2/` 与 `ComfyUI/custom_nodes/ComfyUI-MAGI2-Mamad/` 分别由 `cli_feihou.py` / `cli_mamad.py` 经 ComfyUI 核心在进程内调用，`WF-MAGI2`、`Magi2-ComfyUI-HmAI`、`ComfyUI-MAGI2Wrapper` 仅作参考源码；`ComfyUI/` 以 `git subtree` 引入 [`Comfy-Org/ComfyUI`](https://github.com/Comfy-Org/ComfyUI)（提交 `507b5830`）作为本地 ComfyUI 核心运行时（不使用其服务 API）；
- 模型文件位于 `models/magi-2/` 下的实际子目录；CLI 启动时自动定位，缺失时报错退出。
- 四个 CLI 均为**单层参数**（无子命令），且对外暴露**完全相同的完整参数集**（模型文件、输入输出、分辨率、R2V、LoRA、guide audio、生成与采样）；上游不支持的功能在显式传入时输出告警并忽略，具体支持差异见第 8 节。

> 仅限非商业用途，遵循 MAGI Model Community License。详见 `ComfyUI/custom_nodes/MAGI-2-ComfyUI/LICENSE`、`ComfyUI/custom_nodes/MAGI-2-ComfyUI/NOTICE` 与文末“许可与来源”。

---

## 1. 模型目录与项目布局

```text
magi-2/
├── cli_alisson.py                  # 主 CLI（MAGI-2-ComfyUI；单文件：上游定位 / 生成编排；资产发现与补丁由 assets.py / compat.py 提供）
├── cli_atomic.py / cli_feihou.py / cli_mamad.py   # 其他上游独立 CLI（均单文件自包含）
├── assets.py                       # 四个 CLI 共用的资产自动发现（多布局回退）、可选 LoRA 自动识别与 --lora 解析
├── common.py                       # 四个 CLI 共用的完整参数集、提示词/素材校验、告警忽略与报告写出骨架
├── compat.py                       # cli_alisson / cli_atomic 共用的上游运行期补丁（ConvRot、ear_vae 单文件、Wan VAE safetensors 等）
├── resolution.py                   # 四个 CLI 共用的分辨率预设（352p/540p/720p）与画幅（16:9/9:16/4:3/3:4/1:1/21:9）
├── media.py                        # 四个 CLI 共用的 MP4 封装（ffmpeg 管道）与 --guide-audio 音频读取/重采样
├── r2v.py                          # 四个 CLI 共用的 R2V 参考素材参数（--ref-* 顺序、校验与规格构造）
├── ComfyUI/                        # ComfyUI 核心运行时（Comfy-Org/ComfyUI，subtree 引入；不使用服务 API）
│   └── custom_nodes/
│       ├── MAGI-2-ComfyUI/         # 上游项目完整源码（未改动；backend/ 供 CLI 直接 import）
│       ├── WF-MAGI2/               # 参考上游项目（Work-Fisher/WF-MAGI2，subtree 引入，CLI 不依赖）
│       ├── ComfyUI-MAGI2-Mamad/    # 上游项目（mamad8c/ComfyUI-MAGI2-Mamad，subtree 引入，cli_mamad.py 经 ComfyUI 核心调用）
│       ├── ComfyUI-MAGI2-Atomic/   # 上游项目（AtomicBot-ai/ComfyUI-MAGI2-Atomic，subtree 引入，cli_atomic.py 直接 import）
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
├── tests/                          # 48 个 unittest 与 bench_upstreams.py（多上游同参数基准脚本，直接运行）
├── requirements.txt / pyproject.toml
├── python -> …                     # 项目 Python 3.12 环境
└── README.md
```

版本控制：`ComfyUI/` 与 `ComfyUI/custom_nodes/` 下的 7 个上游项目均以上游 `git subtree` 引入（保留完整上游提交历史）；`models/`、`outputs/`、`python`、`tools/` 不纳入仓库（见 `.gitignore`）。

资产扫描顺序（`assets.py`）优先匹配实际目录，同时保留兼容回退：

- 分词器：`qwen_tokenizer/` → `qwen3.5-27b-tokenizer/` → `Qwen3.5-27B/` 等；
- 音频解码器：`ear_vae/ear_vae_44k.pyt` → `ear_vae/pretrained_weight/ear_vae_44k.pyt` → 根目录 `ear_vae_44k.pyt` 等；
- TurboVAED：`turbo_vae/` → `turbo_vaed/` → `vae/turbo_vae/`；
- LoRA：`--lora` 可写全路径，也可只写文件名，自动在 `models/magi-2/` 与其 `loras/` 下查找。

环境若需重建，只安装非 torch 依赖（**不要把 PyPI 的 CPU 版 torch 装进项目环境**）：

```bash
./python/python.exe -m pip install --cache-dir .pip-cache -i https://mirrors.aliyun.com/pypi/simple/ -r requirements.txt
```

---

## 2. 快速开始

在项目根执行；Git Bash 用 `./python/python.exe cli_alisson.py`，cmd 用 `python\python.exe cli_alisson.py`。四个 CLI 参数形式一致（均为单层参数）。

```bash
# 1) I2V：首帧图生成带声音视频（默认 352p、5s、8 步）
./python/python.exe cli_alisson.py \
  --image D:/pics/ref.png \
  --prompt "A red fox runs across fresh snow at sunrise, cinematic wide shot, natural light, crisp stereo snow ambience." \
  --output outputs/fox_i2v.mp4 --report-json outputs/fox_i2v_report.json

# 2) R2V：多参考素材（顺序即槽位顺序 ref_1、ref_2、ref_3...）
./python/python.exe cli_alisson.py \
  --prompt "ref_1 and ref_2 walk through a misty pine forest at sunrise. ref_2 speaks calmly; ref_3 is soft background music. Natural stereo wind and footsteps." \
  --ref-image refs/hero.png --ref-image refs/outfit.png \
  --ref-video refs/scene_clip.mp4 \
  --ref-video-audio refs/voice.mp4 refs/voice.wav \
  --ref-audio refs/music.wav \
  --preset 352p --seconds 5 --steps 8 \
  --output outputs/r2v_demo.mp4 --report-json outputs/r2v_demo_report.json

# 3) 自定义参考音频（前缀保持原声，画面动作跟随该声音；wav/flac/ogg）
./python/python.exe cli_alisson.py \
  --image refs/ref.png --prompt "A drummer performs on stage, cinematic lighting, tight sync to the hits." \
  --guide-audio refs/drum_hits.wav --output outputs/guide_demo.mp4

# 4) LoRA：直接写模型目录里的文件名即可（也可写全路径；可重复叠加）
./python/python.exe cli_alisson.py \
  --image refs/ref.png --prompt "A red fox runs across fresh snow at sunrise." \
  --lora magi2_dmd2_v3_4-6step_WIP_g0042.safetensors 1.0 auto 1 0 \
  --sampler euler --steps 8 --output outputs/fox_lora.mp4

# 5) 首帧 + R2V 参考同时使用
./python/python.exe cli_alisson.py --image refs/first_frame.png \
  --ref-image refs/character.png --ref-image refs/prop.png \
  --prompt "The character from ref_1 enters from the first frame holding ref_2; ..." \
  --preset 352p --seconds 5 --output outputs/i2v_plus_r2v.mp4
```

### 通用参数（四个 CLI 参数集完全相同，默认值以 `cli_alisson.py` 为例）

四个 CLI 由共用 `common.py` 注册同一套完整参数（模型文件、输入输出、分辨率、R2V、LoRA、guide、生成与采样）；下表为 `cli_alisson.py` 的默认值，其他 CLI 的默认值差异与上游支持情况见第 8 节。上游不支持的选项仅在显式传入时告警（stderr）并忽略。

| 参数 | 默认 | 说明 |
|---|---|---|
| `--image` | 可省略 | 视频**首帧**（I2V）；不提供时至少给一个 R2V 参考素材；可与 R2V 同时用 |
| `--prompt` / `--prompt-file` | 必填其一 | 提示词；R2V 用 `ref_N` / `figure_N` / `video_N` / `audio_N`，也支持 `@Image1/@Video1/@Audio1/@Ref1` 自动规范化 |
| `--output` | 必填 | 输出 `.mp4`（H.264 + AAC 44.1 kHz 立体声） |
| `--preset` / `--aspect-ratio` | `352p` / `16:9` | `352p`: 640×352，`540p`: 896×512，`720p`: 1280×720；另有 `9:16`、`4:3`、`3:4`、`1:1`、`21:9`；四个 CLI 共用同一组参数与默认值 |
| `--width` / `--height` | 无 | 自定义尺寸，必须同时给出且均为 16 的倍数（覆盖 preset） |
| `--model-root` / `--main-model` / `--qwen` / `--tokenizer` / `--wan-vae` / `--turbo-vae` / `--ear-vae` / `--audio-stats` | 自动发现 | 对应 `assets.py` 的 7 类模型路径，默认在 `models/magi-2` 查找；`--model`、`--qwen-tokenizer`、`--vae`、`--audio-decoder` 为别名。各 CLI 只使用自己上游支持的路径，其余显式传入时告警忽略 |
| `--fps` | `12.5` | 可设 `12.5` 或 `25` |
| `--seconds` | `5.0`（其余 CLI 为 `1.0`） | (0, 30] |
| `--steps` | `8`（其余 CLI 为 `2`） | 官方建议 8 或 16；不建议 4 步（易重影） |
| `--top-k` | `8` | MoE 每 token 激活专家数（alisson / atomic 支持，其余告警忽略） |
| `--sampler` | `unipc2_bh2_logsnr`（其余 CLI 为 `euler`） | alisson 可选 `unipc2_bh2_shifted`、`euler`；feihou 为 ComfyUI 采样器名；mamad 固定 `euler`（传入其它值告警忽略） |
| `--scheduler` | `magi2_shifted`（feihou/mamad 为 `simple`） | alisson / atomic 支持；mamad 固定 `simple`（传入其它值告警忽略） |
| `--attention-backend` | `Default` | 四个 CLI 共用同一套规范名，默认 `Default`（各上游原生精确全注意力，四家都支持）。可选 `Default` / `Flash` / `SageAttention` / `ComfyKitchen` / `Sol Sparse` / `Spark` / `Mamad`（别名 `kitchen` / `Kitchen Attention` / `kitchen (8-bit)` → `ComfyKitchen`，`Flash H8` / `flash (exact)` → `Flash`，`Mamad Attention` → `Mamad` 等）。按上游映射：alisson 支持全部 7 种（`Default` / `Flash H8` / `SageAttention` / `Kitchen Attention` / `Sol Sparse` / `Spark` / `Mamad Attention`）；atomic 支持 `Default` / `Flash H8` / `SageAttention` / `Sol Sparse` / `Spark`；feihou 支持 `Default`（PyTorch 注意力）/ `ComfyKitchen`（默认 comfy_kitchen INT8）；mamad 支持全部 7 种（`full` / `flash (exact)` / `sageattention 2 (8-bit)` / `kitchen (8-bit)` / `sol` / `spark` / `mamad`）。`Mamad` 在 alisson 与 mamad 上游实际实现不同，但共用同一个参数名。当前上游不支持的模式**直接报错**（不告警回退） |
| `--cache-mode` | `Off (Exact)` | `Fast (1.5x)` / `Turbo (1.9x)` 更快但可能损失快速运动细节（alisson / atomic 支持） |
| `--video-shift` / `--audio-shift` | `7.0` / `3.0` | alisson / atomic / mamad 支持；feihou 告警忽略 |
| `--quality` / `--bits` | `balanced` / `auto` | Mamad 量化档位与自定义精度；其余 CLI 告警忽略 |
| `--tier-mode` / `--vram-gb` / `--ram-gb` | `自动分层（推荐）` / `0.0` / `0.0` | feihou 分层模式与显存/内存预留、mamad `ram_gb`（0=自动）；其余 CLI 告警忽略 |
| `--trunk-layers` | `-1`（自动） | Mamad trunk 层数；其余 CLI 告警忽略 |
| `--seed` | 自动随机 | 未指定时每次运行随机生成（日志 `[seed]` 与 `--report-json` 写出实际值）；需要复现时显式指定，例如 `--seed 42` |
| `--tile-size` | `0`（不分块） | 视频解码分块（alisson / atomic 支持，显存紧时可设 256/512） |
| `--report-json` | 无 | 写出模式/参考摘要/LoRA/采样参数/耗时/峰值显存等 |

### 三级权重分层（上游自动）

显存 / 内存 / NVMe 分层由各上游自动决定，CLI 不实现自己的预算规划：`cli_alisson.py` 传入上游 `SwapConfig(vram_preset="Auto (Detect GPU)", ram_cache_gb=automatic_ram_gb())`；`cli_atomic.py` 调用上游 `runner.cache_plan(-1, -1, ...)` 计算自动缓存；`cli_feihou.py` 把 `--tier-mode`（默认自动分层）与预留量交给上游 `tiering.py`；`cli_mamad.py` 的 `--ram-gb 0` / `--trunk-layers -1` 即上游自动。

---

## 3. R2V 多参考素材 / 自定义参考音频 / LoRA

### 3.1 R2V 参考素材参数

**四个 CLI 都支持**同一组 `--ref-*` 参数（参数定义、顺序与校验由共用模块 `r2v.py` 提供）：`cli_alisson.py`、`cli_atomic.py`、`cli_mamad.py` 按命令行出现顺序分配全局槽位 `ref_1, ref_2, ...`（各模态内另行编号 `figure_N`、`video_N`、`audio_N`）；`cli_feihou.py` 沿用其上游素材卡片的编号模型，按「图 → 视频 → 音频」排槽位；它不支持 `--ref-video-audio` 显式配对，传入时告警并将该组合拆分为独立的视频参考与音频参考。所有 `--ref-*` 参数可重复：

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

- 四个 CLI 都有 `--guide-audio PATH` 参数；上游支持情况：`cli_alisson.py`（`encode_guide_audio`）与 `cli_mamad.py`（`MAGI-2 Home Empty Latent` 的 `guide_audio` 输入）可用；`cli_atomic.py` 与 `cli_feihou.py` 的上游没有 guide audio 条件通道，传入时输出告警并忽略（按普通生成继续执行）。
- 语义：前缀保持原声，**画面动作跟随该声音**。
- 支持 `soundfile` 可解码格式（wav/flac/ogg 等）；单声道自动复制为双声道、多声道取前两路、自动重采样到 44.1 kHz 立体声、最长 31 秒；mp3/m4a 若读不了请先转 wav。
- 与 `--ref-audio` 不同：`--ref-audio` 是 R2V 参考槽位；`--guide-audio` 是要跟随的声轨（前缀原声 + 画面卡点）。两者可同时使用。

### 3.3 LoRA

```text
--lora PATH [STRENGTH [SKIP_LAYERS [FIRST_STEP [LAST_STEP]]]]
```

- 四个 CLI 都支持 `--lora`（由共用 `assets.py` 解析参数与查找文件名，`--lora` 可重复叠加）：
  - `cli_alisson.py`、`cli_mamad.py`：使用完整参数（PATH、STRENGTH、SKIP_LAYERS、FIRST_STEP、LAST_STEP）；
  - `cli_atomic.py`、`cli_feihou.py`：上游 LoRA 加载器只接受 PATH 与 STRENGTH，其余参数会给出提示并忽略。
- `PATH`：可写全路径，也可只写 `models/magi-2/` 或 `models/magi-2/loras/` 下的文件名（目录内现有 `magi2_dmd2_v3_4-6step_WIP_g0042.safetensors`）。
- `STRENGTH` 默认 `1.0`；`SKIP_LAYERS` 默认 `auto`（对 DMD2 v3/v4 自动跳过 0/1/38/39 层），也可 `none` 或 `0,1,38-39`；`FIRST_STEP`/`LAST_STEP` 默认 `1`/`0`（0=到最后一步）。
- 示例：`--lora magi2_dmd2_v3_4-6step_WIP_g0042.safetensors 1.0 auto 1 0 --sampler euler`。
- 上游文档对 DMD2 LoRA 的采样器推荐略有差异（`docs/NODES.md` 推荐 `euler`，HF README 示例用 `unipc2_bh2_logsnr` + 8 步）；CLI 不强行覆盖默认值，请按所用 LoRA 的说明选择；DMD2 通常用 6–8 步。

---

## 4. 三级内存（上游自动分层）与本机实测

模型 127.84 GiB 权重中，36 个 MoE 层各含 **3.258 GiB 专家包**（共 117.28 GiB），稠密/适配器/嵌入仅 10.56 GiB。每个扩散步都按 layer 0–39 访问全部层：

```text
显存 VRAM（热）   适配器 + 尽量多的稠密层；剩余放完整 MoE 专家层（GPU 直接算）
内存 RAM（温）    放不显存的专家层，整层常驻，每步经 PCIe 预取到显存
NVMe（冷）        两级都放不下的专家层：每步直接从 safetensors 流式读
                  无缓冲直读（O_DIRECT / FILE_FLAG_NO_BUFFERING）+ pinned 缓冲 + 预取
```

以主 CLI（`cli_alisson.py`）为例，分层完全交给上游 `MAGI-2-ComfyUI` 后端自动决策，CLI 只传 `SwapConfig(vram_preset="Auto (Detect GPU)", ram_cache_gb=automatic_ram_gb())`（其余 CLI 各有自己的上游自动分层，见第 2 节）：

- `resolve_swap()` 按当前空闲显存取显存缓存、`experts_per_batch`、`token_chunk`；采样器随后用 `cache_that_fits()` 按实际 token 数收紧显存缓存；
- `automatic_ram_gb()` 取当前空闲内存 − `max(20 GiB, 22% 总内存)` 作为内存缓存上限（运行时上游再按“可用内存 − 8 GiB”兜底）；
- 冷层由上游流式封装从 safetensors 直读；

### 默认路径实测（RTX 4090 48 GB / 256 GB RAM / CUDA 13.0 / Windows）

默认资产解析（不传 `--qwen-tokenizer`/`--turbo-vae`/`--vae`/`--ear-vae`），规格 352p、1 秒、2 步、seed 42、默认 `unipc2_bh2_logsnr`，输入为合成首帧（已清理）；**不是质量样例，也不是 8 步/5 秒基准**。

| 指标 | 实测值 |
|---|---|
| 上游自动指派的 `runtime_plan` | `vram_cache=32.0 GiB`、`ram_cache=175.0 GiB`、`experts_per_batch=128`、`token_chunk=1024`、`auto=true` |
| 驻留与命中（上游自动分层实测） | 显存专家 5 层（16.29 GiB）+ 稠密 40 层（10.07 GiB）；内存专家 31 层（100.99 GiB）；NVMe 流式 0 次 |
| 峰值显存 | 去噪 32.51 GiB；解码 2.47 GiB |
| 耗时 | 文本 27.8s；首帧 2.0s；去噪 113.8s（首步 83.4 / 热步 22.3）；解码 12.0s；封装 0.4s；**总 160.2s** |

- 该机器 256 GB 内存下自动分层把全部权重放进显存 + 内存（0 个 NVMe 冷层）；显存/内存更小的机器由上游自动把更多层下放到 NVMe。
- 文本编码首次约 27–30s（逐层解量化 27.9 GB Qwen 权重）。
- R2V 参考视频的两种音频配对方式均受支持（`--ref-video` 自带音轨 / `--ref-video-audio` 显式配对）。

**未验证范围**：12/16/24 GB 显存、32/48/64/128 GB 内存、Linux、AMD ROCm、25 fps、`Fast/Turbo` 缓存模式、`720p` 完整 8 步、R2V/LoRA 的 6–8 步成片质量、接近 30s 的长参考视频未在本机完整跑过。建议先用 `--preset 352p --seconds 1 --steps 2` 小烟测。

---

## 5. 上游源码零改动与兼容层

- **上游源码**：`ComfyUI/custom_nodes/MAGI-2-ComfyUI/` 直接使用上游 `alisson-anjos/MAGI-2-ComfyUI` 的完整源码树（`backend/`、`nodes.py`、`docs/`、`examples/`、`web/`、许可文件等），上游源码不做修改，适配全部通过运行时补丁完成。
- 四个 CLI 的 `_load_backend()` 在运行时把各自上游目录加入 `sys.path`（`cli_alisson.py` / `cli_atomic.py` 通过 `from backend import ...` 直接 import 上游代码，`cli_feihou.py` / `cli_mamad.py` 进程内导入对应包并复用 `ComfyUI/` 核心）；同时关闭字节码写入（`sys.dont_write_bytecode = True`），避免往上游目录写 `__pycache__`。
- **所有适配都在共享 `compat.py` 的运行时补丁段完成**（不写回上游文件，`cli_alisson.py` / `cli_atomic.py` 共用）：
  1. **Qwen INT8 ConvRot**：替换 `W4A8JointTextEncoder._load_submodule_keys`（仅 INT8 分支读 `convrot_groupsize`，其他格式走原逻辑）并绑定 `(x @ H) @ W_rot.T`；
  2. **单文件 `ear_vae/ear_vae_44k.pyt`**：`AudioFileAdapter` 让上游 `audio_dir` 推导把 `.pyt` 路径原样传递，`AudioVAE.__init__` 运行时补丁只在参数为文件时直读；
  3. **Wan2.2 VAE `.safetensors`**：运行时替换 `native.vae2_2._video_vae`，仅对 `.safetensors` 用 `safetensors.torch.load_file`；
  4. **Qwen 视觉塔 `rotary_emb`**（仅 `cli_atomic.py`）：为旧版上游重建新版 transformers 的视觉旋转嵌入；
- **直接使用的上游能力**：`build_reference_spec` / `encode_references` / `encode_text(reference_groups=...)` / `encode_guide_audio` / `encode_first_frame` / `sample_latents(ref_latents=, guide_audio=, loras=)` / `decode_samples`、`lora.py`、`native/references.py`、各上游原生注意力后端（`Default` / `Flash` / `SageAttention` / `ComfyKitchen` / `Sol Sparse` / `Spark` / `Mamad`）、TurboVAED 等。

---

## 6. 测试

```bash
./python/python.exe -m unittest discover -s tests -v
```

48 项测试全部通过：上游 backend 在平铺布局下可 import；`models/magi-2` 目录完整性（分词器、TurboVAED、`ear_vae/`、LoRA 发现）；Qwen ConvRot 数值一致性；R2V 参数顺序/配对解析与四个 CLI 完全相同的参数集；四个 CLI 共用 `--prompt-file` / `--lora` / `--guide-audio`；上游不支持的功能（guide audio、FeiHou 视频+音频配对、各上游专有选项）显式传入时告警并忽略（覆盖四个 CLI 各自的不支持选项）；模型路径别名与回退解析；`--seed` 默认随机生成与显式值保留；统一注意力模式表（默认 `Default`、`Mamad` 双上游同名、别名归一化、上游不支持直接报错）；LoRA 文件名解析与校验；guide audio 重采样；兼容层不包裹上游 StreamingMagi2Wrapper；资产兼容布局、存在性校验与四个 CLI 共用 `assets.py`；alisson / atomic 共用 `compat.py`；分辨率预设/画幅四 CLI 共用 `resolution.py`；`cli_atomic.py` 选项/默认路径/本地权重格式判定；`tests/bench_upstreams.py` 报告归一化、排序汇总与受阻项目跳过；`cli_feihou.py` 选项/默认路径与基准注册；`cli_mamad.py` 选项/默认路径与基准注册。

---

## 7. 已知限制

- 四个 CLI 均为单层参数，且对外暴露完全相同的完整参数集；不支持的功能在显式传入时告警并忽略：`cli_atomic.py` / `cli_feihou.py` 忽略 `--guide-audio`，`cli_feihou.py` 将 `--ref-video-audio` 拆分为独立视频与音频参考，各上游忽略自己不支持的模型/采样选项。均支持 I2V、R2V、`--prompt` / `--prompt-file`、`--lora`、分辨率预设与画幅；显存 / 内存 / NVMe 分层均由上游自动决定；未接入的高级节点能力：多提示词批量、Refiner 超分、Experts Profile、EntroPack/渐进专家、Grow/步间重用、mHC Cache、自动 prompt enhancement。
- 参考素材限制由上游决定：图片 ≤50 张；参考视频/独立参考音频单段 2–30 秒、各 ≤10 段、各自总时长 ≤60 秒。
- `--guide-audio` 直接支持 `soundfile` 可解码格式；mp3/m4a 等请先转 wav（`cli_atomic.py` / `cli_feihou.py` 因上游不支持该功能会告警忽略）。
- 三次烟测为 2 步/1 秒/352p 的链路验证（输入为合成素材），不代表 8 步/5 秒成片质量；8 步 R2V/LoRA/guide 成片尚未在本机运行。
- 仅在本机 Windows + RTX 4090 48 GB + 256 GB RAM + 项目 Python 3.12 环境实测；其他硬件请先用 `--preset 352p --seconds 1 --steps 2` 小烟测。
- 文本编码器支持 `qwen3.5_27b_int8_convrot.safetensors` 与上游 W4A8 权重；BF16 原版 Qwen 目录未接入。

---

## 8. 多上游命令行与生成速度对比

### 8.1 命令行接口

| 上游项目 | CLI | 本地状态 |
|---|---|---|
| `MAGI-2-ComfyUI`（Alisson） | `cli_alisson.py`（单层参数：I2V/R2V/LoRA/guide/prompt-file，三级分层走上游自动） | 可运行 |
| `ComfyUI-MAGI2-Atomic` | `cli_atomic.py`（完整统一参数集：I2V/R2V/LoRA（PATH/STRENGTH）/prompt-file，guide audio 告警忽略；内存走上游 `cache_plan` 自动；共享 ConvRot/Wan VAE/单文件 ear_vae 与视觉 rotary 运行期适配） | 可运行 |
| `ComfyUI-MAGI2Wrapper` | — | 不支持本地主权重格式：仅支持 INT4/NVFP4/W4A8/INT8/SN-QTIP-LDLQ，本地为 QTIP TCQ 2-bit |
| `WF-MAGI2` | — | 不支持本地主权重格式：仅支持 BF16/INT4 ConvRot/NVFP4/W4A8/INT8 Tensorwise |
| `Magi2-ComfyUI-HmAI` | — | 仅支持 INT4-ConvRot 权重 |
| `ComfyUI-MAGI2-Mamad` | `cli_mamad.py`（完整统一参数集：I2V/T2V/R2V、LoRA、prompt-file、guide audio、quality/bits/shift/ram/trunk；`folder_paths` 映射 `models/magi-2`，按需建 `ear_vae.pyt` 链接，自动分层；R2V / guide audio 走「MAGI-2 Home Empty Latent → Sampler (Advanced)」；进程内调用 Mamad 节点类，不使用服务进程/API） | 可运行 |
| `ComfyUI-FeiHou-Easy-MAGI2` | `cli_feihou.py`（完整统一参数集：I2V/T2V/R2V、LoRA（PATH/STRENGTH）、prompt-file、tier-mode/vram/ram，guide audio 告警忽略、`--ref-video-audio` 告警拆分；在进程内导入 `ComfyUI/` 核心，不使用服务进程/API） | 可运行 |

> ComfyUI 核心源码已作为 `ComfyUI/` 子树放入本仓库；`cli_feihou.py` 与 `cli_mamad.py` 均在当前进程内 import 使用它（不启动 ComfyUI 服务、不调用服务 API）。

四个 CLI 的共同能力与差异：

- 共同：单层参数、**完全相同的参数集**（`common.py` 统一注册）、默认 `352p / 16:9`、分辨率预设与画幅、I2V、R2V、`--prompt` / `--prompt-file`、`--lora`、`--guide-audio`、`--report-json`；显存 / 内存 / NVMe 分层均交给各自上游自动决定；上游不支持的选项仅在显式传入时输出告警并忽略。
- `--guide-audio`：`cli_alisson.py` 与 `cli_mamad.py` 可用；`cli_atomic.py` 与 `cli_feihou.py` 的上游没有 guide audio 条件通道，告警后忽略。
- `--lora`：`cli_alisson.py` 与 `cli_mamad.py` 使用完整参数；`cli_atomic.py` 与 `cli_feihou.py` 的上游加载器只使用 PATH 与 STRENGTH，其余参数提示后忽略。
- R2V：`cli_feihou.py` 按 图→视频→音频 排槽位，`--ref-video-audio` 告警后拆分为独立的视频与音频参考；其余三个 CLI 按命令行顺序分配槽位并支持四种形式。
- 生成/采样选项支持：`cli_alisson.py` 支持 sampler/scheduler/attention-backend/cache-mode/top-k/shift/tile-size；`cli_atomic.py` 支持同类选项（attention 支持 `Default` / `Flash` / `SageAttention` / `Sol Sparse` / `Spark`）；`cli_feihou.py` 支持 sampler/scheduler/tier-mode/vram-gb/ram-gb（attention 支持 `Default` / `ComfyKitchen`）；`cli_mamad.py` 支持 quality/bits/video-shift/audio-shift/ram-gb/trunk-layers（attention 支持全部 7 种规范名；sampler/scheduler 固定 euler/simple）。其余组合显式传入时告警忽略；`--attention-backend` 不受当前上游支持时直接报错。

`tests/bench_upstreams.py` 用同一份提示词/首帧/尺寸/步数驱动已实现 CLI，并汇总报告（`--compare-only` 可从已有报告生成摘要；四种 CLI 均走上游/自带自动分层）：

```bash
./python/python.exe tests/bench_upstreams.py --projects alisson,atomic,feihou,mamad --image outputs/bench/ref.png \
  --width 640 --height 352 --seconds 1 --steps 2 --seed 42
```

### 8.2 本机实测（RTX 4090 48 GB / 256 GB RAM / Windows / 项目 Python 3.12）

统一设置：640×352、12.5 fps、1 秒、2 步、`--seed 42`（由 `tests/bench_upstreams.py` 显式传给四个 CLI，CLI 自身默认每次随机生成）、euler（alisson/atomic 为 magi2_shifted，feihou 为 simple，mamad 固定 euler/simple）、同一首帧图 `outputs/bench/ref.png` 与提示词、`cache_mode=Off (Exact)`；四种 CLI 均使用各自上游自动分层。首帧图按提示词“A red fox runs across fresh snow at sunrise, cinematic wide shot…”生成（雪地奔跑的红狐日出画面，裁剪缩放为 640×352，原始文件 `outputs/bench/bench_ref_fox.png`），与提示词内容匹配。

| 项目 | 文本 | 首帧 | 去噪 | 解码 | 封装 | 总耗时 | 峰值显存 |
|---|---|---|---|---|---|---|---|
| **ComfyUI-MAGI2-Mamad**（`cli_mamad.py`，自动分层，输出 15 帧/1.20s） | 17.5s | 0.0s | 95.6s | 6.1s | 0.9s | **136.6s** | 41.65 GiB |
| `ComfyUI-MAGI2-Atomic`（`cli_atomic.py`，默认 Default，上游自动分层） | 19.3s | 1.9s | 115.6s | 15.4s | 0.4s | 163.4s | 29.10 GiB |
| `ComfyUI-FeiHou-Easy-MAGI2`（`cli_feihou.py`，默认自动分层，euler/simple） | 39.5s | 5.4s | 116.3s | 7.1s | 0.5s | 181.5s | 41.22 GiB |
| `MAGI-2-ComfyUI`（`cli_alisson.py`，上游自动分层，Auto→Mamad Attention） | 51.9s | 2.2s | 112.5s | 11.2s | 0.4s | 182.2s | 32.51 GiB |

结论：本机本地权重下 **`ComfyUI-MAGI2-Mamad` 总耗时最短（136.6s）**——其去噪 95.6s、解码 6.1s、文本 17.5s 均快，但输出为 15 帧/1.20s（其余为 13 帧/1.04s），且走 Mamad 自动分层；`ComfyUI-MAGI2-Atomic` 163.4s，`ComfyUI-FeiHou-Easy-MAGI2` 181.5s，`MAGI-2-ComfyUI`（Alisson）182.2s。四种 CLI 的 `total` 统一从后端加载前开始计时（含进程内导入/初始化），因此大于表中各阶段之和；文本编码耗时在不同轮次会波动数秒到数十秒（来自磁盘/系统负载、进程初始化与逐层解量化，而非 CLI 缓存策略；Alisson 的 Qwen 权重由上游 `PreadSafetensors` 以 O_DIRECT / NO_BUFFERING 直读，不经系统文件缓存）。Atomic 报告自动缓存参数 `vram_cache_gb=24 / ram_cache_gb=208`（由上游 `cache_plan` 计算）；其快照较旧且未包含“公共权重常驻显存”缓存策略，C++/CUDA 原生采样器不适用于本地 QTIP 2-bit 权重；`cli_atomic.py` 对本地权重的适配包含 Qwen `int8_tensorwise` + ConvRot 运行时补丁，数值上与 `cli_alisson.py` 文本特征余弦 0.9995。产物与原始 JSON 报告在 `outputs/bench/`。

---

## 9. 许可与来源

- 模型权重与 MAGI-2 推理代码：**MAGI Model Community License Agreement v1.0**（仅限个人学习、非营利教学、学术研究与非营利开源项目；商业使用需另行授权）。见 `ComfyUI/custom_nodes/MAGI-2-ComfyUI/LICENSE` 与 `ComfyUI/custom_nodes/MAGI-2-ComfyUI/NOTICE`。
- 上游推理后端与节点代码来自 [`alisson-anjos/MAGI-2-ComfyUI`](https://github.com/alisson-anjos/MAGI-2-ComfyUI)（提交 `ff1651b`），完整保存在 `ComfyUI/custom_nodes/MAGI-2-ComfyUI/` 并保留原版权声明；量化格式与 ConvRot 定义参考 [`alisson-anjos/LatentFlow`](https://github.com/alisson-anjos/LatentFlow)。上游 `backend/native/licenses/` 内保留了 Apache-2.0 等第三方声明。
- Qwen3.5-27B 分词器/config 来自 `Qwen/Qwen3.5-27B`（Apache-2.0）；TurboVAED 来自 `sand-ai/MAGI-2-TurboVAED`；εar-VAE 来自 `earlab/EAR_VAE`；DMD2 LoRA 来自 `Alissonerdx/MAGI-2-ComfyUI`（位于 `models/magi-2/`，可选）。
- 本项目是独立命令行封装、运行时兼容层与生成编排，与 Sand.ai、ComfyUI 官方无隶属关系；显存 / 内存 / NVMe 三级分层分别由各上游后端自动决策。
