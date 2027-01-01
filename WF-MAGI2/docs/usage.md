# 使用说明与常见问题

[回首页](../README.md) · [安装与模型目录](install.md) · [测试回单](../测试回单.txt)

## 查看融合加速

用 `MAGI-2-INT4-ConvRot` 生成时，在 ComfyUI 控制台搜索 `ConvRot tiles`。SM89 沿用 v4.0.0 的路径，SM120 从 v4.1.0 开始按本机自检结果启用。SAGE 和 SOL 仍由画布上的两个节点控制。

| 控制台字段 | 对应工作 |
| --- | --- |
| `dense FP8` | 把 INT4 整数码展开成 FP8，用 cuBLASLt 做稠密矩阵乘法，保留缩放因子 |
| `MoE FP8` | 每次处理一个头，合并专家计算中的旋转、量化、激活和结果写回，减少大块中间数据 |
| `QK-RoPE` | 一次计算归一化和位置旋转，按序写回。每头 128 通道都归一化，仅前 96 个参与旋转 |

每步统计的是实际计算块数，随序列长度和路由变化。某一项为 0，表示该步没走这项融合。三项都没用时没有这一行。INT4 整数码可精确表示，激活转 FP8 有舍入，成片可能变化。

### 50 系的首次自检

用到 ConvRot 的 SM120 设备会在独立的 Python 进程里用小张量试算，和普通计算的结果逐行比较。检查只读本机运行库，不加载模型或读取素材，不联网。首次编译会多花一点时间，同一个 ComfyUI 进程内每张卡复用自己的检查结果。重启后重新检查。

- 看到 `SM120 ConvRot checks passed` 后，先看通过的项目，再看每一步的 `SM120 ConvRot tiles`。通过自检只说明可用，实际采用以计数为准。
- 看到某一项 `check failed`，该项继续用原算法。自检进程异常退出、超过 120 秒、两套 Windows Triton 包同时存在或运行库不匹配，三项都按原算法执行。检查 CUDA、PyTorch、Triton 版本及启动器的 Python 路径，修好后重启。请勿为了提速修改 Windows 看门狗或覆盖整套环境。
- 想排查时，先等队列空闲，在插件根目录用 ComfyUI 的 Python 执行 `python -B check_convrot.py --device 0`。数字是当前进程可见的 CUDA 设备序号。末行 `passed` 对应通过项目和最大逐行相对误差，`failed` 记录失败类型。此命令也可独立检查 SM89。手动结果不会改写正在运行的 ComfyUI。
- 自检不能覆盖所有尺寸或驱动状态。采样中遇到可恢复的算子错误会停用出错的分支。显存不足、驱动重置或底层崩溃仍可能中止任务。

## 关闭本次 FP8 优化

想只比较本次改动，可以在启动 ComfyUI 的同一个终端设置进程环境变量，接着按平时的方法从该终端启动。用图形启动器时需让启动器进程也继承该变量。已在后台运行的实例不会收到新值。

~~~powershell
$env:WF_MAGI2_ADA_FP8 = "0"
~~~

这会一起关闭 SM89 或 SM120 的三条 ConvRot 融合路径，也会跳过 SM120 自检。SAGE 和 SOL 仍按工作流开关执行，原有的硬盘预读也会保留。恢复时关闭这次的实例，在同一个终端执行下列命令，再正常启动。

~~~powershell
Remove-Item Env:\WF_MAGI2_ADA_FP8 -ErrorAction SilentlyContinue
~~~

## 第一次使用

1. 将 Windows 完整包中的 **WF-MAGI2** 文件夹放进 **ComfyUI/custom_nodes**。确认存在 `ComfyUI/custom_nodes/WF-MAGI2/__init__.py`，不要再套一层同名目录。已有原版 Wrapper 可以保留，两套节点的标识独立。
2. 已有对应模型可直接复用。需要下载时，在插件目录双击 **prepare_models.cmd**。选 1 看完整模型的体积，选 2 只补参考组件，确认后才下载。工具使用 Hugging Face，模型默认放在 `ComfyUI/models/magi2`。模型主文件很大，建议放在本地 NVMe 固态硬盘。
3. 用自己的启动器正常启动或重启一次 ComfyUI，刷新页面。把 `example_workflows/WF-MAGI2.json` 拖入画布。日常只启动 ComfyUI。无需额外常驻服务，无需修改系统电源计划。

下载遇到网络中断或限流会自动重试最多 20 次，沿用同一版模型和原目录。权限不足、文件不存在或磁盘空间不足时先解决提示的问题。重新运行时使用相同的目录和选项，已完整的文件可以复用。脚本默认开启 Xet 高性能下载，与生成任务共用电脑时可先设置 `HF_XET_HIGH_PERFORMANCE=0`。在第一次选择前可选 T 临时输入官方只读令牌，或选 M 填写可信的 HTTPS 镜像地址。镜像模式匿名下载。请勿把令牌写入工作流或测试回单。

**已有 NVFP4 时**，将 [MAGI-2-NVFP4](https://huggingface.co/mesmertech/MAGI-2-NVFP4) 的索引、41 个分片和 `audio_latent_stats.safetensors` 一起保留在 `models/magi2/MAGI-2-NVFP4`。多个模型共存时，在模型加载节点选中 `MAGI-2-NVFP4`。本版增加了这种格式的权重直读，计算沿用原来的解包方式。已用真实分片样本核对 Windows 直读和 CPU 解包，整片生成仍需在目标显卡验证。

**已有 W4A8 时**，保留原有 [w4a8_sharded 分片](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/tree/main/w4a8_sharded)，不用再下 INT4。把含索引和 41 个分片的 `w4a8_sharded` 目录放在或映射到 `models/magi2`、`models/diffusion_models` 或这两处的 MAGI 开头的仓库目录下。`audio_latent_stats.safetensors` 可放在分片目录内或它的上一级。也可用 ComfyUI 的额外模型路径指向已有目录。模型选择 `auto` 优先使用完整的 INT4-ConvRot，有两套模型想测 W4A8 时请手选 `w4a8_sharded`。旧工作流若锁了旧模型名，请换到 `auto`。

W4A8 在这里指视频主模型。单文件 `qwen3.5_27b_w4a8_int.safetensors` 仍不能直接用作文本编码器，请使用下方列出的 GGUF 或支持的 Qwen 目录。已有主模型只缺文本编码器时，可运行 `python download.py --text-only --text-encoder q4_k_m`。

**只有源码时**，先在插件目录使用 ComfyUI 自带的 Python 运行 `python fetch_wheels.py`，下载匹配的 wheel（预编译包）。完整包已经带齐。运行 `python fetch_wheels.py --check` 可离线校验当前解释器用的文件。不要把所有 wheel 一起装入宿主环境。

## 直接在素材框里上传

初始显示 **3 个图片框、1 个视频框、3 个音频框**。点空框或拖入文件，可一次选多个。某一类放满后，只为这一类增加一个空框，直到达到上限。移除素材时多余空框会自动收回。

| 操作 | 自动模式 | 模型会收到什么 |
| --- | --- | --- |
| 不传素材 | 文生视频 | 提示词 |
| 放 1 张图 | 首帧图生视频 | 这张图锁定开场，随采样器尺寸居中裁切 |
| 放 2–9 张图 | 多图参考 | 所有图片都参与参考，第一张也不锁定开场 |
| 另加视频或音频 | 按现有图片数处理，叠加音视频条件 | 视频可关闭原声，单独上传的音频保留 |

[默认布局](empty.png) · [一张图](first.png) · [两张图](two.png) · [三张图自动出现第四格](growing.png) · [九图和音视频](all.png) · [全部填满](maximum.png)

- 点击已有素材可替换，点击 × 可移除。图片剩一张时会自动变成首帧。动画图片只取开头一帧。
- 点击缩略图上的 `ref_1` 等编号可写入提示词。例如“保持 ref_1 的人物发型和服饰，在 ref_2 的窗边转身，轻轻合上书”。先排图片，再排视频、独立音频。首帧不编号。改变数量或顺序后请核对提示词中的编号。
- 参考视频最多 **10 段**，独立音频最多 **10 段**。每段 2–30 秒，视频合计最多 60 秒，独立音频合计最多 60 秒。视频原声随视频一起使用，不占独立音频名额。关闭原声会一起跳过所有视频的音轨，独立音频仍保留。
- 参考视频逐帧读取，大画面按参考编码尺寸和帧率缩减。多声道音频自动混为立体声。素材数和总时长是输入上限，参考越多，显存和内存需求越高。
- 素材直接存到当前 ComfyUI 的 input 目录。工作流保存相对文件名，不内嵌原文件。移除不会删除磁盘上的文件。把个人工作流发给别人前请留意文件名和提示词。

## 速度和显存

基础优化随采样器启用。启动时注册节点，运行时根据模型、可用内存和设备选路径。默认关闭“跨片缓存”，单片运算仍会利用可用缓存。

- Windows + CUDA 下，INT4-ConvRot、W4A8 和 NVFP4 分片在兼容时用 `nvme_dynamic`。只读并行预取专家权重，经锁页内存异步传入显卡。优先保留公共矩阵，有余量再按实际路由调整常用专家。显存紧时常驻专家可能为零，模型仍保留原有路由。
- Qwen 使用独立进程。参考素材的临时文件默认写在 ComfyUI 的临时目录。若该目录在系统盘且空间较紧，可在启动 ComfyUI 前将 `WF_MAGI2_TEMP_DIR` 设为其他盘上可写的目录。编码、采样和解码之间按阶段释放资源。长序列在符合条件的 Windows 混合架构 CPU 上临时让采样线程优先使用性能核，离开计算段后恢复。已有线程或进程限制会被尊重。计算行数上限根据显存和内核条件调整。
- **SAGE** 和 **SOL** 可分别关闭或旁路。8 步同时启用时，计划由 SAGE 负责首尾，SOL 负责中间 6 步。只开 SAGE 时计划覆盖所有步。两者都关仍保留基础优化。检查不通过会按可用性退回其他路径。加速可能改变细节或声音。
- 采样器底部显示上次实际调用。鼠标停在结果上可查看可用显存、权重缓存上限、专家缓存峰值和命中批数、直读与传输量及采样节点耗时。这里没有统计整块硬盘、整机或完整工作流耗时。
- 720p 分块需手动开启，短边至少 720 像素才生效。把部分中间张量放到系统内存，再按块送回显卡，保留完整时间轴和注意力。会占用更多内存，可能变慢。切回 480p 预设自动关闭。若显存不足，先缩短时长或减少参考素材。
- 原生 20 fps 为扩展模式。10 秒按 200 帧封装，3 秒按 60 帧封装。可选 12.5 或 25 fps。输出在 `ComfyUI/output/video/WF-MAGI2`，前缀为 native。

## 测试时看这三处

1. 控制台的 `SM` 是显卡的计算能力。看 `available` 和 `VRAM cache`，分别是任务开始时的余量和缓存上限。缓存峰值可以比上限小。不同 CPU 核心没有报告性能等级差异时，沿用系统调度，性能核计数为 0 正常。
2. `MAGI-2 MoE reader: nvme_dynamic` 后应有 `convrot_w4a4`、`asym_w4a8_int8` 或 `nvfp4`。再看第一步的 `direct reads` 和 `H2D` 是否大于 0。单看模式名称不能确认实际读盘。每批最多 32 个专家，显卡余量大时增加的是缓存，模型仍按原有规则选专家。
3. 双加速都生效时，默认 8 步、40 层预计 SAGE 80 次、SOL 240 次。控制台分别出现 `first group OK` 并在结束时显示 `disabled False`。若少了一项，看对应的 `unavailable` 或 `disabled` 原因。反馈时附上这几行、分辨率、时长、步数和实际用时即可。遮住私人目录、提示词和素材名。

Windows 上的 `ComfyUI process read I/O` 是整个 ComfyUI 进程在采样期间的读取量，可能包含其他任务和缓存读取。判断直读是否生效请看上面的 `direct reads` 与 `H2D`。若系统无法提供进程计数，插件会跳过该项统计。

## 安装条件和排查

- 适用 Windows x64 标准 CPython。需现有可运行的 ComfyUI、匹配的 CUDA 版 PyTorch、filelock（PyTorch 依赖）、torchvision、Triton 以及 ComfyUI 的音视频及常用 Python 依赖。本次 SM89 实测组合为 RTX 4070 Ti 12 GB、32 GB 内存、Python 3.12、PyTorch 2.10.0+cu130、torchvision 0.25、triton-windows 3.6。其他组合不保证相同速度或可运行时长。
- SAGE / SOL 需要至少 12288 个有效 token 和兼容的 CUDA 环境。跨片缓存和 DMD2 LoRA 会让默认注意力路径回到常规计算。加速组件缺失、已知算子不兼容时会尝试其他可用路径。显存不足、模型缺失、驱动故障等仍需解决。

| 显卡 | 自动选择 | 验证范围 |
| --- | --- | --- |
| RTX 20 系 SM75 | 实验 FP16 采样、常规注意力，关闭 SAGE 和 SOL。需要 PyTorch 本身支持 SM75 | 在 4070 Ti 上模拟该分支出片，待真机确认。建议先试 1 秒短片 |
| RTX 30 系 SM86 | 尝试 SAGE FP16 和 SOL | 在 4070 Ti 上验证调度与相应算子，待真机确认 |
| RTX 40 系 SM89 | 优先 SAGE FP8 和 SOL，包括 16 GB 和 24 GB 型号 | 4070 Ti 实测，其他显存容量的预算经模拟 |
| RTX 50 系和 RTX PRO Blackwell SM120 | 尝试 SAGE FP8 和 SOL。INT4-ConvRot 通过自检后按项启用融合 | 旧版有 5060 Ti 和 RTX PRO 5000 的注意力外测记录。v4.1.0 融合已离线编译，待 SM120 实机验证 |

W4A8 已在真实分片上比对过直读、传输、缓存复用和前 3 层输出。整片速度、最长时长和画面质量需要在目标机器上实测。

- 优先使用适配的已有算子。在 Windows x64 标准 CPython 3.10 及以上、PyTorch 2.10 及以上、CUDA 13.0 且已装 Triton 时，可尝试加载随包 SAGE 备用版本。本次在 Python 3.12 和 PyTorch 2.10.0+cu130 上实测加载，其他组合仅模拟版本判断。整包文本组件配有 CPython 3.10 至 3.14 的 wheel。SOL 备用库见 [版本说明](../vendor/sol/README.md)。wheel 的 Python 标签兼容性不能保证整套模型的兼容性。
- 插件按需校验 SHA-256 后在 `%LOCALAPPDATA%/WF-MAGI2-Auto` 展开私有依赖，不在启动时运行 pip 或自动下载模型。缺少 wheel 时用完整包或运行 fetch_wheels.py。
- 主模型可选 MAGI-2-INT4-ConvRot、W4A8 分片或 MAGI-2-NVFP4，另需 Qwen3.5-27B-Q4_K_M.gguf 与 tokenizer、turbo_vae、ear_vae.pyt。单图另需 Wan2.2_VAE.pth。多图或视频另需 Wan 和 Qwen 视觉组件。已有完整 Qwen 文本模型的视觉文件也可以复用。
- 若脚本找不到解释器，请在插件目录用 ComfyUI 自带的 Python 执行下列命令。默认 INT4 首次完整下载约 268 GB，按实际仓库文件为准。可把磁盘余量留给运行缓存。

~~~powershell
# 联网查询文件大小，不下载模型
python download.py --format int4 --text-encoder q4_k_m --r2v --dry-run
# 如需 NVFP4，先查大小。确认要下载时删除这一行命令末尾的 --dry-run
python download.py --format nvfp4 --text-encoder q4_k_m --r2v --dry-run
# 全新准备默认 INT4 模型
python download.py --format int4 --text-encoder q4_k_m --r2v
# 已有基础模型时只补参考组件
python download.py --r2v-only
~~~

[上游 Wrapper](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper) · [MAGI-2](https://github.com/SandAI-org/MAGI-2) · [第三方许可](../THIRD_PARTY_LICENSES.md)
