# ComfyUI-FeiHou-Easy-MAGI2

**中文** | [English](README_EN.md)

在 ComfyUI 里跑 MAGI-2（4820 亿参数的音视频 MoE 模型）。

- **一个文件夹就是全部**：界面、节点和推理引擎都在这里，不需要再装别的 MAGI-2 节点。
- **素材面板**：用法和 Easy H3 一样。
- **三级内存**：按 Strata / Basalt 的思路，把模型分到显存、内存和 NVMe。

## 安装

1. 把本文件夹放进 `ComfyUI/custom_nodes`。
2. 依赖只有一个 `imageio-ffmpeg`（处理参考视频和声音），多数 ComfyUI 已经装了；没有就执行 `pip install -r requirements.txt`。
3. 下载模型，重启 ComfyUI，载入 `workflow` 文件夹里的工作流，有中文版和英文版，内容相同。工作流用 [ComfyUI-FeiHou-Toolbox](https://github.com/FX-FeiHou/ComfyUI-FeiHou-Toolbox) 的「Video Combine V2」保存视频；没装 Toolbox 时，换成任何能接图像、声音和帧率的保存节点即可。

| 文件 | 大小 | 来源 | 放到 |
| --- | --- | --- | --- |
| `magi2_qtip_2bit.safetensors`，或分片文件夹 `qtip_2bit_sharded` | 约 137 GB | `Alissonerdx/MAGI-2-ComfyUI` | `models/diffusion_models` |
| `audio_latent_stats.safetensors` | 不到 1 KB | 同上 | 主模型旁边 |
| `qwen3.5_27b_w4a8_int.safetensors` | 约 18 GB | 同上 | `models/text_encoders` |
| `ear_vae_44k.pyt` | 约 0.6 GB | `earlab/EAR_VAE` 的 `pretrained_weight` | `models/vae` |
| `wan2.2_vae.safetensors` | 约 1.4 GB | ComfyUI 通用的 Wan2.2 VAE | `models/vae` |

文件可以改名：下拉框会列出对应目录里的全部权重文件，名字像的排在前面。选错文件会直接提示。

主模型请放在 NVMe 固态硬盘上。不想放在 ComfyUI 所在的硬盘，就在 ComfyUI 自带的 `extra_model_paths.yaml` 里加上那个模型目录。

## 支持的主模型

格式自动识别，单个文件或分片文件夹都行。下表的“接近原版”是第 5 层几块真实权重解压后与官方 BF16 的余弦相似度，越接近 1 越好；它只说明权重的精度，不等于画质评分。

| 版本 | 大小 | 来源（Hugging Face） | 需要骨干 | 接近原版 |
| --- | --- | --- | --- | --- |
| 原版 BF16 | 965 GB | `sand-ai/MAGI-2` | 否 | 1 |
| INT8 | 486 GB | `mesmertech/MAGI-2-INT8-ConvRot` | 否 | 1.000 |
| NVFP4（RBA） | 298 GB | `DAGroup-PKU/RBA-MAGI-2-NVFP4` | 否 | 0.997 |
| W4A8 | 275 GB | `Alissonerdx/MAGI-2-ComfyUI`、`mesmertech/MAGI-2-W4A8-ConvRot` | 否 | 0.997 |
| NVFP4 | 272 GB | `mesmertech/MAGI-2-NVFP4` | 否 | 0.995 |
| INT4 | 245 GB | `mesmertech/MAGI-2-INT4-ConvRot` | 否 | 0.99 |
| 2bit→4bit（LatentFlow / Mamad8） | 2bit 加残差 | `Alissonerdx/MAGI-2-ComfyUI` 的 `lf_progressive`；`Mamad8/MAGI-2-experts-1-2-4-bit` | 是，还要同系列的 2bit | 0.99 |
| 2bit（Mamad8） | 119 GB | `Mamad8/MAGI-2-experts-1-2-4-bit` | 是 | 0.94 |
| **2bit（QTIP，推荐）** | 约 137 GB | `Alissonerdx/MAGI-2-ComfyUI`；魔搭 `servasyy/MAGI-2-Q2` | 否 | 未用真实权重核对 |
| 2bit（LatentFlow） | 见仓库 | `lf_experts_2bit_sharded` | 是 | 0.92 |
| 三值（LatentFlow） | 见仓库 | `lf_experts_ternary_sharded` | 是 | 0.87 |
| 1bit（Mamad8） | 61 GB | `Mamad8/MAGI-2-experts-1-2-4-bit` | 是 | 0.79–0.83 |
| 分组 INT4 | 见仓库 | RedRoman 的 `magi2-int4.s4-g64-v1` | 否 | 未用真实权重核对 |

- **骨干**：只含专家的版本缺注意力、路由等约 4% 的权重，要另配一份：`magi2_lf_non_moe_bf16.safetensors`（37 GB）或 `magi2_lf_non_moe_w6a8.safetensors`（20 GB）。放进 `models/diffusion_models` 后，会自动找到并配上；没有专门的骨干文件时，也会借用另一个完整模型里的。
- LatentFlow 没有公布解码用的数值，这里的数值由真实权重与官方原版对照推算得到。
- **不支持** MAGI-2-preview（1140 亿参数）：它是另一种网络结构，加载时会直接提示。

## 节点

**加载器（三级内存）**

- 40 个色块显示每一层放在显存、内存还是硬盘，以及每一步要从硬盘读多少。模型还没下载时按 2bit 版预估。
- 正在生成时，面板显示这次真正在用的分层；其余时候是按当前空闲量的预估。
- “测硬盘速度”从模型文件里读最多 2 GB 来测速，不写入任何数据。

**媒体**

- 素材面板：9 张图片、3 段视频、3 段音频。点击或拖入上传，拖动调换位置，视频和音频可以截取并预览。
- “参考视频的声音”（`video_audio`）：参考视频自带的声音是否也作为参考。
- `h3_media` 可以接 Easy H3 的素材节点，但只传连线进去的素材；在 Easy H3 面板里上传的文件不在它的输出里。

**生成**

- 提示词、画面、时长和种子。`media` 接媒体节点；不接就是文生视频。
- 提示词里输入 `@` 选择媒体节点里的素材，例如 `让@Image1的女孩走进@Image2的房间`。`@图片1`、`@视频1`、`@音频1` 也可以。选好后会显示成带缩略图的标签，鼠标停上去看大图；变红说明这个编号没有素材。
- “生成方式”（`mode`）：自动 / 文生视频 / 首帧图生视频 / 参考生视频。首帧模式用编号最小的图片作第一帧，其余素材当参考。
- “帧率”（`fps`）：12.5、15、16、20、24、25、30。官方只提供 12.5 和 25，其他帧率效果没有官方保证；帧率越高，计算量按比例增加。
- `model` 是标准的模型输出，`magi2_context` 接输出节点。

**输出**

- 把生成节点的设置拆成条件、latent、噪波、两个 VAE、帧率和报告，接到 ComfyUI 原版节点。

**采样和解码用 ComfyUI 原版节点**（需要较新的 ComfyUI）

| 环节 | 节点 | 官方默认 |
| --- | --- | --- |
| shift | 不用接，模型自带官方数值 | 画面 7、声音 3；想改时才加 `MiniMaxH3SigmaShift`（名字带 H3，这里通用） |
| sigma、步数 | `BasicScheduler` | simple；不用 LoRA 16 步，用加速 LoRA 6 步 |
| 采样器 | `KSamplerSelect` | euler；heun 这类每步算两遍的，时间约翻倍 |
| 采样 | `BasicGuider` + `SamplerCustomAdvanced` | 不需要 CFG |
| 解码 | `VAEDecode`、`VAEDecodeAudio` | |

## 二次采样

`workflow` 里的「二次采样」工作流：第一遍用小尺寸定下动作、构图和声音，「二采放大」还原成画面后放大，第二遍用大尺寸补细节。

- 生成节点的分辨率是第一遍的尺寸，成片尺寸由放大倍数决定：352P 放大 1.5 倍是 960×528，480P 放大 1.5 倍是 1280×720（16:9）。
- 第二遍的 `BasicScheduler`：用加速 LoRA 时 3 步，不用时 5 步；`denoise` 0.3。调高会多出新细节，也更容易偏离第一遍。
- 声音在第一遍完成，第二遍不改动。首帧图生视频时，首帧按大尺寸重新编码。

## LoRA

「FeiHou Easy MAGI-2 LoRA」接在加载器和生成节点之间，要叠加几个就串几个。文件放 `models/loras`。

- 示例工作流默认用 Alissonerdx 的 6 步加速 LoRA：[magi2_dmd2_v3_4-6step_WIP_g0042.safetensors](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/loras/magi2_dmd2_v3_4-6step_WIP_g0042.safetensors)（108 MB，放 `models/loras/Magi2`）。作者仍标为训练中（WIP）；想多点细节用 8 步，不要用 4 步，快动作会有重影。
- 没有这个文件，或想要最好画质：选中 LoRA 节点按 Ctrl+B 略过，并把 `BasicScheduler` 的步数改成 16。
- 任何量化版本都能用：增量加在每个线性层的输出上，不改动压缩的权重。
- 加速 LoRA 要同时把 `BasicScheduler` 的步数改成它要求的步数（例如 6），采样器用 `euler`，强度 1，其余不变。
- 只支持 MAGI-2 正式版的 LoRA。给 preview 版或别的模型训练的，加载时会直接提示。
- ComfyUI 原版的 LoRA 节点对这里不生效，它改的是 ComfyUI 自己加载的权重。

## 注意力加速接口

不接加速节点时，默认用 ComfyUI 自带的 INT8 注意力（comfy kitchen），不用另装东西；显卡或版本不支持就用 PyTorch 的。

加速节点接在 `model` 连线上，有两层接口：

1. **通用**：每次注意力都经过 `transformer_options["optimized_attention_override"]`。除了 comfy kitchen，q、k、v 的形状都是 `[1, 8, 行数, 136]`，k 和 v 比 q 多一行，那是模型自带的“汇点”；`transformer_options["block_index"]` 是层号。
2. **逐层**：`diffusion_model.blocks.{0..39}.attn.forward`，可以用 `add_object_patch` 整体替换。参数见 `engine/model.py` 的 `Attention`。

| 现有节点 | 效果 |
| --- | --- |
| `ModelAttentionBackend` 选 comfy kitchen attention | 推荐，和默认一样。5.2 万 token 时每层注意力从约 2.1 秒降到约 0.17 秒，误差不到 1% |
| `ModelAttentionBackend` 选 pytorch attention | Windows 版 PyTorch 没有 Flash 内核，长视频会慢很多，只用来排查问题 |
| SageAttention | 不加速：最多支持 128 维，这里是 136 维，会退回普通注意力 |
| `BlockSparseAttention`（Spark、Sol） | 不要接：要求 q 和 k 行数相同，会退回普通注意力，反而更慢 |
| 只给 H3 用的补丁 | 不能用 |

## 分层是怎么做的

1. 开始采样时，重新测量空闲显存和可用内存。
2. 按分辨率、时长和参考素材预留计算用的显存，剩下的放模型层；放不下的进内存；再放不下的留在硬盘。
3. 每一步按第 0 层到第 39 层的顺序计算。要从硬盘读的层均匀隔开，由后台线程提前读好。
4. 权重在三级里都保持文件原来的压缩形式，用到时才在显卡上展开。
5. 生成结束后，显存和内存全部归还。

同样的批量设置下，层放在哪里不影响画面，只影响速度。显存大小变化时批量会跟着变，画面可能有舍入级别的细微差别。

显存或内存明显不够时会直接停下并说明缺多少，不会硬跑。

Strata 和 Basalt 会把“最常用的专家”留在显存里，这里没有照搬：视频一次要算上万个 token，几乎每一步都会用到全部专家，固定分层更合适。

## 专家计算

MAGI-2 最费时间的是专家计算。RTX 30 系或更新的 NVIDIA 显卡用 `engine/experts.cu` 里的显卡程序（INT8 张量核心），第一次用时由 PyTorch 自带的编译器现场编译，约 1 秒，不用装 CUDA。

- RTX 5090、10 万 token（480P、10 秒、25 帧）实测：一步从 118.9 秒降到 79.7 秒。
- 结果和原算法相差 1.8%～2.9%，和原算法只换分批大小的差别（2.7%）相当。
- 别的显卡，以及 NVFP4、BF16、分组 INT4 格式，自动用原来的算法。

## 速度参考

下表是旧算法测的，现在会更快。

2bit 版真实权重，在 RTX 5090 上逐层测得，只含计算和从内存上传，**不含读盘、装载模型和解码**。放不进显存和内存的层每步都要从硬盘读，会更慢；更大的格式也是：

| 画面（12.5 帧） | token | 每层 | 估算每步 | 6 步（加速 LoRA） | 16 步 |
| --- | --- | --- | --- | --- | --- |
| 640×352，5 秒 | 约 1.5 万 | 0.5～0.7 秒 | 约 25 秒 | 约 2.5 分钟 | 约 7 分钟 |
| 480P，5 秒 | 约 2.7 万 | 0.8～0.9 秒 | 约 35 秒 | 约 3.5 分钟 | 约 9 分钟 |
| 480P，10 秒 | 约 5.2 万 | 1.4～1.6 秒 | 约 60 秒 | 约 6 分钟 | 约 16 分钟 |

## 常见问题

- **内存 48 GB 及以下的 Windows 电脑**：节点不使用锁页内存，避免显存明明够却报 CUDA OOM，搬运会慢一些。内存更大的电脑如果也遇到，给 ComfyUI 加启动参数 `--disable-pinned-memory`，节点会一起关掉。
- **爆显存**：先关掉其他占显存的程序，再把“额外预留显存”（`vram_reserve_gb`）填 2 左右，或降低分辨率、时长。
- **内存吃紧**：加大“额外预留内存”（`ram_reserve_gb`），或把“分层方式”（`tier_mode`）改成“省内存”。
- **解码失败**：保持种子和参数不变，再点一次运行，不会重新采样。画面太大时可以把 `VAEDecode` 换成原版的分块解码。

## 测试

```
python tests/test_easy_magi2.py
```

用 ComfyUI 的 Python 运行，不需要模型权重。文件夹不在 `custom_nodes` 里时，先把环境变量 `COMFYUI_PATH` 设成 ComfyUI 的位置，才会跑接原版节点的那组测试。

## 许可证

本节点包为 GPL-3.0，推理代码为自行编写，不包含 Sand AI 的代码和任何权重。MAGI-2 的权重和生成结果适用 MAGI Model Community License，仅限非商业用途，商用需要 Sand AI 书面授权。
