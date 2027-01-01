# WF-MAGI2 · ComfyUI 视频生成与加速

在 ComfyUI 里用一个工作流做文生视频、首帧图生视频和多素材参考。输出一条带声音的 MP4。默认 848 × 480、10 秒、原生 20 fps、8 步，SAGE 和 SOL 已接好。

> **非官方修改版，免费供非商业用途。** Copyright © 2026 SANDAI PTE. LIMITED. All rights reserved.<br>
> 使用和分发须遵守 [MAGI Model Community License Agreement v1.0 全文](LICENSE) 及附录 1。第 III 节要求商业使用许可材料、衍生模型或输出前，另行签署书面商业许可并取得明确授权。第 V.2 节限制使用上述材料及输出开发或改进其他 AI 模型，包括为此批量调用或制作训练数据。例外以协议原文为准。请一并阅读 [分发须知](下载页须知.txt)、[NOTICE](NOTICE) 和 [改动说明](CHANGES.md)。

**[下载 Windows 完整插件包](https://github.com/Work-Fisher/WF-MAGI2/releases/latest/download/WF-MAGI2-Windows-x64.zip)**　·　[示例工作流](example_workflows/WF-MAGI2.json)　·　[部署指南](docs/install.md)　·　[实测记录](docs/benchmarks.md)

[![山风凉 · 点击查看 10 秒原生视频](docs/demo.gif)](docs/examples/courtyard-sm89.mp4)

**《山风凉》**　[看 v4.0.0，10 秒有声 MP4](docs/examples/courtyard-sm89.mp4) · [看同一张图的旧版](docs/examples/courtyard-original.mp4)<br>
动图只作预览。两条 MP4 都是 200 帧，无插帧。想逐帧对照，解压后双击 `docs/compare.html`，可同步播放、切换音轨，也能直接打开另外四条样片。

## v4.1.0 给 RTX 50 系加了什么

使用 `MAGI-2-INT4-ConvRot` 时，SM120 显卡首次采样会自动做一次小规模数值检查。稠密投影、MoE 专家计算、QK 归一化与位置旋转分别检查。通过哪项就用哪项，保留原来的工作流和 SAGE、SOL 开关。已安装 v4.0.0 的用户只需要更新插件，模型和素材可以继续用。

**验证范围**　SM120 已通过离线编译检查，尚未在 50 系实机上跑完整片。下面是 4070 Ti 上 v4.0.0 的同片对照。[查看自检和回退方法](docs/usage.md#查看融合加速)

## 4070 Ti 跑一条要多久

同一台 RTX 4070 Ti 12 GB、32 GB 内存、NVMe 固态硬盘，同图、同词、种子 42。两次都开 SAGE 和 SOL，使用 `MAGI-2-INT4-ConvRot`，关闭跨片缓存、720p 分块，未接 LoRA。

| 山院 10 秒 · 8 步 | 采样节点 | 整单含编码和保存 |
| --- | ---: | ---: |
| 原版，已开 SAGE 和 SOL | 22 分 15 秒 | 24 分 47 秒 |
| v4.0.0，另开 SM89 FP8 融合 | **18 分 10 秒** | **20 分 05 秒** |
| 耗时变化 | 缩短 18.3% | 缩短 19.0% |

两次各跑一条。只看采样更接近这次改动的效果。两次的空闲内存不同，公共矩阵缓存上限为 2.75 和 4.25 GiB，整单用时也受编码影响。[逐步耗时、运行环境和限制](docs/benchmarks.md)

## 怎么装

1. 先准备能正常运行的 Windows x64 版 ComfyUI、NVIDIA 显卡、CUDA 版 PyTorch 和匹配的 Triton。实测环境是 Python 3.12、PyTorch 2.10.0+cu130、triton-windows 3.6。
2. 从 [Releases（版本下载页）](https://github.com/Work-Fisher/WF-MAGI2/releases/latest) 下载 **WF-MAGI2-Windows-x64.zip**。解压后把 `WF-MAGI2` 整个文件夹放进 `ComfyUI/custom_nodes/`。确认能找到 `ComfyUI/custom_nodes/WF-MAGI2/__init__.py`。GitHub 的 Source code 和 Code → Download ZIP 是源码版，需另行[补齐依赖](docs/install.md#源码安装)。
3. 已有模型可直接复用。第一次下载可双击插件目录中的 `prepare_models.cmd`，选 `1` 先看体积，确认后才下载。主模型和配套文件合计约 **268 GB**，默认放在 `ComfyUI/models/magi2/`。建议放在本地 NVMe 固态硬盘。插件包不含模型权重。
4. 用原来的启动器重启 ComfyUI，刷新网页。把插件内的 `example_workflows/WF-MAGI2.json` 拖进画布，填好提示词后运行。成片默认在 `ComfyUI/output/video/WF-MAGI2/`。

[手动放模型、源码安装、给 AI 的部署说明](docs/install.md) · [完整使用说明及常见问题](docs/usage.md)

## 一个工作流怎么用

![WF-MAGI2 素材、加速和输出节点](docs/overview.png)

在左侧点框或拖入素材。每类放满后自动多出一格，不需要外接素材节点。

| 你放的素材 | 生成方式 |
| --- | --- |
| 全部留空 | 文生视频 |
| 一张图 | 用作首帧，按输出画幅居中裁切 |
| 2–9 张图 | 全部作为参考。第一张也参与参考，不锁定首帧 |
| 视频或音频 | 可与图片一起用。视频、独立音频各最多 10 段，每段 2–30 秒，每类合计最多 60 秒 |

要让人物按镜头行动，可以直接写时间和景别。比如用山院画面做首帧时，可以这样写。

> 0–2 秒，远景。午后的竹棚下，三人围坐石台，男子低头斟茶。<br>
> 2–4 秒，切中间女子的脸。她看着左边的男子，笑问“谢公子，怎的不敢抬头？”<br>
> 4–5 秒，切手部特写。茶汤快到杯沿，他突然收壶。<br>
> 5–7 秒，切右侧女子的侧脸。她抿住嘴，目光从杯子移向男子。<br>
> 7–10 秒，切回三人中景。他越过中间的女子，把茶递给右侧的客人。只留风声、人声和茶具碰撞声。

这是分镜写法示例，模型的实际切点可能有偏差。多素材时点缩略图上的 `ref_1` 等编号，可把对应标记插入提示词。

## 怎么看加速有没有生效

- **权重传输**。硬盘是总仓，内存是中转站，显存是前线。前线用着上一批，下一批已经在路上。日志里找 `nvme_dynamic`，再看 `direct reads` 和 `H2D` 是否有实际读盘和传输量。
- **SAGE 与 SOL**。两者都能用时，8 步里 SAGE 负责首尾，SOL 负责中间 6 步。看采样器下方的上次统计，本次为 `SAGE ×80 / SOL ×240`。其中一个组件不可用时可单独关掉。
- **ConvRot 融合**。在 SM89、SM120 上看每步的 `ConvRot tiles`。后面三项计数表示实际完成的计算块数，和 SAGE、SOL 次数分开。FP8 有舍入误差，同一种子的表情、动作和声音可能变化。[如何单独关闭融合](docs/usage.md#关闭本次-fp8-优化)
- **720p**。短边达到 720 像素时可手动开分块，把部分中间数据暂存在内存。它可能增加用时。12 GB 显存建议先试短片，3 秒成功不能推算 10 秒也能跑完。

## 更多视频案例

下列是这台机器在早期版本上的记录，展示不同画幅、时长和题材。点片名查看原生 20 fps 有声 MP4。

| 样片 | 画面尺寸 | 片长 | 步数 | 当时的方案 | 整单耗时 |
| --- | --- | ---: | ---: | --- | ---: |
| [街市](docs/examples/market.mp4) | 848 × 480 | 10 秒 | 8 | SAGE + SOL | 25 分 43 秒 |
| [门外有埋伏](docs/examples/ambush.mp4) | 848 × 480 | 10 秒 | 6 | SAGE + SOL | 17 分 10 秒 |
| [辞行](docs/examples/farewell-720p.mp4) | 1280 × 720 | 3 秒 | 8 | SAGE + SOL | 18 分 10 秒 |
| [断锁](docs/examples/unbound.mp4) | 704 × 400 | 15 秒 | 6 | 常规注意力 | 43 分 15 秒 |

旧版《门外有埋伏》《辞行》《断锁》当时还额外输出过插帧版，整单计时包含该环节，这里只提供原生帧率版。不同工作流的用时不能直接用来计算新版提速比例。所有样片都是 AI 生成的测试素材，已移除内嵌工作流和输入文件名。

## 反馈与来源

报错时附上显卡和显存、内存、模型格式、画面尺寸、片长、步数、控制台第一条报错和采样器统计。可用 [测试回单](测试回单.txt)，发出前遮住令牌、私人路径、素材名和提示词。

[上游 MAGI-2](https://github.com/SandAI-org/MAGI-2) · [上游 ComfyUI-MAGI2Wrapper](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper) · [第三方许可](THIRD_PARTY_LICENSES.md) · [版本改动](CHANGES.md)
