# WF-MAGI2 修改说明

本项目是基于 [MAGI-2](https://github.com/SandAI-org/MAGI-2) 与 [mesmerlord/ComfyUI-MAGI2Wrapper](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/tree/21b07e123c0c3de81c5982f4e21851031812b0ef) 的非官方修改版。对照版本为 21b07e123c0c3de81c5982f4e21851031812b0ef。没有修改、分发或训练模型权重。

## v4.1.0 · SM120 兼容更新

- 为 SM120 增加 `check_convrot.py`。首次使用 INT4-ConvRot 时用独立进程检查稠密 FP8、MoE FP8 和 QK-RoPE，逐项与参考结果比对。自检崩溃、超时或运行环境不一致时沿用原路径。每台设备的结果只在本次进程中复用。
- 更新 `backend/ada_fp8.py` 和 `backend/stream.py`。成功执行的块数按显卡架构和采样步记录。SM89 保留已有计算方式，其他权重格式和显卡的选择逻辑不变。继续支持 `WF_MAGI2_ADA_FP8=0`。
- 保留按余量分配的读盘批量、缓存策略和独立的 SAGE、SOL 节点，不需要改工作流或重下模型。更新安装、检查说明和测试回单。
- SM120 已完成目标架构离线编译，未在该架构上实测整片。4070 Ti 实测记录见 [同片测试](docs/benchmarks.md)。

## v4.0.0 · 4070 Ti 实测版

- 新增 `backend/ada_fp8.py`，为 NVIDIA SM89 上的 `convrot_w4a4` 权重接入 FP8 计算。INT4 保持压缩存储，在 GPU 上按需展开。按头处理专家激活，融合分组矩阵乘、SwiGLU、旋转、路由加权和 FP32 累加中的相邻操作。
- 修改 `backend/stream.py`，将投影、稠密前馈、MoE 专家层和注意力前的 QK 归一化与位置旋转接入新路径。稠密投影兼容不足 16 行的尾块。保留原分块上限、DMD2 增量位置、SAGE 和 SOL 节点。执行成功的块数按步写入控制台。
- 新路径按架构、权重格式和算子条件启用。可设置 `WF_MAGI2_ADA_FP8=0` 关闭。激活值和归约有舍入差异，可能影响专家选择、画面与声音。当前完整同片测试使用 4070 Ti 12 GB，未据此推断整条 40 系的性能。
- 更新 `README.md`，新增 `docs/install.md`、`docs/usage.md`、`docs/benchmarks.md` 和无内嵌工作流的演示视频。保留单一示例工作流。Windows 完整包附带与 `vendor/wheels.json` 一致的预编译依赖。Git 源码不含 wheel 或模型。

## v3 外测版

- SAGE 优先复用已有版本。放宽随包备用 wheel 的 Python 和 PyTorch 版本判断，保留 CUDA 13.0、平台及实际算子检查。
- 为 MAGI-2-NVFP4 增加 Windows 直读、预取和缓存支持，保留原有计算方式与普通读取回退。
- 模型下载遇到断连和限流时自动等待重试。可选临时令牌或匿名 HTTPS 镜像，默认开启 Xet 高性能模式。
- 编码临时文件优先使用 ComfyUI 临时目录，可用 WF_MAGI2_TEMP_DIR 指定位置。
- Windows 增加 ComfyUI 进程读取统计，直读与显卡传输继续单独计量。
- LoRA 接错节点时提示连接 WF-MAGI2 的模型加载节点。

示例工作流和显存策略沿用 v2，每批直读上限仍为 32 个专家。

## v2 外测版

- 自动发现 W4A8 分片及上级目录的音频统计文件。增加按实际文件偏移读取相对缩放、通道缩放和共享码表的路径，复用解包工作区。
- 根据本次可用显存、内存、输入长度以及用户上限分配缓存。直读批量符合 256 专家分组，显存余量大时放宽专家缓存。分块仍需手动开启。
- SAGE 与 SOL 分开检查，30 系使用兼容的 FP16 注意力选项，40/50 系尝试 FP8。首组计算检查实际结果。SM75 增加实验性 FP16 采样与 FP32 文本计算。兼容范围见 README。
- 在采样器已有运行记录中补充预算、缓存命中和回退信息。

## 相对上游的已修改文件

| 文件 | 变更 |
| --- | --- |
| __init__.py、nodes.py | 独立标识和类型，前端注册，素材自动分流，编码与采样、独立加速节点、分块开关、原生视频输出 |
| backend/__init__.py、backend/media.py、backend/sampler.py | 采样时钟增加 20 fps，音画时长对齐，条件和流式采样支持 |
| backend/memory.py、backend/weights.py | 缓存预算、专家传输、可选残差卸载和节点设置 |
| backend/magi2.py、backend/text.py | 按采样输入类型处理旋转位置编码，在 SM75 上为 Qwen 层选用 FP32 |
| backend/stream.py、backend/unpack.py | 分批计算、长序列调度、可选注意力实现与 LoRA 相关适配 |
| download.py | 便携解释器导入路径、可选模型准备向导、空间检查与按缺失文件选择下载 |
| README.md、.gitignore | 改用本包说明与本地文件排除规则 |

## 新增文件

- backend/materials.py 和 web 下的 wf_magi2.js、graph.js、materials.js、controls.js、wf.css 实现按需增加的素材框、分组时长校验、参考视频逐帧读取和方向校正、音轨选择、加速计划和运行回报。
- backend/auto_accel.py、backend/nvme_io.py、backend/expert_stats.py、backend/sampling_cpu.py 实现按任务选择的传输、缓存与调度。
- backend/clip_attention.py、backend/sol_runtime.py 适配注意力。sol_runtime.py 中的 SOL 调用改编自 [Comfy-Org/comfy-kitchen](https://github.com/Comfy-Org/comfy-kitchen) 0.2.41 的 CUDA 后端，限本模型的张量布局，附 [Apache 2.0 许可](vendor/sol/LICENSE) 和 [声明](vendor/sol/NOTICE)。
- backend/dmd2.py 提供可选兼容功能。默认模板不接 LoRA。backend/finish.py 对齐帧数和音频并记录实际运行数据。
- isolated_encode.py、backend/local_runtime.py、fetch_wheels.py、vendor/wheels.json、prepare_models.cmd 提供隔离编码、依赖校验和首次安装辅助。首次展开依赖由 filelock 协调并发，文件全部写完才标记就绪，避免 Windows 用户目录跨卷重命名失败。只在显式准备依赖或模型时下载。
- example_workflows/WF-MAGI2.json 为本项目唯一示例。docs 下为使用测试素材拍摄的 ComfyUI 画布截图。另附 CHANGES.md、下载页须知.txt 与 vendor/sol 内的说明、许可和校验值。
- 本包未沿用上游的示例、基准文件与全局安装清单。保留 [LICENSE](LICENSE)、[NOTICE](NOTICE)、[原第三方声明](THIRD_PARTY_LICENSES.md) 与 [Apache 2.0](licenses/Apache-2.0.txt)。

## 完整包的预编译依赖

完整包中的 wheel 保持发行方原始字节，版本和 SHA-256 见 [清单](vendor/wheels.json)。源码目录不收录二进制。SageAttention 使用 [Windows 社区构建](https://github.com/woct0rdho/SageAttention/releases/tag/v2.2.0-windows.post6)，comfy-kitchen 使用 [PyPI 0.2.41](https://pypi.org/project/comfy-kitchen/0.2.41/#files)。文本依赖来源为各自的 PyPI 发行包，包括 gguf、hf-xet、huggingface-hub、regex、safetensors、tokenizers、transformers 和 typer。

各依赖的许可与归属见各 wheel 中的 dist-info 目录。另附 [tokenizers 项目](https://github.com/huggingface/tokenizers) 适用的 [Apache 2.0 许可](licenses/Apache-2.0.txt)。预编译依赖许可与 MAGI-2 材料许可各自适用。
