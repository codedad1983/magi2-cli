# 安装与模型准备

[回首页](../README.md) · [使用说明](usage.md) · [实测数据](benchmarks.md)

本插件为非官方修改版，免费供非商业用途。请先阅读 [许可协议及附录 1](../LICENSE) 和 [分发须知](../下载页须知.txt)，特别是第 III 节和第 V.2 节。插件、ComfyUI 和模型权重需要分别准备。

## 已经装过旧版

等队列空闲后关闭 ComfyUI。用完整包更新时，先把旧插件移到 `custom_nodes` 外备份，再放入新目录。模型、输入素材和个人工作流留在原处。检查新插件目录里同时有 `check_convrot.py`、`backend/ada_fp8.py` 和 `backend/stream.py`，重启后继续使用原工作流。需要回退时，关闭程序，移出新版，把备份放回原处。

SM120 首次使用 INT4-ConvRot 时会单独检查三项融合，无需另接节点。已经装好 Triton 的环境不要再叠装另一个发行包。请用 ComfyUI 所在环境核查 `python -m pip show triton triton-windows`。如有冲突，先确认实际使用的 Python 和匹配版本。[查看自检日志及停用方法](usage.md#查看融合加速)

## Windows 完整包

1. 先确认现有 ComfyUI 能启动，且使用 NVIDIA 显卡。带依赖版含文本编码器相关 Python 包和 SAGE、SOL 的备用 wheel，不含 Python、ComfyUI、显卡驱动、PyTorch、Triton 或模型权重。
2. 从 [Releases](https://github.com/Work-Fisher/WF-MAGI2/releases/latest) 下载 `WF-MAGI2-Windows-x64.zip`。想核对完整性，可运行 `Get-FileHash .\WF-MAGI2-Windows-x64.zip -Algorithm SHA256`，与同一版本的 `SHA256SUMS.txt` 比较。
3. 解压得到一个 `WF-MAGI2` 目录，放进 `ComfyUI\custom_nodes`。如果已有旧版，先把它移到 `custom_nodes` 外备份，避免同时加载两份。使用自己的启动器，不需要单独启动加速服务。
4. 在插件目录运行 `.\prepare_models.cmd --check`，核对当前 ComfyUI 所用 Python 的 wheel。这个选项只查本地文件。自定义虚拟环境若未被脚本识别，请改用它的 Python 运行 `fetch_wheels.py --check`。
5. 模型已放好可以跳过下载。否则双击 `prepare_models.cmd`，`1` 查看全套模型，`2` 查看参考组件。确认许可、体积和目标盘后再输入 `Y`。请为缓存、临时文件和成片另外留空间。

### 源码安装

Code → Download ZIP 和 git clone 不含 wheel。在 ComfyUI 根目录打开 PowerShell。下面的命令适用于官方 Windows 便携版的常见目录。若启动器使用虚拟环境，请把 `$py` 指向它实际启动的 Python。

~~~powershell
$py = (Resolve-Path ..\python_embeded\python.exe).Path
git clone https://github.com/Work-Fisher/WF-MAGI2.git .\custom_nodes\WF-MAGI2
Set-Location .\custom_nodes\WF-MAGI2
& $py -B fetch_wheels.py
& $py -B fetch_wheels.py --check
~~~

已有源码目录可跳过克隆。`fetch_wheels.py` 按当前解释器选包，核对 [SHA-256 清单](../vendor/wheels.json)，下载到插件内部的 `vendor` 目录。正常使用不需要运行全局 pip。无法联网时直接使用带依赖版。

## 模型怎么放

下面是本次测试机采用的目录。`.safetensors` 分片、索引和配置文件请保留下载时的文件名和层级。

~~~text
ComfyUI/
├─ custom_nodes/
│  └─ WF-MAGI2/
│     ├─ __init__.py
│     ├─ backend/
│     ├─ vendor/
│     └─ example_workflows/WF-MAGI2.json
└─ models/
   └─ magi2/
      ├─ MAGI-2-INT4-ConvRot/
      │  ├─ model.safetensors.index.json
      │  ├─ model-00001-of-00041.safetensors  …  model-00041-of-00041.safetensors
      │  └─ audio_latent_stats.safetensors
      ├─ Qwen3.5-27B-Q4_K_M.gguf
      ├─ qwen35-tokenizer/
      ├─ qwen35-vision/
      ├─ Wan2.2_VAE.pth
      ├─ turbo_vae/
      └─ ear_vae.pyt
~~~

| 用途 | 本机使用的文件 | 参考体积 |
| --- | --- | ---: |
| 主模型 | [MAGI-2-INT4-ConvRot](https://huggingface.co/mesmertech/MAGI-2-INT4-ConvRot) | 244.85 GB |
| 文本 | [Qwen3.5-27B Q4_K_M](https://huggingface.co/unsloth/Qwen3.5-27B-GGUF) 与分词文件 | 16.75 GB |
| 图像与视频参考 | Wan2.2 VAE 与 Qwen 视觉组件 | 4.98 GB |
| 画面和音频解码 | Turbo VAE、EAR VAE | 1.02 GB |

整套实测约 267.61 GB，按十进制 GB 统计，各项已四舍五入。下载脚本使用的文件组合会随选项变化。`qwen35-vision` 含有完整分词文件时可复用，未必需要单独的 `qwen35-tokenizer`。已有 W4A8 或 NVFP4 时，先看[已有模型的接入方式](usage.md)，避免重复下载。

手动确认大小时，在插件目录使用上文的 `$py`。第一条只查远端元数据，后两条按实际需要二选一。

~~~powershell
& $py download.py --format int4 --text-encoder q4_k_m --r2v --dry-run
# 全套
& $py download.py --format int4 --text-encoder q4_k_m --r2v
# 已有主模型和文本组件，只补参考组件
& $py download.py --r2v-only
~~~

## 第一次运行

- 重启 ComfyUI，刷新网页，将 `example_workflows/WF-MAGI2.json` 拖入画布。左边不放素材也能运行。请先用一张普通横图测试首帧模式。
- 显存紧张时先用 480p、原生 20 fps、3 秒。确认能出片后再改到 10 秒。时长会影响注意力加速能否启用。
- 看采样器底部的上次运行结果，再看 `output/video/WF-MAGI2` 中的 MP4。10 秒 20 fps 应为 200 帧。若想复现[性能记录](benchmarks.md)，请选择 INT4-ConvRot、8 步、双加速，不接 LoRA，关闭跨片缓存和 720p 分块。
- 提示缺节点时先在启动日志中查找 `WF-MAGI2` 和第一条导入错误。模型下拉框为空时，检查模型分片、索引和配置是否被多套了一层目录。

## 交给本机 AI 部署

将下面这段和仓库链接一起发给能操作电脑的助手。

> 请为我的现有 ComfyUI 部署 Work-Fisher/WF-MAGI2。先确认实际使用的 ComfyUI 根目录、启动器、Python 解释器、CUDA 版 PyTorch、Triton、显卡、空闲显存、内存和磁盘空间。阅读仓库 LICENSE 与下载页须知。优先复用已有模型及额外模型目录。使用Work-Fisher/WF-MAGI2 仓库最新的 Windows 插件压缩包并校验 SHA-256，或按源码方式补齐匹配的 wheel。将插件放入 custom_nodes/WF-MAGI2，旧版备份到 custom_nodes 之外。保留现有启动方式和环境，避免覆盖用户工作流、模型或系统 Python。<br>
> 列出缺失模型、下载目标和预计占用，已有授权范围内只补缺少的文件。队列空闲后重启 ComfyUI，确认节点注册和前端显示。使用随包唯一工作流测试，记录成片的分辨率、时长、帧率、音轨、各加速路径实际调用次数、采样耗时与整单耗时。任何未验证的步骤单独说明。我的本地目录、凭据、输入素材和提示词不要上传。
