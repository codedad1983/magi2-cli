# SOL 备用组件 · Windows x64

这里是 [comfy-kitchen 0.2.41 的 PyPI 原始发行包](https://pypi.org/project/comfy-kitchen/0.2.41/#files)。WF-MAGI2 完整包已包含这三个 wheel。无需再次安装，无需在系统 Python 中运行 pip。

| 标准 CPython | 原始文件 | 体积 |
| --- | --- | --- |
| 3.10 | [comfy_kitchen-0.2.41-cp310-cp310-win_amd64.whl](https://files.pythonhosted.org/packages/82/b7/7997d5f05575e0ee16b6fa00b2b6b32be92bbc907cb2354b6929a5149048/comfy_kitchen-0.2.41-cp310-cp310-win_amd64.whl) | 65.28 MB |
| 3.11 | [comfy_kitchen-0.2.41-cp311-cp311-win_amd64.whl](https://files.pythonhosted.org/packages/af/6a/4a7ac7763c18693ad2677da60007d577954d0ac03f7c523d9e2aebe8db7a/comfy_kitchen-0.2.41-cp311-cp311-win_amd64.whl) | 65.28 MB |
| 3.12 / 3.13 / 3.14 | [comfy_kitchen-0.2.41-cp312-abi3-win_amd64.whl](https://files.pythonhosted.org/packages/f6/c0/403dd5e44158a0def758c20850f80200ebc39ff702d177493b96e4d480bf/comfy_kitchen-0.2.41-cp312-abi3-win_amd64.whl) | 65.28 MB |

3.12 的 abi3 包由插件用于 3.12 至 3.14。标签匹配只涉及 Python 二进制接口，仍需兼容的显卡、CUDA 与 PyTorch。插件按 CUDA 计算能力和实际算子选择 SOL。RTX 30、40、50 系会尝试匹配，20 系走常规注意力。可随时关闭或旁路 SOL，不影响基础传输和调度。

仅有源码时，在插件根目录运行 python fetch_wheels.py 自动获取当前环境所需的 wheel，或将匹配的文件放入 vendor/sol。可用 python fetch_wheels.py --check 一次校验所需依赖。

原包校验值见 [SHA256SUMS.txt](SHA256SUMS.txt)。保留 [LICENSE](LICENSE) 和 [NOTICE](NOTICE)。
