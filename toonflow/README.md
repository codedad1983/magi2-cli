# MAGI-2 Toonflow 自定义媒体供应商

本目录提供 4 个 Toonflow 自定义视频供应商，分别包装项目根目录下的 4 个 MAGI-2 独立 CLI（不启动、不调用 ComfyUI 服务）：

| 文件 / Provider ID | CLI 脚本 | 模型 ID | 上游后端 |
|---|---|---|---|
| `magi2AlissonLocalR2V.ts` | `cli_alisson.py` | `magi2AlissonR2V` | MAGI-2-ComfyUI（Alisson） |
| `magi2AtomicLocalR2V.ts` | `cli_atomic.py` | `magi2AtomicR2V` | ComfyUI-MAGI2-Atomic |
| `magi2FeihouLocalR2V.ts` | `cli_feihou.py` | `magi2FeihouR2V` | ComfyUI-FeiHou-Easy-MAGI2 |
| `magi2MamadLocalR2V.ts` | `cli_mamad.py` | `magi2MamadR2V` | ComfyUI-MAGI2-Mamad |

## 使用

1. 将需要的 `.ts` 文件放入 Toonflow 的自定义供应商目录（与现有 `pikaH3FlexLocalR2V.ts` 等文件同一目录）。
2. 供应商内已写死当前项目路径（`C:/Users/codedad/Documents/magi-2`）：

   ```ts
   const PROJECT_DIR = "C:/Users/codedad/Documents/magi-2";
   const PYTHON_EXE = PROJECT_DIR + "/python/python.exe";
   const CLI_SCRIPT = PROJECT_DIR + "/cli_alisson.py"; // 各文件对应自己的 CLI
   ```

   如果项目目录移动，修改每个文件开头的 `PROJECT_DIR` 即可；权重仍由 CLI 自动从 `<项目>/models/magi-2` 发现，无需额外配置。
3. 供应商文件不使用任何 `import`，直接通过 `this.tool.terminal` 调用本机 Python 与 CLI（Toonflow 桌面端能力，安装/保存源码时会提示确认）。

## 请求字段映射

| Toonflow `VideoRequest` | CLI 参数 / 行为 |
|---|---|
| `model` | 必须是对应文件的模型 ID（见上表） |
| `prompt` | 以 Base64 写入工作区 `assets/generated/magi2_<stamp>.txt`，再以 `--prompt-file` 传入（避免长中文/特殊字符走命令行）；提示词可用 MAGI-2 槽位标记 `ref_N` / `figure_N` / `video_N` / `audio_N` |
| `firstFrame` | 写入工作区 `assets/generated/refs/` 后传 `--image`（I2V 首帧） |
| `images` | 最多 50 张，逐个传 `--ref-image` |
| `videos` | 最多 10 段，逐个传 `--ref-video`（默认带入视频自带音轨） |
| `audios` | 最多 10 条，逐个传 `--ref-audio` |
| `duration` | `--seconds`：1~30 的整数秒，默认 `5`；metadata 列出常用档位 1/2/3/4/5/6/8/10/15/20/30 |
| `ratio` | `--aspect-ratio`：`16:9`、`9:16`、`4:3`、`3:4`、`1:1`、`21:9`，默认 `16:9` |
| `resolution` | `--preset`：`352p`、`540p`、`720p`，默认 `352p` |
| `other.steps` | `--steps`：1~100，默认 `8`（四个供应商统一显式传 8 步） |
| `other.seed` | `--seed`：整数；不传时由 CLI 每次随机生成 |
| `other.fps` | `--fps`：`12.5` 或 `25`；不传时 CLI 默认 `12.5` |
| `other` 其它键 | 明确报错拒绝 |

- 至少需要 `firstFrame`、`images`、`videos`、`audios` 之一；全部为空会报错（不提供纯 T2V）。
- 不支持 `lastFrame`、`watermark`，也不支持 `generateAudio=false`（MAGI-2 固定联合生成画面与音轨）；传入会明确报错。
- 输出的 MP4 为 H.264 + AAC 立体声，写入工作区 `assets/generated/` 后由供应商读取并转成二进制返回给 Toonflow。
- 参考素材、提示词临时文件与 CLI 输出的视频原文件都会在 `finally` 中清理（无论成功失败）；Toonflow 保存的副本不受影响。
- 时长较长/步数较多时生成很慢，供应商超时设为 1 小时；CLI 内部显存/内存/NVMe 分层由各自上游自动处理。

## 元数据

每个供应商声明：

```ts
mode: ["endFrameOptional", ["imageReference:50", "videoReference:10", "audioReference:10"]]
audio: true
durationResolutionMap: [{
  duration: [1, 2, 3, 4, 5, 6, 8, 10, 15, 20, 30],
  resolution: ["352p", "540p", "720p"],
  ratio: ["16:9", "9:16", "4:3", "3:4", "1:1", "21:9"],
}]
```

`endFrameOptional` 对应首帧 I2V（本供应商不支持尾帧，因此只允许只给首帧）；参考模式上限为图 50 / 视频 10 / 音频 10，与 CLI / 上游限制一致。

## 限制

- Toonflow 标准 `VideoRequest` 没有映射 CLI 的 LoRA、`--guide-audio`、`--sampler`、`--scheduler`、`--cache-mode`、`--tiling`、`--model-root` 等高级参数；需要时请直接调用对应 `cli_*.py`。
