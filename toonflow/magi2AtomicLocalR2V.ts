/**
 * Toonflow 自定义媒体供应商：本地 CLI · MAGI-2 图生视频 / 多参考生视频（Atomic）
 *
 * 不依赖 ComfyUI 服务：通过 this.tool.terminal 调用项目目录下的 MAGI-2 独立 CLI 脚本
 * C:/Users/codedad/Documents/magi-2/cli_atomic.py（解释器：C:/Users/codedad/Documents/magi-2/python/python.exe），
 * 权重由 CLI 自动从项目 models/magi-2 目录加载。
 *
 * - terminal 的 cwd 为 Toonflow 当前工作区，CLI 把视频写到工作区内的 assets/generated 目录；
 *   供应商读取后转成二进制返回，Toonflow 会保存到工作区并写入节点的视频输出。
 * - 首帧（firstFrame）写入 assets/generated/refs 后以 --image 传入；参考图 images、参考视频 videos、
 *   参考音频 audios 先经 stdin 以 base64 写入 assets/generated/refs，再分别以 --ref-image /
 *   --ref-video / --ref-audio 传入。
 * - 提示词经 stdin 以 base64 写入 assets/generated/magi2_<stamp>.txt，以 --prompt-file 传入，
 *   避免长中文提示词走命令行编码/长度限制；提示词可直接使用 MAGI-2 槽位标记 ref_N / figure_N / video_N / audio_N。
 * - 不论成功或失败，finally 都会清理临时参考素材、提示词文件与 CLI 输出的视频原文件
 *   （Toonflow 保存的副本由宿主管理，不在清理范围内）。
 * - MAGI-2 联合生成画面与音轨，输出 H.264 + AAC 立体声 MP4。
 */

type MediaInput =
  | { type: "url"; url: string; mimeType?: string; name?: string }
  | { type: "base64"; data: string; mimeType: string; name?: string }
  | { type: "binary"; data: Uint8Array; mimeType: string; name?: string };

type MediaAsset = MediaInput & { mediaType: "image" | "video" | "audio" };

type ProviderTaskValue = null | boolean | number | string | ProviderTaskValue[] | { [key: string]: ProviderTaskValue };
type ProviderTaskData = { [key: string]: ProviderTaskValue };

type VideoRequest = {
  model: string;
  prompt: string;
  mode?: unknown;
  images?: MediaInput[];
  videos?: MediaInput[];
  audios?: MediaInput[];
  firstFrame?: MediaInput;
  lastFrame?: MediaInput;
  duration?: number;
  ratio?: string;
  resolution?: string;
  generateAudio?: boolean;
  watermark?: boolean;
  other?: Record<string, unknown>;
};

type TerminalOptions = {
  cwd?: string;
  env?: Record<string, string>;
  stdin?: string;
  timeout?: number;
};

type TerminalResult = {
  exitCode: number;
  stdout: string;
  stderr: string;
};

type FetchResponse = {
  ok: boolean;
  status: number;
  arrayBuffer(): Promise<ArrayBuffer>;
};

type Context = {
  config: Record<string, unknown>;
  signal?: AbortSignal;
  saveTaskData?: (data: ProviderTaskData) => Promise<void>;
  tool: {
    terminal: (command: string[], options?: TerminalOptions) => Promise<TerminalResult>;
    fetch?: (input: string, init?: { method?: string; signal?: AbortSignal }) => Promise<FetchResponse>;
    errorMessage?: (error: unknown) => string;
  };
};

/** 项目目录与便携 Python 解释器（项目根目录下的 ./python）。 */
const PROJECT_DIR = "C:/Users/codedad/Documents/magi-2";
const PYTHON_EXE = PROJECT_DIR + "/python/python.exe";
/** MAGI-2 独立 CLI 脚本。 */
const CLI_SCRIPT = PROJECT_DIR + "/cli_atomic.py";
/** 相对 Toonflow 工作区的输出目录（terminal 的 cwd 即工作区根目录）。 */
const OUTPUT_DIR = "assets/generated";
/** 相对工作区的临时参考素材目录。 */
const REF_DIR = "assets/generated/refs";
/** 读取生成文件并输出 Base64（stdout 上限 64MB，5~10 秒 1080p MP4 足够）。 */
const BASE64_SNIPPET = "import base64,sys;sys.stdout.write(base64.b64encode(open(sys.argv[1],'rb').read()).decode())";
/** 从 stdin 读取 Base64 并写入指定文件（自动创建父目录）。 */
const WRITE_FILE_SNIPPET =
  "import base64,os,sys;p=sys.argv[1];d=os.path.dirname(p);d and os.makedirs(d,exist_ok=True);open(p,'wb').write(base64.b64decode(sys.stdin.read()))";
/** 删除临时文件（忽略不存在）。 */
const REMOVE_FILES_SNIPPET = "import os,sys\nfor p in sys.argv[1:]:\n    try: os.remove(p)\n    except OSError: pass";
const PYTHON_ENV: Record<string, string> = { PYTHONUTF8: "1", PYTHONIOENCODING: "utf-8" };

const RATIOS: string[] = ["16:9", "9:16", "4:3", "3:4", "1:1", "21:9"];
/** metadata 中展示的常用时长档位；CLI --seconds 实际支持 (0, 30] 内任意整数秒。 */
const DURATIONS: number[] = [1, 2, 3, 4, 5, 6, 8, 10, 15, 20, 30];
const RESOLUTIONS: string[] = ["352p", "540p", "720p"];
const DEFAULT_RATIO = "16:9";
const DEFAULT_DURATION = 5;
const DEFAULT_RESOLUTION = "352p";
const DEFAULT_STEPS = 8;
const MAX_REF_IMAGES = 50;
const MAX_REF_VIDEOS = 10;
const MAX_REF_AUDIOS = 10;

const EXT_BY_KIND: Record<MediaKind, Record<string, string>> = {
  image: {
    "image/png": "png",
    "image/jpeg": "jpg",
    "image/jpg": "jpg",
    "image/webp": "webp",
    "image/bmp": "bmp",
  },
  video: {
    "video/mp4": "mp4",
    "video/webm": "webm",
    "video/quicktime": "mov",
    "video/x-matroska": "mkv",
    "video/avi": "avi",
  },
  audio: {
    "audio/wav": "wav",
    "audio/x-wav": "wav",
    "audio/wave": "wav",
    "audio/mpeg": "mp3",
    "audio/mp3": "mp3",
    "audio/flac": "flac",
    "audio/x-flac": "flac",
    "audio/ogg": "ogg",
    "audio/mp4": "m4a",
    "audio/x-m4a": "m4a",
    "audio/aac": "aac",
  },
};
const DEFAULT_EXT: Record<MediaKind, string> = { image: "png", video: "mp4", audio: "wav" };

/** 首次加载权重 + 去噪 + 解码，长视频耗时较长，给足 1 小时。 */
const GENERATE_TIMEOUT_MS = 60 * 60 * 1000;
const IO_TIMEOUT_MS = 2 * 60 * 1000;
const FETCH_TIMEOUT_MS = 2 * 60 * 1000;

type MediaKind = "image" | "video" | "audio";

function taskFailed(message: string): Error {
  return Object.assign(new Error(message), { code: "MEDIA_TASK_FAILED" });
}

function tail(text: string, max: number): string {
  const oneLine = String(text ?? "").replace(/\s+/g, " ").trim();
  return oneLine.length > max ? "…" + oneLine.slice(-max) : oneLine;
}

function validateMediaShape(input: MediaInput, label: string): void {
  if (!input || typeof input !== "object") throw new Error(label + "数据格式不正确。");
  const raw = input as { type?: unknown; data?: unknown; url?: unknown };
  if (raw.type === "binary" && !(raw.data instanceof Uint8Array)) throw new Error(label + "数据格式不正确。");
  if (raw.type === "base64" && (typeof raw.data !== "string" || !raw.data)) throw new Error(label + "数据格式不正确。");
  if (raw.type === "url" && (typeof raw.url !== "string" || !raw.url || !URL.canParse(raw.url))) throw new Error(label + "地址无效。");
  if (raw.type !== "binary" && raw.type !== "base64" && raw.type !== "url") {
    throw new Error(label + "类型不受支持：" + String(raw.type));
  }
}

function optNumber(value: unknown, name: string): number | undefined {
  if (value === undefined || value === null || value === "") return undefined;
  const num = typeof value === "number" ? value : Number(String(value).trim());
  if (!Number.isFinite(num)) throw new Error("other." + name + " 需为数值。");
  return num;
}

function validateVideoRequest(request: VideoRequest): {
  prompt: string;
  ratio: string;
  seconds: number;
  resolution: string;
  steps: number;
  seed: number | undefined;
  fps: number | undefined;
  firstFrame: MediaInput | undefined;
  images: MediaInput[];
  videos: MediaInput[];
  audios: MediaInput[];
} {
  if (request.model !== "magi2AtomicR2V") throw new Error("不支持的模型：" + String(request.model));
  if (typeof request.prompt !== "string" || !request.prompt.trim()) throw new Error("请填写视频提示词");

  const firstFrame = request.firstFrame;
  const images = request.images ?? [];
  const videos = request.videos ?? [];
  const audios = request.audios ?? [];
  if (firstFrame) validateMediaShape(firstFrame, "首帧");
  for (const image of images) validateMediaShape(image, "参考图");
  for (const video of videos) validateMediaShape(video, "参考视频");
  for (const audio of audios) validateMediaShape(audio, "参考音频");
  if (request.lastFrame) throw new Error("该供应商不支持尾帧（lastFrame），请使用首帧 firstFrame 或参考素材。");
  if (images.length > MAX_REF_IMAGES) throw new Error("参考图最多 " + MAX_REF_IMAGES + " 张，当前为 " + images.length + " 张。");
  if (videos.length > MAX_REF_VIDEOS) throw new Error("参考视频最多 " + MAX_REF_VIDEOS + " 段，当前为 " + videos.length + " 段。");
  if (audios.length > MAX_REF_AUDIOS) throw new Error("参考音频最多 " + MAX_REF_AUDIOS + " 条，当前为 " + audios.length + " 条。");
  if (!firstFrame && !images.length && !videos.length && !audios.length) {
    throw new Error("MAGI-2 需要首帧（firstFrame）或至少一个参考素材（images / videos / audios）。");
  }
  if (request.generateAudio === false) {
    throw new Error("MAGI-2 固定联合生成带音轨的视频（画面与声音同时生成），不支持关闭声音。");
  }
  if (request.watermark) throw new Error("该供应商没有水印开关。");

  const seconds = request.duration ?? DEFAULT_DURATION;
  if (!Number.isInteger(seconds) || seconds < 1 || seconds > 30) {
    throw new Error("时长需为 1~30 的整数秒，当前为 " + String(seconds) + " 秒。");
  }
  const ratio = request.ratio ?? DEFAULT_RATIO;
  if (!RATIOS.includes(ratio)) {
    throw new Error("该模型只支持这些画面比例：" + RATIOS.join("、") + "。");
  }
  const resolution = request.resolution ?? DEFAULT_RESOLUTION;
  if (!RESOLUTIONS.includes(resolution)) {
    throw new Error("该模型只支持这些分辨率档位：" + RESOLUTIONS.join("、") + "。");
  }

  const other = request.other ?? {};
  const allowedOther = ["steps", "seed", "fps"];
  for (const key of Object.keys(other)) {
    if (!allowedOther.includes(key)) {
      throw new Error("该供应商不支持额外参数：" + key + "（可用：" + allowedOther.join("、") + "）。");
    }
  }
  let steps = DEFAULT_STEPS;
  const otherSteps = optNumber(other.steps, "steps");
  if (otherSteps !== undefined) {
    if (!Number.isInteger(otherSteps) || otherSteps < 1 || otherSteps > 100) {
      throw new Error("other.steps 需为 1~100 的整数。");
    }
    steps = otherSteps;
  }
  let seed: number | undefined;
  const otherSeed = optNumber(other.seed, "seed");
  if (otherSeed !== undefined) {
    if (!Number.isInteger(otherSeed)) throw new Error("other.seed 需为整数。");
    seed = otherSeed;
  }
  let fps: number | undefined;
  const otherFps = optNumber(other.fps, "fps");
  if (otherFps !== undefined) {
    if (otherFps !== 12.5 && otherFps !== 25) throw new Error("other.fps 仅支持 12.5 或 25。");
    fps = otherFps;
  }

  return { prompt: request.prompt.trim(), ratio, seconds, resolution, steps, seed, fps, firstFrame, images, videos, audios };
}

async function runTerminal(ctx: Context, command: string[], options: TerminalOptions): Promise<TerminalResult> {
  try {
    return await ctx.tool.terminal(command, options);
  } catch (error) {
    ctx.signal?.throwIfAborted();
    const detail = String((error as Error)?.message ?? error);
    throw new Error("调用本机 Python 失败：" + detail);
  }
}

function extForMime(kind: MediaKind, mimeType: string): string {
  const mime = String(mimeType || "").toLowerCase().split(";")[0].trim();
  return EXT_BY_KIND[kind][mime] ?? DEFAULT_EXT[kind];
}

function mediaLabel(kind: MediaKind): string {
  return kind === "image" ? "图片/首帧" : kind === "video" ? "参考视频" : "参考音频";
}

async function mediaToBase64(ctx: Context, input: MediaInput, kind: MediaKind): Promise<{ base64: string; ext: string }> {
  const label = mediaLabel(kind);
  if (input.type === "binary") {
    if (!input.data?.length) throw new Error(label + "内容为空。");
    return { base64: Buffer.from(input.data).toString("base64"), ext: extForMime(kind, input.mimeType || "") };
  }
  if (input.type === "base64") {
    const raw = String(input.data ?? "").replace(/^data:[^;]+;base64,/, "").trim();
    if (!raw) throw new Error(label + "内容为空。");
    return { base64: raw, ext: extForMime(kind, input.mimeType || "") };
  }
  if (!input.url || !URL.canParse(input.url)) throw new Error(label + "地址无效。");
  const parsed = new URL(input.url);
  if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
    throw new Error(label + "地址必须是 http(s) 链接：" + input.url);
  }
  if (!ctx.tool.fetch) throw new Error("当前宿主不支持下载" + label + "链接，请改用上传素材。");
  const signal = combineSignal(ctx.signal, FETCH_TIMEOUT_MS);
  let response: FetchResponse;
  try {
    response = await ctx.tool.fetch(input.url, { method: "GET", signal });
  } catch (error) {
    ctx.signal?.throwIfAborted();
    throw new Error("下载" + label + "失败：" + String((error as Error)?.message ?? error));
  }
  if (!response.ok) throw new Error("下载" + label + "失败，HTTP " + response.status);
  const bytes = await response.arrayBuffer();
  if (!bytes.byteLength) throw new Error(label + "内容为空。");
  return { base64: Buffer.from(bytes).toString("base64"), ext: extForMime(kind, input.mimeType || "") };
}

function combineSignal(signal: AbortSignal | undefined, timeoutMs: number): AbortSignal {
  const timeoutSignal = AbortSignal.timeout(timeoutMs);
  return signal ? AbortSignal.any([signal, timeoutSignal]) : timeoutSignal;
}

async function writeBase64File(ctx: Context, relPath: string, base64: string, label: string): Promise<void> {
  const written = await runTerminal(ctx, [PYTHON_EXE, "-c", WRITE_FILE_SNIPPET, relPath], {
    cwd: ".",
    env: PYTHON_ENV,
    stdin: base64,
    timeout: IO_TIMEOUT_MS,
  });
  if (written.exitCode !== 0) {
    throw taskFailed("写入" + label + "失败：" + (tail(written.stderr, 300) || relPath));
  }
}

export default {
  id: "magi2AtomicLocalR2V",
  label: "本地 CLI · MAGI-2 图生视频 / 多参考生视频（Atomic）",
  version: "1.0.0",
  readme: "# 本地 CLI · MAGI-2 图生视频 / 多参考生视频（Atomic）\n\n通过项目根目录下的独立命令行脚本 `cli_atomic.py` 调用 MAGI-2（不启动、不调用 ComfyUI 服务）。\n\n- CLI：`C:/Users/codedad/Documents/magi-2/cli_atomic.py`；解释器：`C:/Users/codedad/Documents/magi-2/python/python.exe`。\n- 权重目录：`C:/Users/codedad/Documents/magi-2/models/magi-2`（由 CLI 自动发现）。\n- 后端说明：上游 ComfyUI-MAGI2-Atomic 后端：本推广显式传 8 步；显存/内存缓存由上游 cache_plan 自动计算，支持 R2V 图/视频/音频参考。\n- 输入模式：首帧 `firstFrame`（`--image`，I2V）或多参考素材：参考图 `images`（`--ref-image`，最多 50 张）、参考视频 `videos`（`--ref-video`，最多 10 段）、参考音频 `audios`（`--ref-audio`，最多 10 条）；至少提供首帧或一个参考素材；不支持尾帧 `lastFrame`。\n- 时长：1~30 秒的整数秒（`--seconds`，默认 5 秒；metadata 列出常用档位：1、2、3、4、5、6、8、10、15、20、30）。\n- 分辨率档位：`352p`、`540p`、`720p`（`--preset`，默认 `352p`）；画幅：`16:9`、`9:16`、`4:3`、`3:4`、`1:1`、`21:9`（`--aspect-ratio`，默认 `16:9`）。\n- 默认去噪 8 步（`--steps`），可用 `other.steps`（1~100）覆盖；`other.seed` 指定随机种子，`other.fps` 可选 `12.5` / `25`；其它 `other` 键会被拒绝。\n- 画面与音轨联合生成：固定输出 H.264 + AAC 立体声 MP4，不支持 `generateAudio=false` 与 `watermark`。\n- 提示词可直接使用 MAGI-2 的槽位标记：`ref_N`（按参考素材顺序编号）、`figure_N`（参考图）、`video_N`（参考视频）、`audio_N`（参考音频）；参考素材按 `images` → `videos` → `audios` 的顺序传入 CLI。\n- 参考素材写入工作区 `assets/generated/refs/`，提示词写入 `assets/generated/magi2_<stamp>.txt` 并以 `--prompt-file` 传入；生成结束（无论成功或失败）都会清理临时素材、提示词与 CLI 输出的视频原文件。\n- 备注：CLI 的 LoRA / `--guide-audio` / 采样器等高级参数未映射到 Toonflow 标准请求字段；需要时可直接调用 CLI。",
  rules: [],
  models: [
    {
      id: "magi2AtomicR2V",
      label: "MAGI-2 图生视频 / 多参考生视频（Atomic CLI · ComfyUI-MAGI2-Atomic）",
      type: "video",
      // 首帧模式（首帧可选、尾帧不支持）+ 多参考素材上限：图 50 / 视频 10 / 音频 10。
      mode: ["endFrameOptional", ["imageReference:50", "videoReference:10", "audioReference:10"]],
      audio: true,
      durationResolutionMap: [
        {
          duration: [1, 2, 3, 4, 5, 6, 8, 10, 15, 20, 30],
          resolution: ["352p", "540p", "720p"],
          ratio: ["16:9", "9:16", "4:3", "3:4", "1:1", "21:9"],
        },
      ],
    },
  ],

  async generateVideo(this: Context, request: VideoRequest): Promise<MediaAsset[]> {
    this.signal?.throwIfAborted();
    const v = validateVideoRequest(request);

    const stamp = Date.now().toString(36) + "_" + Math.random().toString(36).slice(2, 8);
    const refPaths: string[] = [];
    const promptPaths: string[] = [];
    const generatedPaths: string[] = [];
    let firstFrameRel: string | null = null;
    const imagePaths: string[] = [];
    const videoPaths: string[] = [];
    const audioPaths: string[] = [];
    try {
      // 1) 把首帧 / 参考图 / 参考视频 / 参考音频写入工作区内的临时文件
      if (v.firstFrame) {
        this.signal?.throwIfAborted();
        const { base64, ext } = await mediaToBase64(this, v.firstFrame, "image");
        firstFrameRel = REF_DIR + "/magi2_" + stamp + "_first." + ext;
        await writeBase64File(this, firstFrameRel, base64, "首帧");
        refPaths.push(firstFrameRel);
      }
      for (let i = 0; i < v.images.length; i++) {
        this.signal?.throwIfAborted();
        const { base64, ext } = await mediaToBase64(this, v.images[i], "image");
        const relPath = REF_DIR + "/magi2_" + stamp + "_img" + i + "." + ext;
        await writeBase64File(this, relPath, base64, "参考图");
        refPaths.push(relPath);
        imagePaths.push(relPath);
      }
      for (let i = 0; i < v.videos.length; i++) {
        this.signal?.throwIfAborted();
        const { base64, ext } = await mediaToBase64(this, v.videos[i], "video");
        const relPath = REF_DIR + "/magi2_" + stamp + "_vid" + i + "." + ext;
        await writeBase64File(this, relPath, base64, "参考视频");
        refPaths.push(relPath);
        videoPaths.push(relPath);
      }
      for (let i = 0; i < v.audios.length; i++) {
        this.signal?.throwIfAborted();
        const { base64, ext } = await mediaToBase64(this, v.audios[i], "audio");
        const relPath = REF_DIR + "/magi2_" + stamp + "_aud" + i + "." + ext;
        await writeBase64File(this, relPath, base64, "参考音频");
        refPaths.push(relPath);
        audioPaths.push(relPath);
      }

      // 2) 把提示词以 base64 写入工作区内的临时文件，以 --prompt-file 传给 CLI（避免长中文提示词走命令行）
      const promptRelPath = OUTPUT_DIR + "/magi2_" + stamp + ".txt";
      await writeBase64File(this, promptRelPath, Buffer.from(v.prompt, "utf8").toString("base64"), "提示词文件");
      promptPaths.push(promptRelPath);

      // 3) 调用 MAGI-2 独立 CLI 生成视频
      const outputRelPath = OUTPUT_DIR + "/magi2_atomic_" + stamp + ".mp4";
      generatedPaths.push(outputRelPath);
      const command = [
        PYTHON_EXE,
        CLI_SCRIPT,
        "--prompt-file",
        promptRelPath,
        "--output",
        outputRelPath,
        "--preset",
        v.resolution,
        "--aspect-ratio",
        v.ratio,
        "--seconds",
        String(v.seconds),
        "--steps",
        String(v.steps),
      ];
      if (v.fps !== undefined) command.push("--fps", String(v.fps));
      if (v.seed !== undefined) command.push("--seed", String(v.seed));
      if (firstFrameRel) command.push("--image", firstFrameRel);
      for (const relPath of imagePaths) command.push("--ref-image", relPath);
      for (const relPath of videoPaths) command.push("--ref-video", relPath);
      for (const relPath of audioPaths) command.push("--ref-audio", relPath);

      const result = await runTerminal(this, command, {
        cwd: ".",
        env: PYTHON_ENV,
        timeout: GENERATE_TIMEOUT_MS,
      });
      if (result.exitCode !== 0) {
        const reason = tail(result.stderr, 600) || tail(result.stdout, 600) || "未知错误";
        throw taskFailed("MAGI-2 生成失败：" + reason);
      }

      // 4) 读取生成视频并转成二进制返回
      this.signal?.throwIfAborted();
      const encoded = await runTerminal(this, [PYTHON_EXE, "-c", BASE64_SNIPPET, outputRelPath], {
        cwd: ".",
        env: PYTHON_ENV,
        timeout: IO_TIMEOUT_MS,
      });
      if (encoded.exitCode !== 0) {
        throw taskFailed("读取生成视频失败：" + (tail(encoded.stderr, 300) || outputRelPath));
      }
      const base64 = String(encoded.stdout ?? "").trim();
      if (!base64) throw taskFailed("读取生成视频失败：内容为空（" + outputRelPath + "）");
      const buffer = Buffer.from(base64, "base64");
      if (!buffer.byteLength) throw taskFailed("读取生成视频失败：解码后为空（" + outputRelPath + "）");

      return [
        {
          mediaType: "video",
          type: "binary",
          data: new Uint8Array(buffer),
          mimeType: "video/mp4",
          name: "magi2_atomic_" + stamp + ".mp4",
        },
      ];
    } finally {
      // 5) 清理临时素材、提示词文件与 CLI 输出的视频原文件（尽力而为，不影响生成结果，成功失败都清理）
      const cleanupPaths = [...refPaths, ...promptPaths, ...generatedPaths];
      if (cleanupPaths.length) {
        try {
          await this.tool.terminal([PYTHON_EXE, "-c", REMOVE_FILES_SNIPPET, ...cleanupPaths], {
            cwd: ".",
            env: PYTHON_ENV,
            timeout: IO_TIMEOUT_MS,
          });
        } catch {
          /* 忽略清理失败 */
        }
      }
    }
  },
};
