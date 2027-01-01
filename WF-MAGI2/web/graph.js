// WF-MAGI2 graph controls and imports into the active ComfyUI input directory.
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

export const idOf = node => node?.comfyClass || node?.type || "";
export const control = (node, name) => node?.widgets?.find(w => w.name === name);
export const value = (node, name) => control(node, name)?.value;
export const enabled = node => !!node && ![2, 4].includes(node.mode) && !!value(node, "enabled");
const socket = (node, name) => node.inputs?.findIndex(input => input.name === name) ?? -1;
export function source(node, name) {
    const i = socket(node, name);
    return i >= 0 ? node.getInputNode?.(i) : null;
}
export function dests(node, index = 0) {
    return (node.getOutputNodes?.(index) || []).filter(Boolean);
}
export function edit(node, fn) {
    const graph = node.graph;
    if (!graph || graph.getNodeById(node.id) !== node) return;
    graph.beforeChange?.(node);
    try {
        return fn(graph);
    } finally {
        graph.afterChange?.(node);
        node.setDirtyCanvas?.(true, true);
    }
}
export function assign(node, fields) {
    for (const key of Object.keys(fields)) {
        const i = socket(node, key);
        if (i >= 0 && node.inputs[i].link != null)
            throw Error("该参数由连线控制，请在上游修改。");
        if (!control(node, key)) throw Error("未找到参数 " + key);
    }
    edit(node, () => {
        for (const [key, next] of Object.entries(fields)) {
            const w = control(node, key);
            if (w.value === next) continue;
            w.value = next;
            w.callback?.call(w, next, app.canvas, node, node.pos);
        }
    });
}

export const mediaSpec = {
    image: { text: "参考图", accept: ".png,.jpg,.jpeg,.webp,.bmp,.gif" },
    video: { text: "参考视频", accept: ".mp4,.webm,.mov,.mkv,.avi,.m4v" },
    audio: { text: "参考音频", accept: ".wav,.mp3,.flac,.m4a,.ogg,.opus,.aac" }
};

export function thumbnail(name) {
    if (!name || /(^|[\\/])\.\.([\\/]|$)|:|^[\\/]/.test(name)) return "";
    const chunks = name.replace(/\s*\[input\]$/, "").split(/[\\/]/);
    const params = new URLSearchParams({
        filename: chunks.pop(), subfolder: chunks.join("/"), type: "input", preview: "webp;72"
    });
    return api.apiURL("/view?" + params);
}
async function duration(file, kind) {
    if (kind === "image") return;
    const media = document.createElement(kind);
    const url = URL.createObjectURL(file);
    try {
        media.preload = "metadata";
        const seconds = await new Promise(resolve => {
            const timeout = setTimeout(() => resolve(null), 4000);
            const done = v => { clearTimeout(timeout); resolve(v); };
            media.onloadedmetadata = () => done(media.duration);
            media.onerror = () => done(null);
            media.src = url;
        });
        if (Number.isFinite(seconds) && (seconds < 1.9 || seconds > 30.1))
            throw Error("这段素材是 " + seconds.toFixed(2) + " 秒，请选 2–30 秒的片段。");
        return Number.isFinite(seconds) ? seconds : 0;
    } finally {
        media.removeAttribute("src");
        media.load();
        URL.revokeObjectURL(url);
    }
}
const clipSeconds=new Map();
export async function importFiles(node, kind, files, status, retained=[]) {
    const graph=node.graph;
    const active=()=>graph && node.graph===graph && graph.getNodeById(node.id)===node && app.canvas?.graph===graph;
    const durations=[];
    let seconds=retained.reduce((sum,name)=>sum+(clipSeconds.get(name)||0),0);
    for (const file of files) {
        if (!file.size || !mediaSpec[kind].accept.split(",").some(ext => file.name.toLowerCase().endsWith(ext)))
            throw Error("文件为空或类型不符，请选择 " + mediaSpec[kind].accept);
        const length=await duration(file, kind) || 0;
        durations.push(length);
        seconds+=length;
        if(seconds>60.1)throw Error(mediaSpec[kind].text+"合计最多 60 秒，请删减后再试。");
    }
    const names = [];
    for (const file of files) {
        if (!active()) throw Error("画布已切换，已停止连接。");
        status("正在导入 " + (names.length+1) + " / " + files.length);
        const data = new FormData();
        data.append("image", file, file.name);
        data.append("type", "input");
        data.append("overwrite", "false");
        const response = await api.fetchApi("/upload/image", { method: "POST", body: data });
        if (!response.ok) throw Error("导入失败（" + response.status + "），请检查文件大小和 ComfyUI 权限。");
        const result = await response.json();
        if (!result.name || result.type !== "input") throw Error("ComfyUI 未返回可用的素材名。");
        const name=result.subfolder ? result.subfolder + "/" + result.name : result.name;
        if(durations[names.length])clipSeconds.set(name,durations[names.length]);
        names.push(name);
    }
    if (!active()) throw Error("画布已切换，已停止添加素材。");
    return names;
}
