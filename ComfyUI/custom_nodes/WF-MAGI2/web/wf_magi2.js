import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { idOf } from "./graph.js";
import { materials } from "./materials.js";
import { acceleration, sampling } from "./controls.js";

const components = {
    WFMAGI2Sampler:[sampling,173,330],
    WFMAGI2SageAttention:[acceleration,46,190],
    WFMAGI2SOLAttention:[acceleration,46,190]
};
const labels = {
    swap:"缓存配置", materials:"素材", first_frame:"首帧", ref_latents:"参考编码",
    samples:"采样结果", model:"模型", video:"视频", audio:"音频", text:"提示词",
    width:"宽度", height:"高度", seconds:"时长（秒）", fps:"帧率", steps:"采样步数", seed:"种子",
    enabled:"加速", tile_720p:"720p 分块", keep_cache:"跨片缓存",
    text_encoder:"文本模型", vae:"视觉编码", audio_decoder:"声音模型", video_decoder:"视频解码",
    tile_size:"解码块大小", images:"图像", prompt:"提示词"
};
const memo=new WeakMap();
const originalCamera=new WeakMap();
function finishPanel(node, root) {
    const style=document.createElement("link");
    style.rel="stylesheet";
    style.href=new URL("./wf.css",import.meta.url).href;
    root.prepend(style);
    const header=root.querySelector("header");
    if (!header) return;
    const button=document.createElement("button");
    button.className="focus";
    button.innerHTML='<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M3 9V3h6m6 0h6v6M3 15v6h6m6 0h6v-6"/></svg>';
    const describe=(text)=>{button.title=text;button.setAttribute("aria-label",text);};
    describe("放大此节点，再点一次返回");
    button.onclick=()=>{
        const c=app.canvas, ds=c?.ds;
        if (!ds || node.graph!==c.graph) return;
        const previous=originalCamera.get(node);
        if (previous) {
            ds.scale=previous.scale;
            ds.offset[0]=previous.x;ds.offset[1]=previous.y;
            originalCamera.delete(node);
            describe("放大此节点，再点一次返回");
            button.setAttribute("aria-pressed","false");
        } else {
            originalCamera.set(node,{scale:ds.scale,x:ds.offset[0],y:ds.offset[1]});
            const r=c.canvas.getBoundingClientRect();
            const w=r.width, h=r.height;
            const zoom=Math.min(1.8, (w-94)/(node.size[0]+48), (h-206)/(node.size[1]+93));
            ds.scale=Math.max(ds.min_scale||0.12,zoom);
            ds.offset[0]=(w/2+22)/ds.scale-node.pos[0]-node.size[0]/2;
            ds.offset[1]=(h/2+32)/ds.scale-node.pos[1]-node.size[1]/2+26;
            describe("返回原视图");
            button.setAttribute("aria-pressed","true");
        }
        ds.computeVisibleArea?.();
        c.setDirty(true,true);
    };
    header.appendChild(button);
}
const colors={
    WFMAGI2ReferenceInputs:["#25495b","#192c39"],
    WFMAGI2EncodeReferences:["#25495b","#192c39"],
    WFMAGI2SageAttention:["#25514f","#1c3035"],
    WFMAGI2SOLAttention:["#4b426a","#29273d"],
    WFMAGI2Decode:["#544337","#302a29"]
};
function localize(node) {
    for(const item of [...(node.inputs||[]),...(node.outputs||[]),...(node.widgets||[])]) {
        const name=labels[item.name];
        if(name && (!item.label || item.label===item.name)) item.label=name;
    }
}
function panel(id) {
    const host=document.createElement("div");
    host.className="wf-magi2-widget";
    host.dataset.wf=id;
    const root=host.attachShadow({mode:"open"});
    for (const event of ["pointerdown","mousedown","dblclick","keydown"]) {
        host.addEventListener(event,e=>{
            if (event!=="keydown" || ["Enter"," "].includes(e.key)) e.stopPropagation();
        });
    }
    return root;
}
function install(node) {
    const id=idOf(node);
    if (!id.startsWith("WFMAGI2")) return;
    localize(node);
    const editor=node.widgets?.find(w=>w.name==="prompt")?.inputEl;
    if (id==="WFMAGI2TextEncode" && editor?.style) {
        Object.assign(editor.style,{fontFamily:'"Microsoft YaHei UI","PingFang SC",sans-serif',fontSize:"15px",lineHeight:"1.65",padding:"11px",boxSizing:"border-box"});
    }
    if (memo.has(node)) {memo.get(node)();return;}
    const shades=colors[id]||["#2e4462","#1b2a3d"];
    node.color??=shades[0];
    node.bgcolor??=shades[1];
    if(id==="WFMAGI2ReferenceInputs") {
        node.setSize?.([Math.max(node.size[0],350),Math.max(node.size[1],433)]);
        return;
    }
    if(!components[id] || typeof node.addDOMWidget!=="function") return;
    const [factory,height,width]=components[id];
    const root=panel(id), host=root.host;
    const refresh=factory(node,root);
    finishPanel(node,root);
    const w=node.addDOMWidget("wf_panel","wf_magi2",host,{
        serialize:false, hideOnZoom:false,
        getMinHeight:()=>height, getMaxHeight:()=>height,
        onDraw:()=>refresh()
    });
    w.serialize=false;
    memo.set(node,refresh);
    const min=node.computeSize?.() ?? [width,height];
    node.setSize?.([Math.max(node.size[0],width,min[0]),Math.max(node.size[1],min[1])]);
    refresh();
}

app.registerExtension({
    name:"WF.MAGI2.Canvas",
    getCustomWidgets() {
        return {WFMAGI2_FILES(node,name) {
            const root=panel("WFMAGI2ReferenceInputs");
            const widget=materials(node,root,name);
            finishPanel(node,root);
            return {widget};
        }};
    },
    // Only fit the pristine bundled template. Never recenter edited graphs or other tabs.
    beforeConfigureGraph(data) {
        if(data?.id!=="59fac966-d8cc-4b20-940b-83d87ba2462a" || data.nodes?.length!==9) return;
        const ds=data.extra?.ds;
        if(ds?.scale!==0.696 || ds.offset?.[0]!==130 || ds.offset?.[1]!==206) return;
        const rect=app.canvas?.canvas?.getBoundingClientRect();
        if(!rect || rect.width<350 || rect.height<350) return;
        // ComfyUI hides native node labels at very low zoom. On a small display
        // stack decode and save in the same column, keeping the same graph.
        const available=rect.width-139;
        let width=2427;
        const decode=data.nodes.find(n=>String(n.id)==="5");
        const save=data.nodes.find(n=>String(n.id)==="7");
        const output=data.groups?.find(g=>String(g.id)==="3");
        if (available/width < .625 && decode?.pos?.[0]===1736 && save?.pos?.[0]===2070 && output?.bounding) {
            width=2084;
            decode.pos=[1736,112];
            save.pos=[1736,460];
            output.bounding[2]=width-output.bounding[0];
        }
        const zoom=Math.min(1.12,available/width,(rect.height-218)/866);
        ds.scale=Number(Math.max(.59,zoom).toFixed(4));
        ds.offset=[Math.max(78/ ds.scale,(rect.width/2+18)/ds.scale-width/2),
                   Math.max(135/ds.scale,(rect.height/2+32)/ds.scale-433)];
    },
    nodeCreated(node) {install(node);},
    loadedGraphNode(node) {install(node);},
    afterConfigureGraph() {
        for (const node of app.graph?._nodes||[]) memo.get(node)?.();
    },
    setup() {
        api.addEventListener("executed",event=>{
            const info=event.detail?.output?.wf_magi2_run?.[0];
            if(!info)return;
            const id=event.detail.display_node ?? event.detail.node;
            const node=app.graph?.getNodeById(id);
            if(idOf(node)==="WFMAGI2Sampler") memo.get(node)?.(info);
        });
    }
});
