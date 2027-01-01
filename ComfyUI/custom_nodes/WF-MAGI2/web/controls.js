import { idOf, source, dests, value, assign, enabled } from "./graph.js";

const sage="WFMAGI2SageAttention", sol="WFMAGI2SOLAttention";
const samples=["WFMAGI2Sampler","WFMAGI2StagedSampler"];
const isSample=n=>samples.includes(idOf(n));
const linked=n=>[sage,sol,"WFMAGI2DMD2LoRA"].includes(idOf(n));

function findSampler(node) {
    let next=node;
    for (let i=0; i<10 && next; i++) {
        if (isSample(next)) return next;
        const list=dests(next).filter(n=>isSample(n) || linked(n));
        if (list.length!==1) return null;
        next=list[0];
    }
    return null;
}

function graphProfile(node) {
    let prev=source(node,"model"), useSage=false, useSol=false, reason="";
    for (let i=0; i<10 && prev; i++) {
        const id=idOf(prev);
        if (id===sage && enabled(prev)) useSage=true;
        if (id===sol && enabled(prev)) useSol=true;
        if (id==="WFMAGI2DMD2LoRA" && ![2,4].includes(prev.mode)) reason="LoRA 使用常规注意力";
        if (id==="WFMAGI2ModelLoader" && value(prev,"keep_cache")) reason="跨片缓存使用常规注意力";
        prev=source(prev,"model");
    }
    const override=value(node,"attention_mode");
    if (override && override!=="nodes") reason="高级采样器指定 " + override;
    return {useSage,useSol,reason};
}

export function acceleration(node,root) {
    root.innerHTML='<section class="plan"><div class="cells"></div><p></p></section>';
    const line=root.querySelector(".cells"), desc=root.querySelector("p");
    const isSage=idOf(node)===sage;
    line.classList.add(isSage?"mint":"lilac");
    let last="";
    return ()=>{
        const sampler=findSampler(node);
        const steps=Number(value(sampler,"steps"));
        const profile=sampler?graphProfile(sampler):null;
        const on=enabled(node), key=JSON.stringify([on,steps,profile]);
        if(last===key)return;
        last=key;
        line.replaceChildren();
        const canRun=on && !profile?.reason && steps>0;
        let active=0;
        for(let i=0; i<Math.min(steps||1,100); i++) {
            const part=document.createElement("i");
            const edge=i===0 || i===steps-1;
            if(canRun && (isSage ? (edge || !profile.useSol) : !edge)) {
                part.className="active";
                active++;
            }
            line.appendChild(part);
        }
        desc.textContent=!on?"未选用":profile?.reason || (!sampler || !steps ? "连接采样器后显示计划"
            : !active ? "当前步数没有中间步" : "计划 " + (active===steps?"全程":isSage?"首尾":"中间") + " " + active+" 步");
        line.title=desc.title=desc.textContent+"。兼容性在采样时检查，实际调用见采样器下方。";
    };
}

export function sampling(node,root) {
    root.innerHTML='<section class="timing"><header><b class="frames"></b><span class="clock"></span></header>' +
        '<div class="options"><button data-key="480">480p</button><button data-key="720">720p</button>' +
        '<button data-key="turn" title="交换画面宽高"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M4 11V5h14l-3-3M20 13v6H6l3 3"/></svg><span></span></button></div>' +
        '<div class="options rates"><button data-rate="12.5">12.5 fps</button><button data-rate="20">20 fps</button><button data-rate="25">25 fps</button></div>' +
        '<p class="explain" role="status"></p><div class="actual" aria-live="polite"></div></section>';
    const $=key=>root.querySelector("."+key);
    const frames=$("frames"), clock=$("clock"), text=$("explain"), actual=$("actual");
    const keys=[...root.querySelectorAll("button")];
    const get=k=>Number(value(node,k));
    let last="", stats=null;
    for(const b of keys) {
        b.onclick=()=>{
            try {
                if (b.dataset.rate) assign(node,{fps:Number(b.dataset.rate)});
                else {
                    const w=get("width"),h=get("height");
                    let [width,height]=b.dataset.key==="turn"?[h,w]:(b.dataset.key==="720"?[1280,720]:[848,480]);
                    if (h>w && b.dataset.key!=="turn") [width,height]=[height,width];
                    assign(node,b.dataset.key === "480" ? {width,height,tile_720p:false} : {width,height});
                }
                last="";
                refresh();
            } catch(e) {
                text.textContent=e.message;
                text.classList.add("warn");
            }
        };
    }
    function refresh(report) {
        if (report?.frames>0 && report.fps>0) stats=report;
        const w=get("width"), h=get("height"), fps=get("fps"), seconds=get("seconds");
        const tiles=!!value(node,"tile_720p");
        const is720=Math.min(w,h)>=720;
        const profile=graphProfile(node);
        const key=JSON.stringify([w,h,fps,seconds,tiles,stats,profile]);
        if (key===last) return;
        last=key;
        const ok=[12.5,20,25].includes(fps);
        const count=Math.max(1,Math.floor(seconds*fps+.5000001));
        frames.textContent=ok && Number.isFinite(count) ? "原生 " + count + " 帧" : "检查采样参数";
        clock.textContent=w+" × "+h+"　"+seconds+" 秒";
        for(const b of keys) {
            const k=b.dataset.key;
            const active=b.dataset.rate ? Number(b.dataset.rate)===fps :
                (k==="720" ? Math.max(w,h)===1280 && Math.min(w,h)===720 : Math.max(w,h)===848 && Math.min(w,h)===480);
            if(k==="turn") {
                b.querySelector("span").textContent=h>w?"转横屏":"转竖屏";
            } else b.setAttribute("aria-pressed",String(active));
        }
        text.classList.toggle("warn",!ok || (tiles && !is720));
        text.textContent=!ok?"请选择 12.5、20 或 25 fps。":tiles ? (is720?"分块会占用更多内存，用来节省显存。":"短边不足 720，分块将自动跳过。")
            : is720?"显存紧张时可手动开启 720p 分块。":"首帧随画幅裁切，音画自动对齐。";
        if (!stats) {
            const cached=profile.reason==="跨片缓存使用常规注意力";
            actual.textContent=cached ? "已选跨片缓存 · 动态预读暂停" : "自动优化　权重预读 · 分层缓存 · CPU 调度";
            actual.title=cached ? "关闭模型节点的跨片缓存，即可恢复自动调度。" :
                "按设备和模型启用。长序列优先用性能核，采样后显示本次读盘与加速记录。";
        } else {
            const used=[];
            if(stats.sage_fp8)used.push("SAGE ×"+stats.sage_fp8);
            if(stats.sage_fp16)used.push("SAGE FP16 ×"+stats.sage_fp16);
            if(stats.sol)used.push("SOL ×"+stats.sol);
            if(stats.native)used.push("常规 ×"+stats.native);
            if(stats.partial)used.push("部分回退");
            if(!used.length)used.push("常规注意力");
            if(stats.tiles)used.push("分块");
            const transfer=stats.io==="keep_cache"?"跨片缓存":stats.io==="standard"?"常规读取":stats.read_gb>0?"专家直读":"自动读取";
            const details=[transfer];
            if(stats.fast_cpus) details.push("性能核 ×"+stats.fast_cpus+" 线程");
            if(stats.expert_rows) details.push(stats.expert_rows+" 行/批上限");
            actual.textContent="上次　"+used.join(" / ")+"\n"+details.join(" · ");
            actual.dataset.ready="1";
            const budget=stats.available_gib==null?"":"采样前可用显存 "+stats.available_gib+" GiB，权重缓存上限 "+stats.cache_cap_gib+" GiB。每批最多 "+stats.batch+" 个专家。\n";
            const peak=!stats.expert_format?"":"专家格式 "+stats.expert_format+"。专家缓存峰值 "+stats.expert_gpu_gib+" GiB 显存 / "+stats.expert_ram_gib+" GiB 内存，分别复用 "+stats.gpu_hits+" / "+stats.ram_hits+" 批。\n";
            const fallback=stats.disabled?.length?"本次停用 "+stats.disabled.join("、")+"，详情见控制台。\n":"";
            actual.title="上次 "+stats.frames+" 帧，"+stats.fps+" fps，采样节点 "+stats.seconds+" 秒。按注意力层调用计数。\n"+
                "读盘模式 "+stats.io+"。专家直读 "+(stats.read_gb||0)+" GB，内存传入 GPU "+(stats.h2d_gb||0)+" GB（仅统计专家直读路径）。\n"+
                budget+peak+fallback+(stats.fast_cpus?"采样线程临时优先使用性能核。":"沿用系统 CPU 调度。");
        }
    }
    return refresh;
}
