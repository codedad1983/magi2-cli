import { mediaSpec, thumbnail, importFiles, value, idOf, dests, assign, edit } from "./graph.js";

function insertReference(node, label) {
    const fields=dests(node).filter(n=>idOf(n)==="WFMAGI2TextEncode");
    if (fields.length!==1) throw Error("请手动在提示词里填入 "+label);
    const field=fields[0], prompt=String(value(field,"prompt")||"");
    const editor=field.widgets.find(w=>w.name==="prompt")?.inputEl;
    const here=editor?.value===prompt && (editor.selectionStart>0 || editor.selectionEnd>0);
    const a=here?editor.selectionStart:prompt.length, b=here?editor.selectionEnd:a;
    const token=(a && !/\s$/.test(prompt.slice(0,a))?" ":"")+label+" ";
    assign(field,{prompt:prompt.slice(0,a)+token+prompt.slice(b)});
    if(here)editor.setSelectionRange(a+token.length,a+token.length);
}

const kinds = ["image","video","audio"];
const bounds = {image:[3,9],video:[1,10],audio:[3,10]};
const keyOf = kind=>kind==="image"?"images":kind;
const empty = ()=>({images:[],video:[],audio:[],sound:true});

function button(parent,cls,label,action) {
    const b=document.createElement("button");
    b.type="button";
    b.className=cls;
    b.title=label;
    b.setAttribute("aria-label",label);
    b.onclick=action;
    parent.appendChild(b);
    return b;
}

// Unfilled boxes are display only. The graph stores file names in reference order.
export function materials(node, root, name) {
    root.innerHTML='<section class="materials"><header><b class="mode"></b></header>'+
        kinds.map(kind=>'<div class="sub"><strong>'+mediaSpec[kind].text+'</strong>'+
            '<span class="count '+kind+'Count"></span>'+
            (kind==="video"?'<button type="button" class="sound" hidden></button>':"")+'</div>'+
            '<div class="grid '+(kind==="image"?"sheet":"tracks")+' '+kind+'Grid"></div>').join("")+
        '<div role="status" aria-live="polite" class="feedback"></div></section>';
    const el=key=>root.querySelector("."+key);
    const feedback=el("feedback"),sound=el("sound");
    let raw="{}", data=empty(), busy=false, timer, height=391;
    const current=()=>!busy && node.mode!==2 && node.mode!==4;
    function message(text="",warning=false) {
        clearTimeout(timer);
        feedback.textContent=text||"音视频每段 2–30 秒，每类合计最多 60 秒。";
        feedback.title=feedback.textContent;
        feedback.classList.toggle("warn",warning);
        if(text && !busy)timer=setTimeout(()=>message(),warning?7200:2500);
    }
    function assignFiles(next) {
        edit(node,()=>{
            const packed={};
            for(const key of ["images","video","audio"])if(next[key].length)packed[key]=next[key];
            if(next.video.length && next.sound===false)packed.sound=false;
            widget.value=JSON.stringify(packed);
        });
    }
    async function upload(kind, index, files) {
        if(!current() || !files.length)return;
        const key=keyOf(kind), list=data[key], [,limit]=bounds[kind];
        const replace=index<list.length;
        if(files.length>limit-list.length+Number(replace))
            return message(mediaSpec[kind].text+"最多 "+limit+(kind==="image"?" 张":" 段")+"，请减少选择。",true);
        const initial=raw;
        busy=true;
        root.host.setAttribute("aria-busy","true");
        message("正在检查素材…");
        try {
            const names=await importFiles(node,kind,files,message,list.filter((_,i)=>i!==index));
            if(initial!==raw)throw Error("素材已变化，未覆盖新的选择。");
            const next=[...list];
            next.splice(index,replace?1:0,...names);
            assignFiles({...data,[key]:next});
        } catch(e) {
            busy=false;
            message(e.message||"文件导入失败。",true);
        } finally {
            busy=false;
            root.host.removeAttribute("aria-busy");
        }
    }
    function choose(kind,index) {
        if(!current())return;
        const input=document.createElement("input");
        input.type="file";
        input.accept=mediaSpec[kind].accept;
        input.multiple=index>=data[keyOf(kind)].length;
        input.onchange=()=>upload(kind,index,[...input.files]);
        input.click();
    }
    function dropzone(box,kind,index) {
        for(const event of ["dragenter","dragover","dragleave","drop"])box.addEventListener(event,e=>{
            if(![...e.dataTransfer.types].includes("Files"))return;
            e.preventDefault();e.stopPropagation();
            box.classList.toggle("over",event==="dragenter" || event==="dragover");
            if(event==="drop")upload(kind,index,[...e.dataTransfer.files]);
        });
    }
    sound.onclick=()=>{if(current())assignFiles({...data,sound:!data.sound});};

    function slot(grid,kind,index,file,token) {
        const pic=kind==="image",box=document.createElement("div"),key=keyOf(kind);
        box.className="slot "+(pic?"picture":"track "+kind)+(file?" linked":"");
        box.dataset.key=kind+"_"+(index+1);
        const label=mediaSpec[kind].text+" "+(index+1);
        const action=(file?"替换":"选择")+label;
        const pick=button(box,"choose",action,()=>choose(kind,index));
        if(!file) {
            pick.title=action+" · 可多选或拖入";
            pick.innerHTML='<span class="index">'+String(index+1).padStart(2,"0")+'</span><span class="plus">+</span>';
        } else {
            pick.title=action+" · "+file;
            if(pic) {
                const preview=document.createElement("img");
                preview.alt=label;
                preview.onerror=()=>{if(box.isConnected)message("图片不可用，请重新上传。",true);};
                const url=thumbnail(file);
                if(url)preview.src=url;
                pick.append(preview);
            } else {
                const filename=document.createElement("span");
                filename.textContent=file.split("/").pop();
                pick.append(filename);
            }
            if(token)button(box,"ref","插入 "+token+" · "+file,()=>{
                try{insertReference(node,token);message("已插入 "+token);}
                catch(e){message(e.message,true);}
            }).textContent=token;
            else {
                const tag=document.createElement("span");
                tag.className="firstTag";tag.textContent="首帧";box.append(tag);
            }
            button(box,"unlink","移除"+label+"，保留输入文件",()=>{
                if(!current())return;
                assignFiles({...data,[key]:data[key].filter((_,i)=>i!==index)});
            }).textContent="×";
        }
        dropzone(box,kind,index);
        grid.append(box);
    }
    function render() {
        const n=data.images.length,other=!!(data.video.length||data.audio.length);
        el("mode").textContent=n>1?"多图参考":n===1?"首帧图生视频":other?"音视频参考":"文生视频";
        sound.hidden=!data.video.length;
        sound.setAttribute("aria-pressed",String(data.sound));
        sound.textContent=data.sound?"原声已开":"原声已关";
        sound.title="控制所有参考视频的原声，不影响独立音频";
        let order=0, extra=0;
        for(const kind of kinds) {
            const list=data[keyOf(kind)], [min,max]=bounds[kind];
            const count=Math.min(max,Math.max(min,list.length+1));
            const grid=el(kind+"Grid");
            el(kind+"Count").textContent=list.length+" / "+max;
            grid.replaceChildren();
            const cols=kind==="image"?3:Math.min(count,Math.max(3,Math.ceil(count/2)));
            grid.style.gridTemplateColumns="repeat("+cols+", minmax(0,1fr))";
            extra+=(Math.ceil(count/cols)-1)*(kind==="image"?82:67);
            for(let i=0;i<count;i++) {
                const token=list[i] && !(kind==="image" && n===1)?"ref_"+(++order):"";
                slot(grid,kind,i,list[i],token);
            }
        }
        message();
        height=391+extra;
        // Resize only vertically, preserving any user-selected width.
        requestAnimationFrame(()=>{
            if(!node.graph || node.flags?.collapsed)return;
            const target=height+42;
            if(Math.abs(node.size[1]-target)>1)node.setSize([node.size[0],target]);
            node.setDirtyCanvas?.(true,true);
        });
    }
    function restore(next) {
        raw=typeof next==="string"?next:"{}";
        try {
            const record=JSON.parse(raw);
            if(!record||typeof record!=="object"||Array.isArray(record))throw Error();
            data=empty();
            data.sound=record.sound!==false;
            for(const kind of kinds) {
                const key=keyOf(kind);
                let list=record[key]??[];
                if(kind!=="image" && typeof list==="string")list=list?[list]:[];
                if(!Array.isArray(list)||list.length>bounds[kind][1]||list.some(f=>!f||typeof f!=="string"))throw Error();
                data[key]=list;
            }
            render();
        } catch {
            data=empty();render();message("未能读取原素材，请重新添加。",true);
        }
    }
    const widget=node.addDOMWidget(name,"wf_files",root.host,{
        serialize:true,hideOnZoom:false,getValue:()=>raw,setValue:restore,
        getMinHeight:()=>height,getMaxHeight:()=>height
    });
    render();
    return widget;
}
