// ComfyUI shows the text of an error only behind "See details". This shows ours at once. The buttons, also for help, stand on the node: what_now.js
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const shown = [];
const clear = () => { for (const away of shown.splice(0)) away(); };
const show = (detail, severity = "error") => {
    try {
        const toast = app.extensionManager.toast, life = 60000; // for a minute, until it is closed, or until the next run
        if (severity === "error" && toast.dismiss) { // newer ComfyUI: only this way gives the number that closes it
            const id = toast.error("MAGI-2 Home", { description: detail, duration: life });
            shown.push(() => toast.dismiss(id));
            return;
        }
        const message = { severity, summary: "MAGI-2 Home", detail, life };
        toast.add(message);
        if (severity === "error") shown.push(() => toast.remove?.(message));
    } catch (e) {
        console.warn("MAGI-2 Home:", detail, e); // a notice must never stop anything else
    }
};

app.registerExtension({
    name: "MAGI2Home.Messages",
    setup() {
        let ask = ""; // the request for a report comes just before the error it belongs to, see engine/trouble.py
        api.addEventListener("magi2home.ask", ({ detail: e }) => (ask = `\n${e.text}`));
        api.addEventListener("execution_start", () => (ask = ""));
        api.addEventListener("magi2_home_notice", ({ detail: e }) => show(e.text, "warn")); // the clip goes on: see not_tested() in engine/settings.py
        api.addEventListener("execution_error", ({ detail: e }) => {
            if (e.node_type?.startsWith("MAGI2Home") || /MAGI-?2[- ](Home|Mamad)/.test(e.exception_type)) show(e.exception_message.trim() + ask);
        });
        const queue = api.queuePrompt; // refused before the start: a missing file, no fitting card
        api.queuePrompt = async function () {
            clear();
            try {
                return await queue.apply(this, arguments);
            } catch (e) {
                const found = Object.values(e.response?.node_errors ?? {}).filter((n) => n.class_type?.startsWith("MAGI2Home")).flatMap((n) => n.errors);
                const files = { LoadVideo: "a video in 'Load Video'", LoadImage: "a picture in 'Load Image'", LoadAudio: "a sound in 'Load Audio'" };
                const nodes = Object.values(arguments[1]?.output ?? {}); // the workflow: a node without a file stops ours too
                const without = Object.values(e.response?.node_errors ?? {}).filter((n) => files[n.class_type] && nodes.some((m) => m.class_type?.startsWith("MAGI2Home")));
                const all = Object.entries(e.response?.node_errors ?? {}), ours = nodes.some((m) => m.class_type?.startsWith("MAGI2Home"));
                const leaf = (v) => String(v).split(/[\\/]/).at(-1);
                const gone = ours ? all.filter(([, n]) => !files[n.class_type]).flatMap(([, n]) => n.errors.filter((x) => x.type === "value_not_in_list" && /\.\w{2,12}$/.test(x.extra_info?.received_value)).map((x) => leaf(x.extra_info.received_value))) : [];
                for (const name of new Set(gone)) show(`${name} is not installed. If 'MAGI-2 Home Load Model' offers it, press Download there. Otherwise choose another file.`);
                for (const [id, n] of all.filter(([, n]) => n.class_type?.startsWith("MAGI2Home"))) {
                    const open = n.errors.filter((x) => x.type === "required_input_missing").map((x) => x.extra_info?.input_name ?? x.details);
                    if (open.length) show(`Connect ${open.join(" and ")} to '${arguments[1]?.output?.[id]?._meta?.title ?? n.class_type}'.`);
                }
                for (const text of new Set(without.map((n) => `Choose ${files[n.class_type]} first.`))) show(text);
                const texts = found.filter((x) => x.type === "custom_validation_failed").map((x) => x.details.replace(/^\w+ - /, ""));
                for (const text of new Set(texts)) show(text);
                throw e;
            }
        };
    },
});
