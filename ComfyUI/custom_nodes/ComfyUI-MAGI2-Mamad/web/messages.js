// Notices of ours at the edge of the page. A failed Run: one sentence and a button to the node that stopped, where the rest stands (what_now.js). ComfyUI itself shows an error only behind "See details".
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const shown = [];
/** Closes the notices of the last run. */
export const clear = () => { for (const away of shown.splice(0)) away(); };

/** button: [text, what happens]. Returns what closes the notice. */
export function notice(detail, severity = "error", button = null) {
    try {
        const toast = app.extensionManager.toast, life = 60000; // for a minute, until it is closed, or until the next run
        if (toast.dismiss && (severity === "error" || button)) { // newer ComfyUI: only this way takes a button and gives the number that closes the notice
            const number = toast[severity]("MAGI-2 Home", { description: detail, duration: life, ...(button ? { action: { label: button[0], onClick: () => { toast.dismiss(number); button[1](); } } } : {}) });
            if (severity === "error") shown.push(() => toast.dismiss(number));
            return () => toast.dismiss(number);
        }
        const message = { severity, summary: "MAGI-2 Home", detail, life };
        toast.add(message);
        if (severity === "error") shown.push(() => toast.remove?.(message));
        return () => toast.remove?.(message);
    } catch (e) {
        console.warn("MAGI-2 Home:", detail, e); // a notice must never stop anything else
    }
}

app.registerExtension({
    name: "MAGI2Home.Messages",
    setup() {
        api.addEventListener("magi2_home_notice", ({ detail: e }) => notice(e.text, "warn")); // the clip goes on: see not_tested() in engine/settings.py
        api.addEventListener("execution_error", ({ detail: e }) => {
            if (!e.node_type?.startsWith("MAGI2Home") && /MAGI-?2[- ](Home|Mamad)/.test(e.exception_type)) notice(e.exception_message.trim());
        });
    },
});
