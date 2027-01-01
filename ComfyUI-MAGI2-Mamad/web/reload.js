// These nodes were updated and ComfyUI was restarted, but this page is still open: it has the old buttons and settings until it is loaded again. ComfyUI itself only says that it is connected again.
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { notice } from "./messages.js";
import { say } from "./words.js";

const running = async () => {
  try {
    const answer = await api.fetchApi("/magi2_home/version");
    return answer.ok ? (await answer.json()).version : null;
  } catch {
    return null;
  }
};

app.registerExtension({
  name: "MAGI2Home.Reload",
  async setup() {
    const first = running();                                         // the version this page belongs to
    let said = null;
    api.addEventListener("reconnected", async () => {
      const mine = await first, now = await running();
      if (!mine || !now || now === mine || now === said) return;
      said = now;
      notice(say`MAGI-2 is now version ${now}. Reload the page to get what is new.`, "info", [say("Reload"), () => location.reload()]);
    });
  },
});
