"""'MAGI-2 Home Night List': many clips from one list, one after the other, each its own file. engine/night_list.py reads the list and remembers what is done.
The server hands the rows to ComfyUI's own queue, one at a time: so it goes on without the page, and after a restart."""
import json
import logging
import os
import ssl
import threading
import time
import urllib.error
import urllib.request
import uuid

from .engine import night_list as L
from .try_node import Any

log = logging.getLogger("MAGI-2 Home")
_lock = threading.RLock()
_night = None                                                        # the list, L.Night
_client = None                                                       # the page that asked last: it gets the progress and the pictures
_times = {}                                                          # what decides the time of a clip -> (seconds, why not)
AFTER_START, EVERY = 20, 2                                           # seconds
SHAPES = 40                                                          # so many different lengths and sizes get their own estimate


class MAGI2HomeNightList:
    CATEGORY = "MAGI-2 Home/Tools"
    RETURN_TYPES = ()
    FUNCTION = "nothing"
    DESCRIPTION = "Experimental. Makes many clips from a list: one prompt per line, or a table from a spreadsheet. Every row uses this workflow and becomes its own file. Press 'Start the list'; it goes on when the page is closed, a row fails or ComfyUI restarts."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "list": ("STRING", {"default": "", "multiline": True, "dynamicPrompts": False, "placeholder": "One prompt per line.\n\nOr a table with names in its first line:\nprompt, seed, seconds, size, picture, name\n\nPaste it, or drop a file here.",
                                "tooltip": "One prompt per line; for longer ones, a line --- between them. Or a table from a spreadsheet, with names in its first line: prompt, seed, seconds, size, picture, video, sound, name, or any setting of the workflow. An empty cell keeps the workflow's own value."}),
            "folder": ("STRING", {"default": "Night list", "tooltip": "The folder in ComfyUI's output folder for the clips."}),
        }, "optional": {
            "together": ("INT", {"default": 1, "min": 1, "max": 32, "advanced": True, "tooltip": "So many clips share one Run if only their prompts differ: the weights are read from the SSD once for all of them. Needs more of the card's memory. If a shared Run fails, its clips are made one by one. 1: every clip alone."}),
        }}

    def nothing(self, **_):
        return ()


class MAGI2HomeNightNames:
    DEV_ONLY = True
    CATEGORY = "MAGI-2 Home/Tools"
    RETURN_TYPES, RETURN_NAMES, OUTPUT_IS_LIST, INPUT_IS_LIST = ("STRING",), ("filename_prefix",), (True,), True
    FUNCTION = "split"
    DESCRIPTION = "Part of 'MAGI-2 Home Night List', which adds it by itself."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"names": ("STRING", {"default": "", "multiline": True, "dynamicPrompts": False}), "clips": (Any("*"),)}}

    def split(self, names, clips):
        return (L.names_for(names[0].split("\n"), len(clips)),)


NODE_CLASS_MAPPINGS = {"MAGI2HomeNightList": MAGI2HomeNightList, "MAGI2HomeNightNames": MAGI2HomeNightNames}
NODE_DISPLAY_NAME_MAPPINGS = {"MAGI2HomeNightList": "MAGI-2 Home Night List", "MAGI2HomeNightNames": "MAGI-2 Home Night List, names"}


# ---- before the start

def _files(column):
    import folder_paths
    kinds = {L.PICTURE: ["image"], L.VIDEO: ["video"], L.SOUND: ["audio", "video"]}[column]
    folder, found = folder_paths.get_input_directory(), []
    for at, inside, names in os.walk(folder):
        inside[:] = [d for d in inside if not d.startswith(".")]
        found += [os.path.relpath(os.path.join(at, n), folder).replace(os.sep, "/") for n in names]
    return sorted(folder_paths.filter_files_content_types(found, kinds), key=lambda f: (f.count("/"), f))


def _choose(kind, name, text):
    """The choice of a menu that is meant. None: this setting is no menu."""
    from .engine import try_values as T
    from .try_node import describe
    found = describe(kind, name)
    if found.kind != "COMBO" or not found.choices:
        return None
    try:
        return T.choose(text, found.choices)[0]
    except T.Wrong as e:
        raise L.Wrong(f"{name}: {e}") from None


def _read(body):
    """(the workflow, rows, what each changes, notes)"""
    graph = L.clean(body.get("graph"))
    rows, notes = L.read(body.get("text"), lambda head: L.has(graph, head))
    seen = {}
    changes, more = L.plan(graph, rows, lambda column: seen[column] if column in seen else seen.setdefault(column, _files(column)), _choose) if rows else ([], [])
    return graph, rows, changes, notes + more


def _seconds(graph):
    """(seconds of one Run of this workflow or None, why)"""
    from . import nodes_estimate as N
    from .engine import try_values as T
    graph = {k: {"class_type": n["class_type"], "inputs": n["inputs"]} for k, n in graph.items()}
    total, why = 0., None
    for at in [k for k in graph if N._runs(graph, k)]:
        key = T.alike(graph, N._above(graph, at))
        known = _times.get(key)
        if not known or time.time() - known[2] > 600:
            with N._lock:
                now = N.answer(graph, sampler=at)["now"]
            known = _times[key] = (now.get("total_s") if now.get("fits") else None, None if now.get("fits") else now.get("why"), time.time())
            while len(_times) > 500:
                _times.pop(next(iter(_times)))
        if known[0] is None:
            return None, known[1]
        total += known[0]
    return total or None, why


def _together(body):
    try:
        return max(1, min(32, int(body.get("together") or 1)))
    except (TypeError, ValueError):
        return 1


def _expected(graph, changes, together=1):
    """The seconds of every row, and why one of them doesn't fit"""
    known, groups, out, why = {}, {}, [None] * len(changes), None
    for i, change in enumerate(changes):
        groups.setdefault(L.alike(graph, change["set"]) if together > 1 else i, []).append(i)
    for some in groups.values():
        for part in (some[k:k + together] for k in range(0, len(some), together)):
            new = L.shared(graph, [changes[i]["set"] for i in part], ["x"] * len(part), "")
            for one in [part] if new else [[i] for i in part]:
                change = changes[one[0]]["set"]
                key = len(one), json.dumps([c for c in change if not isinstance(c[2], str) and not c[1].endswith("seed")])
                if key not in known:
                    try:
                        known[key] = _seconds(new or L.filled(graph, change, "")) if len(known) < SHAPES else (None, None)
                    except Exception as e:                           # the list runs without its time
                        log.debug("The time for a row of the list is not known: %r", e)
                        known[key] = None, None
                for i in one:
                    out[i] = known[key][0] and known[key][0] / len(one)
                why = why or known[key][1]
    return out, why


def _bytes(graph, change):
    places, new = L.places(graph), L.filled(graph, change["set"], "")
    value = lambda name: new[places[name][0][0]]["inputs"][places[name][0][1]] if places.get(name) else None
    w, h, s = value(L.WIDTH), value(L.HEIGHT), value(L.SECONDS)
    fps = next((n["inputs"]["fps"] for n in new.values() if isinstance(n["inputs"].get("fps"), (int, float))), 12.5)
    return L.bytes_of(w, h, fps, s) if w and h and s else 0


def look(body):
    """{"rows", "wrong": [[row, why]], "notes", "seconds" or None, "why", "bytes", "free"} or {"error"}"""
    import shutil
    import folder_paths
    try:
        graph, rows, changes, notes = _read(body)
    except L.Wrong as e:
        return {"error": str(e)}
    good = [c for c in changes if not c["wrong"]]
    seconds, why = _expected(graph, good, _together(body))
    os.makedirs(folder_paths.get_output_directory(), exist_ok=True)
    return {"rows": len(rows), "wrong": [[i, c["wrong"]] for i, c in enumerate(changes, 1) if c["wrong"]][:20], "bad": len(changes) - len(good), "notes": notes, "why": why,
            "seconds": sum(seconds) if seconds and None not in seconds else None, "bytes": sum(_bytes(graph, c) for c in good), "sign": L.sign(body.get("text")), "free": shutil.disk_usage(folder_paths.get_output_directory()).free,
            "columns": [k for k in L.places(graph) if k not in (L.WIDTH, L.HEIGHT)] if not rows else []}


def start(body):
    global _client
    try:
        graph, rows, changes, _ = _read(body)
    except L.Wrong as e:
        return {"error": str(e)}
    if not any(not c["wrong"] for c in changes):
        return {"error": changes[0]["wrong"] if changes else "The list is empty."}
    seconds = iter(_expected(graph, [c for c in changes if not c["wrong"]], _together(body))[0])
    with _lock:
        _client = body.get("client") or _client
        _night.start(body.get("folder"), graph, body.get("workflow"), body.get("places"), rows, changes, [None if c["wrong"] else next(seconds) for c in changes], L.sign(body.get("text")), _together(body))
        log.info("Night List: %d clips are waiting.", sum(r["state"] == L.WAITING for r in _night.rows))
        return _night.show()


def do(body):
    try:
        with _lock:
            _night.do(body.get("do"), body.get("row"))
            return _night.show()
    except L.Wrong as e:
        return {"error": str(e)}


# ---- while it runs

def _send(server, data):
    """One workflow into ComfyUI's queue, the way its page does it: so checks, other nodes and the version of ComfyUI count as always. Returns its id; L.Wrong: this row can't run."""
    from comfy.cli_args import args
    safe = bool(getattr(args, "tls_keyfile", None) and getattr(args, "tls_certfile", None))
    host = {"0.0.0.0": "127.0.0.1", "": "127.0.0.1", "::": "[::1]"}.get(server.address, f"[{server.address}]" if ":" in server.address else server.address)
    context = ssl.create_default_context()
    context.check_hostname, context.verify_mode = False, ssl.CERT_NONE                                                                  # this PC talks to itself
    way = urllib.request.build_opener(urllib.request.ProxyHandler({}), urllib.request.HTTPSHandler(context=context))
    request = urllib.request.Request(f"{'https' if safe else 'http'}://{host}:{server.port}/api/prompt", json.dumps(data).encode(), {"Content-Type": "application/json"})
    try:
        with way.open(request, timeout=300) as answer:
            return json.load(answer)["prompt_id"]
    except urllib.error.HTTPError as e:
        with e:
            if e.code != 400:
                raise
            try:
                body = json.load(e)
            except ValueError:
                body = {}
            raise L.Wrong(_why(body if isinstance(body, dict) else {})) from None


def _why(body):
    """ComfyUI's answer to a workflow that it doesn't take: 'LoadModel: This sampler needs an NVIDIA card.'"""
    found = [f"{node.get('class_type', '').replace('MAGI2Home', '')}: {error.get('details') or error.get('message')}" for node in (body.get("node_errors") or {}).values() if isinstance(node, dict) for error in node.get("errors") or []]
    error = body.get("error")
    return " ".join(dict.fromkeys(found))[:600] or str(error.get("message") if isinstance(error, dict) else error or "ComfyUI did not take the workflow.")


def _outcome(entry):
    """(files, error, seconds, cancelled) of a finished Run, from ComfyUI's history"""
    status = entry.get("status") or {}
    messages = [m for m in status.get("messages") or [] if len(m) == 2 and isinstance(m[1], dict)]
    times = {name: detail.get("timestamp") for name, detail in messages}
    began, ended = times.get("execution_start"), times.get("execution_success")
    took = (ended - began) / 1000 if began and ended else None
    files = [{k: f.get(k) or "" for k in ("filename", "subfolder", "type")} for out in (entry.get("outputs") or {}).values() for some in out.values() if isinstance(some, (list, tuple)) for f in some
             if isinstance(f, dict) and f.get("filename") and f.get("type") == "output"]
    for name, detail in messages:
        if name == "execution_interrupted":
            return files, None, took, True
        if name == "execution_error":
            return files, " ".join(str(detail.get("exception_message") or detail.get("exception_type") or "The clip stopped.").split())[:600], took, False
    if status.get("status_str") == "error":
        return files, "ComfyUI could not finish the clip. Its console says why.", took, False
    return files, None if files else "The clip was made, but no file was saved.", took, False


def _written(rows):
    """The files of a Run that ended with ComfyUI. A file that was cut off is removed."""
    import folder_paths
    base, found = folder_paths.get_output_directory(), []
    prefixes = [graph[at]["inputs"]["filename_prefix"] for row in rows for graph in [_night.prompt([row])[0]] for at in L.saves(graph)]
    for prefix in prefixes:
        inside, name = os.path.split(prefix)
        folder = os.path.join(base, inside)
        for file in sorted(os.listdir(folder)) if os.path.isdir(folder) else ():
            path = os.path.join(folder, file)
            if file.startswith(name + "_") and os.path.getmtime(path) >= (rows[0].get("begun") or 0):
                with open(path, "rb") as f:
                    whole = not file.lower().endswith((".mp4", ".mov")) or b"moov" in f.read()                                          # without it, the writing was cut off
                if not whole:
                    os.remove(path)                                  # nothing can open it, and the clip is made again
                else:
                    found.append({"filename": file, "subfolder": inside, "type": "output"})
    return found


def _turn(server):
    """Looks after the Run that is going on, or begins the next one."""
    queue = server.prompt_queue
    with _lock:
        rows = _night.running()
        if rows:
            key = rows[0]["id"]
            entry = queue.get_history(prompt_id=key).get(key)
            if entry:
                files, error, took, cancelled = _outcome(entry)
                if cancelled:
                    return _night.wait("The clip was cancelled, so the list waits. 'Go on' makes this clip again.", rows)
                _night.finish(rows, files, error, took)
                left = sum(r["state"] == L.WAITING for r in _night.rows)
                for row in rows:
                    how = {L.DONE: "is finished", L.FAILED: f"failed ({row['error']})"}.get(row["state"], f"is made again, alone ({error or 'the shared Run saved no file for it'})")
                    log.log(logging.INFO if row["state"] == L.DONE else logging.WARNING, "Night List: %s %s. Clips left: %d.", row["name"], how, left)
                return
            running, waiting = queue.get_current_queue_volatile() if hasattr(queue, "get_current_queue_volatile") else queue.get_current_queue()
            going, lost = any(item[1] == key for item in running), not any(item[1] == key for item in [*running, *waiting])
            for row in rows:
                row["since"] = row.get("since") or (time.time() if going else None)
                row["lost"] = row.get("lost", 0) + 1 if lost else 0  # it may be on its way from the queue to the history
            if rows[0]["lost"] > 2:
                _night.wait("The clip was taken out of the queue, so the list waits.", rows)
            return
        rows = _night.next()
        if not rows:
            return
        graph, workflow = _night.prompt(rows)
        key = str(uuid.uuid4())
        _night.begin(rows, key)                                      # noted before it is sent: a crash finds it as running
    try:
        extra = {"extra_pnginfo": {"workflow": workflow}} if workflow else {}
        got = _send(server, {"prompt": graph, "prompt_id": key, "extra_data": extra, **({"client_id": _client} if _client else {})})
    except L.Wrong as e:
        with _lock:
            _night.finish(rows, [], str(e))
        log.warning("Night List: %s can't run (%s)", rows[0]["name"], e)
    except Exception as e:                                           # no answer: the same would happen to every row
        with _lock:
            _night.wait(f"ComfyUI did not take the clip: {e}", rows)
        log.warning("Night List waits: %r", e)
    else:
        with _lock:
            if got != key:                                           # an older ComfyUI chooses the id itself
                for row in rows:
                    row["id"] = got
                _night.keep()


def _work(server):
    while not getattr(server, "port", None):
        time.sleep(1)
    with _lock:
        _night.restarted(_written)
        left = 0 if not _night.state or _night.state["paused"] else sum(r["state"] == L.WAITING for r in _night.rows)
    if left:
        log.info("Night List goes on in %d s: %d clips are left. Stop it with 'Pause' in 'MAGI-2 Home Night List'.", AFTER_START, left)
        time.sleep(AFTER_START)
    while True:
        try:
            _turn(server)
        except Exception as e:
            log.warning("Night List: %r", e)
            time.sleep(30)
        time.sleep(EVERY)


def routes(server):
    import asyncio
    from aiohttp import web

    def answer(work, body):
        try:
            return web.json_response(work(body))
        except Exception as e:
            log.warning("Night List: %r", e)
            return web.json_response({"error": "The list could not be read."}, status=500)

    def post(path, work):
        @server.routes.post("/magi2_home/night/" + path)
        async def reply(request):
            try:
                body = await request.json()
            except ValueError:
                body = None
            if not isinstance(body, dict):
                return web.json_response({"error": "The request holds no JSON object."}, status=400)
            return await asyncio.get_running_loop().run_in_executor(None, answer, work, body)

    for path, work in (("look", look), ("start", start), ("do", do)):
        post(path, work)

    @server.routes.get("/magi2_home/night")
    async def state(request):
        global _client
        _client = request.query.get("client") or _client
        with _lock:
            return web.json_response(_night.show())


try:
    from server import PromptServer
    if getattr(PromptServer, "instance", None):
        import folder_paths
        _night = L.Night(os.path.join(folder_paths.get_user_directory(), "magi2_night_list.json"))
        routes(PromptServer.instance)
        threading.Thread(target=_work, args=(PromptServer.instance,), name="MAGI-2 Night List", daemon=True).start()
except ImportError:                                                  # outside ComfyUI
    pass
