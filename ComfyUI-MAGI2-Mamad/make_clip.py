"""Make one clip or run a text file of prompts through a running ComfyUI server."""

import argparse
import json
import sys
import time
from copy import deepcopy
from http.client import HTTPException
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import quote, urlencode, urlsplit
from urllib.request import Request, urlopen
from uuid import uuid4


DEFAULT_WORKFLOW = Path(__file__).resolve().parent / "workflows/api/magi2_home_t2v_api.json"
PROMPT_INPUTS = {"MAGI2HomeTextEncode": "prompt", "MAGI2HomePrompt": "from_assistant"}
SAVE_PREFIXES = {"SaveVideo": "video/ComfyUI", "MAGI2HomeSaveClip": "MAGI-2"}
VIDEO_SUFFIXES = {".mp4", ".mov", ".webm", ".mkv", ".avi", ".m4v"}
POLL_SECONDS = 2
REQUEST_SECONDS = 30


class ClipError(Exception):
    """The server rejected the job or completed it without a video."""


class ServerError(Exception):
    """The job's state could not be determined."""


def load_workflow(path):
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    graph = data.get("prompt", data) if isinstance(data, dict) else None
    if not isinstance(graph, dict) or not graph or any(
        not isinstance(node, dict)
        or not isinstance(node.get("class_type"), str)
        or not isinstance(node.get("inputs"), dict)
        for node in graph.values()
    ):
        raise ValueError(f"{path} must contain a ComfyUI workflow exported in API format.")
    return graph


def prompt_field(graph, specified):
    if specified:
        node_id, field = specified
        if not isinstance(graph.get(node_id, {}).get("inputs", {}).get(field), str):
            raise ValueError(f"Node {node_id} needs an editable text input named {field}. Choose the source field for a linked input.")
        return node_id, field

    options = []
    for node_id, node in graph.items():
        field = PROMPT_INPUTS.get(node["class_type"])
        if field and isinstance(node["inputs"].get(field), str):
            options.append((node_id, field))
    if len(options) == 1:
        return options[0]
    found = ", ".join(f"{node_id} {field}" for node_id, field in options) or "none"
    raise ValueError(f"Choose the prompt input with --prompt-field NODE INPUT. Found these MAGI-2 text fields ({found}).")


def save_nodes(graph):
    outputs = {}
    for node_id, node in graph.items():
        kind = node["class_type"]
        if kind in SAVE_PREFIXES:
            prefix = node["inputs"].get("filename_prefix", SAVE_PREFIXES[kind])
            if not isinstance(prefix, str):
                raise ValueError(f"Set a literal filename_prefix on {kind} node {node_id} before exporting.")
            outputs[node_id] = (kind, prefix or SAVE_PREFIXES[kind])
    if not outputs:
        raise ValueError("Add a Save Video or MAGI-2 Home Save Clip node and export the workflow again.")
    return outputs


def clip_workflow(template, target, outputs, prompt, suffix):
    graph = deepcopy(template)
    node_id, field = target
    graph[node_id]["inputs"][field] = prompt
    for node_id, (kind, prefix) in outputs.items():
        if kind == "MAGI2HomeSaveClip":
            prefix = prefix[:100 - len(suffix)]
        graph[node_id]["inputs"]["filename_prefix"] = prefix + suffix
    return graph


def jobs_from_args(args):
    if args.batch is None:
        prompt = args.prompt.strip()
        if not prompt:
            raise ValueError("Enter a prompt with at least one non-whitespace character.")
        return [(1, prompt)]
    with args.batch.open(encoding="utf-8-sig") as stream:
        jobs = [(number, line.strip()) for number, line in enumerate(stream, 1) if line.strip()]
    if not jobs:
        raise ValueError(f"{args.batch} has no prompts. Put one prompt on each non-blank line.")
    return jobs


def server_url(value):
    try:
        parts = urlsplit(value)
        port = parts.port
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Give the HTTP or HTTPS URL of your ComfyUI server.") from exc
    if (
        parts.scheme not in {"http", "https"} or not parts.hostname or parts.username is not None
        or port == 0 or parts.query or parts.fragment or any(char.isspace() for char in value)
    ):
        raise argparse.ArgumentTypeError("Give the HTTP or HTTPS URL of your ComfyUI server without credentials, query, or fragment.")
    return value.rstrip("/")


def validation_message(body):
    error = body.get("error")
    message = error.get("message") if isinstance(error, dict) else error
    reasons = []
    for node_id, node in (body.get("node_errors") or {}).items():
        for error in node.get("errors", []):
            reason = error.get("details") or error.get("message")
            if reason:
                reasons.append(f"{node.get('class_type', 'Node')} {node_id} reported {reason}")
    return ". ".join([message or "ComfyUI rejected the workflow", *reasons])


def request_json(server, path, payload=None, timeout=REQUEST_SECONDS):
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    request = Request(server + path, data=data, headers=headers)
    try:
        with urlopen(request, timeout=timeout) as response:
            body = json.load(response)
    except HTTPError as exc:
        with exc:
            if payload is not None and exc.code == 400:
                try:
                    body = json.load(exc)
                except (ValueError, OSError, HTTPException):
                    body = {}
                raise ClipError(validation_message(body if isinstance(body, dict) else {})) from exc
        raise ServerError(f"ComfyUI returned HTTP {exc.code} for {path}.") from exc
    except (OSError, ValueError, HTTPException) as exc:
        raise ServerError(f"Could not read ComfyUI's response for {path}. {exc}") from exc
    if not isinstance(body, dict):
        raise ServerError(f"Expected a JSON object from ComfyUI at {path}.")
    return body


def submit(server, graph):
    response = request_json(server, "/prompt", {"prompt": graph})
    prompt_id = response.get("prompt_id")
    if not isinstance(prompt_id, str) or not prompt_id:
        raise ServerError("ComfyUI did not return a prompt ID.")
    return prompt_id


def wait_for_history(server, prompt_id, timeout):
    path = "/history/" + quote(prompt_id, safe="")
    deadline = time.monotonic() + timeout if timeout else None
    errors = 0
    while True:
        remaining = max(0, deadline - time.monotonic()) if deadline is not None else REQUEST_SECONDS
        if not remaining:
            raise ServerError(f"The {timeout}-second wait for {prompt_id} expired.")
        try:
            history = request_json(server, path, timeout=min(remaining, REQUEST_SECONDS))
        except ServerError:
            errors += 1
            if errors == 3:
                raise
        else:
            errors = 0
            if prompt_id in history:
                record = history[prompt_id]
                if not isinstance(record, dict):
                    raise ServerError(f"ComfyUI returned unreadable history for {prompt_id}.")
                return record
        wait = max(0, deadline - time.monotonic()) if deadline is not None else POLL_SECONDS
        time.sleep(min(POLL_SECONDS, wait))


def saved_videos(history):
    status = history.get("status") or {}
    if status.get("status_str") == "error" or status.get("completed") is False:
        for event, details in reversed(status.get("messages") or []):
            if event == "execution_interrupted":
                raise ClipError("ComfyUI interrupted the clip.")
            if event == "execution_error":
                node = details.get("node_type", "Node")
                detail = details.get("exception_message") or details.get("exception_type") or "execution failed"
                raise ClipError(f"{node} {details.get('node_id', '?')} reported {detail}")
        raise ClipError("ComfyUI could not finish the clip. Check its console for details.")

    files = {}
    for node_output in (history.get("outputs") or {}).values():
        for key in ("images", "videos", "gifs"):
            for entry in node_output.get(key, []):
                if not isinstance(entry, dict) or entry.get("type") != "output":
                    continue
                filename = entry.get("filename")
                if isinstance(filename, str) and Path(filename).suffix.lower() in VIDEO_SUFFIXES:
                    subfolder = entry.get("subfolder") or ""
                    files[subfolder, filename] = None
    if not files:
        raise ClipError("ComfyUI finished the job without a saved video. Check the save node in your workflow.")
    return list(files)


def run_jobs(args, jobs, template, target, outputs):
    run_id = uuid4().hex[:8]
    saved = 0
    for number, prompt in jobs:
        label = f"Line {number}" if args.batch is not None else "Clip"
        graph = clip_workflow(template, target, outputs, prompt, f"_{run_id}_{number:04d}")
        try:
            prompt_id = submit(args.server, graph)
            print(f"{label} queued ({prompt_id}).", file=sys.stderr, flush=True)
            files = saved_videos(wait_for_history(args.server, prompt_id, args.timeout))
        except ClipError as exc:
            print(f"{label} failed. {exc}", file=sys.stderr, flush=True)
            continue
        except ServerError as exc:
            print(f"{label} status is unknown. {exc} Check the ComfyUI queue or history before retrying.", file=sys.stderr, flush=True)
            break
        for subfolder, filename in files:
            name = "/".join(part for part in (subfolder.replace("\\", "/"), filename) if part)
            query = urlencode({"filename": filename, "subfolder": subfolder, "type": "output"})
            print(f"{label} saved {name}\n{args.server}/view?{query}", flush=True)
        saved += 1

    if args.batch is not None:
        print(f"Saved videos for {saved} of {len(jobs)} prompts.", flush=True)
    return 0 if saved == len(jobs) else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    prompts = parser.add_mutually_exclusive_group(required=True)
    prompts.add_argument("prompt", nargs="?", help="text to turn into a clip")
    prompts.add_argument("--batch", type=Path, metavar="FILE", help="UTF-8 text file with one prompt per non-blank line")
    parser.add_argument("--server", type=server_url, default="http://127.0.0.1:8188", help="ComfyUI URL (defaults to %(default)s)")
    parser.add_argument("--workflow", type=Path, default=DEFAULT_WORKFLOW, metavar="JSON", help="API workflow (defaults to MAGI-2 Home Text to Video)")
    parser.add_argument("--prompt-field", nargs=2, metavar=("NODE", "INPUT"), help="text input to fill if the workflow has more than one choice")
    parser.add_argument("--timeout", type=int, default=0, metavar="SECONDS", help="maximum wait per clip including queue time (0 waits until finished)")
    args = parser.parse_args(argv)
    if args.timeout < 0:
        parser.error("--timeout must be zero or a positive number of seconds")
    try:
        jobs = jobs_from_args(args)
        graph = load_workflow(args.workflow)
        target = prompt_field(graph, args.prompt_field)
        outputs = save_nodes(graph)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    try:
        return run_jobs(args, jobs, graph, target, outputs)
    except KeyboardInterrupt:
        print("\nStopped waiting. Check ComfyUI for the current clip.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
