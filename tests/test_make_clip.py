"""Run with python tests/test_make_clip.py. The ComfyUI HTTP responses are synthetic."""

import io
import json
import sys
import tempfile
import unittest
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError, URLError

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import make_clip as cli


def result(prompt_id, filename="clip with space.mp4", subfolder="video/set & take"):
    return {
        prompt_id: {
            "outputs": {
                "6": {"text": ["Sampler report"]},
                "9": {
                    "images": [
                        {"filename": filename, "subfolder": subfolder, "type": "output"},
                        {"filename": "preview.mp4", "subfolder": "", "type": "temp"},
                        {"filename": "still.png", "subfolder": "", "type": "output"},
                    ],
                    "animated": [True],
                },
            },
            "status": {"status_str": "success", "completed": True, "messages": []},
        }
    }


def http_error(status, body):
    return HTTPError("http://example.test/prompt", status, "Error", {}, io.BytesIO(json.dumps(body).encode()))


class MakeClip(unittest.TestCase):
    def setUp(self):
        contexts = ExitStack()
        self.addCleanup(contexts.close)
        self.directory = Path(contexts.enter_context(tempfile.TemporaryDirectory()))
        self.requests = []
        contexts.enter_context(patch.object(cli.time, "sleep"))
        self.urlopen = contexts.enter_context(patch.object(cli, "urlopen", side_effect=self.next_response))
        self.stdout = contexts.enter_context(redirect_stdout(io.StringIO()))
        self.stderr = contexts.enter_context(redirect_stderr(io.StringIO()))

    def next_response(self, request, timeout):
        body = json.loads(request.data) if request.data is not None else None
        self.requests.append((request.get_method(), request.full_url, body))
        response = next(self.responses)
        if isinstance(response, BaseException):
            raise response
        return io.BytesIO(json.dumps(response).encode())

    def file(self, name, data):
        path = self.directory / name
        path.write_bytes(data)
        return str(path)

    def test_single_uses_bundled_video_graph_and_waits_for_matching_id(self):
        self.responses = iter([{"prompt_id": "one"}, result("different"), result("one")])
        prompt = "Une bille roule. 火花。"
        self.assertEqual(cli.main([prompt]), 0)
        self.assertEqual([request[:2] for request in self.requests], [
            ("POST", "http://127.0.0.1:8188/prompt"),
            ("GET", "http://127.0.0.1:8188/history/one"),
            ("GET", "http://127.0.0.1:8188/history/one"),
        ])
        graph = self.requests[0][2]["prompt"]
        self.assertEqual(graph["2"]["inputs"]["prompt"], prompt)
        self.assertEqual(graph["5"]["inputs"]["positive"], ["2", 0])
        self.assertEqual(graph["8"]["inputs"]["audio"], ["7", 1])
        self.assertRegex(graph["9"]["inputs"]["filename_prefix"], r"^video/MAGI-2_[0-9a-f]{8}_0001$")
        self.assertIn("/view?filename=clip+with+space.mp4&subfolder=video%2Fset+%26+take&type=output", self.stdout.getvalue())
        self.assertNotIn("preview.mp4", self.stdout.getvalue())
        self.assertNotIn(prompt, self.stdout.getvalue() + self.stderr.getvalue())

    def test_batch_is_sequential_continues_after_failure_and_names_duplicates(self):
        inputs = self.file("prompts.txt", "\ufeff  Bézier arc  \r\n\r\nSecond prompt\r\nBézier arc\r\n".encode())
        failed = {
            "two": {"status": {"status_str": "error", "completed": False, "messages": [
                ["execution_error", {"node_id": "5", "node_type": "MAGI2HomeKSampler", "exception_message": "Synthetic model error"}]
            ]}}
        }
        self.responses = iter([{"prompt_id": "one"}, result("one"), {"prompt_id": "two"}, failed,
                               {"prompt_id": "three"}, result("three", "again.mov")])
        self.assertEqual(cli.main(["--batch", inputs, "--server", "https://example.test/comfy/"]), 1)
        self.assertEqual([method for method, _, _ in self.requests], ["POST", "GET"] * 3)
        self.assertTrue(all(url.startswith("https://example.test/comfy/") for _, url, _ in self.requests))
        payloads = [body["prompt"] for method, _, body in self.requests if method == "POST"]
        self.assertEqual([g["2"]["inputs"]["prompt"] for g in payloads], ["Bézier arc", "Second prompt", "Bézier arc"])
        prefixes = [g["9"]["inputs"]["filename_prefix"] for g in payloads]
        self.assertEqual([p.rsplit("_", 1)[1] for p in prefixes], ["0001", "0003", "0004"])
        self.assertEqual(len({p.rsplit("_", 1)[0] for p in prefixes}), 1)
        self.assertIn("Line 3 failed. MAGI2HomeKSampler 5 reported Synthetic model error", self.stderr.getvalue())
        self.assertIn("Line 4 saved", self.stdout.getvalue())
        self.assertIn("Saved videos for 2 of 3 prompts.", self.stdout.getvalue())

    def test_workflow_explicit_target_preserves_reference_and_other_prompt(self):
        graph = {
            "12:1": {"class_type": "MAGI2HomeTextEncode", "inputs": {"prompt": "Original draft", "references": ["3", 0]}},
            "2": {"class_type": "MAGI2HomeTextEncode", "inputs": {"prompt": "Another prompt"}},
            "3": {"class_type": "LoadImage", "inputs": {"image": "synthetic-fixture.png"}},
            "9": {"class_type": "MAGI2HomeSaveClip", "inputs": {"filename_prefix": "a" * 100, "codec": "ProRes"}},
        }
        workflow = self.file("api.json", json.dumps({"prompt": graph}).encode())
        with self.assertRaises(SystemExit) as exc:
            cli.main(["Test scene", "--workflow", workflow])
        self.assertEqual(exc.exception.code, 2)
        self.assertIn("--prompt-field NODE INPUT", self.stderr.getvalue())
        self.urlopen.assert_not_called()

        self.responses = iter([{"prompt_id": "abc"}, result("abc", "clip.mov", "")])
        self.assertEqual(cli.main(["Test scene", "--workflow", workflow, "--prompt-field", "12:1", "prompt"]), 0)
        posted = self.requests[0][2]["prompt"]
        self.assertEqual(posted["12:1"]["inputs"], {"prompt": "Test scene", "references": ["3", 0]})
        self.assertEqual(posted["2"], graph["2"])
        self.assertEqual(posted["3"], graph["3"])
        self.assertEqual(posted["9"]["inputs"]["codec"], "ProRes")
        self.assertEqual(len(posted["9"]["inputs"]["filename_prefix"]), 100)
        self.assertEqual(json.loads(Path(workflow).read_text())["prompt"], graph)

    def test_structured_prompt_uses_from_assistant_without_breaking_link(self):
        graph = {
            "11": {"class_type": "MAGI2HomeTextEncode", "inputs": {"prompt": ["2", 0]}},
            "2": {"class_type": "MAGI2HomePrompt", "inputs": {"from_assistant": "", "scene": "Example"}},
            "9": {"class_type": "SaveVideo", "inputs": {}},
        }
        workflow = self.file("api.json", json.dumps(graph).encode())
        self.responses = iter([{"prompt_id": "abc"}, result("abc")])
        self.assertEqual(cli.main(["New scene", "--workflow", workflow]), 0)
        posted = self.requests[0][2]["prompt"]
        self.assertEqual(posted["11"], graph["11"])
        self.assertEqual(posted["2"]["inputs"], {"from_assistant": "New scene", "scene": "Example"})

    def test_bad_batch_and_ui_workflow_fail_without_a_request(self):
        batch = self.file("empty.txt", b"\n \n")
        workflow = self.file("ui.json", b'{"nodes": [{"id": 2, "type": "MAGI2HomeTextEncode"}]}')
        for args in (["--batch", batch], ["A prompt", "--workflow", workflow]):
            with self.assertRaises(SystemExit) as exc:
                cli.main(args)
            self.assertEqual(exc.exception.code, 2)
        self.assertIn("has no prompts", self.stderr.getvalue())
        self.assertIn("API format", self.stderr.getvalue())
        self.urlopen.assert_not_called()

    def test_validation_error_reports_node_and_next_line_runs(self):
        batch = self.file("prompts.txt", b"one\ntwo\n")
        rejection = http_error(400, {"error": {"message": "Validation failed"}, "node_errors": {
            "4": {"class_type": "VAELoader", "errors": [{"details": "Select a VAE installed on the server"}]}
        }})
        self.responses = iter([rejection, {"prompt_id": "two"}, result("two")])
        self.assertEqual(cli.main(["--batch", batch]), 1)
        self.assertIn("Line 1 failed. Validation failed. VAELoader 4 reported Select a VAE installed", self.stderr.getvalue())
        self.assertIn("Line 2 saved", self.stdout.getvalue())

    def test_poll_retries_reads_without_resubmitting(self):
        self.responses = iter([{"prompt_id": "one"}, URLError("Connection reset"), result("one")])
        self.assertEqual(cli.main(["A scene"]), 0)
        self.assertEqual([method for method, _, _ in self.requests], ["POST", "GET", "GET"])

    def test_uncertain_submission_stops_batch_without_retrying(self):
        batch = self.file("prompts.txt", b"one\ntwo\n")
        self.responses = iter([URLError("Connection reset after sending")])
        self.assertEqual(cli.main(["--batch", batch]), 1)
        self.assertEqual([method for method, _, _ in self.requests], ["POST"])
        self.assertIn("Check the ComfyUI queue or history before retrying", self.stderr.getvalue())

    def test_timeout_keeps_current_job_on_server_and_stops_batch(self):
        batch = self.file("prompts.txt", b"one\ntwo\n")
        self.responses = iter([{"prompt_id": "one"}, {}])
        with patch.object(cli.time, "monotonic", side_effect=[100, 100, 101, 101]):
            self.assertEqual(cli.main(["--batch", batch, "--timeout", "1"]), 1)
        self.assertEqual([method for method, _, _ in self.requests], ["POST", "GET"])
        self.assertIn("The 1-second wait for one expired", self.stderr.getvalue())

    def test_completed_history_with_only_preview_is_failure(self):
        self.responses = iter([{"prompt_id": "one"}, {"one": {"outputs": {"8": {
            "images": [{"filename": "preview.mp4", "subfolder": "", "type": "temp"}]}
        }}}])
        self.assertEqual(cli.main(["A scene"]), 1)
        self.assertIn("without a saved video", self.stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
