"""Reproduce the standalone W4A8 encoder environment independently of ComfyUI's backend registry."""
from pathlib import Path
import contextlib
import json
import sys
import time


def main():
    request, output = map(Path, sys.argv[1:])
    spec = json.loads(request.read_text())
    with contextlib.redirect_stdout(sys.stderr):
        import torch
        from safetensors.torch import save_file
        from backend import paths, pipeline
        torch.set_num_threads(8)
        start = time.perf_counter()
        with torch.inference_mode():
            batch = pipeline.encode_text_batch(Path(spec['encoder']), spec['prompts'], paths.find_magi2_code_dir(),
                                               tokenizer_override=spec['tokenizer'])
            items = {str(i): x.contiguous().cpu() for i, x in enumerate(batch['texts'])}
            if not all(torch.isfinite(x).all() for x in items.values()):
                raise ValueError('Non-finite Qwen features')
            save_file(items, str(output))
    print(json.dumps(dict(event='done', clips=len(items), seconds=time.perf_counter()-start)), flush=True)


if __name__ == '__main__':
    main()
