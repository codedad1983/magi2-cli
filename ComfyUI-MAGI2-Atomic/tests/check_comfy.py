"""Validate all example API graphs with a local ComfyUI checkout, without rendering."""
import asyncio
import sys
import json
from pathlib import Path

root=Path(__file__).resolve().parents[1]
comfy=Path(sys.argv[1]).resolve()
sys.path.insert(0,str(comfy))
sys.argv=[str(comfy/'main.py'),'--cpu','--disable-all-custom-nodes','--disable-auto-launch']
from comfy.cli_args import args
args.cpu=True
import nodes
import execution

async def run():
    from server import PromptServer
    from app.assets.manager import default_asset_manager
    # Register extension routes as a real server would, without opening a socket.
    args.front_end_root=str(comfy)
    PromptServer(asyncio.get_running_loop(),default_asset_manager())
    await nodes.init_extra_nodes(init_custom_nodes=False,init_api_nodes=False)
    assert await nodes.load_custom_node(str(root)),root
    failed=0
    for p in sorted((root/'examples').glob('*.json')):
        graph=json.loads(p.read_text())
        ok,error,outputs,issues=await execution.validate_prompt('schema-only',graph,None)
        print(p.name,ok,outputs,issues,error)
        if not ok or issues or not outputs:failed+=1
    if failed:raise AssertionError(f'{failed} invalid graphs')
asyncio.run(run())
