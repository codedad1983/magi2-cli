"""加载器面板用的两个接口：查看分层计划、实测硬盘速度。都只读文件，不改任何东西。"""

from __future__ import annotations

import asyncio

from . import assets, tiering
from .nodes import ASPECTS, FRAME_RATES, RESOLUTIONS, output_size, plan_for

_registered = False


def _model(body: dict):
    return assets.compose(assets.resolve("model", str(body.get("model") or "")))


def _tokens(output: dict) -> int:
    """按连着的生成节点估算 token；没连或参数不全时按 640x352、5 秒算。"""
    width, height = output_size(ASPECTS.get(output.get("aspect")) or 16 / 9, RESOLUTIONS.get(output.get("resolution"), 640 * 352))
    seconds = min(15.0, max(1.0, float(output.get("seconds") or 5)))
    return tiering.output_tokens(width, height, seconds, float(output["fps"]) if str(output.get("fps")) in FRAME_RATES else 12.5)


def build_plan(body: dict) -> dict:
    # 正在生成时，显存和内存大多是这次任务自己占着的，按剩下的空闲量重算会误报成“全在硬盘”
    if (plan := tiering.running) is not None:
        return {**plan.to_dict(), "problem": "", "running": True}
    options = {
        "tier_mode": body.get("tier_mode") if body.get("tier_mode") in tiering.MODES else tiering.MODE_AUTO,
        "vram_reserve_gb": max(0.0, float(body.get("vram_reserve_gb") or 0)),
        "ram_reserve_gb": max(0.0, float(body.get("ram_reserve_gb") or 0)),
    }
    problem, model = "", None
    try:
        model = _model(body)
        tiering.read_layout(model)
    except Exception as exc:
        problem, model = str(exc), None
    data = plan_for(model, options, _tokens(body.get("output") or {})).to_dict()
    data.update(problem=problem, running=False)
    return data


def test_disk(body: dict) -> dict:
    speed = tiering.measure_disk(_model(body).main)
    return {"speed": speed}


def register_routes() -> None:
    global _registered
    if _registered:
        return
    try:
        from aiohttp import web
        from server import PromptServer  # type: ignore

        table = PromptServer.instance.routes
    except Exception:
        return  # 不在 ComfyUI 里（例如跑测试）
    _registered = True

    def endpoint(work):
        async def handler(request):
            try:
                body = await request.json()
                if not isinstance(body, dict):
                    raise ValueError("请求格式不对")
                return web.json_response(await asyncio.to_thread(work, body))
            except Exception as exc:
                return web.json_response({"error": str(exc)}, status=400)

        return handler

    table.post("/feihou_magi2/plan")(endpoint(build_plan))
    table.post("/feihou_magi2/disk_speed")(endpoint(test_disk))
