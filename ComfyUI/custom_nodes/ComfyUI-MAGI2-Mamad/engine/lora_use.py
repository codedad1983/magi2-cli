"""A LoRA can say in its own header how strong it wants to be: "use": "strength_model 0, sound_strength 1". 'Load LoRA' fills that in when somebody chooses the file, see web/lora_use.js."""
import re

NAMES = "strength_model", "sound_strength", "first_step", "last_step", "start_percent", "end_percent"


def use(path):
    """{name of an input: number}, {} if the file says nothing. Only numbers, and only for these inputs."""
    from .lora import _open
    try:
        says = str(_open(path)[1].get("use") or "")[:500]
    except ValueError:                                               # not a LoRA, or cut off: the Run says so
        return {}
    return {name: float(value) for name, value in re.findall(r"(\w+)\s*[:=]?\s*(-?\d{1,5}(?:\.\d{1,4})?)(?![\w.])", says) if name in NAMES}


def routes(server, loras):
    """loras: gives name -> path of the installed ones. No other file is read."""
    from aiohttp import web
    import asyncio

    @server.routes.get("/magi2_home/lora")
    async def lora(request):
        def look():
            path = loras().get(request.query.get("name", ""))
            return use(path) if path else {}
        return web.json_response({"use": await asyncio.get_running_loop().run_in_executor(None, look)})
