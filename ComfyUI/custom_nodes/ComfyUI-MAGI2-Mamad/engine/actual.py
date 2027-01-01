"""One private timing event per sampler call, even when it runs several clips in sequence."""
import logging
import time
from contextlib import contextmanager
from contextvars import ContextVar

from . import shown

_reports = ContextVar("magi2_sampler_reports", default=None)


def collect(reports):
    shown.remember(reports)
    current = _reports.get()
    if current is not None:
        current.extend(reports)


@contextmanager
def timed(node_id):
    reports = []
    token = _reports.set(reports)
    start = time.perf_counter()
    try:
        yield
    finally:
        _reports.reset(token)
    if node_id is None or not reports:
        return
    try:
        from server import PromptServer
        server = PromptServer.instance
        if server.client_id:                                        # never broadcast to other clients
            server.send_sync("magi2_home_actual", dict(
                node=str(node_id), total_s=time.perf_counter() - start,
                steps_s=sum(row[2] for r in reports for row in r["rows"]),
                wait_s=sum(r["waited"] for r in reports)), server.client_id)
    except Exception as e:
        logging.getLogger("MAGI-2 Home").debug("Could not display the sampler time: %s", e)
