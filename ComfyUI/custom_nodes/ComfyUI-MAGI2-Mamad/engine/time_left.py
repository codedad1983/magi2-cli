"""Tells the page how long each step should take. web/finished.js counts down from it, and corrects it with the steps as they come."""
import logging


def tell(seconds, rounds=1):
    """seconds: of every step by calculation. rounds: how often all steps are made, for clips that don't fit on the card together. A fault here never stops a clip."""
    try:
        from server import PromptServer
        server = PromptServer.instance
        if server.client_id:                                         # never to other clients
            server.send_sync("magi2_home_steps", dict(node=str(server.last_node_id), seconds=[round(float(s), 2) for s in seconds], rounds=int(rounds)), server.client_id)
    except Exception as e:
        logging.getLogger("MAGI-2 Home").debug("No time left for the page: %s", e)
