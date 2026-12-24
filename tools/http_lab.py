"""Serve the local FastAPI application over a real loopback socket for integration checks."""

import socket
import threading
import time
from contextlib import contextmanager

import requests
import uvicorn

from tools.launch import HTTP_LOOP


@contextmanager
def live(app):
    with socket.socket() as sock, requests.Session() as session:
        session.trust_env = False
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        instance = uvicorn.Server(
            uvicorn.Config(app, loop=HTTP_LOOP, log_level="error", access_log=False)
        )
        worker = threading.Thread(
            target=instance.run, kwargs={"sockets": [sock]}, daemon=True
        )
        worker.start()
        try:
            start = time.monotonic()
            while not instance.started:
                if not worker.is_alive() or time.monotonic() - start > 45:
                    raise RuntimeError("Failed to start the local test server")
                time.sleep(0.03)
            yield session, f"http://127.0.0.1:{port}"
        finally:
            instance.should_exit = True
            worker.join(90)
            if worker.is_alive():
                raise RuntimeError("Test server did not shut down")
