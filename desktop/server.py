"""The portal's web server in a thread of this process, on a free port of 127.0.0.1."""
import socket
import sys
import threading
import time

import uvicorn


class Server:
    def __init__(self):
        self.socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        if sys.platform == "win32":
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        self.socket.bind(("127.0.0.1", 0))
        self.port = self.socket.getsockname()[1]
        self.thread = self.uvicorn = self.error = None

    def start(self, app, timeout=120):
        self.uvicorn = uvicorn.Server(uvicorn.Config(
            app, log_config=None, access_log=False, lifespan="on", server_header=False, ws="none",
            timeout_graceful_shutdown=2))
        self.thread = threading.Thread(target=self.run, name="server", daemon=True)
        self.thread.start()
        deadline = time.monotonic() + timeout
        while not self.uvicorn.started:
            if not self.thread.is_alive() or time.monotonic() > deadline:
                raise RuntimeError("The local server did not start.") from self.error
            time.sleep(0.02)

    def run(self):
        try:
            self.uvicorn.run(sockets=[self.socket])
        except BaseException as exc:
            self.error = exc

    def stop(self, timeout=70):  # app.leave_running_job may need 65 s to release a Colab session.
        if self.thread and self.thread.is_alive():
            self.uvicorn.should_exit = True
            self.thread.join(timeout)
        self.socket.close()
