"""Run by the rtseg-python of an installed app for check_update.py: rtseg-python use_data.py save|show

`save` changes settings in the person's own data folder through the app's server. Both print what a person would find
there: the version, the settings and the jobs with the checksums of their results.
"""
import hashlib
import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

from desktop import settings


class ComputeServer(BaseHTTPRequestHandler):
    """As much of a compute server as the app needs before it saves the address and the key."""
    def do_GET(self):
        content = json.dumps({"service": "rtsegmentator-compute", "protocol": 1, "version": "0", "ready": True, "tasks": ["total"]}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)


def main(action):
    root = settings.data_root()
    settings.configure(root)
    from desktop.instance import Instance
    from desktop.selftest import Checks
    from desktop.shell import Shell
    instance = Instance(root)
    assert instance.acquire(), "The app is still running"
    shell = Shell(root, instance)
    shell.start_portal()
    app = Checks(shell, None, None)
    if action == "save":
        server = HTTPServer(("127.0.0.1", 0), ComputeServer)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        for path, value in (("/server", {"url": f"http://127.0.0.1:{server.server_port}", "key": "key-of-the-update-test"}),
                            ("", {"backend": "server", "gpu": "L4"})):
            app.ask("/api/v1/compute" + path, json.dumps(value).encode(), "PUT", Content_Type="application/json")
    compute = app.ask("/api/v1/compute")
    jobs = {job["id"]: [job["status"], hashlib.sha256(app.request(f"/api/v1/jobs/{job['id']}/result")[1]).hexdigest()]
            for job in app.ask("/api/v1/jobs")["jobs"]}
    print(json.dumps({"version": app.ask("/api/v1/config")["version"], "jobs": jobs,
                      "settings": [compute["settings"], compute["server"]["connected"], compute["server"]["url"]]}), flush=True)
    shell.finish()
    os._exit(0)


main(sys.argv[1])
