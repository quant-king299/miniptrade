"""Check the bundled server in an empty user configuration."""
import json
import os
from pathlib import Path
import socket
import subprocess
import tempfile
import time
from urllib.error import URLError
from urllib.request import urlopen

root = Path(__file__).resolve().parents[1]
name = "miniptrade-server"
backend = root / "miniptrade-electron/backend" / name / (name + (".exe" if os.name == "nt" else ""))
with socket.socket() as listener:
    listener.bind(("127.0.0.1", 0))
    port = listener.getsockname()[1]
base = f"http://127.0.0.1:{port}"
with tempfile.TemporaryDirectory() as home:
    with subprocess.Popen([str(backend), "--port", str(port)],
                          env=dict(os.environ, MINIPTRADE_HOME=home)) as process:
        try:
            for attempt in range(60):
                if process.poll() is not None:
                    raise RuntimeError("Bundled backend exited during startup")
                try:
                    with urlopen(base + "/api/health", timeout=2) as response:
                        assert json.load(response)["status"] == "ok"
                    break
                except (URLError, TimeoutError):
                    time.sleep(1)
            else:
                raise RuntimeError("Bundled backend did not become ready")

            for resource in ("/", "/icon.png", "/vendor/echarts/echarts.min.js",
                             "/vendor/monaco/loader.js"):
                with urlopen(base + resource, timeout=5) as response:
                    assert response.read(1), resource
            assert len(list((Path(home) / "strategies").glob("*.py"))) == 3
        finally:
            process.terminate()
