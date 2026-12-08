"""Bundle the local server for the current OS and architecture."""
from pathlib import Path
import os
import subprocess
import sys

root = Path(__file__).resolve().parents[1]
server = root / "miniptrade-server"
electron = root / "miniptrade-electron"
assets = {
    server / "webui": "webui",
    server / "examples": "examples",
    electron / "icon.png": ".",
    electron / "node_modules/echarts/dist": "node_modules/echarts/dist",
    electron / "node_modules/monaco-editor/min/vs": "node_modules/monaco-editor/min/vs",
}

if __name__ == "__main__":
    arguments = [
        sys.executable, "-m", "PyInstaller", "--noconfirm", "--onedir",
        "--name", "miniptrade-server", "--distpath", str(electron / "backend"),
        "--workpath", str(root / "build" / "desktop"), "--specpath", str(root / "build"),
        "--collect-submodules", "uvicorn", "--collect-submodules", "converters",
    ]
    for directory, destination in assets.items():
        arguments += ["--add-data", f"{directory}{os.pathsep}{destination}"]
    subprocess.run([*arguments, str(server / "server.py")], check=True, cwd=root)
