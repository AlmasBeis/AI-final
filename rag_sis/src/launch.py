"""Windows demo launcher. Only bind to loopback."""
import os
import shutil
import subprocess
import sys
import time
import webbrowser
from pathlib import Path

import requests

from src.config import ROOT, load_config

URL = "http://127.0.0.1:8501"


def ready(url):
    try:
        return requests.get(url, timeout=1).ok
    except requests.RequestException:
        return False


def main():
    if ready(URL + "/_stcore/health"):
        webbrowser.open(URL)
        return
    llm = load_config()["llm"]
    host = llm["host"]
    exe = shutil.which("ollama") or str(Path(os.environ["LOCALAPPDATA"]) / "Programs/Ollama/ollama.exe")
    if not ready(host + "/api/version"):
        if not Path(exe).is_file():
            raise SystemExit("Please install Ollama first. See README.md.")
        subprocess.Popen([exe, "serve"], creationflags=subprocess.CREATE_NO_WINDOW)
        for _ in range(30):
            if ready(host + "/api/version"):
                break
            time.sleep(0.5)
        else:
            raise SystemExit("Ollama did not start.")
    models = requests.get(host + "/api/tags", timeout=5).json()["models"]
    if not any(m["name"] == llm["model"] for m in models):
        subprocess.run([exe, "pull", llm["model"]], check=True)
    print("Open", URL, "and keep this window open. Press Ctrl+C to stop.")
    sys.exit(subprocess.call([sys.executable, "-m", "streamlit", "run", "app.py",
                              "--server.address=127.0.0.1", "--server.port=8501",
                              "--server.headless=false", "--browser.serverAddress=127.0.0.1",
                              "--browser.gatherUsageStats=false"], cwd=ROOT))


if __name__ == "__main__":
    main()
