"""Start the dashboard and open it in the browser (used by start.sh / start.bat).

Runs Streamlit headless, so there is no first-run e-mail prompt that would
leave a non-technical user staring at a frozen window, then opens the
browser once the server reports healthy.
"""
from __future__ import annotations

import subprocess
import sys
import time
import urllib.request
import webbrowser
from pathlib import Path


def main(port: int = 8501) -> int:
    app = Path(__file__).resolve().parent.parent / "app.py"
    cmd = [sys.executable, "-m", "streamlit", "run", str(app), "--server.headless=true",
           f"--server.port={port}", "--browser.gatherUsageStats=false"]
    proc = subprocess.Popen(cmd)
    url = f"http://localhost:{port}"
    for _ in range(180):
        if proc.poll() is not None:
            print("The dashboard stopped while starting; see the messages above.")
            return proc.returncode or 1
        try:
            urllib.request.urlopen(url + "/_stcore/health", timeout=1)
            break
        except OSError:
            time.sleep(1)
    print(f"\nQuantSignal is running at {url}  — close this window (or press Ctrl+C) to stop.\n")
    webbrowser.open(url)
    try:
        return proc.wait()
    except KeyboardInterrupt:
        proc.terminate()
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
