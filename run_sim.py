#!/usr/bin/env python3
"""Окно с виртуальной рукой и столом одной командой. Порты свои, настоящему robotd не мешает.

python run_sim.py [номер сцены]
"""
import subprocess
import sys
import time
from pathlib import Path

from remote import robotd_alive

HERE = Path(__file__).resolve().parent
HTTP, UDP, AGENT = "18765", "18766", "18770"
URL = f"http://127.0.0.1:{HTTP}"

if __name__ == "__main__":
    seed = str(int(sys.argv[1])) if len(sys.argv) > 1 else "0"
    robot = subprocess.Popen([sys.executable, HERE / "robotd.py", "--sim", "--scene", seed, "--cameras", "", "--http-port", HTTP, "--udp-port", UDP])
    try:
        while not robotd_alive(URL):
            if robot.poll() is not None:
                sys.exit("robotd не запустился, причина выше")
            time.sleep(0.1)
        sys.exit(subprocess.call([sys.executable, HERE / "app.py", "--robotd", "--robotd-url", URL, "--udp-port", UDP, "--agent-port", AGENT]))
    finally:
        robot.terminate()
        robot.wait(10)
