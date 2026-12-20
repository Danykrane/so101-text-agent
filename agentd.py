#!/usr/bin/env python3
"""agentd: текстовые команды для SO-101. HTTP API в agent/contracts.py, порт 127.0.0.1:8770.

Sim: robotd.py --sim --scene --cameras '', зрение агент выберет сам по mode из /state. Порты: --robotd URL, --udp-port, --port.
Момент agentd не включает: только пользователь в окне или robotctl.
"""

from __future__ import annotations

import argparse
import json
import signal
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from agent.contracts import AGENT_PORT
from agent.core import SQUEEZE, Agent, Cameras
from remote import RemoteDriver, robotd_alive


class Handler(BaseHTTPRequestHandler):
    agent: Agent

    def log_message(self, fmt, *args):
        pass

    def _send(self, code: int, body: dict) -> None:
        data = json.dumps(body, ensure_ascii=False, default=lambda v: v.tolist()).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        url = urlparse(self.path)
        if url.path == "/scene":
            try:
                return self._send(200, self.agent.scene())
            except RuntimeError as e:  # зрение еще грузится или камеры не отвечают
                return self._send(409, {"error": str(e)})
        if url.path != "/status":
            return self._send(404, {"error": "нет такого пути"})
        self._send(200, self.agent.status(int(parse_qs(url.query).get("since", ["0"])[0])))

    def do_POST(self):
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
            if self.path == "/command":
                self._send(200, {"task_id": self.agent.command(str(body["text"])[:500], body.get("at"))})
            elif self.path == "/cancel":
                self.agent.cancel()
                self._send(200, {"ok": True})
            else:
                self._send(404, {"error": "нет такого пути"})
        except (ValueError, KeyError, TypeError) as e:
            self._send(400, {"error": f"неверный запрос: {e}"})
        except RuntimeError as e:  # robotd не отвечает
            self._send(409, {"error": str(e)})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sim", action="store_true", help="зрение из сцены robotd --sim --scene; без ключа решает mode из /state")
    ap.add_argument("--squeeze", type=float, default=SQUEEZE, help="%% сжатия предмета ниже точки касания, больше = сильнее")
    ap.add_argument("--port", type=int, default=AGENT_PORT)
    ap.add_argument("--robotd", default="http://127.0.0.1:8765")
    ap.add_argument("--udp-port", type=int, default=8766)
    args = ap.parse_args()
    robot = RemoteDriver(args.robotd.rstrip("/"), ("127.0.0.1", args.udp_port), on_log=lambda m: print(m, flush=True))
    agent = Handler.agent = Agent(robot, squeeze=min(max(args.squeeze, 0.5), 3.0))  # выше 3 %: мандарин раздавит

    def connect():  # robotd могут запустить позже; /status отвечает и без него
        while not robotd_alive(robot.port):
            time.sleep(0.3)
        robot.start()

    def load_eyes():  # модели грузятся секунды: /status в это время отвечает, ready=false
        try:
            while robot.state is None and not args.sim:  # пока robotd нет, неизвестно, железо это или sim
                time.sleep(0.1)
            if args.sim or robot.call("/state")["mode"] == "sim":
                from agent.sim import SimPerception

                eyes = SimPerception(robot)
                agent.frames, agent.perception = eyes.frames, eyes
            else:
                from agent.perception import load

                agent.frames, agent.perception = Cameras(robot), load()
        except Exception as e:  # noqa: BLE001 — причину должен увидеть пользователь в окне
            agent.error = f"Зрение не загрузилось: {e}"
            print(agent.error, flush=True)

    threading.Thread(target=load_eyes, daemon=True).start()
    threading.Thread(target=connect, daemon=True).start()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    server.daemon_threads = True
    print(f"agentd: http://127.0.0.1:{args.port}, {args.robotd}", flush=True)

    def quit_(*_):
        # serve_forever нельзя останавливать из его же потока, а сигнал приходит именно в него
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, quit_)
    signal.signal(signal.SIGINT, quit_)
    server.serve_forever(poll_interval=0.1)
    if Handler.agent.busy:
        try:
            Handler.agent.cancel()
        except RuntimeError as e:
            print(f"Остановить руку не удалось: {e}", flush=True)  # robotd встанет сам: lease траектории
    robot.close()


if __name__ == "__main__":
    main()
