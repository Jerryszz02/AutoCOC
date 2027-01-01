"""Private loopback desktop. No device access from page loads or history reads."""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
from threading import Lock
import time
import webbrowser

from ..errors import AutoCOCError, FlowError
from .engine import Engine
from .goals import confirm, initial, TERMINAL
from .planner import propose
from .review import review, stopped_battle
from .store import Store, Wallet

FILES = Path(__file__).parent / "ui"
TYPES = {"index.html": "text/html", "app.js": "text/javascript", "style.css": "text/css",
         "village.svg": "image/svg+xml"}


class Desktop:
    def __init__(self, store, config):
        self.store, self.config = store, config
        self.engine = None
        self.lock = Lock()
        self.seen = time.monotonic()

    def active(self):
        e = self.engine
        return e and e.thread and e.thread.is_alive()

    def state(self, task):
        with self.store.transaction() as db:
            history = []
            for key, row in db.execute("SELECT id,state FROM tasks ORDER BY rowid DESC LIMIT 400"):
                s = json.loads(row)
                if not s.get("desktop"):
                    continue
                history.append(dict(id=key, plan=s["plan"], status=s["status"], started=s["started"]))
                if len(history) == 40:
                    break
        if task is None:
            task = next((h["id"] for h in history if h["status"] not in TERMINAL), None)
        result = dict(history=history, id=task, development=self.store.development,
                      owner=self.engine.task if self.active() else None)
        if task:
            s = self.store.load(task)
            if not s.get("desktop"):
                raise FlowError("非桌面任务")
            if s["status"] == "draft" and not self.active():
                pending = stopped_battle(self.store)
                if pending:
                    result["review"] = pending[0]
            with self.store.transaction() as db:
                messages = db.execute("""SELECT json_extract(detail,'$.text') FROM events
                    WHERE task=? AND json_extract(detail,'$.event')='用户'
                    ORDER BY rowid DESC LIMIT 100""", (task,)).fetchall()
            result.update(state=s, bill=self.store.bill(task), events=self.store.recent(task),
                          messages=[row[0] for row in reversed(messages)])
        return result

    def call(self, op, task=None, **args):
        self.seen = time.monotonic()
        if op == "state":
            return self.state(task)
        if op == "new":
            if self.active():
                raise FlowError("请先停止当前任务")
            return self.state(self.store.create(dict(initial(), desktop=True)))
        if op == "manual":
            subprocess.Popen([sys.executable, "-m", "autococ.gui", "--config", str(self.config)],
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            return {}
        s = self.store.load(task)
        if not s.get("desktop") or s["status"] in TERMINAL:
            raise FlowError("历史记录仅供查看")
        if self.active() and self.engine.task != task:
            raise FlowError("其他任务正在运行")
        if op == "propose":
            suggestion = propose(Wallet(self.store, task), args["text"], args["message"])
            return suggestion
        with self.lock:
            if op == "review" and not self.active():
                review(self.store, self.config, task, args["version"], args["expected"])
            elif op == "plan":
                confirm(self.store, task, args["version"], args["message"], args["plan"],
                        args.get("mode", "set"), budget=args.get("budget", ...), preview=args.get("preview"))
                if args.get("text"):
                    self.store.log(task, event="用户", text=args["text"][:500])
            elif op == "budget":
                self.store.adjust(task, args["budget"], args["version"])
                self.store.log(task, event="任务预算已调整", amount=args["budget"])
            elif op == "start":
                if self.active():
                    raise FlowError("执行器已启动")
                if args["version"] != s["version"]:
                    raise FlowError("计划已更新，请重新核对")
                engine = Engine(self.store, task, self.config)
                engine.start(args["version"])
                self.engine = engine
            elif op in ("pause", "resume", "stop") and self.active() and self.engine.task == task:
                self.engine.control(op, version=args["version"] if op == "resume" else None)
            else:
                raise FlowError("无法操作该任务")
        return self.state(task)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send_data(self, body, mime="application/json", status=200):
        self.send_response(status)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Security-Policy", "default-src 'self'; object-src 'none'; "
                         "style-src 'self' 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        filename = "index.html" if self.path == "/" else self.path.removeprefix("/")
        if filename not in TYPES or self.headers.get("Host") != self.server.host:
            return self.send_error(404)
        self.send_data((FILES / filename).read_bytes(), TYPES[filename])

    def do_POST(self):
        if (self.path != "/agent" or self.headers.get("Host") != self.server.host
                or self.headers.get("Origin") != "http://" + self.server.host
                or not secrets.compare_digest(self.headers.get("X-AutoCOC", ""), self.server.token)):
            return self.send_error(403)
        try:
            length = int(self.headers["Content-Length"])
            if not 0 < length < 16384:
                raise ValueError
            data = json.loads(self.rfile.read(length))
            result = self.server.app.call(**data)
        except AutoCOCError as exc:
            return self.send_data(json.dumps({"error": str(exc)[:200]}).encode(), status=400)
        except Exception:
            return self.send_data(json.dumps({"error": "请检查任务参数、配置或模型回复"}).encode(), status=400)
        self.send_data(json.dumps(result).encode())


def server(app):
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    srv.app, srv.token = app, secrets.token_urlsafe(32)
    srv.host = f"127.0.0.1:{srv.server_port}"
    srv.timeout = 1
    return srv


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("config.toml"))
    parser.add_argument("--development", action="store_true")
    args = parser.parse_args()
    config = args.config.resolve()
    if args.development:
        store = Store(config.parent / "reports/phase2/phase2.sqlite3", development=True)
    else:
        path = Path.home() / ".autococ/agent/tasks.sqlite3"
        store = Store(path, initialize=not path.exists())
    app = Desktop(store, config)
    with server(app) as srv:
        url = "http://" + srv.host + "/#" + srv.token
        chrome = Path(os.environ.get("PROGRAMFILES", "")) / "Google/Chrome/Application/chrome.exe"
        if chrome.is_file():
            subprocess.Popen([str(chrome), "--app=" + url])
        else:
            webbrowser.open(url)
        while time.monotonic() - app.seen < 90 or app.active():
            srv.handle_request()
            if time.monotonic() - app.seen > 90 and app.active():
                s = store.load(app.engine.task)
                if s["status"] == "running":
                    app.engine.control("pause")
                elif s["status"] not in ("pausing", *TERMINAL):
                    app.engine.stop.set()
                    app.engine.wake.set()
                    app.engine.thread.join()


if __name__ == "__main__":
    main()
