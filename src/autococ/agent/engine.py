"""A single foreground owner holds the OS lease across retries, pauses and budget waits."""
from threading import Event, Thread
import time

from ..errors import FlowError, Refused, StopRequested
from ..queue_lock import run_lock
from ..task_ledger import BalanceUnavailable
from ..task_runtime import performance_scope
from ..task_startup import awake
from .device import Device, NetworkReview, Reloaded
from .goals import Plan, TERMINAL, begin, finish, pick
from .store import BudgetError

LABELS = dict(collect="收集资源", request="免费求援", train="检查军队", regular="常规战斗", event="活动赠兵",
              ore_inventory="盘点矿石", close="关闭 MuMu 1")


def backoff(n):
    return min(300, 2 ** min(9, max(n, 1)))


class Engine:
    def __init__(self, store, task, path, *, factory=Device, strict=False):
        self.store, self.task, self.path = store, task, path
        self.factory, self.strict = factory, strict
        self.stop, self.wake, self.ready = Event(), Event(), Event()
        self.failure = None
        self.thread = None
        self.device = None

    def start(self, version):
        if self.thread is not None:
            raise FlowError("执行器已启动")
        self.thread = Thread(target=self.run, args=(version,), name="AutoCOC-agent", daemon=False)
        self.thread.start()
        self.ready.wait()
        if self.failure:
            raise self.failure

    def control(self, command, *, version=None):
        if not self.thread or not self.thread.is_alive():
            raise FlowError("此窗口未持有操作权")
        with self.store.change(self.task, version=version) as s:
            if s["status"] in TERMINAL:
                raise FlowError("任务已结束")
            if command == "stop":
                self.stop.set()
                s.update(status="stopped", phase="已停止", ended=time.time())
            elif command == "pause" and s["status"] in ("running", "budget", "waiting"):
                s.update(status="pausing", phase="暂停中，正在收尾")
            elif command == "resume" and s["status"] in ("paused", "budget", "waiting", "blocked"):
                s.update(status="running", phase="重新核对账号和现场", retries=0)
            else:
                raise FlowError("当前状态不能执行此操作")
            s["version"] += 1
        self.store.log(self.task, event=command)
        self.wake.set()

    def run(self, version):
        try:
            with run_lock(), awake(), performance_scope():
                self.device = self.factory(self.store, self.task, self.path, self.stop, strict=self.strict)
                with self.store.change(self.task, version=version) as s:
                    if s["status"] in TERMINAL or not s["plan"]:
                        raise FlowError("任务不可启动")
                    Plan(**s["plan"])
                    s.update(started=s["started"] or time.time(), status="running", phase="核对主村",
                             version=version+1)
                self.ready.set()
                self.store.log(self.task, event="取得操作权")
                try:
                    self.loop()
                finally:
                    self.device.disconnect()
        except StopRequested:
            with self.store.change(self.task) as s:
                s.update(status="stopped", phase="已停止", ended=time.time())
        except Exception as exc:
            self.failure = exc
            if self.ready.is_set():
                with self.store.change(self.task) as s:
                    if s["status"] not in TERMINAL:
                        s.update(status="blocked", phase="执行器异常退出，需核实现场再继续")
                self.store.log(self.task, event="执行器异常退出", error=type(exc).__name__)
        finally:
            self.ready.set()

    def loop(self):
        while not self.stop.is_set():
            self.wake.clear()
            s = self.store.load(self.task)
            if s["status"] in TERMINAL:
                break
            if s["status"] == "pausing":
                with self.store.change(self.task) as current:
                    if current["status"] == "pausing":
                        phase = "已暂停，继续时先复核本次操作" if current["action"] else "已暂停"
                        current.update(status="paused", phase=phase)
                continue
            if s["status"] != "running":
                self.wake.wait(15)
                continue
            try:
                self.step(s)
            except Exception as exc:
                if self.stop.is_set():
                    break
                self.on_error(exc)
                if isinstance(self.device, Device):
                    self.device.compact(failed=True)
            finally:
                self.device.disconnect()

    def on_error(self, exc):
        message = str(exc)[:220] if isinstance(exc, FlowError) else type(exc).__name__
        status = "running"
        if isinstance(exc, BudgetError):
            status = "budget"
        elif isinstance(exc, Refused) or any(k in message for k in (
                "account_in_use", "其他设备", "其他未决", "未核实的奖励", "宝石变化", "MAA",
                "不在前台", "禁止抢占", "仅支持国际服", "未配置", "停止标记")):
            status = "blocked"
        with self.store.change(self.task) as s:
            if s["status"] != "running":
                s["last_error"] = message
                return
            s["retries"] += 1
            s["issues"] = s.get("issues", 0) + 1
            delay = backoff(s["retries"]) if status == "running" else 0
            if isinstance(exc, BalanceUnavailable):
                delay = max(30, delay)
            if isinstance(exc, Reloaded):
                delay = 2  # The new binding must be checked promptly. Repeated taps have a separate cooldown.
            if isinstance(exc, NetworkReview):
                delay = 95  # A scheduled read must not inherit the delay for repeated failed actions.
            record, _ = Device.load_attempt(s)
            if record.get("load_check") and not record.get("restart_retry") and delay:
                delay = max(delay, int(record["load_check"]["at"] + 95 - time.time()))
            s.update(phase=message + (f" · {delay} 秒后复查" if delay else ""),
                     status=status, retry_at=time.time()+delay if delay else None)
            if "昵称区域" in message and s["retries"] >= 3:
                s.update(status="blocked", phase="无法核实账号，已挂起")
        self.device.log("异常", error=message, delay=delay)
        if delay:
            self.wake.wait(delay)

    def step(self, snapshot):
        d = self.device
        if snapshot["action"]:
            d.open(snapshot)
            result = d.reconcile(snapshot)
            d.log("续办复核", token=snapshot["action"]["id"], result=result)
            with self.store.change(self.task) as s:
                if result is None:
                    s["action"] = None
                else:
                    finish(s, snapshot["action"]["id"], result)
                if "close" in s["finished"] and s["status"] == "running":
                    s.update(status="done", phase=s["outcome"], ended=time.time())
            if isinstance(d, Device):
                d.compact(failed=True, reconciled=snapshot["action"].get("run"))
            return
        values, capacities = d.observe(snapshot)
        now = time.time()
        with self.store.change(self.task) as s:
            if s["status"] != "running" or s["version"] != snapshot["version"]:
                return
            if values["gems"] != s.setdefault("gems", values["gems"]):
                raise Refused("宝石变化，停止输入")
            if s.get("last_reload", 0) > s.get("observed", 0):
                # This is the first verified home after a disconnect. A new
                # maintenance action must not inherit a five-minute network delay.
                s.update(retries=0, retry_at=None)
            s.update(inventory=values, last_home=values, capacities=capacities, observed=now)
            kind = pick(s, now)
            if kind == "done":
                s.update(status="done", phase=s["outcome"], ended=now)
            elif kind in ("observe", "wait_gold"):
                s.update(phase="等待可用金币" if kind == "wait_gold" else "库存待重读")
        d.log("库存判定", inventory=values, capacities=capacities, next=kind,
              count=s["count"], maintenance=s["maintenance"])
        if kind in ("done", "observe", "wait_gold"):
            d.compact()
            if kind != "done":
                self.wake.wait(60 if kind == "wait_gold" else 3)
            return
        if kind == "regular":
            d.wallet.preflight()
        with self.store.change(self.task) as s:
            if s["status"] != "running" or s["version"] != snapshot["version"]:
                return
            token = begin(s, kind)
            s["action"]["run"] = d.run
            s["phase"] = LABELS[kind]
        d.log("动作开始", tool=kind, token=token)
        result = d.perform(kind, token, values)
        with self.store.change(self.task) as s:
            finish(s, token, result)
            if result.get("unavailable") and not s["fallback"] and s["status"] == "running":
                s.update(status="blocked", phase="未能确认活动赠兵")
            if kind == "close" and s["status"] == "running":
                s.update(status="done", phase=s["outcome"], ended=time.time(), inventory=values)
        d.log("动作完成", tool=kind, token=token, count=s["count"], result=result)
        if result.get("status") != "failed":
            d.compact()
        elif isinstance(d, Device):
            d.compact(failed=True)
        if kind in ("event", "regular") and not result.get("deployed"):
            self.wake.wait(max(5, backoff(s["empty_rounds"])))
