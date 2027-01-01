"""Device adapter. A lease holder uses one known account and one verified action at a time."""
from dataclasses import replace
import json
from pathlib import Path
import re
import time
from uuid import uuid4

from ..config import load_config
from ..errors import FlowError, Refused
from ..flow import return_to_village
from ..home_evidence import storage_detail_visible
from ..live_session import connect
from ..objectives import read_progress
from ..overlay import Recovery, candidate, phase_end_notice
from ..preflight import storage
from ..recovery import RETRY_REGION, _require_retry
from ..routine_config import GoalConfig, RoutineConfig, TaskSpec
from ..single_round import PACKAGE, SingleRunner, inventory, prepare_queue
from ..task_ledger import file_hash
from ..task_plans import Preferences
from ..task_startup import SERIAL, Startup, account_reference, check_maa, idle_dialog, state
from .goals import Plan
from .store import Wallet


def profile(path, folder, kind):
    config = load_config(path)
    if config.hybrid_ai.api_key_env != "DEEPSEEK_API_KEY":
        raise Refused("仅可使用既有 DeepSeek 环境配置")
    if kind in ("regular", "event"):
        task = TaskSpec("battle", "resources", strategy="event_line" if kind == "event" else "edrag_hybrid",
                        max_battles=1, max_searches=1, goal=GoalConfig(battles=1))
    else:
        task = TaskSpec(kind, kind)
    config = replace(config, routine=RoutineConfig((task,), max_searches=1, max_gold=1800),
                     runtime=replace(config.runtime, report_dir=folder, dry_run=False))
    return prepare_queue(config)


class Reloaded(FlowError):
    """A verified reload was sent. Discard the old window binding."""


class NetworkReview(FlowError):
    """An independent read of the same error is due after the observation interval."""


def ordinary_disconnect(frame):
    if frame.scene != "disconnected" or frame.confidence < .9:
        return False
    rows = frame.observations.get("ocr", [])
    text = "".join("".join(r["text"].split()) for r in rows)
    if re.search("设备|登录|登陆|账号|帐号|购买|支付|充值|维护|切换|更新|验证|封禁|异地", text):
        return False
    _require_retry(frame)
    if "连接中断" in text:
        required = (("连接中断", 275, 330),
                    ("与服务器失去连接，请检查您的网络连接后再次尝试。", 325, 375),
                    ("重试", 380, 460))
        for label, low, high in required:
            hits = [r for r in rows if r.get("text") == label and .95 <= r.get("confidence", 0) <= 1
                    and len(r.get("bbox", ())) == 4 and 305 <= r["bbox"][0] < r["bbox"][2] <= 975
                    and low <= r["bbox"][1] < r["bbox"][3] <= high]
            if len(hits) != 1:
                return False
        buttons = [b for b in frame.observations["buttons"] if b.get("name") == "retry"]
        return (len(buttons) == 1 and buttons[0].get("text") == "重试"
                and tuple(buttons[0]["bbox"]) == tuple(hits[0]["bbox"]))
    return idle_dialog(frame) or any(
        re.fullmatch(r"(?:您已与服务器断开连接|与服务器断开连接|网络连接已断开|您已断开连接)[。！!]?",
                     "".join(r["text"].split())) and r["confidence"] >= .93
        and 305 <= r["bbox"][0] < r["bbox"][2] <= 975 and 320 <= r["bbox"][1] <= 380 for r in rows)


def _loading_caption(frame, rows):
    if any(r["text"] == "正在载入" and r["confidence"] >= .95
           and 580 <= r["bbox"][1] <= 620 for r in rows):
        return True
    # Whole-screen OCR occasionally clips the fourth character. Require
    # the exact native crop of all four glyphs, including that character.
    hits = [r for r in rows if r["text"] == "正在载" and .99 <= r["confidence"] <= 1
            and 596 <= r["bbox"][0] < r["bbox"][2] <= 677
            and 590 <= r["bbox"][1] < r["bbox"][3] <= 625]
    if len(hits) != 1 or not getattr(frame, "screenshot_path", None):
        return False
    import hashlib
    from ..images import read_frame
    pixels = read_frame(frame.screenshot_path)
    return (pixels is not None and pixels.shape == (1440, 2560, 3)
            and hashlib.sha256(pixels[1190:1232, 1200:1360].tobytes()).hexdigest() in {
                "b5b931e1b2be27e7fa372233903f8f61a4c2903272f8e7ee8fd0a07715b7a54b",
                "0e41b6228e6864508f0914109f8f5f8e05e30af0ca3fa32e8f58b4f9d177764f",
            })


def transient_load_failure(frame):
    """Recognize a dropped connection during loading, never an account choice."""
    o = frame.observations
    if (frame.scene != "popup" or frame.confidence < .8 or o.get("account_in_use")
            or tuple(o.get("source_resolution", ())) != (2560, 1440)):
        return False
    rows = o.get("ocr", [])
    # "切换目标" appears in the Inferno Tower hint below the loading bar.
    if any(re.search("设备|账号|帐号|切换|密码|验证|绑定|封禁|异地|更新|支付|购买|充值|维护|重新登录",
                     "".join(r["text"].split()).replace("切换目标", "") if r.get("bbox") and r["bbox"][1] >= 640
                     else "".join(r["text"].split())) for r in rows):
        return False
    dialog = [r for r in rows if r.get("bbox") and 265 <= r["bbox"][1] <= 465]
    if len(dialog) != 3 or not _loading_caption(frame, rows):
        return False
    for label, y in (("登录失败", 294), ("请稍后重试。", 334), ("重试", 408)):
        hit = [r for r in dialog if r["text"] == label and .97 <= r["confidence"] <= 1
               and 316 <= r["bbox"][0] < r["bbox"][2] <= 450 and abs(r["bbox"][1] - y) <= 6]
        if len(hit) != 1:
            return False
    buttons = o.get("buttons", [])
    if len(buttons) != 1 or buttons[0].get("text") != "重试":
        return False
    _require_retry(frame)
    return tuple(buttons[0]["bbox"]) == tuple(hit[0]["bbox"])


def recent_socket_timeout(adb, pid, since):
    """Read only the pinned game's recent error tag. Never retain or transmit log text."""
    now = time.time()
    lines = adb.run(["shell", "logcat", "-d", "--pid=" + pid, "-v", "epoch", "-t", "500",
                     "GameApp:E", "*:S"], serial=SERIAL, timeout_sec=6, check=False)
    if lines.returncode:
        return False
    for line in lines.stdout.splitlines():
        error = re.match(r"^\s*(\d+\.\d+)\s+(\d+)\s+\d+\s+E\s+GameApp\s*:.*SocketTimeoutException.*timed out", line)
        if error and error[2] == pid and max(since, now - 900) < float(error[1]) <= now:
            return True
    return False


def plain_loading_screen(frame):
    o = frame.observations
    rows = o.get("ocr", [])
    return (frame.scene == "starting" and frame.confidence >= .65 and o.get("frame_id")
            and not o.get("account_in_use") and not o.get("buttons")
            and tuple(o.get("source_resolution", ())) == (2560, 1440)
            and len(rows) == 3 and all(r["confidence"] >= .95 for r in rows)
            and rows[0]["text"] == "部落冲突" and 70 <= rows[0]["bbox"][1] <= 100
            and rows[1]["text"] == "正在载入" and 580 <= rows[1]["bbox"][1] <= 605
            and rows[2]["bbox"][1] >= 640
            and not re.search("账号|帐号|登录|验证|更新|支付|绑定|充值|封禁|维护|密码|异地", rows[2]["text"]))


class Device:
    def __init__(self, store, task, path, stop, *, strict=False):
        self.store, self.task, self.path, self.stop = store, task, Path(path), stop
        self.wallet = Wallet(store, task)
        self.folder = store.path.parent / "runs" / task
        self.marker = Path.home() / ".autococ/single-pending.json"
        self.strict = strict
        self.session = None
        self.reference = account_reference()
        self.run = None
        self.binding = [SERIAL, file_hash(self.reference), file_hash(self.path)]
        with store.change(task) as s:
            if s.setdefault("binding", self.binding) != self.binding:
                raise Refused("配置或指定账号参考已变化，不能自动续办")

    def log(self, event, **data):
        self.store.log(self.task, event=event, run=self.run, **data)

    def phase(self, text):
        with self.store.change(self.task) as s:
            if s["status"] == "running":
                s["phase"] = text

    def disconnect(self):
        if self.session:
            session, self.session = self.session, None
            session.__dict__.pop("event", None)
            session.progress_callback = None
            session.close()

    def open(self, s):
        self.disconnect()
        check_maa()
        if [SERIAL, file_hash(self.reference), file_hash(self.path)] != self.binding:
            raise Refused("任务期间配置或指定账号参考发生变化")
        if (self.path.parent / "reports/desktop-resume.json").exists():
            raise Refused("存在第一版未续办任务，需先复核")
        if storage(self.folder) < 3 * 1024**3:
            raise Refused("剩余空间不足 3 GiB")
        if (self.path.parent / "reports/STOP").exists():
            raise Refused("存在停止标记")
        action = s["action"] or {}
        recover = None
        if self.marker.exists():
            marker = json.loads(self.marker.read_bytes())
            recover = marker["action"]
            if (marker["run"] != action.get("run") or recover not in ("battle", "collect", "request")
                    or recover != {"regular": "battle", "event": "battle"}.get(action.get("kind"), action.get("kind"))):
                raise Refused("存在其他未决操作，保留原标记")
        self.run = uuid4().hex
        config = profile(self.path, self.folder, "train")
        self.config = config
        now = time.monotonic()
        startup = Startup(config, Preferences(), self.stop, lambda e: self.phase(e["text"]), now, now+900)
        self.startup = startup
        if action.get("kind") == "close":
            # Never open a fresh game or reissue shutdown to check a prior close.
            status = state(startup.command("info", "--vmindex", "1"))
            if status == "stopping":
                raise FlowError("等待 MuMu 1 完成关机")
            if status != "off":
                raise Refused("关闭请求结果不明，禁止重复发送")
            return
        adb = startup.connect()
        directory = self.folder / self.run
        if recover:
            # Bind the owner to the original UUID without overwriting the original evidence.
            directory /= action["run"]
        session = connect(config, adb, SERIAL, directory, reference=self.reference, stop_event=self.stop,
                          recover_action=recover)
        self.session = session
        session.agent_daily = True
        session.recognizer.recognize_defense_result = True
        session.recognizer.recognize_scroll = recover == "battle"
        session.agent_home = self.home_reference
        session.desktop_allowance = self.wallet
        session.collection_guard = session.pending
        session.pending.before_begin = self.before_input
        session.allow_free_overflow = False
        session.startup_wait = startup.wait
        session.recovery = Recovery(enabled=True)
        session.boundary = "launch"
        session.event = self._trace(session.event)
        try:
            self.restore(startup, action)
            startup.confirm(session)
        finally:
            session.startup_wait = None
        session.begin_task()
        session.boundary = None
        if s.get("gems") is not None and inventory(session.last_snapshot)["gems"] != s["gems"]:
            self.review_increase(s)
        if not action and not self.marker.exists():
            self.remember_home(session.last_snapshot)
        if s.get("diagnosed"):
            with self.store.change(self.task) as current:
                current.pop("diagnosed", None)
        self.log("主村账号已确认", startup=startup.log.get("total_sec"))

    def review_increase(self, s):
        from .gem_review import verify

        session = self.session
        after = inventory(session.last_snapshot)
        if (self.strict or not s.get("action") or session.pending.action != "battle"
                or not session.verified_home or after["gems"] <= s["gems"]):
            raise Refused("宝石读数变化，挂起复核")
        session.pending._check_owner("battle")
        receipt = next((e for e in self.store.recent(self.task) if e["event"] == "工具回执"), None)
        inputs = verify(self.folder, s, after, receipt)
        first = session.last_snapshot.observations.get("frame_id")
        frame = session.observe("review-battle-increase")
        obs = frame.observations
        if (not first or not obs.get("frame_id") or first == obs["frame_id"] or obs.get("repeated_pixels")
                or obs.get("account_in_use") or not session.verified_home or inventory(frame) != after):
            raise Refused("宝石读数变化，回村复核不一致")
        session.check_device()
        session.pending._check_owner("battle")
        proof = dict(token=s["action"]["id"], battle=s["action"]["run"], inputs=inputs,
                     before=s["gems"], after=after["gems"], frames=[first, obs["frame_id"]])
        # Persist the verified increase before normal owner-checked reconciliation.
        # Never confirm a pending marker here or treat this as strict accounting.
        with self.store.change(self.task, version=s["version"]) as current:
            if (current["status"] != "running" or current["action"] != s["action"]
                    or current["gems"] != s["gems"] or self.stop.is_set()):
                raise Refused("宝石复核期间任务已变化")
            current["gem_review"] = proof
            current["gems"] = after["gems"]
        s["gems"] = after["gems"]
        self.log("战后宝石净增加，已核对输入与主村，来源未确认", **proof)

    def remember_home(self, frame):
        """Keep just the latest verified HUD, independently of evidence rotation."""
        from ..device_reader import _check_home
        path = self.folder.parent / "last-verified.png"
        raw = frame.screenshot_path.read_bytes()
        _check_home(self.reference.read_bytes(), raw)
        proof = dict(binding=self.binding, run=self.run, stamp=time.time(), gems=inventory(frame)["gems"],
                     digest=file_hash(frame.screenshot_path))
        for target, data in ((path, raw), (path.with_suffix(".json"), json.dumps(proof).encode())):
            temp = target.with_suffix("." + uuid4().hex)
            with temp.open("xb") as out:
                out.write(data)
            temp.replace(target)

    def home_reference(self):
        from ..device_reader import _check_home
        from ..hybrid_battle_map import image_at
        path = self.folder.parent / "last-verified.png"
        meta = path.with_suffix(".json")
        if (self.marker.exists() or any(p.is_symlink() or not p.is_file() for p in (path, meta))):
            raise FlowError("缺少已核实的近期主村或存在未决操作，保留战报")
        proof = json.loads(meta.read_bytes())
        if (proof.get("binding") != self.binding or not 0 <= time.time() - proof["stamp"] < 86400
                or type(proof.get("gems")) is not int or not re.fullmatch("[0-9a-f]{32}", proof["run"])
                or file_hash(path) != proof["digest"]):
            raise FlowError("近期主村参考已改变或失效，保留战报")
        _check_home(self.reference.read_bytes(), path.read_bytes())
        image = image_at(path)
        if file_hash(path) != proof["digest"]:
            raise FlowError("读取期间主村参考发生变化")
        return image, proof["gems"], proof["run"]

    def before_input(self, action):
        with self.store.change(self.task) as s:
            current = s["action"]
            if not current or s["status"] != "running":
                raise FlowError("任务已暂停或停止，取消新操作")
            if action == "battle" and s["version"] != current["version"]:
                raise FlowError("搜敌前计划发生变化，回村重读")
            current["sent"] = True

    def _trace(self, original):
        def event(kind, **data):
            if kind == "star_bonus_action":
                from ..star_bonus import bonus_step, follows
                step = bonus_step(data["proof"])
                self.session.check_device()
                self.session.pending._check_owner("battle")
                with self.store.change(self.task) as s:
                    a = s["action"]
                    if (not a or not a.get("sent") or a["kind"] not in ("regular", "event")
                            or a["run"] != self.session.directory.name or self.stop.is_set()
                            or s["status"] not in ("running", "pausing")
                            or not follows(a.get("bonus_step"), step)):
                        raise Refused("胜利之星进度变化，禁止重复输入")
                    a["bonus_step"] = step
            original(kind, **data)
            placed = (kind == "timeline_effect" and data["command"]["kind"] in ("deploy_troop", "deploy_hero")
                      or kind == "event_line_verified")
            if placed or kind in ("search_reserved", "battle_candidate", "timeline_command"):
                if kind == "timeline_command" and data["command"]["kind"] == "select":
                    return
                with self.store.change(self.task) as s:
                    action = s["action"]
                    if placed:
                        action["deployed"] = True
                    elif kind == "search_reserved":
                        action["reserved"] = True
                        s["searches"] += 1
                    elif kind == "battle_candidate":
                        action["scouted"] = True
                    else:
                        action["attempted"] = True
        return event

    def restore(self, startup, action):
        session = self.session
        frame = session.observe("agent-stage")
        scene = frame.scene
        self.log("现场复核", scene=scene)
        if scene == "account_in_use" or frame.observations.get("account_in_use"):
            raise Refused("账号被其他设备占用")
        if scene == "village" and storage_detail_visible(frame):
            self.dismiss_storage_detail(frame)
            return
        if scene == "starting" and plain_loading_screen(frame):
            self.check_stalled_start(frame)
        if scene == "popup" and transient_load_failure(frame):
            self.restart_frozen_load(frame)
        if scene == "disconnected":
            if not ordinary_disconnect(frame):
                raise Refused("非普通断线，禁止重新载入")
            again = session.observe("agent-reload-check")
            if (not ordinary_disconnect(again) or not frame.observations.get("frame_id")
                    or not again.observations.get("frame_id")
                    or again.observations["frame_id"] == frame.observations.get("frame_id")):
                raise FlowError("断线画面已变化")
            with self.store.change(self.task) as s:
                if s["status"] != "running" or self.stop.is_set():
                    raise FlowError("任务已暂停或停止，取消重新载入")
                if time.time() - s.get("last_reload", 0) < 90:
                    raise FlowError("等待上一轮重连")
                s["last_reload"] = time.time()
            session.click(again, "retry", region=RETRY_REGION)
            self.log("已点击重新载入")
            self.stop.wait(6)
            raise Reloaded("重连后重新绑定设备与账号")
        if scene == "battle" and not session.pending.action:
            from .defense import defender, review
            if defender(frame, live=True):
                review(self, frame, live=True)
                raise NetworkReview("正在防守，等待实时战报")
        if scene == "popup" and frame.observations.get("matched_reasons") == ["verified_live_defense_result"]:
            from .defense import review
            review(self, frame, live=False)
            return
        if ((scene == "popup" and frame.observations.get("victory_scroll"))
                or (scene == "unknown" and action.get("scroll_step")
                    and session.pending.action == "battle")):
            from .scroll import recover
            recover(self, frame, action)
            return
        if scene == "popup" and phase_end_notice(frame):
            self.dismiss_phase_end(frame)
            return
        if (scene in ("unknown", "popup") and action.get("kind") == "ore_inventory"
                and any(r.get("text") == "英雄装备" for r in frame.observations.get("ocr", []))):
            from .ore_return import resume
            resume(self, action)
            return
        if scene == "popup" and candidate(frame):
            session.recovery.recover(session, frame)
            return
        state = self.store.load(self.task)
        if (scene in ("unknown", "popup") and state["retries"] >= 2
                and scene not in state.get("diagnosed", [])):
            from .planner import diagnose
            suggestion = diagnose(self.wallet, scene, action.get("kind") in ("regular", "event"),
                                   self.run, stop=self.stop)
            with self.store.change(self.task) as current:
                current.setdefault("diagnosed", []).append(scene)
            self.log("受限恢复建议", suggestion=suggestion)
            if suggestion == "pause":
                raise Refused("无法确定当前弹窗，等待复核")
            if suggestion == "wait":
                raise FlowError("等待画面恢复")
        if not action:
            return
        if scene in ("search", "training", "request", "clan_chat", "donation"):
            session.boundary = None
            return_to_village(session, initial_snapshot=frame)
        if action["kind"] not in ("regular", "event") or session.pending.action != "battle":
            return
        if scene == "battle_reward":
            self.resume_bonus(frame, action)
            return
        if scene in ("enemy_village", "battle"):
            # No replay, no surrender. Wait for the server to end the match.
            self.phase("等待已有战斗结束")
            frame = session.wait_for({"settlement", "village"}, timeout_sec=245,
                                     label="agent-finish", purpose="settlement", poll_interval_sec=5)
            startup.deadline = time.monotonic() + 75
        if frame.scene == "settlement":
            if frame.observations.get("battle_reward_claim"):
                raise Refused("存在未核实的奖励，请复核")
            session.click(frame, "return_home")
            session.wait_for({"village"}, timeout_sec=45, label="agent-return")
            self.log("从已确认结算回村")

    def resume_bonus(self, frame, action):
        from ..star_bonus import _current, bonus_step, finish_star_bonus, follows
        session = self.session
        session.pending._check_owner("battle")
        if (not action.get("deployed") or not action.get("sent") or session.directory.name != action["run"]
                or not re.fullmatch("[a-f0-9]{32}", action["run"])):
            raise Refused("奖励缺少已实投的战斗记录")
        step = bonus_step(_current(session, frame))
        previous = action.get("bonus_step")
        if previous is None:
            # Older interrupted battles journalled attempted steps before input.
            # Replay evidence only. Never infer the last step from the current UI.
            path = self.folder / action["run"] / "events.jsonl"
            if not path.is_file() or path.resolve() != path:
                raise Refused("缺少原战斗步骤记录")
            with path.open("rb") as stream:
                for line in stream:
                    event = json.loads(line)
                    if event["kind"] != "star_bonus_action":
                        continue
                    stage = bonus_step(event["proof"])
                    if (event["run"] != action["run"] or event["battle_id"] != action["id"]
                            or not follows(previous, stage)):
                        raise Refused("胜利之星记录与战斗不符")
                    previous = stage
            if previous is not None:
                with self.store.change(self.task) as s:
                    if s["action"] != action or s["status"] != "running":
                        raise FlowError("战斗进度已变化")
                    s["action"]["bonus_step"] = previous
        if not follows(previous, step):
            raise Refused("胜利之星步骤未前进，禁止重放")
        receipt = {}
        session.battle_id = action["id"]
        session.live_timeline = True
        finish_star_bonus(session, frame, [], receipt, previous=previous)
        self.log("胜利之星回村复核", previous=previous, steps=len(receipt["actions"]))

    def dismiss_storage_detail(self, first):
        """A previously opened storage panel must never supply village balances."""
        from ..device_reader import _check_home
        from ..resource_capacity import read_tooltip_capacity, verified_tooltip
        session = self.session
        if (session.client_version, session.client_version_code) != ("19.32.21", 190032022):
            raise FlowError("储量详情版本不匹配")
        provider = session.recognizer.provider
        seen = set()
        previous = None
        for i in range(2):
            session.check_device()
            frame = first if i == 0 else session.observe("storage-detail-recheck")
            o = frame.observations
            key = o.get("frame_id")
            if (frame.scene != "village" or not storage_detail_visible(frame)
                    or not key or key in seen or o.get("repeated_pixels")
                    or o.get("source_resolution") != [2560, 1440]
                    or not 0 <= time.monotonic() - o.get("observed_at_monotonic", 0) <= 10):
                raise FlowError("储量详情画面变化，等待复核")
            seen.add(key)
            _check_home(self.reference.read_bytes(), frame.screenshot_path.read_bytes())
            proofs = []
            for name in ("gold", "elixir", "dark_elixir"):
                proof = read_tooltip_capacity(frame.screenshot_path, name, provider, session.client_version)
                if proof and verified_tooltip(frame, name, proof, provider, session.client_version):
                    proofs.append((name, proof["capacity"]))
            if len(proofs) != 1 or (previous and proofs != previous):
                raise FlowError("储量详情证据不足，等待复核")
            previous = proofs
        if session.pending.action:
            session.pending._check_owner(session.pending.action)
        else:
            session.pending.check()
        session.check_device()
        with self.store.change(self.task) as s:
            action = (s["action"] or {}).get("id", "startup")
            if s.get("detail_closed") == action:
                raise Refused("已尝试关闭储量详情，禁止重复输入")
            if self.stop.is_set() or s["status"] != "running":
                raise FlowError("任务已暂停或停止")
            s["detail_closed"] = action
        session.tap(frame, (980, 12), reason="Close reverified storage detail")
        self.log("关闭已复核的储量详情", resource=proofs[0][0])
        self.stop.wait(1)

    def check_stalled_start(self, frame):
        """A socket timeout can freeze the loading bar without any retry control."""
        session = self.session
        state = self.store.load(self.task)
        record, issued = self.load_attempt(state)
        last = record.get("restart_retry") or issued
        if (not last or state.get("gems") is None or state.get("bar_restart")
                or not state.get("last_reload", 0) < last["at"]
                or not 300 <= time.time() - last["at"] <= 900
                or session.capture.serial != SERIAL or session.config.runtime.dry_run):
            return
        session.check_device()
        adb = session.capture.adb
        pid = adb.run(["shell", "pidof", PACKAGE], serial=SERIAL, timeout_sec=5).stdout.strip()
        if not pid.isdecimal() or pid != last["pid"] or not recent_socket_timeout(adb, pid, last["at"]):
            return
        proof = dict(pid=pid, digest=file_hash(frame.screenshot_path), retry=last["at"])
        prior = state.get("bar_check")
        uid = frame.observations["frame_id"]
        if not prior or any(prior.get(k) != v for k, v in proof.items()):
            with self.store.change(self.task) as s:
                s["bar_check"] = dict(proof, at=time.time(), frame=uid, run=self.run)
            raise NetworkReview("核实网络超时后的载入进度")
        if prior["run"] == self.run or prior["frame"] == uid or not 90 <= time.time() - prior["at"] <= 600:
            return
        again = session.observe("agent-recheck-bar")
        if (not plain_loading_screen(again) or not again.observations.get("repeated_pixels")
                or again.observations["frame_id"] in (uid, prior["frame"])
                or file_hash(again.screenshot_path) != proof["digest"]):
            return
        check_maa()
        session.check_device()
        with self.store.change(self.task) as s:
            if (s["status"] != "running" or self.stop.is_set() or s.get("bar_restart")
                    or s.get("bar_check") != prior or s.get("last_reload") != state["last_reload"]):
                raise FlowError("现场变化，取消重启")
            s["bar_restart"] = dict(at=time.time(), pid=pid, run=self.run)
        session.check_device()
        with session.device_call("restart_stalled_game"):
            adb.run(["shell", "am", "force-stop", PACKAGE], serial=SERIAL, timeout_sec=6)
        self.log("重启网络超时后进度停滞的游戏")
        self.stop.wait(4)
        raise Reloaded("重新核实载入进度及主村")

    def restart_frozen_load(self, first):
        """Restart at most once. A persistent network prompt needs a separate timed check."""
        session = self.session
        state = self.store.load(self.task)
        if (state.get("gems") is None
                or not 0 <= time.time() - state.get("last_reload", 0) <= 1800):
            raise Refused("载入失败，无法确认重连状态")
        if time.time() - state["last_reload"] < 90:
            raise FlowError("等待上一轮重连")
        if state.get("frozen_restart"):
            self.retry_after_restart(first, state)
            return
        seen = {first.observations.get("frame_id")}
        for _ in range(2):
            if self.stop.wait(3):
                raise FlowError("已取消重启")
            session.check_device()
            frame = session.observe("agent-load-recheck")
            uid = frame.observations.get("frame_id")
            if (not uid or uid in seen or None in seen or not transient_load_failure(frame)
                    or not frame.observations.get("repeated_pixels")):
                raise FlowError("载入画面变化，重新核对")
            seen.add(uid)
        check_maa()
        session.check_device()
        if session.capture.serial != SERIAL or session.config.runtime.dry_run:
            raise Refused("未核实目标实例")
        with self.store.change(self.task) as s:
            if (s["status"] != "running" or self.stop.is_set() or s.get("frozen_restart")
                    or s.get("last_reload") != state.get("last_reload")):
                raise FlowError("状态变化，取消重启")
            s["frozen_restart"] = True
            s["frozen_frame"] = first.observations["frame_id"]
        session.check_device()
        with session.device_call("restart_frozen_game"):
            session.capture.adb.run(["shell", "am", "force-stop", PACKAGE], serial=SERIAL, timeout_sec=6)
        self.log("重启断线后载入卡住的游戏")
        self.stop.wait(4)
        raise Reloaded("重新核实游戏前台与账号")

    def retry_after_restart(self, frame, state):
        """Verify the same transient dialog in two separately bound checks minutes apart."""
        session = self.session
        # A later verified home followed by a new disconnect is a new incident.
        # Preserve earlier checks and issued attempts across process restarts.
        record, issued = self.load_attempt(state)
        previous = record.get("load_check")
        uid = frame.observations.get("frame_id")
        if (not uid or state.get("frozen_frame") == uid or record.get("restart_retry") or not transient_load_failure(frame)
                or frame.observations.get("repeated_pixels") or session.capture.serial != SERIAL
                or session.config.runtime.dry_run):
            raise Refused("载入重试已用尽或当前提示无法核实")
        check_maa()
        session.check_device()
        pid = session.capture.adb.run(["shell", "pidof", PACKAGE], serial=SERIAL, timeout_sec=5).stdout.strip()
        if not pid.isdecimal():
            raise Refused("无法唯一核实游戏进程")
        if issued:
            if issued.get("pid") != pid or issued.get("run") == self.run or issued.get("frame") == uid:
                raise Refused("载入重试后现场无法核实")
            if time.time() - issued["at"] < 300:
                raise FlowError("等待最近一次网络重试")
            if not recent_socket_timeout(session.capture.adb, pid, issued["at"]):
                raise Refused("未核实新的游戏网络超时")
        with self.store.change(self.task) as s:
            record, current = self.load_attempt(s)
            if (s["status"] != "running" or self.stop.is_set() or record.get("restart_retry") or current != issued
                    or state["last_reload"] != s.get("last_reload") or previous != record.get("load_check")):
                raise Refused("重试前任务状态已改变")
            if not previous:
                record["load_check"] = dict(at=time.time(), pid=pid, frame=uid, run=self.run)
            elif (previous["pid"] != pid or previous["frame"] == uid or previous["run"] == self.run
                  or not 90 <= time.time() - previous["at"] <= 600):
                raise Refused("载入等待期间进程或现场已改变")
            else:
                record["restart_retry"] = dict(at=time.time(), pid=pid, frame=uid, run=self.run)
        if not previous:
            raise NetworkReview("网络载入未恢复，等待独立复查")
        session.check_device()
        session.click(frame, "retry", region=RETRY_REGION)
        self.log("重启后复核载入错误并重试")
        self.stop.wait(6)
        raise Reloaded("等待服务器重试后重新核实游戏")

    @staticmethod
    def load_attempt(s):
        record = Device.load_record(s)
        issued = None
        # Two further pairs of observations at most, within the original 30-minute window.
        for _ in range(2):
            if not record.get("restart_retry"):
                break
            issued = record["restart_retry"]
            record = record.setdefault("network_recheck", {})
        return record, issued

    @staticmethod
    def load_record(s):
        verified = s.get("observed") or 0
        previous = (s.get("restart_retry") or {}).get("at")
        if previous and previous < verified < s.get("last_reload", 0):
            return s.setdefault("later_loads", {}).setdefault(str(verified), {})
        return s

    def dismiss_phase_end(self, first):
        session = self.session
        state = self.store.load(self.task)
        if state.get("notice_attempted") or state.get("gems") is None:
            raise Refused("精工阶段公告需先核实账号，禁止重复点击")
        ids = set()
        for i in range(2):
            session.check_device()
            frame = first if not i else session.observe("phase-notice-check")
            o = frame.observations
            gems = [r for r in o["ocr"] if r["text"] == str(state["gems"]) and r["confidence"] >= .94
                    and 1130 <= r["bbox"][0] < r["bbox"][2] <= 1240 and 164 <= r["bbox"][1] < r["bbox"][3] <= 208]
            if (frame.scene != "popup" or not phase_end_notice(frame) or len(gems) != 1
                    or not o.get("frame_id") or o["frame_id"] in ids or o.get("repeated_pixels")
                    or not 0 <= time.monotonic() - o["observed_at_monotonic"] <= 8):
                raise FlowError("精工阶段公告发生变化，保留现场")
            ids.add(o["frame_id"])
        if session.pending.action:
            session.pending._check_owner(session.pending.action)
        else:
            session.pending.check()
        with self.store.change(self.task) as s:
            if s["status"] != "running" or s.get("notice_attempted"):
                raise FlowError("状态变化，取消关闭公告")
            s["notice_attempted"] = True
        session.tap(frame, (965, 159), reason="Close verified defense phase notice")
        self.log("关闭已核实的精工阶段公告")
        self.stop.wait(1)

    def observe(self, s):
        self.open(s)
        session = self.session
        plan = Plan(**s["plan"])
        values = inventory(session.last_snapshot)
        capacities = {}
        if plan.stock and not s["queue"] and not s["action"] and not s.get("sealed"):
            spec = TaskSpec("stock", "resources", strategy="edrag_hybrid", goal=plan.goal)
            progress = read_progress(session, spec)
            values = progress.values
            capacities = {k: progress.target[k] for k in plan.full}
        return values, capacities

    def reconcile(self, s):
        action = s["action"]
        kind = action["kind"]
        if not self.session:
            return dict(confirmed=True)
        values = inventory(self.session.last_snapshot)
        if kind == "close":
            raise Refused("关闭请求结果不明，禁止重复发送")
        pending = self.session.pending
        if pending.action:
            if kind == "request":
                raise Refused("求援已发出但未核实，禁止重放")
            if values["gems"] != s["gems"]:
                raise Refused("待核实宝石变化")
            before = s["last_home"]
            exact_search = (not action.get("attempted") and not action["deployed"]
                            and action.get("reserved") and values == {**before, "gold": before["gold"] - 1800})
            self.log("未决动作回村复核", token=action["id"], action=kind, inventory=values,
                     deployed=action["deployed"], strict_accounting=bool(exact_search))
            if self.strict and kind in ("regular", "event") and not exact_search:
                raise Refused("未决搜敌或战斗未通过严格核账")
            pending.confirm(pending.action)
        if self.strict and kind in ("regular", "event") and action["deployed"]:
            raise Refused("已复核回村，但本场严格核账未完成")
        if kind == "ore_inventory":
            # open() may have just recovered the panel. The pre-open snapshot
            # cannot contain that receipt, so read it before deciding to retry.
            current = self.store.load(self.task)
            if current.get("action") != action or current["status"] != "running":
                raise FlowError("盘点任务已变化")
            receipt = current.get("ore_return")
            if not receipt:
                return None
            if (receipt["token"] != action["id"] or not self.session.verified_home
                    or values != current["last_home"] or values != s["last_home"]):
                raise Refused("查矿石返回后的账号或库存未核实")
            return dict(status="succeeded", recovered=True, ores=receipt["amounts"])
        if kind == "train":
            return None
        if kind in ("collect", "request") and not action.get("sent"):
            # Re-observe free maintenance only if its irreversible boundary was never reached.
            return None
        if kind in ("regular", "event"):
            return dict(ended=True, deployed=action["deployed"], recovered=True)
        return dict(recovered=True, skipped=True)

    def inspect_ore_zoom(self, token, values):
        from ..current_ore import close_view
        from ..device_reader import _check_home
        from ..session import issue_zoom

        session = self.session
        first = getattr(session, "last_snapshot", None)
        if first is None or not close_view(first, values):
            return
        if (not session.verified_home or session.searches_left or session.capture.serial != SERIAL
                or (session.client_version, session.client_version_code) != ("19.32.21", 190032022)):
            raise FlowError("未确认查矿石的主村视角")
        session.check_device()
        frame = session.observe("ore-close-view")
        a, b = first.observations, frame.observations
        if (not close_view(frame, values) or a["frame_id"] == b["frame_id"]
                or first.screenshot_path == frame.screenshot_path
                or not 0 < b["observed_at_monotonic"] - a["observed_at_monotonic"] <= 12):
            raise FlowError("主村近景变化，未调整镜头")
        _check_home(self.reference.read_bytes(), frame.screenshot_path.read_bytes())
        check_maa()
        session.pending.check()
        session._validate_snapshot(frame)
        with self.store.change(self.task) as s:
            action = s.get("action") or {}
            if (s.get("ore_zoom") or s["status"] != "running" or self.stop.is_set()
                    or action.get("kind") != "ore_inventory" or action.get("id") != token
                    or action.get("version") != s["version"] or action.get("run") != self.run
                    or not 0 <= time.monotonic() - b["observed_at_monotonic"] <= 8):
                raise FlowError("主村近景已调整或计划变化，禁止重复缩放")
            s["ore_zoom"] = dict(run=self.run, frames=[a["frame_id"], b["frame_id"]])
        issue_zoom(session)
        self.log("盘点前缩小已核验的主村近景")
        raise Reloaded("缩放后重新核实主村与资源")

    def perform(self, kind, token, values):
        if [SERIAL, file_hash(self.reference), file_hash(self.path)] != self.binding:
            raise Refused("启动后配置或账号参考发生变化")
        session = self.session
        session.pending.check()
        session.check_device()
        if kind == "close":
            check_maa()
            self.startup.deadline = time.monotonic() + 60
            if state(self.startup.command("info", "--vmindex", "1")) != "ready":
                raise Refused("实例状态已变化")
            session.check_device()
            self.startup.command("control", "-v", "1", "shutdown")
            while state(self.startup.command("info", "--vmindex", "1")) != "off":
                self.startup.wait()
            return dict(confirmed=True)
        config = profile(self.path, self.folder, kind)
        session.config = config
        runner = SingleRunner(config, None, SERIAL, stop_event=self.stop, recovery=kind != "event")
        runner.balance = runner.initial = values
        session.begin_task()
        battle = kind in ("regular", "event")
        session.searches_left = session.battle_search_limit = int(battle)
        session.battle_id = token
        session.progress_callback = self.phase
        if kind == "ore_inventory":
            session.inspect_ore_zoom = lambda: self.inspect_ore_zoom(token, values)
        try:
            result = runner._handler("battle" if battle else kind)(session)
        finally:
            if kind == "ore_inventory":
                del session.inspect_ore_zoom
        m = result.metrics
        d = m.get("deployment") or {}
        row = dict(status=result.status, reason=result.reason[:240], ended=bool(m.get("rounds_completed")
                   and m.get("returned_home")), deployed=bool(d.get("deployed_units") or d.get("heroes")),
                   victory=m.get("victory"), strict_ok=bool(m.get("inventory_reconciled")),
                   gold=m.get("confirmed_search_cost_gold"), stars=m.get("stars"),
                   ores={k: v["amount"] for k, v in ((m.get("inventory") or {}).get("ores") or {}).items()},
                   unavailable=kind == "event"
                   and result.status == "limited" and not d.get("attempted_placements"))
        self.log("工具回执", tool=kind, token=token, **row)
        if session.pending.action or result.status == "failed" and not (battle and row["ended"]):
            raise FlowError(result.reason)
        if self.strict and battle and row["ended"] and not row["strict_ok"]:
            raise Refused("开发严格核账失败")
        return row

    def compact(self, *, failed=False, reconciled=None):
        # Trim only this adapter's session and the exact run just reconciled.
        if not self.session or self.marker.exists():
            return
        self._trim(self.session.directory / "frames", failed)
        if reconciled and re.fullmatch("[a-f0-9]{32}", reconciled):
            self._trim(self.folder / reconciled / "frames", True)
            # Each reconnect has its own parent, even across process restarts.
            # Only retire its evidence after the exact original action cleared.
            for attempt in self.folder.iterdir():
                if (re.fullmatch("[a-f0-9]{32}", attempt.name) and attempt.is_dir()
                        and attempt.resolve() == attempt):
                    self._trim(attempt / reconciled / "frames", True)

    def _trim(self, directory, failed):
        if (not directory.is_relative_to(self.folder) or not directory.is_dir() or directory.resolve() != directory
                or self.marker.exists()):
            return
        files = sorted(p for p in directory.glob("*.png")
                       if not p.is_symlink() and p.is_file() and re.fullmatch(r"\d{5}-[\w-]+\.png", p.name))
        # A bounded number of return frames is enough for steady-state evidence.
        # Preserve the first and last failure frames when compacting an interrupted run.
        remove = files[1:-5] if failed else files[:-1]
        for path in remove:
            if not path.is_symlink():
                path.unlink()
