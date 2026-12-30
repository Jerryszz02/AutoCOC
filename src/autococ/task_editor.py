"""Task-specific editors. Edit dataclass copies, never rebuild a task from a subset of fields."""
from dataclasses import replace
from decimal import Decimal, InvalidOperation
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, ttk

from .desktop import TASK_LABELS
from .plans import ACCEPT_RISK, GAMES_MODES, NAMES
from .routine_config import BATTLE_KINDS, GoalConfig
from .task_plans import goal_key, new_task
from .task_widgets import BLUE, INK, LINE, MUTED, PAPER, SOFT, WARN, button, clear, divider, font, label, row

GOALS = {"count": "指定场数", "full": "打满资源", "clan": "部落竞赛", "event": "刷活动"}
STYLES = {"two_edge": "单边投放", "fixed": "战前固定计划", "edrag_hybrid": "雷龙清边",
          "file": "自定义策略文件", "edrag_line": "旧版雷龙", "verified": "旧版已验证策略"}
INFO = {
    "collect": ("收集主村中可领取的资源，回村核对库存。", "没有可收集气泡或库存已满时跳过。"),
    "request": ("免费请求一次援军，不使用宝石加速。", "冷却中或城堡已满时跳过。未能确认发送结果时停下，不重复提交。"),
    "train": ("打开军队页面，读取兵种、数量与容量后回村。", "只读检查，不训练或替换部队。每场战斗前仍会再次检查。"),
    "ore_inventory": ("读取闪亮、璀璨和星辉矿石，不领取或消耗。", "请在 19.32.21 单独运行，关闭周期维护与异常恢复。"),
    "event_reward": ("只领取选中的免费档位并核实到账，不购买通行证。", "需要当期活动及对应适配。当前仅有旧版标定。"),
    "donate": ("捐兵已暂停。", "保留原方案设置，不会执行。"),
}


def title(task):
    if task.kind == "clan_games" and task.games_mode == "read_only":
        return "只读部落竞赛"
    if task.strategy == "event_line":
        return "活动赠兵一字划"
    if task.kind in BATTLE_KINDS:
        return "自动战斗"
    return "领取免费奖励" if task.kind == "event_reward" else TASK_LABELS[task.kind]


def minutes(text):
    total = Decimal(text) * 60
    if not total.is_finite() or abs(total-round(total)) > Decimal(".0000001"):
        raise ValueError()
    return int(round(total))


class Editor:
    @property
    def selected(self):
        return self.plan.tasks[self.index]

    def set_task(self, **changes):
        tasks = list(self.plan.tasks)
        tasks[self.index] = replace(self.selected, **changes)
        self.plan = replace(self.plan, tasks=tuple(tasks))
        self.summary()

    def set_goal(self, **changes):
        self.set_task(goal=replace(self.selected.goal, **changes))

    def set_pref(self, **changes):
        self.pref = replace(self.pref, **changes)
        self.summary()

    def set_plan(self, **changes):
        self.plan = replace(self.plan, **changes)
        self.summary()

    def change_event(self, track):
        old = self.selected
        if old.event_track == track:
            return
        self.drafts[old.id, "event-" + old.event_track] = (old, False)
        saved = self.drafts.get((old.id, "event-" + track))
        if saved:
            event = replace(saved[0], enabled=old.enabled)
        else:
            event = replace(old, event_track=track, strategy="two_edge", strategy_file="",
                            goal=GoalConfig(target=10 if track else 1000))
        self.set_task_object(event)
        self.summary()

    def change_goal(self, key):
        old = self.selected
        current_key = "full" if old.id in self.empty_stocks else goal_key(old)
        if current_key == key:
            return
        self.empty_stocks.discard(old.id)
        if current_key == goal_key(old):
            self.drafts[old.id, current_key] = (old, old.id in self.pref.fixed)
        fixed = set(self.pref.fixed) - {old.id}
        saved = self.drafts.get((old.id, key))
        if saved:
            task, active = saved
        else:
            active = old.id in self.pref.fixed and key in ("count", "full")
            kind = {"clan": "clan_games", "event": "event"}.get(key, "resources")
            task = new_task(kind, task_id=old.id)
            if kind == "resources" and old.kind == "resources":
                task = replace(old, goal=task.goal)
            if key == "full":
                task = replace(task, goal=GoalConfig(full_resources=("gold", "elixir")))
        if active:
            fixed.add(old.id)
        self.pref = replace(self.pref, fixed=tuple(sorted(fixed)))
        self.set_task_object(replace(task, enabled=old.enabled))
        self.advanced = False
        self.render()

    def set_task_object(self, task):
        self.plan = replace(self.plan, tasks=(*self.plan.tasks[:self.index], task, *self.plan.tasks[self.index+1:]))

    def note(self, text, *, warn=False):
        line = row(self.fields, pady=(3, 9))
        text_label = label(line, text, color=WARN if warn else MUTED, size=14, wraplength=490)
        line.bind("<Configure>", lambda e: text_label.configure(wraplength=max(260, e.width-6)))

    def field(self, text):
        box = row(self.fields, pady=4)
        label(box, text)
        return box

    def toggle(self, text, on, change, *, box=None):
        box = box or self.field(text)
        btn = button(box, "已开启" if on else "已关闭", lambda: self.redraw(change, not on),
                     color=BLUE if on else MUTED, bg=SOFT if on else "#f3f6fb", padx=13)
        btn.pack(side="right")
        self.controls[text] = btn

    def redraw(self, func, value):
        func(value)
        self.draw_editor(reset=False)

    def choice(self, text, value, choices, change):
        box = self.field(text)
        combo = ttk.Combobox(box, values=list(choices.values()), state="readonly", font=font(), width=21)
        combo.set(choices.get(value, str(value)))
        combo.pack(side="right", ipady=3)
        combo.bind("<<ComboboxSelected>>", lambda e: self.redraw(change, list(choices)[combo.current()])
                   if combo.current() >= 0 else combo.set(choices[value]))
        self.controls[text] = combo

    def number(self, text, value, change, *, unit="", optional=False, minute=False, minimum=1, box=None):
        box = box or self.field(text)
        if unit:
            label(box, " " + unit, side="right", color=MUTED, size=14)
        raw = "" if value is None else (f"{value/60:.10f}".rstrip("0").rstrip(".") if minute else str(value))
        var = tk.StringVar(self.root, value=raw)
        entry = tk.Entry(box, textvariable=var, font=font(), width=11, justify="center",
                         relief="flat", highlightthickness=1, highlightbackground=LINE, highlightcolor=BLUE)
        entry.pack(side="right", ipady=5)
        self.controls[text] = entry

        def sync(*_):
            try:
                value = var.get().strip()
                n = None if optional and not value else (minutes(value) if minute else int(value))
                if n is not None and n < minimum:
                    raise ValueError()
                self.invalid.discard(text)
                entry.configure(fg=INK)
                change(n)
            except (ValueError, InvalidOperation, OverflowError):
                self.invalid.add(text)
                entry.configure(fg=WARN)
                self.summary()
        var.trace_add("write", sync)

    def file(self, text, value, change):
        box = self.field(text)
        def choose():
            path = filedialog.askopenfilename(parent=self.root, filetypes=[("TOML", "*.toml")])
            if path:
                self.redraw(change, path)
        button(box, "选择文件", choose, color=BLUE).pack(side="right")
        if value:
            label(box, Path(value).name[-28:], color=MUTED, size=13, side="right")

    def draw_editor(self, reset=True):
        self.showing_progress = False
        self.more_box = None
        if reset:
            self.right.view.yview_moveto(0)
        clear(self.fields)
        self.controls = {}
        self.invalid.clear()
        if not self.plan.tasks:
            self.note("从左侧添加任务，然后在这里设置目标。")
            return
        t = self.selected
        head = row(self.fields, pady=(0, 6))
        label(head, title(t), size=22, bold=True)
        button(head, "  ⋯  ", lambda: self.item_menu(head), size=19, color=MUTED).pack(side="right")
        if t.strategy == "event_line":
            self.gift_editor()
        elif t.kind in BATTLE_KINDS:
            self.battle_editor(t)
        else:
            for message in INFO[t.kind]:
                self.note(message)
            if t.kind == "event_reward":
                self.choice("免费档位", t.free_reward_target, {"shiny": "闪亮矿石", "glowy": "璀璨矿石"},
                            lambda k: self.set_task(free_reward_target=k))
            if t.kind in ("request", "collect", "train"):
                self.toggle("完成此项后暂停，重开后续办", self.pref.pause_after == t.id,
                            lambda on: self.set_pref(pause_after=t.id if on else ""))
        divider(self.fields, 5)
        self.controls["更多设置"] = button(self.fields, "更多设置   " + ("⌃" if self.advanced else "⌄"),
                                         self.expand, color=MUTED, padx=0)
        self.controls["更多设置"].pack(fill="x")
        if self.advanced:
            self.show_more()
        self.summary()

    def item_menu(self, head):
        self.popup(head, [(name, lambda action=name: self.row_action(action))
                          for name in ("上移", "下移", "复制", "移除")], right=True)

    def expand(self):
        self.advanced = not self.advanced
        toggle = self.controls["更多设置"]
        toggle.configure(text="更多设置   " + ("⌃" if self.advanced else "⌄"))
        if self.advanced:
            self.show_more()
            self.root.update_idletasks()
            self.right.view.yview_moveto(max(0, (toggle.winfo_y()-60) / max(1, self.fields.winfo_reqheight())))
        else:
            self.more_box.pack_forget()
            self.right.view.yview_moveto(0)
        toggle.focus_set()

    def show_more(self):
        if self.more_box is None:
            parent = self.fields
            self.more_box = self.fields = tk.Frame(parent, bg=PAPER)
            try:
                self.more(self.selected)
            finally:
                self.fields = parent
        self.more_box.pack(fill="x")

    def battle_editor(self, t):
        label(row(self.fields, pady=(0, 7)), "战斗目标", size=16, bold=True)
        cards = row(self.fields, pady=(0, 6))
        key = "full" if t.id in self.empty_stocks else goal_key(t)
        for i, (k, name) in enumerate(GOALS.items()):
            active = k == key
            cards.columnconfigure(i, weight=1, uniform="goals")
            outer = tk.Frame(cards, bg=BLUE if active else LINE, padx=2 if active else 1, pady=2 if active else 1)
            outer.grid(row=0, column=i, sticky="nsew", padx=(0 if not i else 5, 0 if i == 3 else 5))
            btn = button(outer, name, lambda g=k: self.change_goal(g), color=BLUE if active else INK, bold=active,
                         bg=SOFT if active else PAPER, icon=self.icons["art-" + k], padx=0, pady=8)
            btn.configure(compound="top")
            btn.pack(fill="both", expand=True)
            if active:
                tick = tk.Label(outer, text="✓", font=font(12, True), bg=BLUE, fg=PAPER, width=2)
                tick.place(relx=1, x=-7, y=6, anchor="ne")
            self.controls[name] = btn
        if key == "count":
            self.count_editor(t)
        elif key == "full":
            self.resources(t.goal)
        elif key == "clan":
            self.choice("竞赛方式", t.games_mode, {**GAMES_MODES, "accept_one": "最多接一条"}, self.games_mode)
            if t.games_mode:
                if t.games_mode != "read_only":
                    self.choice("个人目标", t.personal_target is None, {True: "本期个人满分", False: "指定积分"},
                                lambda cap: self.set_task(personal_target=None if cap else 2000))
                    if t.personal_target is not None:
                        self.number("指定积分", t.personal_target, lambda n: self.set_task(personal_target=n))
                if t.games_mode in ("continuous", "accept_one"):
                    self.note(ACCEPT_RISK, warn=True)
            else:
                self.file("旧竞赛适配", t.goal.adapter_path, lambda path: self.set_goal(adapter_path=path))
        else:
            self.choice("活动类型", t.event_track, {"battle_treasure": "战场寻宝", "": "原活动适配"}, self.change_event)
            if t.event_track:
                self.number("累计收集", t.goal.target, lambda n: self.set_goal(target=n), unit="个宝箱")
                self.note("每场核对战场寻宝进度。达到目标即停，今日可用数量不足时不搜敌。")
            else:
                self.number("活动目标", t.goal.target, lambda n: self.set_goal(target=n), optional=True)
                self.file("活动适配", t.goal.adapter_path, lambda path: self.set_goal(adapter_path=path))
                self.note("需读回同一活动的真实进度。旧版适配未通过当前版本校验时整轮停止。")
        if t.games_mode != "read_only":
            divider(self.fields, 4)
            choices = dict(STYLES)
            if t.kind != "resources":
                choices.pop("fixed")
            if t.kind == "event" or t.kind == "clan_games" and not t.games_mode:
                choices.pop("edrag_hybrid")
            style = ("fixed" if t.id in self.pref.fixed else "file"
                     if t.strategy_file and t.strategy != "edrag_hybrid" and Path(t.strategy_file).name != "single_edge.toml"
                     else t.strategy)
            if t.event_track:
                choices = {"two_edge": STYLES["two_edge"]}
            self.choice("进攻方式", style, choices, self.style)
            if style == "file":
                self.file("策略文件", t.strategy_file, lambda path: self.set_task(strategy_file=path))
            if style == "fixed":
                self.note("每个对手最多一次战前规划。严格遮挡，战中不再请求，计划失效即停。")

    def count_editor(self, task):
        box = self.field("战斗场数")
        n = task.goal.battles or task.max_battles
        def step(delta):
            current = self.selected.goal.battles or self.selected.max_battles
            self.count.set(str(max(1, current+delta)))
        self.controls["+"] = button(box, "＋", lambda: step(1), color=BLUE, bg=SOFT, padx=11, size=18)
        self.controls["+"].pack(side="right")
        label(box, "场  ", color=MUTED, side="right")
        self.count = tk.StringVar(self.root, value=str(n))
        entry = tk.Entry(box, textvariable=self.count, width=5, font=font(19, True), bd=0, justify="center", fg=INK)
        entry.pack(side="right")
        self.controls["战斗场数"] = entry
        self.controls["-"] = button(box, "−", lambda: step(-1), color=BLUE, bg=SOFT, padx=12, size=18)
        self.controls["-"].pack(side="right")
        for i in (3, 2):
            button(box, f"{i} 场", lambda v=i: self.count.set(str(v)), color=MUTED, size=13).pack(side="right", padx=5)

        def sync(*_):
            try:
                value = int(self.count.get())
                if value < 1:
                    raise ValueError()
                self.invalid.discard("战斗场数")
                self.set_goal(battles=value)
            except ValueError:
                self.invalid.add("战斗场数")
                self.summary()
        self.count.trace_add("write", sync)

    def style(self, value):
        t = self.selected
        path = ""
        if value == "file":
            path = filedialog.askopenfilename(parent=self.root, filetypes=[("策略", "*.toml")])
            if not path:
                return
        fixed = set(self.pref.fixed) - {t.id}
        if value == "fixed":
            fixed.add(t.id)
        self.pref = replace(self.pref, fixed=tuple(sorted(fixed)))
        self.set_task(strategy={"file": "two_edge", "fixed": "edrag_hybrid"}.get(value, value),
                      strategy_file=path)

    def games_mode(self, mode):
        self.set_task(games_mode=mode, max_challenges=self.selected.max_challenges if mode else 1,
                      max_stalled_battles=self.selected.max_stalled_battles if mode else 2,
                      goal=GoalConfig(target=self.selected.goal.target),
                      personal_target=self.selected.personal_target if mode else None,
                      strategy=self.selected.strategy if mode else "two_edge")

    def track_stock(self, goal):
        if goal.resource_targets or goal.full_resources:
            self.empty_stocks.discard(self.selected.id)
        else:
            self.empty_stocks.add(self.selected.id)

    def resources(self, goal, *, gift=False):
        def apply(g):
            if gift:
                self.set_pref(farm=g.full_resources, any_full=g.match_any)
            else:
                self.track_stock(g)
                self.set_task(goal=g)

        def flip(key):
            current = goal if gift else self.selected.goal
            full = set(current.full_resources)
            full.symmetric_difference_update([key])
            targets = dict(current.resource_targets)
            targets.pop(key, None)
            if not gift or full:
                apply(replace(current, full_resources=tuple(k for k in NAMES if k in full), resource_targets=targets))
                self.draw_editor(reset=False)
        box = self.field("补满仓库")
        for k, name in reversed(list(NAMES.items())):
            on = k in goal.full_resources
            btn = button(box, ("✓  " if on else "    ") + name, lambda key=k: flip(key),
                         color=BLUE if on else MUTED, bg=SOFT if on else "#f3f6fb", padx=12)
            btn.pack(side="right", padx=3)
            self.controls[name] = btn
        self.choice("停止条件", goal.match_any, {False: "全部满仓", True: "任一满仓"} if not goal.resource_targets
                    else {False: "全部达到", True: "任一达到"}, lambda v: apply(replace(goal if gift else self.selected.goal, match_any=v)))
        if not gift and goal.resource_targets:
            self.stock_fields(goal)

    def stock_fields(self, goal):
        if set(NAMES) - set(goal.full_resources):
            self.note("指定库存的资源请先取消满仓。空白表示不设置数值。")
            for k, name in NAMES.items():
                if k not in goal.full_resources:
                    def set_target(n, key=k):
                        targets = dict(self.selected.goal.resource_targets)
                        if n is None:
                            targets.pop(key, None)
                        else:
                            targets[key] = n
                        self.track_stock(replace(self.selected.goal, resource_targets=targets))
                        self.set_goal(resource_targets=targets)
                    self.number(name+"库存", goal.resource_targets.get(k), set_target, optional=True)

    def gift_editor(self):
        self.note("只投放一组活动赠兵。每个子轮最多搜 1 次，扣 1,800 金币。没有赠兵或投放不明时立即停止。")
        self.choice("执行方式", bool(self.pref.farm), {False: "单场", True: "限额连续补库"},
                    lambda v: self.set_pref(farm=("gold", "elixir") if v else ()))
        if self.pref.farm:
            self.resources(GoalConfig(full_resources=self.pref.farm, match_any=self.pref.any_full), gift=True)
            self.number("子轮上限", self.pref.rounds, lambda n: self.set_pref(rounds=n), unit="场")
            self.number("补库总时长", self.pref.seconds, lambda n: self.set_pref(seconds=n), minute=True, unit="分钟")

    def more(self, t):
        if (t.kind == "resources" and t.strategy != "event_line" and not t.goal.resource_targets
                and (t.goal.full_resources or t.id in self.empty_stocks)):
            self.stock_fields(t.goal)
        if t.kind in BATTLE_KINDS and t.strategy != "event_line":
            label(row(self.fields, pady=8), "本项上限", bold=True)
            self.number("场数上限", t.max_battles, lambda n: self.set_task(max_battles=n), unit="场")
            self.number("每场搜敌", t.max_searches, lambda n: self.set_task(max_searches=n), unit="次")
            self.number("本项时长", t.max_duration_sec, lambda n: self.set_task(max_duration_sec=n),
                        minute=True, unit="分钟")
            self.toggle("达标后结束整轮", t.stop_on_goal, lambda v: self.set_task(stop_on_goal=v))
            self.toggle("本项到限且核账后继续", t.continue_on_limit, lambda v: self.set_task(continue_on_limit=v))
            if t.games_mode:
                self.number("单条挑战目标", t.goal.target, lambda n: self.set_goal(target=n), optional=True)
                self.number("挑战上限", t.max_challenges, lambda n: self.set_task(max_challenges=n))
                self.number("连续无进展上限", t.max_stalled_battles, lambda n: self.set_task(max_stalled_battles=n))
            if t.kind in ("event", "clan_games") and not t.games_mode and not t.event_track:
                self.choice("目标建筑", t.goal.building_type, {"": "由适配器判断", "air_defense": "防空火箭",
                            "spell_factory": "法术工厂"}, lambda value: self.set_goal(building_type=value))
            self.toggle("资源筛选", t.resource_filter.enabled,
                        lambda v: self.set_task(resource_filter=replace(self.selected.resource_filter, enabled=v)))
            if t.resource_filter.enabled:
                for k, name in {**NAMES, "total": "合计"}.items():
                    key = "min_" + k
                    self.number("最低" + name, getattr(t.resource_filter, key),
                                lambda n, field=key: self.set_task(resource_filter=replace(
                                    self.selected.resource_filter, **{field: n})), optional=True, minimum=0)
            divider(self.fields)
        label(row(self.fields, pady=8), "整轮上限", bold=True)
        self.number("整轮时长", self.plan.max_duration_sec, lambda n: self.set_plan(max_duration_sec=n),
                    unit="分钟", minute=True)
        if t.strategy != "event_line":
            self.number("整轮搜敌", self.plan.max_searches, lambda n: self.set_plan(max_searches=n), unit="次")
            self.number("搜敌金币", self.plan.max_gold, lambda n: self.set_plan(max_gold=n))
            self.number("回村维护间隔", self.plan.maintenance_interval_sec, lambda n:
                        self.set_plan(maintenance_interval_sec=n), minute=True, unit="分钟", minimum=0)
            self.note("0 表示不重复。回村后只重复已勾选的收集、求援和军队检查。")
            self.toggle("只做免费检查，库存不足也不搜敌", self.pref.free_only,
                        lambda v: self.set_pref(free_only=v))
