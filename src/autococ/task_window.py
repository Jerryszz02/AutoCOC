"""Native task desktop, with no live action until an explicit start."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from queue import Empty
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog, ttk
from tkinter.scrolledtext import ScrolledText
from uuid import uuid4
import math

from .config import load_config
from .desktop import display_reason, display_status, report_history, report_text, stop_summary, task_reason
from .errors import AutoCOCError, ConfigError
from .plans import ACCEPT_RISK, NAMES, read_plan, target_text
from .routine_config import BATTLE_KINDS, RoutineConfig
from .task_editor import Editor, STYLES, title
from .task_ledger import cost_summary
from .task_plans import Library, Preferences, enabled, issues, model_summary, new_task, searches, short_goal
from .task_runtime import ToolsController, executor, freeze, progress_totals
from .task_worker import WindowController
from .task_widgets import (BG, BLUE, ICONS, INK, LINE, MUTED, PAPER, SOFT, WARN, Card, Scroll,
                           button, clear, divider, font, label, row)

ERRORS = (AutoCOCError, OSError, RuntimeError, ValueError, KeyError, TypeError, AttributeError)


def goal_progress_text(current, target):
    if isinstance(target, dict):
        stock = current if isinstance(current, dict) else {}

        def amount(value):
            return f"{value:,}" if type(value) is int else "—"

        return "   ".join(f"{name} {amount(stock.get(key))} / {amount(target[key])}"
                          for key, name in NAMES.items() if key in target)
    return f"{current if current is not None else '—'} / {target}"


class TaskWindow(Editor):
    def __init__(self, root, path, *, controller=None):
        self.root = root
        root.title("AutoCOC · 日常任务")
        root.geometry("1180x760")
        root.minsize(960, 600)
        root.configure(bg=BG)
        root.option_add("*Font", font())
        self.controller = controller or WindowController()
        self.tool_app = None
        self.busy = self.closing = self.expanded = self.advanced = self.recovery = False
        self.mode = tk.StringVar(root, value="离线预演")
        self.invalid = set()
        self.icons = {p.stem: tk.PhotoImage(master=root, data=p.read_bytes()) for p in ICONS.glob("*.png")}
        root.iconphoto(True, self.icons["castle"])
        self.logs = []
        self.result = self.job = self.report = None
        self.build()
        self.open(path)
        root.bind("<MouseWheel>", self.wheel, add=True)
        root.bind("<Control-s>", lambda e: self.save())
        root.bind("<Control-Return>", lambda e: self.start() if not self.busy else None)
        root.bind("<Escape>", self.escape)
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.after(70, self.poll)

    def build(self):
        nav = row(self.root, height=62, padx=0)
        nav.pack_propagate(False)
        label(nav, " AutoCOC", size=25, bold=True, image=self.icons["castle"],
              compound="left").pack_configure(padx=(34, 38))
        for name, action, icon in (("日常任务", self.back, "list"), ("运行记录", self.history, "history"),
                                   ("设置与工具", self.tools, "options")):
            cell = tk.Frame(nav, bg=PAPER)
            cell.pack(side="left", fill="y", padx=12)
            if icon == "list":
                tk.Frame(cell, bg=BLUE, height=3).pack(side="bottom", fill="x")
            button(cell, "  " + name, action, icon=self.icons[icon], color=BLUE if icon == "list" else MUTED,
                   bold=icon == "list").pack(expand=True)
        self.modes = ttk.Combobox(nav, textvariable=self.mode, state="readonly",
                                  values=("离线预演", "实机执行"), font=font(), width=10)
        self.modes.pack(side="right", padx=(9, 36), ipady=3)
        self.modes.bind("<<ComboboxSelected>>", lambda e: self.summary())
        label(nav, side="right", image=self.icons["desktop"])
        row(self.root, bg=LINE, height=1)
        content = tk.Frame(self.root, bg=BG)
        content.pack(fill="both", expand=True, padx=32, pady=(15, 15))
        content.rowconfigure(0, weight=1)
        content.columnconfigure(0, weight=32, uniform="columns")
        content.columnconfigure(1, weight=68, uniform="columns")
        left = Card(content)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 9))
        right = Card(content, inset=18)
        right.grid(row=0, column=1, sticky="nsew", padx=(9, 0))
        foot = Card(content, inset=12, height=84)
        foot.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(13, 0))
        self.primary = button(foot.body, "开始预演", self.start, color=PAPER, bg=BLUE, bold=True, size=17,
                              padx=29, pady=11)
        self.primary.pack(side="right", padx=6)
        self.route = button(foot.body, "", self.full_plan, size=16, bold=True, anchor="w", pady=2)
        self.route.pack(fill="x")
        self.cost = tk.Label(foot.body, bg=PAPER, fg=MUTED, anchor="w", padx=6, font=font(14), cursor="hand2")
        self.cost.pack(fill="x")
        self.cost.bind("<Button-1>", lambda e: self.full_plan())
        head = row(left.body, pady=(0, 5))
        self.save_as = button(head, " 另存为", lambda: self.save("另存为"), icon=self.icons["save"],
                              size=14, color=MUTED, padx=3)
        self.save_as.pack(side="right")
        self.plan_button = button(head, "日常方案  ⌄", self.menu, size=21, bold=True, anchor="w", padx=4)
        self.plan_button.pack(side="left", fill="x", expand=True)
        self.plan_button.bind("<Configure>", lambda e: self.plan_title(e.width))
        self.setup = tk.Frame(left.body, bg=PAPER)
        self.setup.pack(fill="x")
        divider(left.body, 7)
        self.add_btn = button(left.body, "＋  添加任务", self.add_menu, color=BLUE, bg="#f5f9ff", pady=9)
        self.add_btn.pack(side="bottom", fill="x", pady=(6, 2), padx=4)
        self.left = Scroll(left.body)
        self.right = Scroll(right.body, gutter=14)
        self.fields = self.right.body

    def open(self, path):
        self.path = Path(path).resolve()
        self.mode.set("离线预演")
        self.recovery = self.free_overflow = False
        try:
            self.library = Library(load_config(self.path))
            self.folder = (self.path.parent / self.library.base.runtime.report_dir).resolve()
            self.select(self.library.current)
            if self.pending():
                self.cost.configure(text="已保存断点，请核对原方案后选择「设置与工具 → 继续余下任务」。", fg=WARN)
        except ERRORS as exc:
            self.library = None
            self.primary.configure(state="disabled")
            self.cost.configure(text="配置或方案库校验失败，请在设置中选择配置", fg=WARN)
            self.route.configure(text=str(exc))
            self.logs.append(str(exc))

    def pending(self):
        return (self.folder / "desktop-resume.json").exists()

    def select(self, name):
        self.plan, self.pref = self.library.plans[name]
        self.combo = self.free_overflow = False
        self.drafts = {}
        self.empty_stocks = set()
        self.index = next((i for i, t in enumerate(self.plan.tasks) if t.kind in BATTLE_KINDS), 0)
        self.advanced = False
        self.left.view.yview_moveto(0)
        self.render()

    def popup(self, anchor, choices, right=False):
        menu = tk.Menu(self.root, tearoff=0, font=font())
        for name, action in choices:
            if name:
                menu.add_command(label=name, command=action)
            else:
                menu.add_separator()
        x = anchor.winfo_rootx() + (anchor.winfo_width()-120 if right else 0)
        try:
            menu.tk_popup(x, anchor.winfo_rooty()+anchor.winfo_height())
        finally:
            menu.grab_release()

    def menu(self):
        if not self.library:
            return
        choices = [(("✓  " if name == self.plan.name else "    ")+name,
                    lambda n=name: self.select(n)) for name in self.library.plans]
        choices += [("", None), ("保存      Ctrl+S", self.save),
                    ("恢复上次保存", lambda: self.select(self.library.current if self.combo else self.plan.name))]
        choices.extend((name, lambda k=name: self.save(k)) for name in ("新建", "复制", "改名", "导入"))
        self.popup(self.plan_button, choices)

    def save(self, action="保存"):
        if not self.library:
            return
        try:
            plan, pref = self.plan, self.pref
            if self.invalid or self.empty_stocks:
                raise ConfigError("请修正数字后保存")
            if action == "导入":
                path = filedialog.askopenfilename(parent=self.root, filetypes=[("方案", "*.toml *.json")])
                if not path:
                    return
                plan = read_plan(Path(path))
                pref = Preferences(False, not any(t.strategy == "event_line" for t in enabled(plan)))
            elif action == "新建":
                plan, pref = RoutineConfig((new_task("collect"),), name="新方案"), Preferences()
            if action != "保存":
                name = simpledialog.askstring(action, "方案名称", parent=self.root,
                    initialvalue=plan.name + (" 副本" if action in ("复制", "另存为") else ""))
                if not name or not name.strip():
                    return
                if name.strip() in self.library.plans:
                    raise ConfigError("请使用未占用的方案名称")
                plan = replace(plan, name=name.strip())
            self.library.save(plan, pref, rename=self.plan.name if action == "改名" else None)
            self.select(plan.name)
        except ERRORS as exc:
            self.error(exc)

    def add_menu(self):
        choices = []
        for k in ("collect", "request", "train", "resources", "clan_games", "event", "event_reward",
                  "ore_inventory", "gift"):
            name = {"clan_games": "部落竞赛", "event": "刷活动"}.get(k, title(new_task(k)))
            choices.append((name, lambda kind=k: self.add(kind)))
        self.popup(self.add_btn, choices)

    def add(self, kind):
        if not self.library:
            return
        t = new_task(kind)
        if kind == "gift":
            if enabled(self.plan):
                self.error("赠兵需独立运行，请从方案菜单选择「活动赠兵一字划」或先取消勾选其他任务。")
                return
            self.plan = replace(self.plan, max_searches=1, max_gold=1800, maintenance_interval_sec=0)
        self.index = len(self.plan.tasks)
        self.plan = replace(self.plan, tasks=(*self.plan.tasks, t))
        self.advanced = False
        self.render()
        self.root.update_idletasks()
        self.left.view.yview_moveto(1)

    def row_action(self, action):
        tasks = list(self.plan.tasks)
        t = tasks[self.index]
        if action == "复制":
            new = replace(t, id="task_" + uuid4().hex[:12], enabled=t.strategy != "event_line" and t.enabled)
            self.index += 1
            tasks.insert(self.index, new)
            if t.id in self.pref.fixed:
                self.pref = replace(self.pref, fixed=(*self.pref.fixed, new.id))
        elif action == "移除":
            self.empty_stocks.discard(t.id)
            tasks.pop(self.index)
            self.index = max(0, min(self.index, len(tasks)-1))
            self.pref = replace(self.pref, fixed=tuple(k for k in self.pref.fixed if k != t.id),
                                pause_after="" if self.pref.pause_after == t.id else self.pref.pause_after,
                                farm=self.pref.farm if any(i.strategy == "event_line" for i in tasks) else ())
        else:
            return self.move(self.index, self.index + (1 if action == "下移" else -1))
        self.plan = replace(self.plan, tasks=tuple(tasks))
        self.render()

    def move(self, source, dest):
        items = list(self.plan.tasks)
        if not 0 <= dest < len(items) or source == dest:
            return
        current = self.selected
        items.insert(dest, items.pop(source))
        self.plan = replace(self.plan, tasks=tuple(items))
        self.index = items.index(current)
        self.left_rows()
        self.summary()
        self.names[self.index].focus_set()

    def drop(self, source, y):
        for i, w in enumerate(self.names):
            if w.winfo_rooty() <= y < w.winfo_rooty() + w.winfo_height():
                self.move(source, i)
                break

    def edit(self, i):
        previous = self.index
        self.index, self.advanced = i, False
        for j in {previous, i}:
            active = j == i
            bg = SOFT if active else PAPER
            self.names[j].master.configure(bg=bg)
            self.names[j].configure(bg=bg, fg=BLUE if active else INK, font=font(16, active))
            self.grips[j].configure(bg=bg)
            self.badges[j].configure(bg=bg, fg=BLUE if active else MUTED)
        self.draw_editor()
        self.names[i].focus_set()

    def check(self, i):
        tasks = list(self.plan.tasks)
        t = tasks[i]
        if t.kind == "donate":
            return
        tasks[i] = replace(t, enabled=not t.enabled)
        self.plan = replace(self.plan, tasks=tuple(tasks))
        self.tick(self.checks[i], not t.enabled)
        self.summary()

    def tick(self, widget, on):
        widget.master.configure(bg=BLUE if on else "#aabbd1")
        widget.configure(text="✓" if on else "", bg=BLUE if on else PAPER, fg=PAPER)

    def draw_setup(self):
        clear(self.setup)
        self.startup_btn = button(self.setup, ("⌃  " if self.expanded else "⌄  ")+"MuMu 1  ·  "+self.pref.startup(),
                                  self.expand_setup, color=MUTED, bg=BG, size=13, anchor="w", padx=7, pady=9)
        self.startup_btn.pack(fill="x")
        self.switches = {}
        if self.expanded:
            for k, name in (("emulator", "自动启动模拟器"), ("game", "自动启动游戏")):
                on = getattr(self.pref, k)
                b = button(self.setup, ("☑   " if on else "☐   ") + name,
                           lambda key=k: self.startup_toggle(key), color=BLUE if on else INK, anchor="w")
                b.pack(fill="x")
                self.switches[k] = b

    def startup_toggle(self, key):
        self.pref = replace(self.pref, **{key: not getattr(self.pref, key)})
        self.draw_setup()
        self.summary()
        self.switches[key].focus_set()

    def expand_setup(self):
        self.expanded = not self.expanded
        self.draw_setup()
        self.startup_btn.focus_set()

    def plan_title(self, width):
        if not self.library:
            return
        from tkinter.font import Font
        name = self.plan.name
        face = Font(self.root, font=self.plan_button["font"])
        room = max(38, width - face.measure("  ⌄") - 12)
        if face.measure(name) > room:
            name = name[:max(1, room // 4)]
            while len(name) > 1 and face.measure(name + "…") > room:
                name = name[:-1]
            name += "…"
        self.plan_button.configure(text=name + "  ⌄")

    def left_rows(self):
        clear(self.left.body)
        self.names, self.checks, self.grips, self.badges = [], [], [], []
        self.plan_title(self.plan_button.winfo_width())
        if not self.plan.tasks:
            label(row(self.left.body, pady=15), "尚未添加任务", color=MUTED)
        for i, t in enumerate(self.plan.tasks):
            active = i == self.index
            bg, fg = (SOFT, BLUE) if active else (PAPER, INK)
            line = row(self.left.body, bg=bg, pady=2, height=43)
            line.pack_propagate(False)
            grip = tk.Label(line, image=self.icons["grip"], bg=bg, cursor="fleur")
            grip.pack(side="left", padx=2)
            grip.bind("<ButtonRelease-1>", lambda e, j=i: self.drop(j, e.y_root))
            self.grips.append(grip)
            border = tk.Frame(line, width=21, height=21)
            border.pack(side="left", padx=(2, 6))
            tick = button(border, "", lambda j=i: self.check(j), size=14, bold=True, padx=0, pady=0)
            tick.place(x=1, y=1, width=19, height=19)
            self.tick(tick, t.enabled and t.kind != "donate")
            if t.kind == "donate":
                tick.config(state="disabled")
            self.checks.append(tick)
            badge = label(line, "", size=13, color=BLUE if active else MUTED, side="right")
            badge.pack_configure(padx=(0, 7))
            self.badges.append(badge)
            name = button(line, title(t), lambda j=i: self.edit(j), bold=active, size=16, color=fg, anchor="w")
            name.pack(side="left", expand=True, fill="both")
            self.names.append(name)
            for w in (tick, name):
                w.bind("<Alt-Up>", lambda e, j=i: self.move(j, j-1))
                w.bind("<Alt-Down>", lambda e, j=i: self.move(j, j+1))
            name.bind("<Button-3>", lambda e, j=i: self.context(j))

    def context(self, i):
        self.edit(i)
        self.item_menu(self.names[i])

    def render(self):
        self.draw_setup()
        self.left_rows()
        self.draw_editor()
        self.summary()

    def wheel(self, event):
        for panel in (self.left, self.right):
            if str(event.widget).startswith(str(panel)):
                panel.wheel(event)

    def summary(self):
        if not self.library:
            return
        live = self.mode.get() == "实机执行"
        for badge, task in zip(self.badges, self.plan.tasks):
            text = ""
            if task.strategy == "event_line":
                text = "补库" if self.pref.farm else "单场"
            elif task.kind in BATTLE_KINDS or task.kind == "donate":
                text = short_goal(task)
            badge.configure(text=text if len(text) <= 7 else text[:6]+"…")
        if self.busy:
            return
        cap = self.library.options.max_runs
        if self.combo:
            from .combo import MAX_BATTLES
            cap = MAX_BATTLES
        try:
            blockers = issues(self.plan, self.pref, cap if live else None)
        except ERRORS as exc:
            blockers = [str(exc)]
        if self.empty_stocks:
            blockers.insert(0, "请选择满仓资源或指定库存")
        if self.invalid:
            blockers.insert(0, "请检查 " + "、".join(sorted(self.invalid)))
        active = enabled(self.plan)
        total = searches(self.plan, self.pref, cap)
        amount = model_summary(self.plan, self.pref, self.library.base.hybrid_ai, self.recovery)
        line = "  →  ".join(short_goal(t) for t in active) or "尚未勾选任务"
        if self.pref.farm:
            line += " · " + (" 或 " if self.pref.any_full else "、").join(NAMES[k] for k in self.pref.farm) + "满仓"
        prefix = "MuMu 1  ·  " if live else "离线预演  ·  "
        self.route.configure(text=(self.pref.startup()+"  →  " if live else "")+line)
        self.cost.configure(text=blockers[0] if blockers else (
            f"{prefix}最多搜敌 {total} 次  /  {total * 1800:,} 金币   ·   DeepSeek {amount}   ·   查看计划 ›"),
            fg=WARN if blockers else MUTED)
        self.primary.configure(text="▷  开始实机" if live else "▷  开始预演", bg=BLUE,
                               state="disabled" if blockers else "normal")


    def snapshot(self, *, consent=False, resume=False, live=None):
        if self.invalid or self.empty_stocks:
            raise ConfigError("请修正无效的数值")
        self.library.check()
        return freeze(self.path, self.library.options, self.plan, self.pref, combo=self.combo, resume=resume,
                      live=self.mode.get() == "实机执行" if live is None else live,
                      recovery=self.recovery, consent=consent, free_overflow=self.free_overflow)

    def full_plan(self):
        if not self.library:
            return
        try:
            job = self.job if self.busy else self.snapshot()
            plan = job.config.routine
            total = searches(plan, job.pref, job.battle_cap)
            model = model_summary(plan, job.pref, job.config.hybrid_ai, job.recovery)
            lines = [f"{plan.name}   ·   MuMu 1   ·   {job.pref.startup()}",
                     f"整轮最多 {job.battle_cap} 场，{job.duration/60:g} 分钟。最多搜敌 {total} 次，"
                     f"{total * 1800:,} 金币。DeepSeek {model}。"]
            if plan.maintenance_interval_sec:
                lines.append(f"每 {plan.maintenance_interval_sec / 60:g} 分钟回村执行已勾选的维护项。")
            for i, t in enumerate(enabled(plan), 1):
                detail = f"{i:02}   {title(t)}  ·  {target_text(t) if t.kind != 'event' else short_goal(t)}"
                if t.games_mode in ("accept_one", "continuous"):
                    detail += f"。最多 {t.max_challenges if t.games_mode == 'continuous' else 1} 条。" + ACCEPT_RISK
                if t.kind == "event_reward":
                    detail += "  ·  " + {"shiny": "闪亮矿石", "glowy": "璀璨矿石"}.get(t.free_reward_target, "")
                if t.kind in BATTLE_KINDS and t.games_mode != "read_only":
                    name = ("战前固定计划" if t.id in job.pref.fixed else "活动赠兵一字划"
                            if t.strategy == "event_line" else Path(t.strategy_file).name
                            if t.strategy_file and Path(t.strategy_file).name != "single_edge.toml"
                            else STYLES.get(t.strategy, t.strategy))
                    detail += f"\n      {name}  ·  {executor(t, job.pref)}  ·  每场最多 {min(total, t.max_searches)} 次搜敌"
                    detail += f"\n      本项上限 {t.max_battles} 场，{t.max_duration_sec / 60:g} 分钟。"
                    detail += "达标后结束整轮。" if t.stop_on_goal else "达标后继续。"
                if t.games_mode == "read_only":
                    detail += "。不接取，不搜敌。"
                lines.append(detail)
            if job.pref.free_only:
                lines.append("仅检查，不搜敌，不调用模型。")
            if job.pref.farm:
                resource_goal = (" 或 " if job.pref.any_full else "、").join(NAMES[k] for k in job.pref.farm)
                lines.append(f"赠兵补库至{resource_goal}满仓，最多 {job.pref.rounds} 搜，{job.pref.rounds * 1800:,} 金币，"
                             f"{job.pref.seconds/60:g} 分钟")
            if job.pref.pause_after:
                lines.append(f"在 {job.pref.pause_after} 后暂停，需重开核验。")
            try:
                replace(job, config=replace(job.config, runtime=replace(job.config.runtime, dry_run=False))).prepare()
            except ERRORS as exc:
                lines.append("实机受限  " + str(exc))
            lines.append("方案摘要  " + job.snapshot["sha256"][:16])
            self.text_window("本轮计划", "\n\n".join(lines))
        except ERRORS as exc:
            self.error(exc)

    def dialog(self, name, geometry):
        win = tk.Toplevel(self.root, bg=PAPER)
        win.title("AutoCOC · " + name)
        win.geometry(geometry)
        win.transient(self.root)
        win.bind("<Escape>", lambda e: win.destroy())
        return win

    def text_window(self, title, text):
        win = self.dialog(title, "690x520")
        field = ScrolledText(win, padx=20, pady=18, wrap="word", relief="flat", font=font(), fg=INK)
        field.pack(fill="both", expand=True)
        field.insert("1.0", text)
        field.configure(state="disabled")
        return win

    def error(self, exc):
        messagebox.showerror("AutoCOC", str(exc), parent=self.root)

    def preflight(self):
        from .preflight import record
        try:
            job = self.snapshot(live=False)
            result = record(job.prepare(), "desktop")
            messages = list(result["blockers"])
            try:
                self.snapshot(live=True).prepare()
            except ERRORS as exc:
                messages.append(str(exc))
            self.text_window("运行前检查", "\n".join(messages or ["离线检查通过，设备和账号待实机核验。"]) +
                             f"\n\n模式  {self.mode.get()}\n方案  {job.snapshot['sha256'][:16]}\n"
                             f"源码  {result['revision']}\n配置  {self.path}\n报告  {self.folder}")
        except ERRORS as exc:
            self.error(exc)

    def tools(self):
        win = self.dialog("设置与工具", "680x600")
        panel = tk.Frame(win, bg=PAPER, padx=24, pady=18)
        panel.pack(fill="both", expand=True)
        label(row(panel, pady=6), "设置与工具", bold=True, size=21)
        label(row(panel, pady=4), str(self.path), color=MUTED, wraplength=585, size=13)
        def run(func):
            win.destroy()
            func()
        def choose():
            file = filedialog.askopenfilename(parent=self.root, filetypes=[("基础配置", "*.toml")])
            if file:
                self.open(file)
        actions = row(panel, pady=6)
        button(actions, "选择基础配置", lambda: run(choose), color=BLUE).pack(side="left")
        if not self.library:
            return
        button(actions, "运行前检查", lambda: run(self.preflight), color=BLUE).pack(side="left", padx=14)
        divider(panel)
        serial = tk.StringVar(win, value=self.library.options.serial)
        limit = tk.StringVar(win, value=self.library.options.max_runs)
        for text, value in (("设备地址", serial), ("整轮场数上限", limit)):
            line = row(panel, pady=4)
            label(line, text)
            ttk.Entry(line, textvariable=value, width=26).pack(side="right", ipady=3)
        advice = tk.BooleanVar(win, value=self.recovery)
        tk.Checkbutton(panel, text="本次允许 DeepSeek 协助恢复已识别公告，可能外发脱敏画面并产生费用",
                       variable=advice, bg=PAPER, font=font(14), anchor="w").pack(fill="x", pady=6)

        overflow = tk.BooleanVar(win, value=self.free_overflow)
        tk.Checkbutton(panel, text="本轮允许免费战斗宝箱的黑油奖励在满仓时继续，可能溢出",
                       variable=overflow, bg=PAPER, font=font(14), anchor="w").pack(fill="x", pady=3)

        def apply():
            try:
                opts = replace(self.library.options, serial=serial.get(), max_runs=int(limit.get()))
                opts.validate()
                self.library.options = opts
                self.recovery = advice.get()
                self.free_overflow = overflow.get()
                self.summary()
                win.destroy()
            except ERRORS as exc:
                self.error(exc)
        button(panel, "应用到草稿", apply, color=BLUE, bg=SOFT).pack(anchor="e")
        divider(panel, 10)
        label(row(panel), "策略文件、配兵和法术分页采集、活动只读检查", bold=True)
        button(panel, "打开原有工具窗口  ›", lambda: run(self.legacy_tools), color=BLUE).pack(anchor="w")
        divider(panel, 6)
        label(row(panel), "验收与续办", bold=True)
        bottom = row(panel, pady=4)
        button(bottom, "载入组合 1.5", lambda: run(self.combo_plan), color=BLUE).pack(side="left")
        if self.pending():
            button(bottom, "继续余下任务", lambda: run(lambda: self.start(resume=True)), color=BLUE).pack(side="left")
        label(row(panel), "组合验收需单独选择实机并开始。自动启动关闭，最长 110 分钟。", color=MUTED, size=13)
        label(row(panel, pady=6), "快捷键   空格勾选   Alt + ↑ / ↓ 排序   Ctrl + Enter 开始   Esc 停止或返回",
              color=MUTED, size=13)

    def combo_plan(self):
        from .combo import combo_plan
        self.plan = combo_plan()
        self.pref = Preferences(False, False)
        self.combo, self.recovery, self.free_overflow = True, False, False
        self.drafts = {}
        self.empty_stocks = set()
        self.index = 2
        self.render()

    def legacy_tools(self):
        from .gui import AutoCOCApp
        if self.tool_app and self.tool_app.root.winfo_exists():
            self.tool_app.root.lift()
            return
        desktop = self

        class DataTools(AutoCOCApp):
            def _confirm(self, action):
                if desktop.busy or self.controller.running:
                    desktop.error("已有任务正在运行，请先停止并等待核验结束")
                    return False
                return messagebox.askyesno("仅本次实机读取", action + "需要操作游戏并保存截图。"
                                           "请确认指定实例空闲且游戏位于主村。是否继续？",
                                           default="no", parent=self.root)

            def start_picker(self):
                if self._confirm("配兵和法术分页采集"):
                    super().start_picker()

            def start_event_check(self):
                if self._confirm("检查活动进度"):
                    super().start_event_check()

        win = tk.Toplevel(self.root)
        self.tool_app = tools = DataTools(win, self.path, controller=ToolsController())
        tools.pages.select(1)
        tools.start_button.configure(command=lambda: self.error("请在日常任务窗口开始本轮"))
        tools.single_button.configure(command=lambda: self.error("请载入「打一场」方案"))
        win.title("AutoCOC · 策略与数据工具")

    def view_frame(self, path):
        try:
            original = tk.PhotoImage(master=self.root, data=path.read_bytes())
        except (tk.TclError, OSError) as exc:
            self.error(exc)
            return
        win = self.dialog(path.name, "1000x650")
        bar = row(win, pady=5, padx=8)
        label(bar, f"{original.width()} × {original.height()}", color=MUTED)
        canvas = tk.Canvas(win, bg=BG, highlightthickness=0)
        h = ttk.Scrollbar(win, orient="horizontal", command=canvas.xview)
        v = ttk.Scrollbar(win, orient="vertical", command=canvas.yview)
        canvas.configure(xscrollcommand=h.set, yscrollcommand=v.set)
        h.pack(side="bottom", fill="x")
        v.pack(side="right", fill="y")
        canvas.pack(fill="both", expand=True)
        def zoom(raw):
            canvas.delete("all")
            scale = max(1, math.ceil(original.width()/970), math.ceil(original.height()/570))
            canvas.image = original if raw else original.subsample(scale)
            canvas.create_image(0, 0, anchor="nw", image=canvas.image)
            canvas.configure(scrollregion=canvas.bbox("all"))
        button(bar, "原始尺寸", lambda: zoom(True), color=BLUE).pack(side="right")
        button(bar, "缩放查看", lambda: zoom(False), color=BLUE).pack(side="right")
        zoom(False)

    def history(self):
        if not self.library:
            return
        win = self.dialog("运行记录", "940x670")
        pane = tk.PanedWindow(win, orient="horizontal", bg=LINE, sashwidth=2)
        pane.pack(fill="both", expand=True)
        left, right = tk.Frame(pane, bg=PAPER), tk.Frame(pane, bg=PAPER)
        pane.add(left, width=272)
        pane.add(right)
        label(row(left, pady=12, padx=12), "运行记录", bold=True, size=19)
        box = tk.Listbox(left, relief="flat", font=font(14), selectbackground=BLUE, activestyle="none",
                         exportselection=False)
        box.pack(fill="both", expand=True, padx=8)
        rows, errors = report_history(self.folder)
        for _, data in rows:
            box.insert("end", ("实机  " if data["mode"] == "live" else "预演  ") + str(data["started_at"])[:19])
        details = ScrolledText(right, relief="flat", font=font(14), wrap="word", padx=16, pady=16)
        details.pack(fill="both", expand=True)
        bar = row(right, pady=10, padx=10)
        evidence = ttk.Combobox(bar, state="readonly", width=24)
        evidence.pack(side="left")
        paths = []
        def show(*_):
            if not box.curselection():
                return
            path, data = rows[box.curselection()[0]]
            paths.clear()
            info = data.get("provenance", {}).get("desktop", {})
            frames = [p for t in data["task_results"] for p in t.get("evidence", [])]
            frames.extend(info.get("startup", {}).get("home", []))
            frames.extend(p for g in info.get("goals", []) for p in g.get("evidence", []))
            paths.extend(dict.fromkeys(self.path.parent / p for p in frames if isinstance(p, str)))
            evidence.set("")
            evidence.configure(values=[p.name for p in paths])
            if paths:
                evidence.current(0)
            details.configure(state="normal")
            details.delete("1.0", "end")
            details.insert("1.0", report_text(data))
            if usage := cost_summary(info):
                details.insert("end", "\n\n" + usage)
            if info.get("previous"):
                details.insert("end", "\n\n本轮已核验的前序子轮\n" +
                               "\n".join(r["run"] for r in info["previous"]))
            details.configure(state="disabled")
        def open_file(path, extensions):
            file = path.resolve()
            if file.is_file() and file.suffix.lower() in extensions and file.is_relative_to(self.folder):
                if file.suffix.lower() == ".json":
                    self.text_window(file.name, file.read_text("utf8"))
                else:
                    self.view_frame(file)
            else:
                self.error("文件不在当前报告目录内或已不存在")
        button(bar, "原始截图", lambda: open_file(paths[evidence.current()], {".png", ".jpg"})
               if evidence.current() >= 0 else None, color=BLUE).pack(side="left")
        button(bar, "原始报告", lambda: open_file(rows[box.curselection()[0]][0], {".json"})
               if box.curselection() else None, color=BLUE).pack(side="left")
        def show_log():
            lines = list(errors)
            if box.curselection():
                data = rows[box.curselection()[0]][1]
                info = data.get("provenance", {}).get("desktop", {})
                log = (self.folder / (info.get("log") or "")).resolve()
                if log.parent == self.folder and log.suffix == ".log" and log.is_file():
                    lines.extend(log.read_text("utf8", errors="replace").splitlines())
                else:
                    lines.append("此报告没有关联日志，以下为任务回执。")
                    lines.extend(t["task"] + "  " + task_reason(t) for t in data["task_results"])
            else:
                lines.extend(self.logs)
            self.text_window("日志", "\n".join(lines))
        button(bar, "日志", show_log, color=BLUE).pack(side="left")
        box.bind("<<ListboxSelect>>", show)
        if rows:
            box.selection_set(0)
            show()

    def start(self, resume=False):
        if self.busy:
            self.stop()
            return
        if not self.library or self.controller.running:
            return
        try:
            live = self.mode.get() == "实机执行"
            if resume and not live:
                raise ConfigError("续办需先切换到实机执行")
            consent = False
            if live and any(t.games_mode in ("accept_one", "continuous") for t in enabled(self.plan)):
                consent = messagebox.askyesno("本轮参赛确认", ACCEPT_RISK + "\n\n是否同意本轮接取？",
                                               parent=self.root, default="no")
                if not consent:
                    return
            job = self.snapshot(consent=consent, resume=resume)
            self.controller.start_job(job)
        except ERRORS as exc:
            self.error(exc)
            return
        self.busy = True
        self.free_overflow = False
        self.job, self.result, self.report = job, None, None
        self.modes.configure(state="disabled")
        self.primary.configure(text="■  停止", bg="#b94236", state="normal")
        self.route.configure(text="正在检查方案")
        self.cost.configure(text="本轮方案已固定，后续编辑用于下一轮。")
        self.stars = self.done = self.won = 0
        self.previous = []
        self.segment_net, self.segment_stars = {}, 0
        self.progress_note = "正在准备"
        self.step_notes = []
        self.net = {}
        self.progress_view()

    def progress_view(self):
        self.showing_progress = True
        clear(self.fields)
        self.controls = {}
        self.right.view.yview_moveto(0)
        label(row(self.fields, pady=9), "本轮进度" if self.busy else "本轮结果", size=22, bold=True)
        label(row(self.fields, pady=5), self.progress_note, color=BLUE, size=16, wraplength=495)
        line = row(self.fields, pady=12)
        for key, value in (("已核账", self.done), ("胜场", self.won), ("星数", self.stars)):
            label(line, f"{key}   {value}      ", size=18, bold=True)
        self.note("    ".join(f"{v}净增   {self.net[k]:+,}" if k in self.net else f"{v}净增   —"
                            for k, v in NAMES.items()))
        if not self.busy and self.result:
            if usage := cost_summary(self.result["provenance"].get("desktop", {})):
                self.note(usage)
        divider(self.fields, 9)
        for note in self.step_notes[-7:]:
            self.note(note)
        button(self.fields, "查看本轮计划" if self.busy else "返回任务设置", self.full_plan if self.busy else self.back,
               color=BLUE, bg=SOFT).pack(anchor="w", pady=6)

    def back(self):
        if self.library:
            if self.busy and not self.showing_progress:
                self.progress_view()
            else:
                self.render()

    def escape(self, event):
        if self.busy:
            self.stop()
        else:
            self.back()

    def stop(self):
        self.controller.stop()
        self.route.configure(text="正在停止，等待当前操作安全返回")
        self.primary.configure(text="正在停止", state="disabled")

    def set_totals(self, data, stars, net):
        totals = progress_totals(self.previous, data["battles_completed"], data["battles_won"], stars, net)
        self.done, self.won, self.stars, self.net = (totals[k] for k in ("battles", "wins", "stars", "net"))

    def event(self, data, *, paint=True):
        kind = data["kind"]
        if kind in ("log", "error"):
            self.logs.append(data["text"])
            return
        tasks = {}
        for t in self.job.config.routine.tasks:
            battle = t.kind in BATTLE_KINDS and t.strategy != "event_line" and t.games_mode != "read_only"
            tasks[t.id] = short_goal(t) if battle else title(t)
        if self.job.combo:
            tasks["farm"] = "组合刷资源"
        if kind == "startup":
            self.progress_note = data["text"]
        elif kind == "task_started":
            self.progress_note = tasks.get(data["task"], data["task"])
        elif kind == "task_result":
            name = tasks.get(data["task"], "启动准备" if data["task"] == "initialization" else data["task"])
            if (data.get("metrics") or {}).get("receipt_kind") == "maintenance_return":
                name = "回村复核"
            self.step_notes.append(name + " · " + display_status(data["status"]) + "  " + display_reason(data["reason"]))
        elif kind == "farm":
            self.previous = data["previous"]
            self.segment_net = {k: 0 for k in self.net}
            self.segment_stars = 0
            self.progress_note = f"已核验 {len(self.previous)} 个独立子轮"
        elif kind == "battle_progress":
            self.segment_net = data.get("net", self.segment_net)
            self.segment_stars = data.get("stars", self.segment_stars)
            self.set_totals(data, self.segment_stars, self.segment_net)
            self.progress_note = data["phase"]
            if data.get("goal_target") is not None:
                self.progress_note += "   " + goal_progress_text(data.get("goal_current"), data["goal_target"])
        elif kind == "finished":
            self.result, self.report = data["summary"], data["report"]
            self.busy = False
            self.modes.configure(state="readonly")
            r = self.result
            self.previous = r["provenance"].get("desktop", {}).get("previous", [])
            net = r["provenance"].get("single_round", {}).get("net")
            stars = sum(t["metrics"].get("stars") or 0 for t in r["task_results"]
                        if t["status"] == "succeeded" and t["metrics"].get("receipt_kind") == "battle")
            self.set_totals(r, stars, net)
            self.progress_note = stop_summary(r)
            if (self.step_notes and r["stop_reason"] == "search_limit_reached_without_target"
                    and self.progress_note != display_reason(r["stop_reason"])):
                self.step_notes[-1] = self.progress_note
            if r["mode"] == "live" and self.pending():
                self.progress_note = ("已保存断点，重开后可继续" if not r["failures"] and not r["cancelled"]
                                      else "需复核续办记录") + " · " + self.progress_note
            if r["provenance"].get("desktop", {}).get("pending"):
                self.progress_note = "待复核 · " + self.progress_note
            self.summary()
            self.cost.configure(text=self.progress_note, fg=WARN if r["failures"] else MUTED)
        else:
            return
        if self.busy and not self.controller.stop_event.is_set():
            self.route.configure(text=self.progress_note)
        if paint and self.showing_progress:
            self.progress_view()
        return True

    def poll(self):
        repaint = False
        try:
            for _ in range(100):
                if self.event(self.controller.events.get_nowait(), paint=False):
                    repaint = True
        except Empty:
            pass
        if repaint and self.showing_progress:
            self.progress_view()
        # Worker exit can race the last queue read. Consume its final report before destroying Tk.
        if self.closing and not self.busy and not self.controller.running and not self.tools_running():
            self.root.destroy()
            return
        self.root.after(70, self.poll)

    def tools_running(self):
        return self.tool_app is not None and self.tool_app.controller.running

    def close(self):
        if self.busy or self.controller.running or self.tools_running():
            self.closing = True
            if self.tools_running():
                self.tool_app.close()
            self.stop()
        else:
            self.root.destroy()
