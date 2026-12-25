"""Desktop queue controls. All changes are captured by AutoCOCApp._options."""
from dataclasses import replace
from tkinter import ttk, simpledialog, messagebox, filedialog
import tkinter as tk
from pathlib import Path
from uuid import uuid4

from .desktop import TASK_LABELS, desktop_config
from .errors import AutoCOCError
from .plans import preview, read_plan, load_library, save_library
from .routine_config import TaskSpec, RoutineConfig, GoalConfig
from .single_round import prepare_queue, template, uses_hybrid_queue


class PlanEditor:
    def build_plans(self, left):
        self.library = {}
        self.plan_name = tk.StringVar(value="日常")
        self.search_cap = tk.StringVar(value="2")
        self.gold_cap = tk.StringVar(value="3600")
        self.plan_controls = []
        self.drag_id = None
        bar = ttk.Frame(left, style="Card.TFrame")
        bar.pack(fill="x")
        self.plan_box = ttk.Combobox(bar, textvariable=self.plan_name, state="readonly", width=18)
        self.plan_box.pack(side="left", expand=True, fill="x")
        self.plan_box.bind("<<ComboboxSelected>>", lambda _: self.switch_plan(self.library[self.plan_name.get()]))
        self.plan_controls.append(self.plan_box)
        self.plan_button(bar, "保存", self._save)
        bar = self.toolbar(left)
        for label in ("新建", "复制", "改名", "导入"):
            self.plan_button(bar, label, lambda op=label: self.edit_plan(op))
        self.single_button = self.plan_button(bar, "打一场", lambda: self.switch_plan(template()))
        ttk.Label(left, text="执行顺序", style="Title.TLabel").pack(anchor="w", pady=(12, 4))
        ttk.Label(left, text="拖动排序    双击设置    点击首列启停", style="Muted.TLabel").pack(anchor="w")
        table = self.queue = ttk.Treeview(left, columns=("on", "label"), show="tree", height=6, selectmode="browse")
        table.column("#0", width=42, stretch=False)
        table.configure(displaycolumns=("label",))
        table.column("label", width=245)
        table.pack(fill="both", expand=True, pady=6)
        table.bind("<ButtonPress-1>", self.press_row)
        table.bind("<ButtonRelease-1>", self.drop_row)
        table.bind("<Double-Button-1>", lambda e: self._open_task_config(self.selected_task.get()) if table.identify_column(e.x) != "#0" else None)
        table.bind("<Return>", lambda _: self._open_task_config(self.selected_task.get()))
        table.bind("<space>", lambda _: self.toggle_row())
        table.bind("<<TreeviewSelect>>", self.select_row)
        bar = self.toolbar(left)
        menu = ttk.Menubutton(bar, text="＋ 添加")
        choices = tk.Menu(menu, tearoff=False)
        menu.configure(menu=choices)
        for kind in ("collect", "request", "train", "resources", "event", "event_reward", "ore_inventory", "clan_games"):
            choices.add_command(label=TASK_LABELS[kind], command=lambda k=kind: self.change_rows(k))
        menu.pack(side="left")
        self.plan_controls.append(menu)
        self.plan_button(bar, "复制项", lambda: self.change_rows("copy"))
        self.plan_button(bar, "删除", lambda: self.change_rows("delete"))
        self.up_button = self.plan_button(bar, "↑", lambda: self._move_task(-1))
        self.down_button = self.plan_button(bar, "↓", lambda: self._move_task(1))
        self.plan_button(bar, "设置", lambda: self._open_task_config(self.selected_task.get()))

    def toolbar(self, parent):
        bar = ttk.Frame(parent, style="Card.TFrame")
        bar.pack(fill="x", pady=4)
        return bar

    def plan_button(self, parent, text, callback):
        button = ttk.Button(parent, text=text, width=0, command=callback, padding=(7, 5))
        button.pack(side="left", padx=2, fill="x", expand=True)
        self.plan_controls.append(button)
        return button

    def build_budget(self, left):
        bar = self.toolbar(left)
        for i, (label, variable) in enumerate((("整轮分钟", self.values["minutes"]),
                ("搜敌次数", self.search_cap), ("金币上限", self.gold_cap))):
            bar.columnconfigure(i, weight=1)
            ttk.Label(bar, text=label, style="Muted.TLabel").grid(row=0, column=i, sticky="w")
            entry = ttk.Entry(bar, textvariable=variable, width=9)
            entry.grid(row=1, column=i, sticky="ew", padx=(0, 6))
            self.plan_controls.append(entry)
        bar = self.toolbar(left)
        mode = ttk.Combobox(bar, textvariable=self.mode, values=("离线预演", "实机执行"), state="readonly", width=10)
        mode.bind("<<ComboboxSelected>>", self._mode_changed)
        mode.pack(side="left")
        self.plan_controls.append(mode)
        self.plan_button(bar, "查看本轮计划", self.show_plan)

    def show_plan(self):
        try:
            options = self._options()
            config = desktop_config(self.config_path, replace(options, dry_run=True))
            if uses_hybrid_queue(config.routine):
                config = prepare_queue(config)
            details = preview(config.routine, config.hybrid_ai, max_runs=config.stop.max_runs)
            messagebox.showinfo("队列预演", details + f"\n设备  {options.serial}", parent=self.root)
        except (AutoCOCError, OSError, ValueError) as exc:
            messagebox.showerror("无法预演", str(exc), parent=self.root)

    def load_plans(self, options):
        self.library_path = self.config_path.with_suffix(".plans.desktop.json")
        self.library = load_library(self.library_path)
        if not self.library_path.exists():
            morning = RoutineConfig((TaskSpec("collect", "collect"), TaskSpec("request", "request")), name="早间收集")
            farm = TaskSpec("resources", "resources", max_searches=2, max_battles=3,
                            goal=GoalConfig(full_resources=("gold", "elixir")))
            noon = RoutineConfig((TaskSpec("collect", "collect"), farm), name="午间补库",
                                 max_searches=6, max_gold=10800, max_duration_sec=1800)
            evening = replace(noon, name="晚间刷资源", tasks=(TaskSpec("train", "train"),
                              replace(farm, goal=GoalConfig(battles=3))))
            self.library = {plan.name: plan for plan in (morning, noon, evening, template())}
        if options.routine:
            self.library[options.routine.name] = options.routine
        self.plan_box.configure(values=list(self.library))
        if options.routine:
            options = replace(options, max_duration_sec=options.routine.max_duration_sec)
        self._apply(options)

    def switch_plan(self, plan):
        self._apply(replace(self.base_options, routine=plan, max_duration_sec=plan.max_duration_sec))
        self.allow_advice.set(False)
        self.status.set("已载入 " + plan.name + "，切换前请保存修改。")

    def edit_plan(self, action):
        try:
            if action == "导入":
                path = filedialog.askopenfilename(parent=self.root, filetypes=[("方案", "*.toml *.json")])
                if not path:
                    return
                plan = read_plan(Path(path))
            elif action == "新建":
                plan = RoutineConfig((TaskSpec("collect", "collect"),))
            else:
                plan = self._options().routine
            name = simpledialog.askstring(action, "方案名称", parent=self.root,
                                          initialvalue=plan.name if action != "复制" else plan.name + " 副本")
            if not name or not name.strip():
                return
            name = name.strip()
            if name in self.library:
                raise ValueError("方案名称已存在")
            if action == "改名":
                self.library.pop(plan.name, None)
            self.switch_plan(replace(plan, name=name))
            self._save()
        except (AutoCOCError, OSError, ValueError) as exc:
            messagebox.showerror("无法编辑方案", str(exc), parent=self.root)

    def change_rows(self, action):
        selected = self.selected_task.get()
        if action == "delete":
            if len(self.task_order) == 1:
                self.status.set("请至少保留一项任务。")
                return
            self.task_order.remove(selected)
            for mapping in (self.task_vars, self.task_fields, self.task_kinds, self.full_flags):
                mapping.pop(selected, None)
            key = self.task_order[0]
        else:
            kind = self.task_kinds[selected] if action == "copy" else action
            key = kind if kind not in self.task_order else kind + "_" + uuid4().hex[:6]
            self.task_order.insert(self.task_order.index(selected) + 1, key)
            self.task_kinds[key] = kind
            self.task_vars[key] = tk.BooleanVar(value=kind != "donate")
            if action == "copy":
                self.task_fields[key] = {k: tk.StringVar(value=v.get()) for k, v in self.task_fields[selected].items()}
        self.selected_task.set(key)
        self._render_tasks()
        self.refresh_plan()

    def select_row(self, event):
        selected = self.queue.selection()
        if selected and selected[0] != self.selected_task.get():
            self.selected_task.set(selected[0])

    def toggle_row(self):
        if not self.active:
            key = self.selected_task.get()
            if self.task_kinds[key] != "donate":
                self.task_vars[key].set(not self.task_vars[key].get())
                self._render_tasks()
                self.refresh_plan()

    def press_row(self, event):
        row = self.queue.identify_row(event.y)
        if not row or self.active:
            return
        self.selected_task.set(row)
        if self.queue.identify_column(event.x) == "#0":
            self.toggle_row()
            return "break"
        self.drag_id = row

    def drop_row(self, event):
        row = self.queue.identify_row(event.y)
        origin, self.drag_id = self.drag_id, None
        if not self.active and origin and row and origin != row:
            index = self.task_order.index(row)
            self.task_order.remove(origin)
            self.task_order.insert(index, origin)
            self.selected_task.set(origin)
            self._render_tasks()
            self.refresh_plan()
