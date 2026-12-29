"""Small native Tk building blocks for the task window."""
from pathlib import Path
import tkinter as tk
from tkinter import ttk

INK, MUTED, BLUE, LINE, SOFT, PAPER, BG = "#182842", "#60718a", "#2467e8", "#e2e8f1", "#edf4ff", "#ffffff", "#f3f6fb"
WARN = "#aa471f"
ICONS = Path(__file__).with_name("ui")


def font(size=15, bold=False):
    return ("Microsoft YaHei UI", -size, "bold" if bold else "normal")


def row(parent, *, bg=PAPER, pady=0, padx=0, **kwargs):
    frame = tk.Frame(parent, bg=bg, **kwargs)
    frame.pack(fill="x", padx=padx, pady=pady)
    return frame


def label(parent, text="", *, size=15, color=INK, bold=False, side="left", **kwargs):
    widget = tk.Label(parent, text=text, bg=parent["bg"], fg=color, font=font(size, bold),
                      anchor="w", justify="left", **kwargs)
    widget.pack(side=side)
    return widget


def button(parent, text, command, *, size=15, color=INK, bold=False, bg=None, icon=None, padx=7, pady=6,
           **kwargs):
    widget = tk.Button(parent, text=text, command=command, image=icon or "", compound="left",
                       bg=bg or parent["bg"], fg=color, font=font(size, bold), bd=0, relief="flat",
                       highlightthickness=0, padx=padx, pady=pady, cursor="hand2", takefocus=True,
                       activebackground=SOFT if bg != BLUE else "#1554c6",
                       activeforeground=BLUE if bg != BLUE else PAPER, **kwargs)
    # Ctrl+Enter belongs to the window. It must not edit the draft before freezing it.
    widget.bind("<Return>", lambda e: None if e.state & 0x4 else widget.invoke())
    widget.bind("<FocusIn>", lambda e: widget.configure(relief="solid", bd=1, padx=max(0, padx-1), pady=max(0, pady-1)))
    widget.bind("<FocusOut>", lambda e: widget.configure(relief="flat", bd=0, padx=padx, pady=pady))
    return widget


def divider(parent, pady=4):
    row(parent, bg=LINE, height=1, pady=pady)


def clear(parent):
    for child in parent.winfo_children():
        child.destroy()


class Card(tk.Canvas):
    def __init__(self, parent, *, inset=16, **kw):
        super().__init__(parent, bg=BG, width=1, height=kw.pop('height', 1), highlightthickness=0, **kw)
        self.body = tk.Frame(self, bg=PAPER)
        self.inset = inset
        self.bind("<Configure>", self.fit)

    def fit(self, event):
        w, h = event.width-1, event.height-1
        self.delete("edge")
        self.create_polygon(1, 16, 1, 1, 16, 1, w-16, 1, w, 1, w, 16, w, h-16, w, h, w-16, h,
                            16, h, 1, h, 1, h-16, smooth=True, fill=PAPER, outline=LINE, tags="edge")
        pad = self.inset
        self.body.place(x=pad, y=pad, width=max(1, w-2*pad), height=max(1, h-2*pad))


class Scroll(tk.Frame):
    def __init__(self, parent, *, gutter=0):
        super().__init__(parent, bg=PAPER)
        self.gutter = gutter
        self.pack(fill="both", expand=True)
        self.view = tk.Canvas(self, highlightthickness=0, width=1, height=1, bg=PAPER)
        self.bar = ttk.Scrollbar(self, orient="vertical", command=self.view.yview)
        self.view.configure(yscrollcommand=self.scroll)
        self.view.pack(side="left", fill="both", expand=True, padx=(0, gutter))
        self.body = tk.Frame(self.view, bg=PAPER)
        self.window = self.view.create_window(0, 0, window=self.body, anchor="nw")
        self.view.bind("<Configure>", lambda e: self.view.itemconfigure(self.window, width=e.width))
        self.body.bind("<Configure>", lambda e: self.view.configure(scrollregion=self.view.bbox("all")))

    def scroll(self, lo, hi):
        if float(lo) <= 0 and float(hi) >= 1:
            if self.gutter:
                self.bar.place_forget()
            else:
                self.bar.pack_forget()
        elif not self.bar.winfo_manager():
            if self.gutter:
                self.bar.place(relx=1, anchor="ne", relheight=1, width=self.gutter)
            else:
                self.bar.pack(side="right", fill="y")
        self.bar.set(lo, hi)

    def wheel(self, event):
        if self.bar.winfo_manager():
            self.view.yview_scroll(-int(event.delta / 120), "units")
