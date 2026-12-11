"""OCR 识别文本预览：只读窗口 + 复制按钮。

识别率是数字，识别文本是证据——「111 字 / CER 0.0090」和「看到这 111 个字
长什么样」是两种说服力。日志面板只记一行摘要，全文放这里。
"""

from __future__ import annotations

import tkinter as tk
from tkinter import ttk

from docscan.ui.theme import SP_2, SP_3, Theme


def open_ocr_text_window(
    parent, theme: Theme, text: str, *, lines: int = 0
) -> tk.Toplevel:
    """弹出只读的识别文本窗口。

    Args:
        parent: 父窗口（一般是主窗口）。
        theme: 主题（取等宽/正文字体与配色）。
        text: OCR 识别出的全文。
        lines: 文本行数（仅用于标题栏显示）。
    """
    chars = len("".join(text.split()))
    win = tk.Toplevel(parent)
    win.title(f"OCR 识别文本 · {chars} 字" + (f" / {lines} 行" if lines else ""))
    win.geometry("560x520")
    win.minsize(360, 280)

    frame = ttk.Frame(win)
    frame.pack(fill=tk.BOTH, expand=True, padx=SP_3, pady=SP_3)

    colors = theme.colors
    body = tk.Text(
        frame,
        wrap="char",
        font=theme.font("md"),
        bg=colors["canvas"],
        fg=colors["text"],
        insertbackground=colors["text"],
        relief=tk.FLAT,
        padx=SP_2,
        pady=SP_2,
        spacing1=2,
        spacing3=2,
    )
    bar = ttk.Scrollbar(frame, orient=tk.VERTICAL, command=body.yview)
    body.configure(yscrollcommand=bar.set)
    body.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
    bar.pack(side=tk.RIGHT, fill=tk.Y)

    body.insert("1.0", text or "（未识别到文字）")
    body.configure(state=tk.DISABLED)

    foot = ttk.Frame(win)
    foot.pack(fill=tk.X, padx=SP_3, pady=(0, SP_3))
    ttk.Label(foot, text=f"{chars} 字 / {lines} 行", style="Dim.TLabel").pack(side=tk.LEFT)

    button = ttk.Button(foot, text="复制全文")

    def copy() -> None:
        win.clipboard_clear()
        win.clipboard_append(text)
        button.configure(text="已复制")

    button.configure(command=copy)
    button.pack(side=tk.RIGHT)
    return win
