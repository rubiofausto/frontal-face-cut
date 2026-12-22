"""中英文界面：每处文字写成 L("中文", "English")，按当前语言取一个。"""

from __future__ import annotations

LANG = "zh"


class UserError(RuntimeError):
    """说明已经写成人话的错误，直接显示给用户。"""


def set_lang(code):
    global LANG
    LANG = "en" if code == "en" else "zh"


def L(zh, en):
    return en if LANG == "en" else zh


def many(n, word):
    """英文复数：1 clip / 3 clips。"""
    return f"{n:,} {word}{'' if n == 1 else 's'}"
