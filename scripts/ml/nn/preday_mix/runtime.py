"""同一実行内のキャッシュ、メモリ使用量と再実行の管理。"""

import ctypes
import datetime as dt
import os
from pathlib import Path

D = Path(os.environ.get("PREDAY_MIX_WORK", "data/ml/explore/nn/preday_mix"))


def msg(*args):
    print(dt.datetime.now().strftime("%H:%M:%S"), *args, flush=True)


def check(gb=4):
    if os.name == "nt":
        v = (ctypes.c_uint64 * 8)()
        v[0] = ctypes.sizeof(v)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(v)):
            raise ctypes.WinError()
        if v[2] < gb * 2**30:
            raise MemoryError(
                f"空きメモリ不足（目安 {gb} GiB）。ほかの処理の完了後に再実行してください"
            )


def save(path, values):
    """中断した学習の不完全な配列を次回に読み込まない。"""
    import numpy as np

    tmp = path.with_suffix(".partial")
    with tmp.open("wb") as f:
        np.save(f, values)
    tmp.replace(path)
