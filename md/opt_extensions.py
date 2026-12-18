"""收盘信号扩展。先保留原始信号，再逐级补充，不用当天之后的数据。"""
from __future__ import annotations

import numpy as np
import pandas as pd

VERSION = "2026-12-18-v3"
EFFECTIVE = "20261218"
MIN_BARS = 140
ETF_ORDER = ("588000", "159915", "510500", "510300", "510050")


def add_features(frame):
    f = frame.copy()
    c = f.close
    sd = c.rolling(20).std(ddof=0)
    width = 4 * sd / f.ma20
    f["narrow"] = (width <= width.rolling(120).quantile(.25)).shift(1, fill_value=False)
    f["top"], f["bottom"] = f.ma20 + 2 * sd, f.ma20 - 2 * sd
    f["prev_top"], f["prev_bottom"] = f.top.shift(), f.bottom.shift()
    f["crossbb"] = (c > f.top) & (c.shift() <= f.prev_top)
    f["boxlo"] = f.low.rolling(20).min().shift()
    f["boxhi"] = f.high.rolling(20).max().shift()
    f["eff"] = c.diff(20).abs() / c.diff().abs().rolling(20).sum().replace(0, np.nan)
    f["flatslope"] = (f.ma20 - f.ma20.shift(5)).abs() / f.atr.replace(0, np.nan)
    return f


def conditions(r):
    c, a, pc = r.close, r.atr, r.prev_close
    v = (not r.ext_up and c > r.hi20 and r.fresh_up and
         0 < r.vol20_prev <= r.vol < 1.2 * r.vol20_prev)
    box = (r.state == "震荡" and a > 0 and r.boxlo <= c <= r.boxhi and r.boxlo < r.boxhi
           and r.eff <= .35 and r.flatslope <= 1 and r.bottom <= c <= r.top)
    return {
        "L2V": v and c > r.open and r.touch60 and r.held60 and r.ma60_ok and c > r.ma20,
        "L1V": v and (r.state == "上升" or (c > r.ma60 and r.ma60_ok)),
        "SQ": (not r.ext_up and r.narrow and r.crossbb and 0 < r.vol20_prev <= r.vol
               and c > r.open and r.ma60_ok),
        "BR_call": (box and not r.ext_up and pc < r.prev_bottom and c > r.open
                    and c > pc and r.ma20 - c >= .5 * a),
        "BR_put": (box and not r.ext_dn and r.ma60_dn and pd.notna(r.ivp) and r.ivp < 70
                   and pc > r.prev_top and c < r.open and c < pc and c - r.ma20 >= .5 * a),
    }


def extended_signals(r, base_signals):
    if base_signals:
        return base_signals
    if any(pd.isna(r[k]) for k in ("ma60", "hi20", "atr", "low10", "vol20_prev")):
        return []
    c, a = r.close, r.atr
    flags = conditions(r)

    def signal(name, stop, side=1):
        return [dict(strat=name, dir=side, stop=stop, target=c + 2 * (c - stop))]

    if flags["L2V"]:
        return signal("L2V回踩60日线后突破", min(r.ma20, c - a))
    if flags["L1V"]:
        return signal("L1V趋势突破", min(r.hi20, c - a))
    if flags["SQ"]:
        return signal("SQ布林收窄后向上突破", min(r.ma20, c - a))
    if flags["BR_call"]:
        return signal("BR震荡布林回归", min(r.low, c - a))
    if flags["BR_put"]:
        return signal("BR震荡布林回归", max(r.high, c + a), -1)
    return []


def metadata(name, code):
    family = ("V10" if name.startswith(("L1V", "L2V")) else
              "SQ" if name.startswith("SQ") else "BR" if name.startswith("BR") else "base")
    return dict(strategy_id=family, priority={"base": 0, "V10": 1, "SQ": 1, "BR": 2}[family],
                etf_rank=ETF_ORDER.index(code[:6]) + 1,
                exit_policy="BR_MA20_D3" if family == "BR" else "standard")


def diagnostics(r, size):
    flags = conditions(r)
    return dict(history_bars=size, narrow_prev=bool(r.narrow), cross_upper=bool(r.crossbb),
                ma20_exact=float(r.ma20), br_exit_call=bool(r.close >= r.ma20),
                br_exit_put=bool(r.close <= r.ma20),
                matched_before_priority=[k for k, v in flags.items() if v],
                **{k: float(r[k]) if np.isfinite(r[k]) else None
                   for k in ("top", "bottom", "prev_top", "prev_bottom", "boxlo", "boxhi", "eff", "flatslope")})
