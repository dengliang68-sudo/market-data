"""As-of cash forward adjustment for listed ETF daily bars."""
import numpy as np
import pandas as pd

BASIS = "qfq_cash_v1"


def forward_bars(raw, days, code, dividends):
    bars = raw.reset_index(drop=True).copy()
    dates = bars.trade_date.astype(str)
    if dates.tolist() != list(days) or not dates.is_unique or not dates.is_monotonic_increasing:
        raise ValueError(f"{code}: incomplete ETF calendar")
    if not bars.ts_code.eq(code).all():
        raise ValueError(f"{code}: unexpected instrument")
    cols = ["open", "high", "low", "close"]
    for col in cols + ["vol", "pre_close"]:
        bars[col] = bars[col].astype(float)
    events = {}
    for row in dividends.itertuples(index=False):
        ex = str(row.ex_date)
        if row.ts_code != code or row.div_proc != "实施":
            continue
        if len(ex) != 8 or not ex.isdigit():
            raise ValueError(f"{code}: missing ex-date")
        if not days[0] < ex <= days[-1]:
            continue
        cash = float(row.div_cash)
        if ex not in days or not np.isfinite(cash) or cash <= 0 or events.setdefault(ex, cash) != cash:
            raise ValueError(f"{code}: invalid dividend on {ex}")
    if code == "510500.SH" and days[0] < "20260715" <= days[-1] and events.get("20260715") != 0.149:
        raise ValueError(f"{code}: check 20260715 dividend feed")
    # A known exchange event guards against silent empty results from the feed.
    if code == "510050.SH" and days[0] < "20261202" <= days[-1] and events.get("20261202") != 0.052:
        raise ValueError(f"{code}: check 20261202 dividend feed")
    cash = dates.map(events).astype(float).fillna(0.0)
    # Providers may return raw previous close or exchange ex-reference.
    gap = bars.close.shift() - bars.pre_close
    if not ((gap.abs() < 0.00051) | ((gap - cash).abs() < 0.00051)).iloc[1:].all():
        raise ValueError(f"{code}: unexplained ex-reference or unit conversion")
    offset = cash.iloc[::-1].cumsum().iloc[::-1] - cash
    bars[cols] = bars[cols].sub(offset, axis=0).round(8)
    if not np.isfinite(bars[cols + ["vol"]]).all().all() or (bars[cols] <= 0).any().any():
        raise ValueError(f"{code}: invalid adjusted prices")
    bars["prev_close"] = bars.close.shift()
    return bars[["trade_date", *cols, "vol", "prev_close"]], dict(sorted(events.items()))
