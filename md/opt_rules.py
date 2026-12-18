"""五只 ETF 的收盘信号。保留原始 signals_v2 的顺序，空缺时再判断 V10、SQ、BR。

IV 分位口径与回测一致：参考月份（剩余 ≥15 天的最近月份）平值认购、认沽 IV 的平均，
在近 250 个交易日里的分位（至少 120 天数据）。历史保存在 data/opt_atm_iv_hist.csv，
由 backtest/recommended_portfolio.py 初始化，每天运行 run_options.py 时追加。
"""
from __future__ import annotations

from decimal import Decimal, ROUND_DOWN

import numpy as np
import pandas as pd

from backtest import kc50_backtest as K
from . import opt_extensions as ext
from .client import DATA
from .etf_qfq import BASIS

IV_HIST = DATA / "opt_atm_iv_hist.csv"
RISK = 0.02            # 单笔风险占净值（试运行期 2%，2026-11-09 起；转正后改回 0.03）
DEMO_EQUITY = 100000   # 报告里举例用的净值


def update_iv_hist(panel: dict) -> pd.DataFrame:
    h = pd.read_csv(IV_HIST, dtype={"trade_date": str}) if IV_HIST.exists() else \
        pd.DataFrame(columns=["trade_date", "code", "atm_iv"])
    new = []
    for u in panel["underlyings"]:
        ser = dict(u.get("iv_series_60d") or {})
        now = u["atm_iv"].get(u["iv_ref_month"])
        if now is not None and panel["date"] not in ser:
            ser[panel["date"]] = now
        new += [{"trade_date": d, "code": u["code"], "atm_iv": v} for d, v in ser.items()]
    if new:
        n = pd.DataFrame(new)
        # 今天的数据按交易日幂等更新。历史只填空缺，不用今天的利率重写之前的 IV。
        h = pd.concat([h.loc[h.trade_date != panel["date"]], n], ignore_index=True)
        h = h.drop_duplicates(["trade_date", "code"], keep="first").sort_values(["code", "trade_date"])
        h.to_csv(IV_HIST, index=False)
    return h


def iv_pctile(h: pd.DataFrame, code: str, d: str) -> float | None:
    if not ((h.code == code) & (h.trade_date == d)).any():
        return None
    s = h[(h.code == code) & (h.trade_date <= d)].sort_values("trade_date").atm_iv.astype(float).tail(250)
    if len(s) < 120 or s.iloc[-1] != s.iloc[-1]:
        return None
    return round(float((s <= s.iloc[-1]).mean() * 100), 0)


def _pick(cands: list[dict], cp: str) -> dict | None:
    """和回测 pick_contract 一致：优先剩余 20–45 天的月份，没有就取更远的下一个月份；Delta 最接近 0.5。"""
    c = [x for x in cands if x["cp"] == cp and x["vol"] > 0 and x["oi"] > 0 and x["price"] > 0 and x.get("unit") == 10000]
    inwin = sorted({x["maturity"] for x in c if 20 <= x["days_left"] <= 45})
    later = sorted({x["maturity"] for x in c if x["days_left"] > 45})
    mt = inwin[0] if inwin else (later[0] if later else None)
    if mt is None:
        return None
    return min((x for x in c if x["maturity"] == mt), key=lambda x: abs(abs(x.get("delta_raw", x["delta"])) - 0.5))


def entry_plan(ct, stop_pct):
    cap = (Decimal(str(ct["price"])) * Decimal("1.2")).quantize(Decimal("0.0001"), rounding=ROUND_DOWN)
    risk = cap * ct["unit"] * Decimal(str(stop_pct))
    return dict(limit_price=float(cap), loss_per_lot=float(risk),
                lots_demo=int(Decimal(DEMO_EQUITY) * Decimal(str(RISK)) // risk))


def _chk(items):
    """items: [(条件是否满足, 文字)] → (全部满足?, 不满足的条件文字)"""
    bad = [t for ok, t in items if not ok]
    return (not bad), bad


def explain(r, ivp, cfg) -> list[str]:
    """逐条说明每个规则为什么触发/没触发（与 signals_v2 的判断一一对应）。"""
    f = lambda x, n=3: f"{x:.{n}f}"  # noqa: E731
    c, a = r.close, r.atr
    vr = r.vol / r.vol20_prev if r.vol20_prev else float("nan")
    vm = cfg.get("vol_mult", 1.3)
    up = "是" if r.close > r.open else "否"
    L = []
    # ---- 做多 ----
    if r.ext_up:
        L.append(f"- 做多（L1–L4）：**被偏离过滤挡住**——前一天收盘离 20 日线超过 2.5 倍 ATR，或 20 日线高出 60 日线超过 10%，不追涨。")
    else:
        rules = [
            ("L4 放量大阳线", [(r.pct >= 0.03, f"涨幅 {r.pct*100:.1f}%（需 ≥3%）"), (vr >= 1.5, f"量比 {vr:.2f}（需 ≥1.5）"),
                              (c > r.ma20, f"收盘 {f(c)} 需在 20 日线 {f(r.ma20)} 上方"), (c > r.open, f"需收阳（今天收阳：{up}）")]),
            ("L2 回踩60日线起涨", [(c > r.hi20, f"收盘 {f(c)} 需突破前 20 日最高收盘 {f(r.hi20)}"), (bool(r.fresh_up), "需是第一次突破（昨天已突破过）"),
                                 (vr >= vm, f"量比 {vr:.2f}（需 ≥{vm}）"), (c > r.open, f"需收阳（今天收阳：{up}）"),
                                 (bool(r.touch60), "近 20 天需回踩过 60 日线附近"), (bool(r.held60), "近 20 天收盘需没有有效跌破 60 日线"),
                                 (bool(r.ma60_ok), "60 日线需没有明显向下"), (c > r.ma20, f"收盘需在 20 日线 {f(r.ma20)} 上方")]),
            ("L1 趋势突破", [((r.state == "上升") or (c > r.ma60 and bool(r.ma60_ok)), f"需上升趋势，或收盘在 60 日线 {f(r.ma60)} 上方且 60 日线不向下（现在：{r.state}）"),
                            (c > r.hi20, f"收盘 {f(c)} 需突破前 20 日最高收盘 {f(r.hi20)}"), (bool(r.fresh_up), "需是第一次突破"),
                            (vr >= vm, f"量比 {vr:.2f}（需 ≥{vm}）")]),
            ("L3 回调上车", [(r.state == "上升", f"需上升趋势（现在：{r.state}）"), (bool(r.touch_up), "需回踩到 20 日线附近"),
                            (c > r.open and c > r.prev_close, "需收阳且收盘高于昨收"),
                            (r.max20 - c >= 2 * (c - min(r.low5, c - a)) > 0, "前高空间须至少为止损距离的两倍")]),
        ]
        for name, items in rules:
            ok, bad = _chk(items)
            L.append(f"- {name}：" + ("✅ 条件满足" if ok else "未触发——" + "；".join(bad)))
    ok, bad = _chk([(ivp is not None and ivp >= 95, f"IV 250 日分位 {ivp if ivp is not None else '无'}（需 ≥95）"),
                    (c < r.ma20, f"收盘 {f(c)} 需在 20 日线 {f(r.ma20)} 下方")])
    L.append(f"- R1 恐慌反转：" + ("✅ 条件满足（当天没有其他做多信号时才用）" if ok else "未触发——" + "；".join(bad)))
    # ---- 做空 ----
    if not r.ma60_dn:
        L.append(f"- 做空（S1/S4）：**不做**——60 日线 {f(r.ma60)} 不低于 20 天前，不是空头环境。")
    elif r.ext_dn:
        L.append("- 做空（S1/S4）：**被偏离过滤挡住**——前一天收盘离 20 日线超过 2.5 倍 ATR 或 20 日线低于 60 日线超过 10%，不追空。")
    else:
        bear = c < r.open and c < r.prev_close
        for name, items in [
            ("S1 跌破20日线和平台", [(c < r.ma20, f"收盘 {f(c)} 需跌破 20 日线 {f(r.ma20)}"), (c < r.low10, f"需跌破前 10 日最低 {f(r.low10)}"),
                                  (bool(r.above20_recent), "前 3 天内需还在 20 日线上方（新跌破）"),
                                  (r.ma60 < c and (c - r.ma60) >= 2 * (r.ma20 - c), "到 60 日线需有 ≥2 倍止损距离的空间")]),
            ("S4 反抽20日线受阻", [(r.state == "下降", f"需下降趋势（现在：{r.state}）"), (bool(r.touch20_dn), "近 3 天需反弹碰到 20 日线"),
                                 (bear, "需收阴且收盘低于昨收"), (c < r.ma20, "收盘需在 20 日线下方")]),
        ]:
            ok, bad = _chk(items)
            L.append(f"- {name}：" + ("✅ 条件满足" if ok else "未触发——" + "；".join(bad)))
        if ivp is not None and ivp >= 70:
            L.append(f"- 另外：IV 分位 {ivp:.0f} ≥ 70，即使出做空信号也不做（期权太贵）。")
    return L


def evaluate(panel: dict, days: list[str], *, histories) -> list[dict]:
    h = update_iv_hist(panel)
    out = []
    for u in panel["underlyings"]:
        df = histories[u["code"]]
        if u["price_basis"] != BASIS or df.trade_date.iloc[-1] != panel["date"]:
            raise ValueError("ETF basis/date mismatch")
        active = panel["date"] >= ext.EFFECTIVE
        if active and (len(df) < ext.MIN_BARS or list(df.trade_date) != list(days)):
            raise ValueError(f"{u['code']}: insufficient history for SQ")
        f = K.frame(df.copy())
        if active:
            f = ext.add_features(f)
        r = f.iloc[-1].copy()
        ivp = iv_pctile(h, u["code"], panel["date"])
        r["ivp"] = np.nan if ivp is None else ivp
        sigs = K.signals_v2(r, K.RECOMMENDED["pullback"], K.RECOMMENDED)
        if active:
            sigs = ext.extended_signals(r, sigs)
        res = []
        for s in sigs:
            item = {"strat": s["strat"], "dir": "看涨" if s["dir"] > 0 else "看跌",
                    "u_stop": round(float(s["stop"]), 3), "u_target": round(float(s["target"]), 3)}
            item.update(ext.metadata(s["strat"], u["code"]), u_stop_exact=float(s["stop"]),
                        u_target_exact=float(s["target"]))
            if s["dir"] < 0 and ivp is None:
                item["action"] = "放弃：缺少有效 IV 分位"
            elif s["dir"] < 0 and ivp >= 70:
                item["action"] = f"放弃：IV 分位 {ivp:.0f} ≥ 70，做空信号不做"
            else:
                stop_pct = 0.4 if s["strat"].startswith(("L1", "L2", "S2")) else (0.6 if s["dir"] < 0 else 0.5)
                ct = _pick(u["candidates"], "认购" if s["dir"] > 0 else "认沽")
                item["opt_stop_pct"] = stop_pct
                if ct:
                    item.update(contract=ct, **entry_plan(ct, stop_pct), action="开仓")
                else:
                    item["action"] = "没有符合条件的合约，按规则不开"
            res.append(item)
            if item.get("action") == "开仓":
                break   # 一个品种一次只开一笔，取优先级最高的
        watch = []
        if ivp is not None and ivp >= 90 and r.close < r.ma20 and not any(x["strat"].startswith("R1") for x in res):
            watch.append(f"R1 接近：IV 分位 {ivp:.0f}，≥95 且收盘仍在 20 日线下方即触发")
        why = explain(r, ivp, K.RECOMMENDED)
        extra = {}
        if active:
            extra = ext.diagnostics(r, len(df))
            matched = "、".join(extra["matched_before_priority"]) or "无"
            why += [f"- V10 看首次突破和量比 1.0 至不足 1.2，今日量比 {r.vol/r.vol20_prev:.3f}。",
                    f"- SQ 昨日带宽处在低四分位 {'是' if r.narrow else '否'}，今日上穿上轨 {'是' if r.crossbb else '否'}。",
                    f"- BR 震荡回归，20 日效率 {r.eff:.3f}，MA20 五日变化为 {r.flatslope:.3f} 倍 ATR。",
                    f"- 优先级筛选前符合条件的新增信号为 {matched}。只采用信号表的最终结果。"]
        out.append({"price_basis": BASIS, "strategy_version": ext.VERSION if active else "v2",
                    **extra, "why": why, "code": u["code"], "name": u["name"], "date": panel["date"], "close": round(float(r.close), 3),
                    "state": r.state, "iv_pctile_250d": ivp,
                    "ma5": round(float(r.ma5), 3), "ma20": round(float(r.ma20), 3), "ma60": round(float(r.ma60), 3),
                    "hi20_close": round(float(r.hi20), 3), "low10": round(float(r.low10), 3),
                    "atr": round(float(r.atr), 3), "short_allowed": bool(r.ma60_dn),
                    "ext_up": bool(r.ext_up), "ext_dn": bool(r.ext_dn), "signals": res, "watch": watch})
    return out


def to_markdown(rows: list[dict]) -> list[str]:
    active = rows[0]["strategy_version"] == ext.VERSION
    lines = ["\n## 规则信号 · " + rows[0]["strategy_version"] + "\n",
             "标的用前复权日线，期权用真实报价。信号表只列候选，须再核持仓、挂单和风险额度。"]
    if active:
        lines += ["同一标的依次取原信号、V10、SQ、BR。跨标的先原信号，再 V10 与 SQ 同级，最后 BR。"
                  "同级按科创50、创业板、500、300、50排序。只有 R1 允许按原规则反手。",
                  "BR 为正式信号。实际成交日算第 1 个交易日。认购标的收盘达到或高于当日 MA20，"
                  "认沽标的收盘达到或低于当日 MA20，或第 3 个交易日收盘，以先到者为准，次交易日开盘平全部余仓。"
                  "全平优先，已成交数量不重复处理。"]
    lines += ["仅次交易日全天有效。最高买价为同一合约收盘价乘 1.20，向下取至 0.0001。"
              "开盘或等待时标的触及止损即放弃或撤掉未成交部分，不再重挂。"
              "示例以 10 万元净值、2% 风险按限价计算，单张计划风险不含跳空和费用，不足一张放弃。\n",
              "| 标的 | 收盘 | 状态 | IV分位 | 信号 | 处理 | 标的止损 / 目标 | 合约及昨收 | 限价 | 权利金止损 | 单张计划风险 | 示例张数 |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        head = f"| {r['name']} | {r['close']} | {r['state']} | {r['iv_pctile_250d']} |"
        if not r["signals"]:
            lines.append(head + " 无 | — | — | — | — | — | — | — |")
        for s in r["signals"]:
            ct = s.get("contract")
            desc = f"{ct['name']}（{ct['ts_code']}）{ct['price']:.4f}" if ct else "—"
            cap = f"{s['limit_price']:.4f}" if ct else "—"
            pct = f"{s['opt_stop_pct']:.0%}" if ct else "—"
            action = "开仓候选" if ct else s["action"]
            lines.append(head + f" {s['dir']} {s['strat']} | {action} | {s['u_stop_exact']:.6f} / "
                         f"{s['u_target_exact']:.6f} | {desc} | {cap} | {pct} | "
                         f"{s.get('loss_per_lot', '—')} | {s.get('lots_demo', '—')} |")
    lines += ["\n### 持仓管理\n",
              "初始权利金止损按实际成交价 P 计算。合约收盘 C ≥ 1.5P 才首次激活次日保护。"
              "保护价取原线和 C−0.10P 的较大值，向下取至 0.0001，只升不降，不设 50% 保底。"
              "次交易日盘中严格跌破固定线才首次减半，张数向下取整。标的收盘达目标则次交易日开盘首次减半。"
              "两者只执行一次，余仓提至成本。仅一张时只转保本跟踪。原标的止损、时间、跟踪及到期规则继续适用。",
              "\n### 各标的判断\n"]
    for r in rows:
        lines += [f"**{r['name']}**　MA5 {r['ma5']}，MA20 {r.get('ma20_exact', r['ma20']):.6f}，"
                  f"MA60 {r['ma60']}，ATR {r['atr']}，前20日最高收盘 {r['hi20_close']}，前10日低点 {r['low10']}。",
                  *r["why"], *r["watch"], ""]
    return lines


SIGNAL_LOG = DATA.parent / "reports" / "opt_signal_log.csv"


def append_signal_log(rows: list[dict]) -> None:
    """把每天的规则信号追加到 reports/opt_signal_log.csv（同一天重跑会覆盖当天的记录），供试运行复盘对比实际成交。"""
    recs = []
    for r in rows:
        for s in r["signals"]:
            ct = s.get("contract") or {}
            recs.append({"signal_date": r["date"], "etf": r["name"], "code": r["code"], "dir": s["dir"],
                         "strat": s["strat"], "action": s["action"], "u_close": r["close"],
                         "u_stop": s["u_stop"], "u_target": s["u_target"], "iv_pctile_250d": r["iv_pctile_250d"],
                         "contract": ct.get("ts_code"), "contract_name": ct.get("name"), "opt_close": ct.get("price"),
                         "opt_stop_pct": s.get("opt_stop_pct"), "loss_per_lot": s.get("loss_per_lot"),
                         "lots_demo_10w": s.get("lots_demo"), "strategy_version": r["strategy_version"],
                         **{k: s.get(k) for k in ("strategy_id", "priority", "etf_rank", "exit_policy",
                                                 "limit_price", "u_stop_exact", "u_target_exact")}})
    old = pd.read_csv(SIGNAL_LOG, dtype={"signal_date": str, "contract": str, "code": str}) if SIGNAL_LOG.exists() else pd.DataFrame()
    day = rows[0]["date"] if rows else None
    if len(old) and day:
        old = old[old.signal_date != day]
    new = pd.concat([old, pd.DataFrame(recs)], ignore_index=True)
    if len(new.columns):
        new.to_csv(SIGNAL_LOG, index=False, encoding="utf-8-sig")
