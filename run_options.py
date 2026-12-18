"""ETF 期权数据程序（给「期权交易」项目的盘前简报用）。

用法：
    TS_TOKEN=xxx python run_options.py                # 最近一个 A股交易日收盘后的数据
    TS_TOKEN=xxx python run_options.py --date 20261106
    TS_TOKEN=xxx python run_options.py --skip-if-exists   # 该交易日的报告已经有了就不重跑（定时补跑用）

日期保护：不指定 --date 时，如果最近一个交易日的期权/ETF 日线还没出来（比如开盘前运行），自动退回上一个交易日。
数据检查：任何一个品种的平值 IV 取不到，程序报错退出、不写报告，避免生成一份看起来正常但缺 IV 的报告。

输出：
    reports/YYYYMMDD_opt.md    数据摘要（YYYYMMDD 是数据所属的交易日；第二天早上的简报读它）
    reports/YYYYMMDD_opt.json  完整结构化数据
    data/opt_daily_*.parquet   期权日线增量缓存
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from md import opt, opt_rules  # noqa: E402
from md import opt_extensions as ext
from md.client import trade_days  # noqa: E402

ROOT = Path(__file__).resolve().parent
REPORTS = ROOT / "reports"
REPORTS.mkdir(exist_ok=True)


def complete(d):
    try:
        md = (REPORTS / f"{d}_opt.md").read_text(encoding="utf-8")
        p = json.loads((REPORTS / f"{d}_opt.json").read_text(encoding="utf-8"))
        if p.get("date") != d or d not in md:
            return False
        for key in ("underlyings", "rule_signals"):
            rows = p[key]
            if len(rows) != len(opt.UNDERLYINGS) or {u["code"] for u in rows} != set(opt.UNDERLYINGS):
                return False
            if d >= ext.EFFECTIVE and any(u["date"] != d or u["price_basis"] != opt_rules.BASIS for u in rows):
                return False
        return d < ext.EFFECTIVE or (ext.VERSION in md and p.get("strategy_version") == ext.VERSION and
                                      all(x["strategy_version"] == ext.VERSION and x["history_bars"] >= ext.MIN_BARS
                                          and isinstance(x["signals"], list) and "br_exit_call" in x and "br_exit_put" in x
                                          for x in p["rule_signals"]))
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", help="A股交易日 YYYYMMDD（默认最近交易日）")
    ap.add_argument("--skip-if-exists", action="store_true", help="该交易日的报告已存在就直接退出（定时补跑用）")
    a = ap.parse_args()
    days = trade_days(180, end=a.date or None)
    if not days or (a.date and days[-1] != a.date):
        sys.exit("错误：指定日期不是已确认的交易日。")
    if not opt.day_ready(days[-1]):
        if a.date:
            sys.exit(f"错误：{days[-1]} 的期权或 ETF 日线还没有数据，不能生成报告。")
        print(f"提示：{days[-1]} 的收盘数据还没出来（可能是开盘前运行），退回上一个交易日 {days[-2]}。")
        days = trade_days(180, end=days[-2])
        if not opt.day_ready(days[-1]):
            sys.exit(f"错误：{days[-1]} 的期权或 ETF 日线也没有数据，不能生成报告。")
    d = days[-1]
    if a.skip_if_exists and complete(d):
        print(f"{d} 的期权报告已存在，跳过。")
        return
    histories = {}
    p = opt.option_panel(days, histories=histories)
    bad = opt.check_panel(p)
    if bad:
        sys.exit("错误：关键数据缺失，不生成报告：\n- " + "\n- ".join(bad))

    rules = opt_rules.evaluate(p, days, histories=histories)
    p["rule_signals"] = rules
    p["strategy_version"] = rules[0]["strategy_version"]
    p["quote_format"] = "contract_quotes[ts_code] = [close, unit, adjusted]"
    opt_rules.append_signal_log(rules)
    L = [f"# ETF 期权数据摘要（{d} 收盘）\n",
         f"生成时间 {datetime.now().strftime('%Y-%m-%d %H:%M')}；数据来自 Tushare，IV 和 Delta 按 Black-Scholes 用收盘价计算"
         f"（无风险利率 Shibor 3M = {p['rate']}%），未经人工核对。\n",
         *opt_rules.to_markdown(rules),
         "\n## 品种状态\n",
         "| 品种 | 收盘 | 涨跌% | 趋势 | MA20 | MA60 | MA20 5日斜率% | 10日穿越20日线次数 | 前20日最高/最低收盘 | 量比 | 行情描述（非交易信号） |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for u in p["underlyings"]:
        L.append(f"| {u['name']} | {u['close']} | {u['pct']} | **{u['state']}** | {u['ma20']} | {u['ma60']} | {u['ma20_slope5']} | "
                 f"{u['cross_ma20_10d']} | {u['high20_close']} / {u['low20_close']} | {u['vol_ratio']} | {'；'.join(u['triggers']) or '无'} |")

    L += ["\n## 隐含波动率与持仓结构\n",
          "| 品种 | 平值IV（当月 / 次月） | 参考月份 | 60日IV均值 | IV 60日分位 | IV水平 | 成交PCR | 持仓PCR | 认购最大持仓行权价（压力） | 认沽最大持仓行权价（支撑） |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for u in p["underlyings"]:
        ivs = " / ".join(f"{v}%" if v is not None else "—" for v in u["atm_iv"].values())
        L.append(f"| {u['name']} | {ivs} | {u['iv_ref_month']} | {u['iv_mean_60d']}% | {u['iv_pctile_60d']} | **{u['iv_level']}** | "
                 f"{u['pcr_vol']} | {u['pcr_oi']} | {u['max_oi_call_strike']} | {u['max_oi_put_strike']} |")

    L += ["\n## 合约日历\n", "| 品种 | 到期日 | 剩余天数 | 提示 |", "|---|---|---|---|"]
    for u in p["underlyings"]:
        for c in u["calendar"]:
            L.append(f"| {u['name']} | {c['maturity']} | {c['days_left']} | {c['note']} |")

    L.append("\n## 候选合约（Delta 0.4–0.6，已排除分红调整合约）\n")
    L.append("优先取剩余 20–45 天，否则取后续最近月份。仅使用真实正收盘、成交及持仓量为正的标准合约，"
             "按未舍入的绝对 Delta 与 0.5 的差距选取。是否入选以规则信号为准。\n")
    for u in p["underlyings"]:
        L.append(f"\n### {u['name']}（趋势：{u['state']}；月份：{'、'.join(u['candidate_months'])}）\n")
        if not u["candidates"]:
            L.append("（无符合条件的合约）\n")
            continue
        L += ["| 到期日 | 剩余天数 | 方向 | 合约代码 | 行权价 | 收盘价 | 每张权利金（元） | IV% | Delta | 持仓量 | 成交量 |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        for c in u["candidates"]:
            L.append(f"| {c['maturity']} | {c['days_left']} | {c['cp']} | {c['ts_code']} | {c['strike']} | {c['price']} | "
                     f"{c['cost_per_lot']} | {c['iv']} | {c['delta']} | {c['oi']} | {c['vol']} |")

    text = "\n".join(L) + "\n"
    (REPORTS / f"{d}_opt.md").write_text(text, encoding="utf-8")
    (REPORTS / f"{d}_opt.json").write_text(json.dumps(p, ensure_ascii=False, default=str, allow_nan=False, separators=(",", ":")), encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
