"""Collect the last completed US cash session for the morning report only."""
import csv
import zipfile
import datetime as dt
import io
import json
import math
import os
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zoneinfo import ZoneInfo
import exchange_calendars as xc
import pandas as pd
import requests
from md.client import call
from md.us import _index_stats, TIERS

BJ = ZoneInfo("Asia/Shanghai")
NY = ZoneInfo("America/New_York")
FRED = {"SPX":"SP500","NDX":"NASDAQ100","VIX":"VIXCLS","US10Y":"DGS10"}
YAHOO = {"SPX":"GSPC","NDX":"NDX","VIX":"VIX"}
PRIMARY = {"SPX":"Cboe","NDX":"Nasdaq","VIX":"Cboe"}
OUT = Path("reports")
URL = {
    "CNBC":"https://quote.cnbc.com/quote-html-webservice/restQuote/symbolType/symbol?symbols=.VIX&requestMethod=itv&output=json",
    "Investing":"https://www.investing.com/indices/volatility-s-p-500-historical-data?cid=1096487",
    "Cboe":"https://cdn.cboe.com/api/global/us_indices/daily_prices/{}_History.csv",
    "Nasdaq":"https://indexes.nasdaqomx.com/Index/History/NDX",
    "Yahoo":"https://query1.finance.yahoo.com/v8/finance/chart/%5E{}?range=2y&interval=1d",
    "FRED":"https://fred.stlouisfed.org/graph/fredgraph.csv?id={}",
    "Tencent":"https://web.ifzq.gtimg.cn/appstock/app/fqkline/get?param=us{},day,,,10,qfq",
}

def get(url):
    r=requests.get(url,timeout=(6,15),headers={"User-Agent":"Mozilla/5.0 (compatible; MarketReview/1.0)"})
    r.raise_for_status()
    return r.content.decode("utf-8-sig")

def sessions(now):
    if now.tzinfo is None:
        raise ValueError("Timezone required")
    cal=xc.get_calendar("XNYS")
    end=now.astimezone(NY).date()
    days=cal.sessions_in_range(end-dt.timedelta(days=440),end)
    # Avoid an intraday bar even if this script is invoked outside its AM window.
    while cal.session_close(days[-1]).to_pydatetime()+dt.timedelta(minutes=20)>now:
        days=days[:-1]
    return [d.date().isoformat() for d in days]

def parse(k,s,raw):
    if s=="CNBC":
        q=json.loads(raw)["FormattedQuoteResult"]["FormattedQuote"][0]
        if k!="VIX" or q["symbol"]!=".VIX" or q["type"]!="INDEX" or int(q["code"])!=0:
            raise ValueError("Wrong CNBC instrument")
        stamp=q["last_time"]
        if len(stamp)==10:
            day=dt.date.fromisoformat(stamp)
        else:
            t=dt.datetime.fromisoformat(stamp)
            if t.tzinfo is None or t.astimezone(NY).time()<dt.time(16,14):
                raise ValueError("Incomplete VIX quote")
            day=t.astimezone(NY).date()
        return {day.isoformat():float(q["last"])}
    if s=="Investing":
        # The default instrument is a CFD. Only accept the CBOE index history.
        if (k!="VIX" or '"instrumentId":"1096487","currentContentView":"historical-data"' not in raw
            or not re.search(r'"path":"/indices/volatility-s-p-500\?cid=1096487","isOpen":false,"isParent":false,"type":"index","isCfd":false',raw)):
            raise ValueError("Not closed VIX spot history")
        rows=re.findall(r'<time\s+dateTime="([A-Z][a-z]{2} \d{1,2}, \d{4})"[^>]*>[^<]+</time>\s*</td>\s*<td\b[^>]*>\s*([\d.,]+)\s*</td>',raw)
        if not rows:raise ValueError("No dated VIX history")
        return {dt.datetime.strptime(d,"%b %d, %Y").date().isoformat():float(v.replace(",","")) for d,v in rows}
    if s=="Nasdaq":
        if k!="NDX" or not re.search(r'<title>[^<]*\bNDX\b',raw,re.I):
            raise ValueError("NDX identity")
        m=re.search(r'DATA AS OF\s+(\d{1,2}/\d{1,2}/\d{4}).{0,1800}?data-current-value="([\d,.]+)"',raw,re.S|re.I)
        return {dt.datetime.strptime(m[1],"%m/%d/%Y").date().isoformat():float(m[2].replace(",",""))}
    if s=="Tencent":
        code={"NDX":"usNDX","SPX":"usINX"}[k]
        return {v[0]:float(v[2]) for v in json.loads(raw)["data"][code]["day"]}
    if s=="Yahoo":
        r=json.loads(raw)["chart"]["result"][0]
        if r["meta"]["symbol"]!="^"+YAHOO[k] or r["meta"]["instrumentType"]!="INDEX":
            raise ValueError("Wrong index")
        return {dt.datetime.fromtimestamp(t,NY).date().isoformat():float(c)
                for t,c in zip(r["timestamp"],r["indicators"]["quote"][0]["close"],strict=True) if c is not None}
    if s=="Cboe":
        field="CLOSE" if k=="VIX" else "SPX"
        return {dt.datetime.strptime(r["DATE"],"%m/%d/%Y").date().isoformat():float(r[field])
                for r in csv.DictReader(io.StringIO(raw)) if r.get(field)}
    if s=="FRED":
        return {dt.date.fromisoformat(r["observation_date"]).isoformat():float(r[FRED[k]])
                for r in csv.DictReader(io.StringIO(raw)) if r[FRED[k]] not in {"",".","NA"}}
    raise ValueError("Unknown provider")

def fetch(k,s,end):
    if s=="Tushare":
        day=dt.date.fromisoformat(end)
        df=call("index_global",retries=1,ts_code=k,start_date=(day-dt.timedelta(days=435)).strftime("%Y%m%d"),
                end_date=day.strftime("%Y%m%d"))
        return {dt.date.fromisoformat(str(r.trade_date)).isoformat():float(r.close)
                for r in df.itertuples() if str(r.ts_code)==k}
    sym=FRED[k] if s=="FRED" else YAHOO[k] if s=="Yahoo" else k
    if s=="Tencent" and k=="SPX":sym="INX"
    return parse(k,s,get(URL[s].format(sym)))

def bundle(raw,days):
    # FRED may split a multi-series response by frequency. Read in memory only.
    result={k:{} for k in FRED}
    if raw.startswith(b"PK"):
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            members=[f for f in archive.infolist() if f.filename.endswith(".csv")]
            if len(members)>8 or sum(f.file_size for f in members)>8000000:
                raise ValueError("Invalid FRED bundle")
            parts=[archive.read(f) for f in members]
    else:
        parts=[raw]
    for part in parts:
        for row in csv.DictReader(io.StringIO(part.decode("utf-8-sig"))):
            day=row["observation_date"]
            if not days[0]<=day<=days[-1]:continue
            for k,field in FRED.items():
                value=row.get(field)
                if value not in (None,"",".","NA"):
                    v=float(value)
                    if math.isfinite(v) and v>0:result[k][day]=round(v,2)
    return result

def fred_batch(days):
    try:
        rsp=requests.get(URL["FRED"].format(",".join(FRED.values())),timeout=(5,20))
        rsp.raise_for_status()
        return bundle(rsp.content,days)
    except Exception as e:
        print("FRED combined request unavailable",type(e).__name__)
        return {k:{} for k in FRED}

def collect(days):
    wanted=[(k,s) for k,primary in PRIMARY.items() for s in (primary,"Yahoo")]
    wanted.extend([("VIX","CNBC"),("VIX","Investing"),("SPX","Tencent"),("NDX","Tencent")])
    data={k:{} for k in FRED}
    def work(pair):
        k,s=pair
        try:
            d=fetch(k,s,days[-1])
            return {t:round(v,2) for t,v in d.items() if days[0]<=t<=days[-1] and math.isfinite(v) and v>0}
        except Exception as e:
            print("Unavailable",k,s,type(e).__name__,flush=True)
            return {}
    with ThreadPoolExecutor(9) as pool:
        basket=pool.submit(fred_batch,days)
        futures=[pool.submit(work,p) for p in wanted]
        if os.getenv("TS_TOKEN"):
            data["SPX"]["Tushare"]=work(("SPX","Tushare"))
        fred=basket.result()
        for k,v in fred.items():
            if v:
                data[k]["FRED"]=v
            else:
                wanted.append((k,"FRED"))
                futures.append(pool.submit(work,(k,"FRED")))
        for (k,s),future in zip(wanted,futures):
            data[k][s]=future.result()
    return data

def choose(k,feeds,days):
    target=days[-1]
    prices={s:d[target] for s,d in feeds.items() if target in d}
    prefs=[PRIMARY[k],"Yahoo","CNBC","Investing","Tencent","Tushare","FRED"]
    if not any(s!="FRED" for s in prices):
        raise ValueError(k+" no current non-FRED close")
    counts={s:sum(abs(p-q)<=0.010001 for q in prices.values()) for s,p in prices.items()}
    ranked=sorted(prices,key=lambda s:(-counts[s],prefs.index(s)))
    best=ranked[0]
    if best=="FRED" or counts[best]*2<=len(prices) or (PRIMARY[k] in prices and abs(prices[best]-prices[PRIMARY[k]])>0.010001):
        raise ValueError(k+" unresolved source conflict")
    value=prices[best]
    agree=[s for s,p in prices.items() if abs(p-value)<=0.010001]
    if len(agree)<2:
        raise ValueError(k+" only one current source")
    fred=feeds.get("FRED",{})
    fd=max(fred,default=None)
    evidence={"date":target,"close":value,"source":best,"agree":agree,
              "other_values":{s:p for s,p in prices.items() if s not in agree},
              "latest_dates":{s:max(d,default=None) for s,d in feeds.items()},
              "fred_status":("MATCH" if "FRED" in agree else "CONFLICT" if "FRED" in prices else "LAG" if fd else "UNAVAILABLE"),
              "fred_date":fd,"fred_close":fred.get(fd)}
    if k=="VIX":evidence["quotes"]=prices
    # Match the most recent overlapping date separately when FRED trails.
    for t in reversed(days[-12:]):
        if t in fred:
            other=next((s for s in prefs[:-1] if t in feeds.get(s,{})),None)
            if other:
                evidence["fred_overlap"]={"date":t,"source":other,"delta":round(feeds[other][t]-fred[t],2)}
                break
    return evidence

def index_stats(k,feeds,days,close):
    # Use one observation per exchange session. Never forward fill a missing bar.
    first=dt.date.fromisoformat(days[-1])-dt.timedelta(days=365)
    start=max(i for i,t in enumerate(days) if t<=first.isoformat())
    history={}
    for t in days[start:-1]:
        v=next((feeds[s][t] for s in ("FRED",PRIMARY[k],"Yahoo","Tushare") if t in feeds.get(s,{})),None)
        if v is None:
            return dict(date=days[-1],close=close,history_gap=t)
        history[t]=v
    history[days[-1]]=close
    x=pd.Series(history,dtype=float)
    x.index=pd.to_datetime(x.index)
    return _index_stats(x)

def make_panel(data,days):
    checks={k:choose(k,data[k],days) for k in PRIMARY}
    spx,ndx=[index_stats(k,data[k],days,checks[k]["close"]) for k in ("SPX","NDX")]
    vix=checks["VIX"]["close"]
    rates=data["US10Y"].get("FRED",{})
    rdate=max(rates,default=None)
    panel={"spx":spx,"ndx":ndx,"vix":vix,"vix_date":days[-1],
           "us10y":rates.get(rdate),"us10y_date":rdate,
           "temperature":None,"drawdown_tiers_reached":None,"overheat_partial":None}
    if not any(t["other_values"] for t in checks.values()) and "history_gap" not in spx:
        dd=spx["drawdown_52w"]
        panel.update(temperature="偏冷" if dd<=-10 or vix>=25 else
                     "偏热" if dd>=-2 and spx["vs_ma50"]>=4 and vix<15 else "中性",
                     drawdown_tiers_reached=[d for d in TIERS if dd<=d],
                     overheat_partial={"12个月涨幅>30%":spx["ret_12m"] is not None and spx["ret_12m"]>30,
                                       "跌破200日线":spx["vs_ma200"]<0})
    return panel,checks

def hongkong(day):
    hk=[]
    if not os.getenv("TS_TOKEN"):return hk
    for code,name in (("HSI","恒生指数"),("HKTECH","恒生科技")):
        try:
            date=dt.datetime.strptime(day,"%Y%m%d").date()
            df=call("index_global",ts_code=code,retries=1,start_date=(date-dt.timedelta(days=20)).strftime("%Y%m%d"),
                    end_date=(date-dt.timedelta(days=1)).strftime("%Y%m%d"))
            row=df[df.ts_code==code].sort_values("trade_date").iloc[-1]
            close,pct=float(row.close),float(row.pct_chg)
            if not (math.isfinite(close) and close>0 and math.isfinite(pct)):continue
            hk.append(dict(name=name,date=dt.date.fromisoformat(str(row.trade_date)).strftime("%Y%m%d"),
                           close=round(close,2),pct=round(pct,2)))
        except Exception as e:
            print("Unavailable",code,type(e).__name__)
    return hk

def render(o):
    p=o["us_index_fund"]
    lines=["# 复盘数据摘要（am）","",f"生成时间 {o['generated_bjt']} · 最近美股收盘日 {o['target_session']}",
           "","## 美股指数与波动率","",
           "|品种|收盘日|收盘|采用|同日相符来源|FRED 复核|FRED 日期|","|---|---|---:|---|---|---|---|"]
    for k,c in o["checks"].items():
        lines.append(f"|{k}|{c['date']}|{c['close']:.2f}|{c['source']}|{', '.join(c['agree'])}|{c['fred_status']}|{c['fred_date'] or '待补'}|")
    lines+=["","MATCH 表示同日一致，LAG 表示滞后，UNAVAILABLE 表示未取得，CONFLICT 表示同日存在差异。"]
    for k,c in o["checks"].items():
        if c["other_values"]:lines.append(f"- {k} 存在分歧，待复核 {c['other_values']}")
    for k in ("spx","ndx"):
        s=p[k]
        if "history_gap" in s:
            lines.append(f"- {k.upper()} 历史日线缺 {s['history_gap']}，暂停派生指标。")
        else:
            lines.append(f"- {k.upper()} 日涨跌 {s['pct']}%，52 周最高收盘 {s['high_52w']}，回撤 {s['drawdown_52w']}%，距 50 日线 {s['vs_ma50']}%，距 200 日线 {s['vs_ma200']}%，12 个月收益 {s['ret_12m']}%。")
    lines.append(f"- 美债 10 年期 {p['us10y']}%（{p['us10y_date']}）" if p["us10y"] is not None else "- 美债 10 年期待补")
    if p["temperature"] is not None:
        lines.append(f"- 市场温度 {p['temperature']}，回撤档位 {p['drawdown_tiers_reached']}，过热条件 {p['overheat_partial']}。")
    else:lines.append("- 衍生判断暂缓，待核数据。")
    lines+=["","## 港股指数",""]
    lines.extend(f"- {r['name']} {r['date']} 收盘 {r['close']}，涨跌 {r['pct']}%" for r in o["hk"])
    if len(o["hk"])!=2:lines.append("- 港股行情不全，待单独核验。")
    return "\n".join(lines)+"\n"

def main():
    now=dt.datetime.now(BJ)
    day=now.strftime("%Y%m%d")
    if os.getenv("DAY",day)!=day:raise RuntimeError("Day changed")
    days=sessions(now)
    data=collect(days)
    for k in PRIMARY:
        print(k,days[-1],{s:max(v,default="-") for s,v in data[k].items()},flush=True)
    p,checks=make_panel(data,days)
    hk=hongkong(day)
    o={"schema":"market.am.2","day":day,"target_session":days[-1],
       "generated_bjt":dt.datetime.now(BJ).isoformat(timespec="seconds"),
       "us_index_fund":p,"checks":checks,"hk":hk}
    raw=json.dumps(o,ensure_ascii=False,allow_nan=False,indent=1,default=lambda v:v.item())+"\n"
    text=render(o)
    if os.getenv("TS_TOKEN") and os.environ["TS_TOKEN"] in raw+text:raise RuntimeError("Unexpected content")
    OUT.mkdir(exist_ok=True)
    supplement=OUT/(day+"_us_close.json")
    md,js=[OUT/(day+"_am."+ext) for ext in ("md","json")]
    if not supplement.exists():supplement.write_text(raw,encoding="utf-8")
    if not (md.exists() or js.exists()) and len(hk)==2:
        js.write_text(raw,encoding="utf-8")
        md.write_text(text,encoding="utf-8")
    for k,r in checks.items():
        print("CHECK",k,r["date"],r["close"],r["agree"],"FRED",r["fred_status"],r["fred_date"])
    print("HK rows",len(hk),"history complete",all("history_gap" not in p[k] for k in ("spx","ndx")))

if __name__=="__main__":
    main()
