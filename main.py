import io, json, os, threading, time, datetime as dt
import numpy as np
import pandas as pd
import requests
import yfinance as yf
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse

app = FastAPI()
DATA = {"status": "starting", "progress": "", "updated": None, "stocks": []}
CACHE = "cache.json"
HDR = {"User-Agent": "Mozilla/5.0"}
LOCK = threading.Lock()


def get_symbols():
    r = requests.get(
        "https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv",
        headers=HDR, timeout=30)
    r.raise_for_status()
    df = pd.read_csv(io.StringIO(r.text))
    df.columns = [c.strip() for c in df.columns]
    df = df[df["SERIES"].str.strip() == "EQ"]
    return list(zip(df["SYMBOL"].str.strip(), df["NAME OF COMPANY"].str.strip()))


def analyse(sym, name, d):
    d = d.dropna()
    if len(d) < 30:
        return None
    c, h, l, v = (d[k].values.astype(float) for k in ("Close", "High", "Low", "Volume"))
    last, prev = c[-1], c[-2]
    hi, lo = h[-252:].max(), l[-252:].min()
    s50 = c[-50:].mean() if len(c) >= 50 else None
    s200 = c[-200:].mean() if len(c) >= 200 else None
    dl = np.diff(c[-15:])
    g, ls = dl[dl > 0].sum(), -dl[dl < 0].sum()
    rsi = 100.0 if ls == 0 else 100 - 100 / (1 + g / ls)
    cs = pd.Series(c)
    m = cs.ewm(span=12, adjust=False).mean() - cs.ewm(span=26, adjust=False).mean()
    sg = m.ewm(span=9, adjust=False).mean()
    mac, sig = float(m.iloc[-1]), float(sg.iloc[-1])
    va = v[-20:].mean() if len(v) >= 20 else 0
    vol = float(v[-1] / va) if va else 1.0
    sc, why = 50, []
    if s50 is not None:
        if last > s50: sc += 10; why.append("Price 50-DMA ke upar hai (positive)")
        else: sc -= 10; why.append("Price 50-DMA ke neeche hai (weak)")
    if s200 is not None:
        if last > s200: sc += 10; why.append("Price 200-DMA ke upar hai (long-term strong)")
        else: sc -= 10; why.append("Price 200-DMA ke neeche hai (long-term weak)")
    if rsi < 30: sc += 10; why.append(f"RSI {rsi:.0f}: oversold, bounce ho sakta hai")
    elif rsi > 70: sc -= 10; why.append(f"RSI {rsi:.0f}: overbought, girne ka risk")
    else: sc += 5; why.append(f"RSI {rsi:.0f}: normal zone")
    if mac > sig: sc += 10; why.append("MACD signal line ke upar (momentum up)")
    else: sc -= 10; why.append("MACD signal line ke neeche (momentum down)")
    from_hi, from_lo = (hi - last) / hi * 100, (last - lo) / lo * 100
    if from_hi <= 3: sc += 5; why.append("52-week high ke bahut paas (breakout zone)")
    if from_lo <= 10: why.append("52-week low ke paas hai, risk zyada")
    if vol > 1.5 and last > prev: sc += 5; why.append("Volume spike ke sath price badha")
    sc = int(max(0, min(100, sc)))
    ver = "Strong Buy" if sc >= 70 else "Buy" if sc >= 55 else "Hold" if sc >= 40 else "Avoid"
    r = lambda x: None if x is None else round(float(x), 2)
    return {"sym": sym, "name": name, "last": r(last), "chg": r((last / prev - 1) * 100),
            "hi": r(hi), "lo": r(lo), "fromHi": r(from_hi), "fromLo": r(from_lo),
            "s50": r(s50), "s200": r(s200), "rsi": r(rsi), "mac": r(mac), "sig": r(sig),
            "vol": r(vol), "sc": sc, "ver": ver, "why": why,
            "series": [round(float(x), 2) for x in c[-120:]]}


def refresh():
    if not LOCK.acquire(blocking=False):
        return
    try:
        DATA["status"] = "updating"
        items = get_symbols()
        out = []
        for i in range(0, len(items), 100):
            batch = items[i:i + 100]
            DATA["progress"] = f"{i}/{len(items)}"
            try:
                df = yf.download([s + ".NS" for s, _ in batch], period="1y", group_by="ticker",
                                 threads=True, progress=False, auto_adjust=False)
            except Exception:
                continue
            for s, n in batch:
                try:
                    res = analyse(s, n, df[s + ".NS"][["High", "Low", "Close", "Volume"]])
                    if res: out.append(res)
                except Exception:
                    pass
            time.sleep(1)
        if out:
            DATA["stocks"] = out
            DATA["updated"] = dt.datetime.utcnow().isoformat() + "Z"
            with open(CACHE, "w") as f:
                json.dump({"updated": DATA["updated"], "stocks": out}, f)
        DATA["status"] = "ready" if DATA["stocks"] else "error: data nahi mila, thodi der baad dobara try hoga"
        DATA["progress"] = ""
    except Exception as e:
        DATA["status"] = f"error: {e}"
    finally:
        LOCK.release()


def stale():
    if not DATA["updated"]:
        return True
    age = dt.datetime.utcnow() - dt.datetime.fromisoformat(DATA["updated"].rstrip("Z"))
    return age.total_seconds() > 20 * 3600


def worker():
    if os.path.exists(CACHE):
        try:
            j = json.load(open(CACHE))
            DATA.update(updated=j["updated"], stocks=j["stocks"], status="ready")
        except Exception:
            pass
    while True:
        if stale():
            refresh()
        time.sleep(1800)


threading.Thread(target=worker, daemon=True).start()


@app.get("/api/status")
def status():
    return {"status": DATA["status"], "progress": DATA["progress"],
            "updated": DATA["updated"], "count": len(DATA["stocks"])}


@app.get("/api/stocks")
def stocks():
    return {"status": DATA["status"], "progress": DATA["progress"], "updated": DATA["updated"],
            "stocks": [{k: v for k, v in s.items() if k != "series"} for s in DATA["stocks"]]}


@app.get("/api/stock/{sym}")
def one(sym: str):
    for s in DATA["stocks"]:
        if s["sym"] == sym.upper():
            return s
    raise HTTPException(404, "not found")


@app.get("/")
def home():
    return FileResponse("index.html")

from fastapi.responses import PlainTextResponse


@app.api_route("/ping", methods=["GET", "HEAD"])
def ping():
    return PlainTextResponse("ok")
