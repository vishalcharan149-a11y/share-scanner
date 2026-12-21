import io, json, os, threading, time, datetime as dt
import numpy as np
import pandas as pd
import requests
import yfinance as yf
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, PlainTextResponse

app = FastAPI()
DATA = {"status": "starting", "progress": "", "fprogress": "", "updated": None, "stocks": []}
CACHE = "cache.json"
HDR = {"User-Agent": "Mozilla/5.0"}
LOCK = threading.Lock()
FLOCK = threading.Lock()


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
    chg = (last / prev - 1) * 100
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
    tv = float((c[-20:] * v[-20:]).mean() / 1e7)  # avg daily traded value, Rs crore
    low_liq = tv < 2.0
    big = abs(chg) >= 4.9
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
    if low_liq: why.append(f"Kam liquidity: roz ka avg trade sirf ₹{tv:.2f} Cr, risky")
    if big: why.append("Aaj bada move (circuit jaisa), jaldi ulat sakta hai")
    sc = int(max(0, min(100, sc)))
    ver = "Strong Buy" if sc >= 70 else "Buy" if sc >= 55 else "Hold" if sc >= 40 else "Avoid"
    r = lambda x: None if x is None else round(float(x), 2)
    return {"sym": sym, "name": name, "last": r(last), "chg": r(chg),
            "hi": r(hi), "lo": r(lo), "fromHi": r(from_hi), "fromLo": r(from_lo),
            "s50": r(s50), "s200": r(s200), "rsi": r(rsi), "mac": r(mac), "sig": r(sig),
            "vol": r(vol), "liq": r(tv), "lowLiq": bool(low_liq), "big": bool(big),
            "sc": sc, "ver": ver, "why": why,
            "series": [round(float(x), 2) for x in c[-120:]], "fund": None}


def fund_one(sym):
    try:
        i = yf.Ticker(sym + ".NS").info
    except Exception:
        return None
    if not i:
        return None
    pe, roe, de = i.get("trailingPE"), i.get("returnOnEquity"), i.get("debtToEquity")
    eg, rg, pm = i.get("earningsGrowth"), i.get("revenueGrowth"), i.get("profitMargins")
    if all(x is None for x in (pe, roe, de, eg, rg, pm)):
        return None
    sector = i.get("sector") or ""
    fin = "Financial" in sector
    fs, notes = 50, []
    if pe is not None:
        if pe <= 0: fs -= 10; notes.append("Company abhi ghate me hai (P/E negative)")
        elif pe < 25: fs += 10; notes.append(f"P/E {pe:.1f}: reasonable")
        elif pe > 60: fs -= 10; notes.append(f"P/E {pe:.1f}: bahut mehenga")
        else: notes.append(f"P/E {pe:.1f}: thoda mehenga")
    if roe is not None:
        if roe > 0.15: fs += 10; notes.append(f"ROE {roe*100:.0f}%: achha")
        elif roe < 0.05: fs -= 10; notes.append(f"ROE {roe*100:.0f}%: kamzor")
        else: notes.append(f"ROE {roe*100:.0f}%: theek")
    if de is not None and not fin:
        if de < 50: fs += 10; notes.append(f"Debt/Equity {de/100:.2f}: kam karz")
        elif de > 150: fs -= 10; notes.append(f"Debt/Equity {de/100:.2f}: zyada karz")
        else: notes.append(f"Debt/Equity {de/100:.2f}")
    if eg is not None:
        if eg > 0.15: fs += 10; notes.append(f"Profit growth {eg*100:.0f}%: tez")
        elif eg < 0: fs -= 10; notes.append(f"Profit growth {eg*100:.0f}%: ghat raha hai")
        else: notes.append(f"Profit growth {eg*100:.0f}%")
    if rg is not None:
        if rg > 0.10: fs += 5; notes.append(f"Revenue growth {rg*100:.0f}%")
        elif rg < 0: fs -= 5; notes.append(f"Revenue growth {rg*100:.0f}%: ghat raha hai")
    if pm is not None and pm > 0.10:
        fs += 5; notes.append(f"Profit margin {pm*100:.0f}%")
    fs = int(max(0, min(100, fs)))
    fl = "Strong" if fs >= 65 else "Okay" if fs >= 50 else "Weak"
    r = lambda x, k=1: None if x is None else round(float(x) * k, 2)
    return {"fs": fs, "fl": fl, "pe": r(pe), "roe": r(roe, 100), "de": None if de is None else r(de, 0.01),
            "eg": r(eg, 100), "mcap": i.get("marketCap"), "sector": sector, "notes": notes}


def fund_pass():
    if not FLOCK.acquire(blocking=False):
        return
    try:
        cands = [s for s in DATA["stocks"] if not s["lowLiq"] and s["sc"] >= 55 and s["fund"] is None]
        cands.sort(key=lambda s: -s["sc"])
        cands = cands[:300]
        for n, s in enumerate(cands):
            DATA["fprogress"] = f"{n}/{len(cands)}"
            f = fund_one(s["sym"])
            s["fund"] = f if f else False
            time.sleep(0.6)
        DATA["fprogress"] = ""
        save_cache()
    except Exception:
        DATA["fprogress"] = ""
    finally:
        FLOCK.release()


def save_cache():
    try:
        with open(CACHE, "w") as f:
            json.dump({"updated": DATA["updated"], "stocks": DATA["stocks"]}, f)
    except Exception:
        pass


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
            save_cache()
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
        if DATA["stocks"]:
            fund_pass()
        time.sleep(1800)


threading.Thread(target=worker, daemon=True).start()


def light(s):
    d = {k: v for k, v in s.items() if k not in ("series", "fund", "why")}
    f = s.get("fund")
    if f:
        d["fund"] = {"fs": f["fs"], "fl": f["fl"]}
    return d


@app.get("/api/status")
def status():
    return {"status": DATA["status"], "progress": DATA["progress"], "fprogress": DATA["fprogress"],
            "updated": DATA["updated"], "count": len(DATA["stocks"])}


@app.get("/api/stocks")
def stocks():
    return {"status": DATA["status"], "progress": DATA["progress"], "fprogress": DATA["fprogress"],
            "updated": DATA["updated"], "stocks": [light(s) for s in DATA["stocks"]]}


@app.get("/api/stock/{sym}")
def one(sym: str):
    for s in DATA["stocks"]:
        if s["sym"] == sym.upper():
            return s
    raise HTTPException(404, "not found")


@app.get("/")
def home():
    return FileResponse("index.html")


@app.api_route("/ping", methods=["GET", "HEAD"])
def ping():
    return PlainTextResponse("ok")
