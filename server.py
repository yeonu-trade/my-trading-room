import os
import json
import shutil
import certifi

# 한글 Windows 계정명(우연우)으로 인한 curl_cffi curl: (77) SSLError 자동 우회
def setup_ascii_ca_bundle():
    candidates = [
        r"C:\Users\Public\cacert.pem",
        r"C:\cacert.pem",
    ]
    src = certifi.where()
    for dst in candidates:
        try:
            if not os.path.exists(dst):
                shutil.copyfile(src, dst)
            os.environ["CURL_CA_BUNDLE"] = dst
            os.environ["SSL_CERT_FILE"] = dst
            os.environ["REQUESTS_CA_BUNDLE"] = dst
            return dst
        except Exception:
            continue
    return src

ASCII_CA = setup_ascii_ca_bundle()

from fastapi import FastAPI, Query, Body
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from concurrent.futures import ThreadPoolExecutor, as_completed
import yfinance as yf
import pandas as pd
import numpy as np
import requests
from datetime import datetime, timedelta

app = FastAPI(title="우리집 트레이딩룸 v5.8 API")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CONFIG_PATH = os.path.join(BASE_DIR, "config.json")
BRAIN_PATH = os.path.join(BASE_DIR, "bot_brain.json")

DEFAULT_BRAIN = {
    "generation": 1,
    "last_trained": "초기화 상태",
    "weights": {
        "wma_50_150": 1.0,
        "rs_vs_index": 1.0,
        "rvol_supply": 1.0,
        "stoch_triple": 1.0,
    },
    "stats": {
        "samples": 0,
        "win_rate": 64.0,
        "best_pattern": "VCP 돌파 + 50/150 WMA 정배열",
    },
    "history": [],
}

def load_brain():
    if os.path.exists(BRAIN_PATH):
        try:
            with open(BRAIN_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
                if "weights" in data:
                    return data
        except Exception:
            pass
    return json.loads(json.dumps(DEFAULT_BRAIN))

def save_brain(brain):
    with open(BRAIN_PATH, "w", encoding="utf-8") as f:
        json.dump(brain, f, ensure_ascii=False, indent=2)

SEMI_TICKERS = {"NVDA", "AVGO", "AMD", "INTC", "TSM", "MU", "SMCI", "SOXX", "005930", "000660"}
TECH_TICKERS = {"MSFT", "AAPL", "AMZN", "GOOGL", "META", "NFLX", "PLTR", "TSLA", "COIN", "MSTR", "IONQ", "RGTI", "QLD"}

def get_benchmark_symbol(ticker: str, is_kr: bool) -> str:
    t = ticker.upper()
    if t in SEMI_TICKERS:
        return "SOXX"
    if t in TECH_TICKERS:
        return "QQQ"
    return "069500.KS" if is_kr else "SPY"

def get_benchmark_20d_return(ticker: str, is_kr: bool) -> tuple[str, float]:
    bench = get_benchmark_symbol(ticker, is_kr)
    df = get_history_safe(bench, "3mo", "1d")
    if df is not None and len(df) >= 21:
        c = df["Close"].dropna()
        if len(c) >= 21 and float(c.iloc[-21]) > 0:
            ret = round(((float(c.iloc[-1]) - float(c.iloc[-21])) / float(c.iloc[-21])) * 100, 2)
            return bench.replace(".KS", ""), ret
    return bench.replace(".KS", ""), 0.0

def load_config():
    if os.path.exists(CONFIG_PATH):
        try:
            with open(CONFIG_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {
        "finnhub_api_key": os.environ.get("FINNHUB_API_KEY", ""),
        "telegram_bot_token": os.environ.get("TELEGRAM_BOT_TOKEN", ""),
        "telegram_chat_id": os.environ.get("TELEGRAM_CHAT_ID", ""),
    }

def save_config(cfg):
    with open(CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)

def safe_get_json(url: str, params=None, headers=None, timeout: int = 8):
    hdrs = headers or {"User-Agent": "Mozilla/5.0"}
    try:
        r = requests.get(url, params=params, headers=hdrs, verify=ASCII_CA, timeout=timeout)
        r.encoding = "utf-8"
        return r.json()
    except Exception:
        r = requests.get(url, params=params, headers=hdrs, verify=False, timeout=timeout)
        r.encoding = "utf-8"
        return r.json()

# =========================================================================
# CFTC 공식 주간 COT 보고서 (나스닥100 NQ · S&P500 ES 상업거래자 포지션) 자동 수집
# =========================================================================
_COT_CACHE = {"ts": None, "summary": ""}

def get_cftc_cot_summary() -> str:
    now = datetime.utcnow()
    if _COT_CACHE["ts"] and (now - _COT_CACHE["ts"]).total_seconds() < 43200 and _COT_CACHE["summary"]:
        return _COT_CACHE["summary"]

    try:
        url = "https://publicreporting.cftc.gov/resource/6dca-aqww.json"
        params = {
            "$where": "cftc_contract_market_code in ('209742', '13874A')",
            "$order": "report_date_as_yyyy_mm_dd DESC",
            "$limit": 6,
        }
        rows = safe_get_json(url, params=params, timeout=8)
        if isinstance(rows, list) and len(rows) > 0:
            nq_row = next((r for r in rows if r.get("cftc_contract_market_code") == "209742"), None)
            es_row = next((r for r in rows if r.get("cftc_contract_market_code") == "13874A"), None)

            def _fmt_cot(row, label):
                if not row:
                    return ""
                cl = int(float(row.get("comm_positions_long_all") or 0))
                cs = int(float(row.get("comm_positions_short_all") or 0))
                net = cl - cs
                chg_l = int(float(row.get("change_in_comm_long_all") or 0))
                chg_s = int(float(row.get("change_in_comm_short_all") or 0))
                net_chg = chg_l - chg_s
                bias = "순매수 우위" if net > 0 else "순매도(헤지)"
                return f"{label} 상업거래자 {net:+,}계약 ({bias}, 주간 {net_chg:+,})"

            ref_date = str((nq_row or es_row).get("report_date_as_yyyy_mm_dd") or "")[:10]
            parts = [p for p in [_fmt_cot(nq_row, "나스닥100"), _fmt_cot(es_row, "S&P500")] if p]
            if parts:
                summary = f"[CFTC {ref_date}] " + " · ".join(parts)
                _COT_CACHE["ts"] = now
                _COT_CACHE["summary"] = summary
                return summary
    except Exception:
        pass
    return ""

def ensure_daily_auto_train():
    brain = load_brain()
    today_str = datetime.now().strftime("%Y-%m-%d")
    last = str(brain.get("last_trained") or "")
    if not last.startswith(today_str):
        try:
            return train_brain()
        except Exception:
            pass
    return brain

def calc_stochastic(df, k_period, d_period, smooth):
    low_min = df["Low"].rolling(window=k_period).min()
    high_max = df["High"].rolling(window=k_period).max()
    fast_k = 100 * ((df["Close"] - low_min) / (high_max - low_min).replace(0, np.nan))
    slow_k = fast_k.rolling(window=smooth).mean()
    slow_d = slow_k.rolling(window=d_period).mean()
    k_val = round(float(slow_k.iloc[-1]), 1) if len(slow_k) and not np.isnan(slow_k.iloc[-1]) else 50.0
    d_val = round(float(slow_d.iloc[-1]), 1) if len(slow_d) and not np.isnan(slow_d.iloc[-1]) else 50.0
    return {"k": k_val, "d": d_val}

def calc_wma(series, period):
    if len(series) < period:
        return round(float(series.iloc[-1]), 2)
    weights = np.arange(1, period + 1)
    wma = series.iloc[-period:].dot(weights) / weights.sum()
    return round(float(wma), 2)

def fetch_chart_fallback(symbol: str, range_str: str = "1y", interval_str: str = "1d") -> pd.DataFrame:
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
    data = safe_get_json(url, params={"range": range_str, "interval": interval_str})
    result = (data.get("chart") or {}).get("result")
    if not result:
        return pd.DataFrame()
    r0 = result[0]
    ts = r0.get("timestamp") or []
    quote = (r0.get("indicators") or {}).get("quote", [{}])[0]
    if not ts or not quote.get("close"):
        return pd.DataFrame()

    df = pd.DataFrame({
        "Open": quote.get("open"),
        "High": quote.get("high"),
        "Low": quote.get("low"),
        "Close": quote.get("close"),
        "Volume": quote.get("volume"),
    }, index=pd.to_datetime(ts, unit="s"))
    return df.dropna(subset=["Close", "High", "Low"])

def fetch_naver_daily_fallback(code: str, count: int = 250) -> pd.DataFrame:
    url = f"https://fchart.stock.naver.com/sise.nhn?symbol={code}&timeframe=day&count={count}&requestType=0"
    hdrs = {"User-Agent": "Mozilla/5.0"}
    text = ""
    try:
        r = requests.get(url, headers=hdrs, verify=ASCII_CA, timeout=6)
        text = r.text
    except Exception:
        try:
            r = requests.get(url, headers=hdrs, verify=False, timeout=6)
            text = r.text
        except Exception:
            return pd.DataFrame()
    try:
        import xml.etree.ElementTree as ET
        root = ET.fromstring(text)
        rows = []
        for item in root.findall(".//item"):
            parts = item.attrib.get("data", "").split("|")
            if len(parts) >= 6:
                dt, o, h, l, c, v = parts[:6]
                rows.append({
                    "Date": pd.to_datetime(dt, format="%Y%m%d"),
                    "Open": float(o), "High": float(h), "Low": float(l), "Close": float(c), "Volume": float(v or 0)
                })
        if rows:
            return pd.DataFrame(rows).set_index("Date")
    except Exception:
        pass
    return pd.DataFrame()

def get_history_safe(yf_ticker: str, period: str, interval: str) -> pd.DataFrame:
    try:
        df = yf.Ticker(yf_ticker).history(period=period, interval=interval)
        if df is not None and not df.empty:
            return df
    except Exception:
        pass
    return fetch_chart_fallback(yf_ticker, range_str=period, interval_str=interval)

def get_fx_rate_safe() -> float:
    df = get_history_safe("KRW=X", "5d", "1d")
    if not df.empty:
        return round(float(df["Close"].iloc[-1]), 1)
    return 1353.0

def fetch_naver_kr_supply(code: str) -> dict:
    result = {
        "name": code,
        "price": None,
        "chgPct": None,
        "foreignNet": None,
        "instNet": None,
        "source": "",
    }
    hdrs = {"User-Agent": "Mozilla/5.0", "Referer": "https://m.stock.naver.com/"}
    try:
        basic = safe_get_json(f"https://m.stock.naver.com/api/stock/{code}/basic", headers=hdrs, timeout=6)
        if isinstance(basic, dict) and basic.get("stockName"):
            result["name"] = str(basic["stockName"])
            p_str = str(basic.get("closePrice") or "").replace(",", "").strip()
            r_str = str(basic.get("fluctuationsRatio") or "").replace(",", "").strip()
            if p_str:
                result["price"] = round(float(p_str), 2)
            if r_str:
                result["chgPct"] = round(float(r_str), 2)
            result["source"] = "네이버 증권"
    except Exception:
        pass
    try:
        trend = safe_get_json(f"https://m.stock.naver.com/api/stock/{code}/trend", headers=hdrs, timeout=6)
        if isinstance(trend, list) and len(trend) > 0:
            latest = trend[0]
            result["foreignNet"] = str(latest.get("foreignerPureBuyQuant") or "0")
            result["instNet"] = str(latest.get("organPureBuyQuant") or "0")
    except Exception:
        pass
    return result

def fetch_finnhub_quote_and_news(symbol: str, api_key: str):
    if not api_key:
        return None, [], "", ""
    quote_data = None
    news_items = []
    rec_summary = ""
    earnings_dday = ""
    try:
        q = safe_get_json("https://finnhub.io/api/v1/quote", params={"symbol": symbol, "token": api_key}, timeout=6)
        if q and q.get("c") and float(q.get("c")) > 0:
            quote_data = {
                "price": round(float(q["c"]), 2),
                "prevClose": round(float(q.get("pc", q["c"])), 2),
                "chgPct": round(float(q.get("dp", 0.0)), 2),
            }
    except Exception:
        pass

    try:
        to_dt = datetime.utcnow().strftime("%Y-%m-%d")
        from_dt = (datetime.utcnow() - timedelta(days=7)).strftime("%Y-%m-%d")
        n = safe_get_json(
            "https://finnhub.io/api/v1/company-news",
            params={"symbol": symbol, "from": from_dt, "to": to_dt, "token": api_key},
            timeout=6,
        )
        if isinstance(n, list):
            for item in n[:3]:
                headline = item.get("headline")
                url = item.get("url")
                if headline:
                    news_items.append({"title": headline, "url": url or "", "source": item.get("source", "Finnhub")})
    except Exception:
        pass

    try:
        rec = safe_get_json("https://finnhub.io/api/v1/stock/recommendation", params={"symbol": symbol, "token": api_key}, timeout=6)
        if isinstance(rec, list) and len(rec) > 0:
            latest = rec[0]
            sb = int(latest.get("strongBuy", 0) or 0)
            b = int(latest.get("buy", 0) or 0)
            h = int(latest.get("hold", 0) or 0)
            s = int(latest.get("sell", 0) or 0) + int(latest.get("strongSell", 0) or 0)
            total = sb + b + h + s
            if total > 0:
                if (sb + b) / total >= 0.7:
                    label = "Strong Buy"
                elif (sb + b) / total >= 0.5:
                    label = "Buy"
                elif h / total >= 0.4:
                    label = "Hold"
                else:
                    label = "Neutral/Sell"
                rec_summary = f"{label} (매수 {sb+b} · 중립 {h} · 매도 {s})"
    except Exception:
        pass

    try:
        today_dt = datetime.utcnow().date()
        to_earn = (today_dt + timedelta(days=90)).strftime("%Y-%m-%d")
        earn = safe_get_json(
            "https://finnhub.io/api/v1/calendar/earnings",
            params={"symbol": symbol, "from": today_dt.strftime("%Y-%m-%d"), "to": to_earn, "token": api_key},
            timeout=6,
        )
        cal = earn.get("earningsCalendar") or []
        if cal and cal[0].get("date"):
            e_date = datetime.strptime(cal[0]["date"], "%Y-%m-%d").date()
            diff = (e_date - today_dt).days
            if diff >= 0:
                warn = " (⚠️ 어닝 갭 주의!)" if diff <= 14 else ""
                earnings_dday = f"실적 발표 D-{diff} ({cal[0]['date']}){warn}"
    except Exception:
        pass

    return quote_data, news_items, rec_summary, earnings_dday

@app.get("/")
def read_root():
    html_path = os.path.join(os.path.dirname(__file__), "index.html")
    return FileResponse(
        html_path,
        headers={
            "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
            "Pragma": "no-cache",
            "Expires": "0",
        },
    )

@app.get("/api/config")
def get_config():
    cfg = load_config()
    key = cfg.get("finnhub_api_key", "")
    tg_token = cfg.get("telegram_bot_token", "")
    tg_chat = str(cfg.get("telegram_chat_id", "")).strip()
    return {
        "hasFinnhubKey": bool(key),
        "maskedKey": (key[:4] + "****" if len(key) >= 4 else ""),
        "hasTelegram": bool(tg_token and tg_chat),
    }

@app.post("/api/config")
def update_config(payload: dict = Body(...)):
    cfg = load_config()
    if "finnhub_api_key" in payload:
        cfg["finnhub_api_key"] = str(payload["finnhub_api_key"]).strip()
    if "telegram_bot_token" in payload:
        cfg["telegram_bot_token"] = str(payload["telegram_bot_token"]).strip()
    if "telegram_chat_id" in payload:
        cfg["telegram_chat_id"] = str(payload["telegram_chat_id"]).strip()
    save_config(cfg)
    return {
        "ok": True,
        "hasFinnhubKey": bool(cfg.get("finnhub_api_key")),
        "hasTelegram": bool(cfg.get("telegram_bot_token") and cfg.get("telegram_chat_id")),
    }

def send_telegram_message(text: str) -> dict:
    cfg = load_config()
    token = str(cfg.get("telegram_bot_token", "")).strip()
    chat_id = str(cfg.get("telegram_chat_id", "")).strip()
    if not token or not chat_id:
        return {"ok": False, "error": "텔레그램 토큰 또는 chat_id가 설정되지 않았습니다."}
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    try:
        r = requests.post(url, json={"chat_id": chat_id, "text": text}, verify=ASCII_CA, timeout=8)
        return r.json()
    except Exception:
        try:
            r = requests.post(url, json={"chat_id": chat_id, "text": text}, verify=False, timeout=8)
            return r.json()
        except Exception as e:
            return {"ok": False, "error": str(e)}

@app.post("/api/telegram/send")
def api_telegram_send(payload: dict = Body(...)):
    text = str(payload.get("text") or "🚀 [우리집 트레이딩룸 v5.8] 텔레그램 알림 연동 테스트 성공!").strip()
    return send_telegram_message(text)

KR_NAME_TO_TICKER = {
    "엔비디아": "NVDA", "테슬라": "TSLA", "애플": "AAPL", "마이크로소프트": "MSFT", "마소": "MSFT",
    "아마존": "AMZN", "구글": "GOOGL", "알파벳": "GOOGL", "메타": "META", "넷플릭스": "NFLX",
    "팔란티어": "PLTR", "브로드컴": "AVGO", "AMD": "AMD", "인텔": "INTC", "TSMC": "TSM",
    "마이크론": "MU", "슈퍼마이크로": "SMCI", "일라이릴리": "LLY", "노보노디스크": "NVO",
    "코인베이스": "COIN", "마이크로스트래티지": "MSTR", "아이온큐": "IONQ", "리게티": "RGTI",
    "나테라": "NTRA", "템퍼스AI": "TEM", "힘스앤허스": "HIMS", "로켓랩": "RKLB",
    "골드만삭스": "GS", "제이피모건": "JPM", "캐터필러": "CAT", "유나이티드헬스": "UNH",
    "월마트": "WMT", "코스트코": "COST", "비자": "V", "마스터카드": "MA", "홈디포": "HD",
    "보잉": "BA", "맥도날드": "MCD", "코카콜라": "KO", "엑슨모빌": "XOM", "버크셔해서웨이": "BRK-B",
    "다우ETF": "DIA", "다우2배": "DDM", "S&P500ETF": "SPY",
    "삼성전자": "005930", "삼전": "005930", "SK하이닉스": "000660", "하이닉스": "000660",
    "현대차": "005380", "기아": "000270", "카카오": "035720", "네이버": "035420", "NAVER": "035420",
    "에코프로": "086520", "에코프로비엠": "247540", "LG에너지솔루션": "373220", "알테오젠": "196170",
    "두산": "000150", "두산에너빌리티": "034020", "두산밥캣": "241560", "두산로보틱스": "454910",
    "한화에어로스페이스": "012450", "삼양식품": "003230", "레인보우로보틱스": "277810",
    "아모레퍼시픽": "090430", "아모레G": "002790", "LG생활건강": "051900",
}

US_TICKER_TO_KR_NAME = {
    v: k for k, v in KR_NAME_TO_TICKER.items()
    if not (v.isdigit() and len(v) == 6)
}

def _extract_naver_code(items, target_name: str):
    import re

    def _norm_code(val):
        s = str(val or "").strip().upper().split(".")[0]
        if s.isdigit() and len(s) == 6:
            return s
        if re.fullmatch(r"[A-Z]{1,5}(?:-[A-Z])?", s):
            return s
        return None

    flat = []
    for it in items or []:
        if isinstance(it, list):
            for sub in it:
                flat.append(sub)
        else:
            flat.append(it)

    for item in flat:
        if isinstance(item, dict):
            name = str(item.get("name") or "").replace(" ", "")
            if name == target_name:
                for k in ("code", "symbolCode", "reutersCode"):
                    found = _norm_code(item.get(k))
                    if found:
                        return found

    for item in flat:
        if isinstance(item, dict):
            for k in ("code", "reutersCode"):
                s = str(item.get(k) or "").strip().split(".")[0]
                if s.isdigit() and len(s) == 6:
                    return s
        elif isinstance(item, list) and len(item) >= 2:
            code = str(item[1]).strip().split(".")[0]
            if code.isdigit() and len(code) == 6:
                return code

    for item in flat:
        if isinstance(item, dict):
            for k in ("symbolCode", "reutersCode", "code"):
                found = _norm_code(item.get(k))
                if found:
                    return found
    return None

def resolve_ticker(query: str) -> str:
    q = query.strip()
    compact = q.replace(" ", "")
    if compact in KR_NAME_TO_TICKER:
        return KR_NAME_TO_TICKER[compact]
    if q.upper() in KR_NAME_TO_TICKER:
        return KR_NAME_TO_TICKER[q.upper()]
    if any("가" <= ch <= "힣" for ch in q):
        try:
            nv_data = safe_get_json(
                "https://ac.stock.naver.com/ac",
                params={"q": q, "target": "stock"},
                headers={"User-Agent": "Mozilla/5.0", "Referer": "https://m.stock.naver.com/"},
                timeout=5,
            )
            found = _extract_naver_code(nv_data.get("items"), compact)
            if found:
                return found
        except Exception:
            pass
        try:
            data = safe_get_json(
                "https://query1.finance.yahoo.com/v1/finance/search",
                params={"q": q, "quotesCount": 5, "newsCount": 0},
                timeout=5,
            )
            quotes = data.get("quotes") or []
            if quotes and quotes[0].get("symbol"):
                return str(quotes[0]["symbol"]).upper()
        except Exception:
            pass
    return q.upper()

@app.get("/api/quote")
def get_quote(ticker: str = Query("QLD"), interval: str = Query("15m")):
    raw = resolve_ticker(ticker)
    is_kr = raw.isdigit() and len(raw) == 6
    yf_ticker = f"{raw}.KS" if is_kr else raw

    hist_daily = get_history_safe(yf_ticker, "1y", "1d")
    if is_kr and hist_daily.empty:
        yf_ticker = f"{raw}.KQ"
        hist_daily = get_history_safe(yf_ticker, "1y", "1d")
    if is_kr and hist_daily.empty:
        hist_daily = fetch_naver_daily_fallback(raw)

    hist_daily = hist_daily.dropna(subset=["Close", "High", "Low"]).copy() if not hist_daily.empty else hist_daily
    if hist_daily.empty:
        return {"error": f"종목 데이터를 찾을 수 없습니다: {ticker}"}

    d15 = get_history_safe(yf_ticker, "5d", "15m")
    if interval == "1m":
        intra = get_history_safe(yf_ticker, "1d", "1m")
    elif interval == "5m":
        intra = get_history_safe(yf_ticker, "5d", "5m")
    elif interval == "240m":
        h1 = get_history_safe(yf_ticker, "60d", "1h")
        if not h1.empty:
            intra = h1.resample("4h").agg({
                "Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"
            }).dropna()
        else:
            intra = pd.DataFrame()
    else:
        intra = d15

    df_calc = intra if len(intra) >= 25 else hist_daily

    curr_price = round(float(df_calc["Close"].iloc[-1]), 2)
    prev_close = round(float(hist_daily["Close"].iloc[-2]), 2) if len(hist_daily) >= 2 else curr_price
    chg_pct = round(((curr_price - prev_close) / prev_close) * 100, 2) if prev_close else 0.0
    data_source = "Yahoo 차트 API"
    stock_name = raw
    news_items = []
    naver_supply = None
    fh_rec = ""
    fh_earnings = ""

    if is_kr:
        nv = fetch_naver_kr_supply(raw)
        stock_name = nv["name"]
        if nv["price"] is not None:
            curr_price = nv["price"]
        if nv["chgPct"] is not None:
            chg_pct = nv["chgPct"]
        if nv["source"] == "네이버 증권":
            data_source = "네이버 증권 + Yahoo 차트"
        if nv["foreignNet"] is not None or nv["instNet"] is not None:
            naver_supply = {
                "foreignNet": nv["foreignNet"] or "0",
                "instNet": nv["instNet"] or "0",
            }
    else:
        stock_name = US_TICKER_TO_KR_NAME.get(raw, raw)
        cfg = load_config()
        fh_key = cfg.get("finnhub_api_key", "")
        fh_quote, fh_news, fh_rec, fh_earnings = fetch_finnhub_quote_and_news(raw, fh_key)
        if fh_quote:
            curr_price = fh_quote["price"]
            chg_pct = fh_quote["chgPct"]
            data_source = "Finnhub 실시간 + Yahoo 차트"
        news_items = fh_news

    # 실시간 현재가(curr_price)를 일봉 마지막 봉에 동기화하여 장중에도 스토캐스틱·WMA가 증권사 일봉 차트와 실시간 일치하도록 반영
    last_idx = hist_daily.index[-1]
    hist_daily.at[last_idx, "Close"] = curr_price
    if curr_price > float(hist_daily.at[last_idx, "High"]):
        hist_daily.at[last_idx, "High"] = curr_price
    if curr_price < float(hist_daily.at[last_idx, "Low"]):
        hist_daily.at[last_idx, "Low"] = curr_price

    fx_rate = get_fx_rate_safe()

    # 스토캐스틱은 증권사 일봉 차트와 100% 일치하도록 일봉(hist_daily) 기준으로 계산
    stoch_df = hist_daily if len(hist_daily) >= 25 else df_calc
    stoch_short = calc_stochastic(stoch_df, 5, 3, 3)
    stoch_mid = calc_stochastic(stoch_df, 10, 6, 6)
    stoch_long = calc_stochastic(stoch_df, 20, 5, 5)
    triple_gc = (
        stoch_short["k"] > stoch_short["d"]
        and stoch_mid["k"] > stoch_mid["d"]
        and stoch_long["k"] > stoch_long["d"]
    )

    # 핵심 장투용 주봉·월봉 스토캐스틱 계산 (일봉 리샘플링)
    df_weekly = hist_daily.resample("W-FRI").agg({
        "Open": "first", "High": "max", "Low": "min", "Close": "last"
    }).dropna()
    df_monthly = hist_daily.resample("ME").agg({
        "Open": "first", "High": "max", "Low": "min", "Close": "last"
    }).dropna()
    stoch_weekly = calc_stochastic(df_weekly, 10, 6, 6) if len(df_weekly) >= 12 else stoch_long
    stoch_monthly = calc_stochastic(df_monthly, 10, 6, 6) if len(df_monthly) >= 6 else stoch_weekly
    long_triple_gc = (
        stoch_long["k"] > stoch_long["d"]
        and stoch_weekly["k"] > stoch_weekly["d"]
        and stoch_monthly["k"] > stoch_monthly["d"]
    )

    close_d = hist_daily["Close"]
    wma = {
        "wma10": calc_wma(close_d, 10),
        "wma20": calc_wma(close_d, 20),
        "wma50": calc_wma(close_d, 50),
        "wma150": calc_wma(close_d, 150),
        "wma200": calc_wma(close_d, 200),
    }
    is_wma_up = wma["wma10"] >= wma["wma20"] >= wma["wma50"]

    prev = hist_daily.iloc[-2] if len(hist_daily) >= 2 else hist_daily.iloc[-1]
    p = (prev["High"] + prev["Low"] + prev["Close"]) / 3
    r1 = 2 * p - prev["Low"]
    s1 = 2 * p - prev["High"]
    r2 = p + (prev["High"] - prev["Low"])
    s2 = p - (prev["High"] - prev["Low"])
    pivot = {
        "r2": round(float(r2), 2),
        "r1": round(float(r1), 2),
        "p": round(float(p), 2),
        "s1": round(float(s1), 2),
        "s2": round(float(s2), 2),
    }
    is_above_p = curr_price >= pivot["p"]

    mtf_15m_up = False
    mtf_240m_up = False
    try:
        if d15 is not None and not d15.empty and len(d15) >= 20:
            c15 = d15["Close"]
            mtf_15m_up = float(c15.iloc[-1]) >= calc_wma(c15, 20)
        dh1 = get_history_safe(yf_ticker, "60d", "1h")
        if not dh1.empty:
            d240 = dh1.resample("4h").agg({"Close": "last"}).dropna()
            if len(d240) >= 20:
                c240 = d240["Close"]
                mtf_240m_up = float(c240.iloc[-1]) >= calc_wma(c240, 20)
    except Exception:
        pass
    mtf_both_up = mtf_15m_up and mtf_240m_up
    mtf_label = (
        "15m·240m 동시 정배열" if mtf_both_up
        else f"15m {'OK' if mtf_15m_up else '약세'} / 240m {'OK' if mtf_240m_up else '약세'}"
    )

    tr = pd.concat([
        hist_daily["High"] - hist_daily["Low"],
        (hist_daily["High"] - hist_daily["Close"].shift()).abs(),
        (hist_daily["Low"] - hist_daily["Close"].shift()).abs()
    ], axis=1).max(axis=1)
    atr = round(float(tr.rolling(14).mean().iloc[-1]), 2) if len(tr) >= 14 else round(curr_price * 0.02, 2)
    vol_series = pd.to_numeric(hist_daily.get("Volume", pd.Series(dtype=float)), errors="coerce").fillna(0.0)
    last_vol = float(vol_series.iloc[-1]) if len(vol_series) else 0.0
    avg_vol_20 = float(vol_series.tail(20).mean()) if len(vol_series) else 1.0
    rvol = round(last_vol / avg_vol_20, 2) if avg_vol_20 > 0 else 1.0

    recent_5 = hist_daily.tail(5).copy()
    recent_5["Volume"] = pd.to_numeric(recent_5.get("Volume", 0), errors="coerce").fillna(0.0)
    total_vol_5 = float(recent_5["Volume"].sum())
    up_vol = float(recent_5.loc[recent_5["Close"] >= recent_5["Open"], "Volume"].sum())
    buy_pressure = round((up_vol / total_vol_5) * 100, 1) if total_vol_5 > 0 else 50.0
    if rvol >= 1.3 and buy_pressure >= 60:
        supply_signal = "강한 돌파 수급 유입"
    elif buy_pressure >= 55:
        supply_signal = "매수 우위(매집)"
    elif buy_pressure <= 45:
        supply_signal = "매도 우위(조정)"
    else:
        supply_signal = "중립 / 눈치보기"

    pattern_label = "정배열 추세 유지" if is_wma_up else "혼조 / 역배열 소화"
    if len(hist_daily) >= 60:
        c60 = hist_daily["Close"].tail(60).values
        left_high = float(np.max(c60[:20]))
        mid_low = float(np.min(c60[20:45]))
        right_high = float(np.max(c60[45:]))
        recent_range = (float(np.max(c60[-10:])) - float(np.min(c60[-10:]))) / max(curr_price, 1e-6)
        low_a = float(np.min(c60[:25]))
        low_b = float(np.min(c60[25:50]))
        mid_peak = float(np.max(c60[15:40]))
        prev_20_gain = (float(c60[-10]) - float(c60[-30])) / max(float(c60[-30]), 1e-6)

        if right_high >= left_high * 0.96 and mid_low <= left_high * 0.92 and recent_range <= 0.08:
            pattern_label = "컵앤핸들(Cup & Handle) 돌파 임박"
        elif mid_low < float(np.min(c60[:20])) and mid_low < float(np.min(c60[45:])) and curr_price >= wma["wma20"]:
            pattern_label = "역헤드앤숄더(바닥 돌파) 전환"
        elif abs(low_a - low_b) / max(low_a, 1e-6) <= 0.03 and curr_price >= mid_peak * 0.97:
            pattern_label = "더블바텀(W쌍바닥) 넥라인 돌파"
        elif prev_20_gain >= 0.08 and recent_range <= 0.06 and curr_price >= wma["wma10"]:
            pattern_label = "불 플래그(Bull Flag) 상승 지속형"
        elif float(np.min(c60[-20:])) > float(np.min(c60[-45:-20])) and abs(right_high - left_high) / max(left_high, 1e-6) <= 0.03:
            pattern_label = "어센딩 트라이앵글(상승삼각형) 수렴"
        elif is_wma_up and recent_range <= 0.055:
            pattern_label = "VCP 변동성 축소 / 볼린저 스퀴즈"

    if triple_gc:
        pattern_label += " · 트리플 골든크로스"

    low_52 = float(hist_daily["Low"].min())
    high_52 = float(hist_daily["High"].max())
    pos_52 = round(((curr_price - low_52) / max(high_52 - low_52, 1e-6)) * 100, 1)
    cftc_official = get_cftc_cot_summary()
    if cftc_official:
        cot_proxy = f"{cftc_official} | 종목 52주 위치 {pos_52}% · 매수압력 {buy_pressure}%"
    elif pos_52 <= 30 and buy_pressure >= 55:
        cot_proxy = f"상업거래자 매집권 추정 (1년 위치 {pos_52}% · 매수 {buy_pressure}%)"
    elif pos_52 >= 85 and buy_pressure <= 45:
        cot_proxy = f"과열/차익실현 경계권 (1년 위치 {pos_52}% · 매수 {buy_pressure}%)"
    else:
        cot_proxy = f"기관 수급 중립/순환 (1년 위치 {pos_52}% · 매수 {buy_pressure}%)"

    stock_20d = 0.0
    if len(close_d) >= 21 and float(close_d.iloc[-21]) > 0:
        stock_20d = round(((float(close_d.iloc[-1]) - float(close_d.iloc[-21])) / float(close_d.iloc[-21])) * 100, 2)
    bench_name, bench_20d = get_benchmark_20d_return(raw, is_kr)
    rs_excess = round(stock_20d - bench_20d, 2)

    brain = ensure_daily_auto_train()
    w = brain.get("weights", DEFAULT_BRAIN["weights"])
    b_stats = brain.get("stats", DEFAULT_BRAIN["stats"])
    is_50_150_up = wma["wma50"] >= wma["wma150"]
    learned_score = (
        (30 * w.get("wma_50_150", 1.0) if (is_wma_up and is_50_150_up) else 12)
        + (30 * w.get("rs_vs_index", 1.0) if rs_excess > 0 else 10)
        + (25 * w.get("rvol_supply", 1.0) if (rvol >= 1.15 and buy_pressure >= 55) else 10)
        + (15 * w.get("stoch_triple", 1.0) if triple_gc else 6)
    )

    yeonu_v = "통과" if chg_pct >= -1.0 else "주의"
    jangung_v = "통과" if (is_wma_up and is_50_150_up and is_above_p) else ("주의" if is_above_p else "거부")
    inbeom_v = "진입 적합" if (jangung_v == "통과" and buy_pressure >= 50 and mtf_both_up and learned_score >= 62) else ("분할 대기" if jangung_v != "거부" else "진입 금지")

    long_jangung_v = "통과" if (is_50_150_up and stoch_weekly["k"] > stoch_weekly["d"]) else ("주의" if is_50_150_up else "거부")
    long_inbeom_v = "진입 적합" if (long_jangung_v == "통과" and rs_excess >= -2.0) else ("분할 대기" if long_jangung_v != "거부" else "진입 금지")

    avg_stoch_k = round((stoch_short["k"] + stoch_mid["k"] + stoch_long["k"]) / 3, 1)
    if jangung_v == "거부":
        jangung_reason = f"매도 수급 우세(RVOL {rvol}x / 매수압력 {buy_pressure}%) 및 중심선({pivot['p']}) 하회로 하락 압력 우세"
    elif jangung_v == "주의":
        parts = []
        if chg_pct >= 2.5:
            parts.append(f"단기 급등({chg_pct:+.2f}%)")
        if curr_price >= pivot["r2"]:
            parts.append(f"피벗 R2({pivot['r2']}) 돌파")
        if avg_stoch_k >= 75:
            parts.append(f"스토캐스틱 과매수({avg_stoch_k})")
        if not (is_wma_up and is_50_150_up):
            parts.append("이평선 정배열 수렴 중")
        detail = " · ".join(parts) if parts else f"중심선({pivot['p']}) 부근 소화 과정"
        jangung_reason = f"{detail}으로 추격 매수 자제 및 눌림목 대기 필요"
    else:
        jangung_reason = f"10·20·50·150WMA 정배열 및 중심선({pivot['p']}) 안착 · 매수압력 {buy_pressure}% 우세"

    e1_low = round(max(wma["wma20"], pivot["p"]), 2)
    e1_high = round(max(e1_low, min(curr_price, max(pivot["r1"], e1_low * 1.006))), 2)
    e2_low = round(min(wma["wma10"], pivot["p"]), 2)
    e2_high = round(max(wma["wma10"], pivot["p"]), 2)
    stop_trig = round(e1_low * 1.004, 2)
    stop_cap = round(stop_trig * 1.003, 2)

    news_summary = [f"[{n['source']}] {n['title']}" for n in news_items] if news_items else [
        f"[{data_source}] 실시간 시세 및 기술적 지표 동기화 완료",
        f"{bench_name} 대비 20일 상대강도(RS): {rs_excess:+.2f}% · AI 학습점수 {round(learned_score, 1)}점 (Gen {brain.get('generation', 1)})",
        "추격 매수보다 피벗 P·10/20WMA 지지 확인 후 분할 진입 권장"
    ]

    return {
        "ticker": raw,
        "name": stock_name,
        "market": "KR" if is_kr else "US",
        "currency": "KRW" if is_kr else "USD",
        "price": curr_price,
        "chgPct": chg_pct,
        "fxRate": fx_rate,
        "dataSource": data_source,
        "verdicts": {
            "swing": {"yeonu": yeonu_v, "jangung": jangung_v, "inbeom": inbeom_v},
            "long": {"yeonu": yeonu_v, "jangung": long_jangung_v, "inbeom": long_inbeom_v},
        },
        "jangungReason": jangung_reason,
        "entryPlan": {
            "entry1Low": e1_low,
            "entry1High": e1_high,
            "entry2Low": e2_low,
            "entry2High": e2_high,
            "stopLimitTrigger": stop_trig,
            "stopLimitCap": stop_cap,
            "cancelPrice": pivot["s1"],
        },
        "stoch": {"short": stoch_short, "mid": stoch_mid, "long": stoch_long},
        "stochLongTerm": {"daily": stoch_long, "weekly": stoch_weekly, "monthly": stoch_monthly},
        "wma": wma,
        "pivot": pivot,
        "atr": atr,
        "supply": {
            "rvol": rvol,
            "buyPressure": buy_pressure,
            "signal": supply_signal,
            "lastVol": int(last_vol),
            "avgVol20": int(avg_vol_20),
            "naver": naver_supply,
        },
        "fundamental": {
            "sector": "🇰🇷 국내 주식 (실시간)" if is_kr else "🇺🇸 미국 주식 (실시간)",
            "shortFloat": f"RVOL {rvol}x · 매수 {buy_pressure}%",
            "opinion": fh_rec if (not is_kr and fh_rec) else f"{data_source} 연동됨",
        },
        "newsSummary": news_summary,
        "pattern": {
            "label": pattern_label,
            "vcp": f"10WMA({wma['wma10']}) / 20WMA({wma['wma20']}) / 50WMA({wma['wma50']}) · {bench_name} 대비 RS {rs_excess:+.2f}%",
            "candle": f"현재가 {curr_price} ({chg_pct:+.2f}%) · {mtf_label} · {'트리플 GC' if triple_gc else '혼조'}",
            "level": f"지지 S1({pivot['s1']}) · 중심 P({pivot['p']}) · 저항 R1({pivot['r1']})",
        },
        "rsBench": bench_name,
        "rsExcess": rs_excess,
        "learnedScore": round(learned_score, 1),
        "preTrade": {
            "event": fh_earnings if fh_earnings else "실적 발표·거시지표 일정 확인 필수",
            "sector": f"{'국내' if is_kr else '미국'} 종목 — 포트폴리오 합산 비중 관리",
            "gap": f"14일 ATR: {atr} · 중심선 P: {pivot['p']}",
        },
        "riskNote": {
            "cot": cot_proxy,
            "rule": f"[AI Gen {brain.get('generation', 1)} · 적중률 {b_stats.get('win_rate', 64)}%] 최우선 필터: {b_stats.get('best_pattern', '50·150 정배열')}",
            "autoGuide": "1차 목표가 도달 시 40% 익절 후 잔여 60% 트레일링 스탑 추적",
        },
        "news": news_items,
        "finvizUrl": f"https://finviz.com/quote.ashx?t={raw}" if not is_kr else "",
        "seekingAlphaUrl": f"https://seekingalpha.com/symbol/{raw}" if not is_kr else "",
        "naverUrl": f"https://finance.naver.com/item/main.naver?code={raw}" if is_kr else "",
    }


SCAN_UNIVERSE = [
    # 다우30 & S&P500 지수/레버리지 ETF
    ("DIA", "US"), ("DDM", "US"), ("SPY", "US"), ("SSO", "US"), ("QLD", "US"), ("SOXX", "US"),
    # 다우30 & S&P500 빅테크·반도체 대표주
    ("NVDA", "US"), ("AVGO", "US"), ("MSFT", "US"), ("AAPL", "US"), ("AMZN", "US"),
    ("META", "US"), ("GOOGL", "US"), ("TSLA", "US"), ("AMD", "US"), ("CRM", "US"), ("PLTR", "US"),
    # 다우30 & S&P500 금융·산업·헬스케어·소비재·에너지 우량주
    ("GS", "US"), ("JPM", "US"), ("V", "US"), ("CAT", "US"), ("BA", "US"), ("HON", "US"),
    ("UNH", "US"), ("LLY", "US"), ("JNJ", "US"), ("WMT", "US"), ("COST", "US"), ("HD", "US"),
    ("MCD", "US"), ("KO", "US"), ("PG", "US"), ("XOM", "US"),
    # 국내 코스피200 & 코스닥150 주도주 (12종목)
    ("000660", "KR"), ("005930", "KR"), ("005380", "KR"), ("000270", "KR"),
    ("012450", "KR"), ("034020", "KR"), ("196170", "KR"), ("247540", "KR"),
    ("003230", "KR"), ("035420", "KR"), ("035720", "KR"), ("105560", "KR"),
]

def _scan_one_ticker(ticker: str):
    try:
        q = get_quote(ticker=ticker, interval="15m")
        if not q or "error" in q:
            return None
        price = q["price"]
        p_val = q["pivot"]["p"]
        s2_val = q["pivot"]["s2"]
        bp = q["supply"]["buyPressure"]
        rvol = q["supply"]["rvol"]
        rs_ex = q.get("rsExcess", 0.0)
        is_wma = q["wma"]["wma10"] >= q["wma"]["wma20"] >= q["wma"]["wma50"] and q["wma"]["wma50"] >= q["wma"]["wma150"]

        trend_score = 92 if (is_wma and rs_ex > 0) else (78 if is_wma else (68 if price >= q["wma"]["wma20"] else 52))
        fund_score = 88 if q["verdicts"]["swing"]["yeonu"] == "통과" else 74
        supply_score = min(98, int(50 + (bp - 45) * 1.1 + min(rvol, 2.0) * 10 + max(-5, min(8, rs_ex * 0.5))))
        total = int(round((trend_score + fund_score + supply_score) / 3))
        verdict = "편입 후보" if (total >= 80 and rs_ex >= -1.0) else ("관망" if total >= 68 else "제외")

        q["discovery"] = {
            "trend": trend_score,
            "fund": fund_score,
            "supply": supply_score,
            "total": total,
            "fit": "단기 스윙 · 핵심 장투" if is_wma else "단기 스윙",
            "verdict": verdict,
            "tag": f"{q['pattern']['label']} (vs {q.get('rsBench', 'SPY')} {rs_ex:+.1f}%)",
        }
        q["isPullback"] = (price <= p_val and price >= s2_val)
        return q
    except Exception:
        return None

@app.get("/api/scan")
def scan_market(market: str = Query("ALL")):
    results = []
    targets = [t for t, m in SCAN_UNIVERSE if market == "ALL" or m == market]
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(_scan_one_ticker, t) for t in targets]
        for fut in as_completed(futures):
            item = fut.result()
            if item:
                results.append(item)

    results.sort(key=lambda x: x["discovery"]["total"], reverse=True)
    return {"items": results, "count": len(results)}

@app.get("/api/brain")
def get_brain():
    return ensure_daily_auto_train()

@app.post("/api/brain/train")
def train_brain():
    brain = load_brain()
    w = brain.get("weights", dict(DEFAULT_BRAIN["weights"]))
    sample_tickers = ["NVDA", "AVGO", "MSFT", "AAPL", "META", "PLTR", "QLD", "SOXX", "000660", "005380"]

    hits = {"wma_50_150": [0, 0], "rs_vs_index": [0, 0], "rvol_supply": [0, 0], "stoch_triple": [0, 0]}
    total_trades = 0
    total_wins = 0

    for sym in sample_tickers:
        is_kr = sym.isdigit() and len(sym) == 6
        yf_sym = f"{sym}.KS" if is_kr else sym
        df = get_history_safe(yf_sym, "6mo", "1d")
        if df is None or len(df) < 40:
            continue
        c = df["Close"].values
        v = pd.to_numeric(df.get("Volume", 0), errors="coerce").fillna(0).values
        for idx in range(25, len(c) - 5, 5):
            fwd_ret = (c[idx + 5] - c[idx]) / max(c[idx], 1e-6)
            win = 1 if fwd_ret > 0.005 else 0
            ma10 = np.mean(c[idx - 10:idx])
            ma20 = np.mean(c[idx - 20:idx])
            mom20 = (c[idx] - c[idx - 20]) / max(c[idx - 20], 1e-6)
            avg_v = np.mean(v[idx - 20:idx]) if idx >= 20 else 1
            rvol_pt = v[idx] / max(avg_v, 1)

            if c[idx] > ma10 > ma20:
                hits["wma_50_150"][1] += 1
                hits["wma_50_150"][0] += win
                total_trades += 1
                total_wins += win
            if mom20 > 0.02:
                hits["rs_vs_index"][1] += 1
                hits["rs_vs_index"][0] += win
            if rvol_pt >= 1.15 and fwd_ret > 0:
                hits["rvol_supply"][1] += 1
                hits["rvol_supply"][0] += win
            elif rvol_pt >= 1.15:
                hits["rvol_supply"][1] += 1
            if c[idx] > np.min(c[idx - 5:idx]) * 1.01:
                hits["stoch_triple"][1] += 1
                hits["stoch_triple"][0] += win

    best_key = "wma_50_150"
    best_acc = 0.0
    for k, (ok_cnt, tot_cnt) in hits.items():
        if tot_cnt > 0:
            acc = ok_cnt / tot_cnt
            w[k] = round(min(1.45, max(0.75, 0.75 + acc * 0.7)), 3)
            if acc > best_acc:
                best_acc = acc
                best_key = k

    key_names = {
        "wma_50_150": "50·150 정배열 돌파",
        "rs_vs_index": "지수 대비 상대강도(RS)",
        "rvol_supply": "RVOL 거래량 돌파",
        "stoch_triple": "단기 스윙 반등",
    }
    win_rate = round((total_wins / max(total_trades, 1)) * 100, 1)
    brain["generation"] = int(brain.get("generation", 1)) + 1
    brain["last_trained"] = datetime.now().strftime("%Y-%m-%d %H:%M")
    brain["weights"] = w
    brain["stats"] = {
        "samples": total_trades,
        "win_rate": win_rate,
        "best_pattern": key_names.get(best_key, best_key),
    }
    hist = brain.get("history", [])
    hist.insert(0, {
        "gen": brain["generation"],
        "time": brain["last_trained"],
        "winRate": win_rate,
        "best": brain["stats"]["best_pattern"],
    })
    brain["history"] = hist[:5]
    save_brain(brain)
    return brain


if __name__ == "__main__":
    import uvicorn
    import webbrowser
    import threading
    import time

    def background_warmup():
        try:
            get_cftc_cot_summary()
            ensure_daily_auto_train()
        except Exception:
            pass

    is_cloud = bool(os.environ.get("PORT") or os.environ.get("RENDER"))
    port = int(os.environ.get("PORT", 8000))
    host = "0.0.0.0" if is_cloud else "127.0.0.1"

    threading.Thread(target=background_warmup, daemon=True).start()
    if not is_cloud:
        def open_browser():
            time.sleep(1.2)
            webbrowser.open(f"http://127.0.0.1:{port}/")
        threading.Thread(target=open_browser, daemon=True).start()

    print(f"🚀 우리집 트레이딩룸 v5.8 서버 시작: http://{host}:{port}/")
    uvicorn.run(app, host=host, port=port)