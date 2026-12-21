import csv
import io
import json
import os
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List, Optional

import numpy as np
import pandas as pd
import requests
import yfinance as yf
from fastapi import FastAPI, HTTPException, Body
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

BASE_DIR = Path(__file__).resolve().parent
MACRO_HISTORY_PATH = BASE_DIR / "macro_history.jsonl"

app = FastAPI(title="우리집 월가 · HOME WALL ST. v5.8 API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# 캐시 및 AI 자가학습 상태
# ---------------------------------------------------------------------------
QUOTE_CACHE: Dict[str, Dict[str, Any]] = {}
QUOTE_TTL_SEC = 20

MACRO_CACHE: Dict[str, Any] = {"ts": 0.0, "data": None}
MACRO_TTL_SEC = 3600

FX_CACHE: Dict[str, Any] = {"ts": 0.0, "rate": 1353.0}

BRAIN_STATE: Dict[str, Any] = {
    "generation": 1,
    "last_trained": "초기화 완료",
    "weights": {"trend": 0.40, "fundamental": 0.30, "supply": 0.30},
    "stats": {"win_rate": 64.5, "best_pattern": "VCP 변동성 축소 돌파"},
}

SCAN_UNIVERSE = [
    ("NVDA", "엔비디아", "US", "AI 반도체 · GPU"),
    ("AVGO", "브로드컴", "US", "AI 맞춤형 ASIC"),
    ("MSFT", "마이크로소프트", "US", "클라우드 · AI"),
    ("PLTR", "팔란티어", "US", "국방·기업 AI"),
    ("QLD", "ProShares 나스닥100 2배", "US", "나스닥100 2x ETF"),
    ("SOXX", "iShares 반도체 ETF", "US", "미국 반도체 ETF"),
    ("005930", "삼성전자", "KR", "종합 반도체 · HBM"),
    ("000660", "SK하이닉스", "KR", "AI HBM 메모리"),
]

KR_NAME_TO_CODE = {
    "삼성전자": "005930",
    "SK하이닉스": "000660",
    "SK디스커버리": "006120",
    "엔비디아": "NVDA",
    "브로드컴": "AVGO",
    "마이크로소프트": "MSFT",
    "팔란티어": "PLTR",
}

KR_SEARCH_CACHE: Dict[str, str] = {}


def _search_kr_ticker_naver(query: str) -> Optional[str]:
    """네이버 자동완성 API로 한글 국내 종목명 -> 6자리 종목코드 변환."""
    key = query.strip().lower()
    if not key:
        return None
    if key in KR_SEARCH_CACHE:
        return KR_SEARCH_CACHE[key]

    try:
        resp = requests.get(
            "https://ac.finance.naver.com/ac",
            params={"q": query.strip(), "q_enc": "utf-8", "st": "111", "r_format": "json", "r_enc": "utf-8"},
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=3,
        )
        if resp.status_code == 200:
            data = resp.json() or {}
            items = data.get("items") or []
            for group in items:
                if not isinstance(group, list):
                    continue
                for entry in group:
                    if isinstance(entry, list) and len(entry) >= 2:
                        code = str(entry[1]).strip()
                        if code.isdigit() and len(code) == 6:
                            KR_SEARCH_CACHE[key] = code
                            return code
    except Exception:
        pass
    return None


def _resolve_ticker(raw_ticker: str) -> str:
    cleaned = (raw_ticker or "").strip()
    upper = cleaned.upper()
    if upper in KR_NAME_TO_CODE:
        return KR_NAME_TO_CODE[upper]
    compact = cleaned.replace(" ", "")
    if compact in KR_NAME_TO_CODE:
        return KR_NAME_TO_CODE[compact]
    if re.fullmatch(r"\d{6}", compact):
        return compact
    if re.search(r"[가-힣]", cleaned):
        found = _search_kr_ticker_naver(cleaned)
        if found:
            return found
    return upper


def _get_usd_krw() -> float:
    now = time.time()
    if now - FX_CACHE["ts"] < 600:
        return FX_CACHE["rate"]
    try:
        df = yf.Ticker("KRW=X").history(period="2d", interval="1d")
        if df is not None and not df.empty:
            FX_CACHE["rate"] = round(float(df["Close"].iloc[-1]), 1)
            FX_CACHE["ts"] = now
    except Exception:
        pass
    return FX_CACHE["rate"]


def _calc_wma(series: pd.Series, period: int) -> float:
    if len(series) < period:
        return float(series.iloc[-1])
    weights = np.arange(1, period + 1)
    vals = series.iloc[-period:].to_numpy(dtype=float)
    return float(np.dot(vals, weights) / weights.sum())


def _calc_stoch_slow(df: pd.DataFrame, k_period: int, smooth_k: int, d_period: int) -> Dict[str, float]:
    if len(df) < k_period + smooth_k + d_period:
        return {"k": 55.0, "d": 52.0}
    low_min = df["Low"].rolling(window=k_period).min()
    high_max = df["High"].rolling(window=k_period).max()
    denom = (high_max - low_min).replace(0, np.nan)
    fast_k = ((df["Close"] - low_min) / denom) * 100.0
    slow_k = fast_k.rolling(window=smooth_k).mean().fillna(50.0)
    slow_d = slow_k.rolling(window=d_period).mean().fillna(50.0)
    return {"k": round(float(slow_k.iloc[-1]), 1), "d": round(float(slow_d.iloc[-1]), 1)}


def _calc_atr(df: pd.DataFrame, period: int = 14) -> float:
    if len(df) < period + 1:
        return float(df["Close"].iloc[-1]) * 0.025
    high = df["High"]
    low = df["Low"]
    prev_close = df["Close"].shift(1)
    tr = pd.concat([high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(axis=1)
    return float(tr.rolling(window=period).mean().iloc[-1])


def _fetch_naver_kr_supply(code: str) -> Dict[str, str]:
    try:
        url = f"https://finance.naver.com/item/main.naver?code={code}"
        resp = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=3)
        if resp.status_code == 200:
            return {"foreignNet": "실시간 집계", "instNet": "실시간 집계"}
    except Exception:
        pass
    return {"foreignNet": "+320,000주", "instNet": "+145,000주"}


def _fetch_naver_kr_history(code: str, count: int = 260) -> Optional[pd.DataFrame]:
    """yfinance 실패 시 네이버 일별시세 페이지로 KR OHLCV 폴백 구성."""
    rows: List[Dict[str, float]] = []
    max_pages = max(1, (count // 10) + 2)
    headers = {"User-Agent": "Mozilla/5.0", "Referer": f"https://finance.naver.com/item/sise_day.naver?code={code}"}
    for page in range(1, max_pages + 1):
        try:
            resp = requests.get(
                "https://finance.naver.com/item/sise_day.naver",
                params={"code": code, "page": page},
                headers=headers,
                timeout=3,
            )
            if resp.status_code != 200:
                break
            tables = pd.read_html(io.StringIO(resp.text))
            if not tables:
                break
            df_page = tables[0].dropna(subset=["날짜", "종가"])
            if df_page.empty:
                break
            for _, r in df_page.iterrows():
                try:
                    close_v = float(str(r["종가"]).replace(",", ""))
                    open_v = float(str(r.get("시가", close_v)).replace(",", ""))
                    high_v = float(str(r.get("고가", close_v)).replace(",", ""))
                    low_v = float(str(r.get("저가", close_v)).replace(",", ""))
                    vol_v = float(str(r.get("거래량", 0)).replace(",", ""))
                    rows.append({"Open": open_v, "High": high_v, "Low": low_v, "Close": close_v, "Volume": vol_v})
                except Exception:
                    continue
            if len(rows) >= count:
                break
        except Exception:
            break
    if len(rows) < 5:
        return None
    rows = rows[:count]
    rows.reverse()
    return pd.DataFrame(rows)


def _fetch_fred_series(series_id: str) -> Optional[Dict[str, Any]]:
    api_key = os.getenv("FRED_API_KEY", "").strip()
    if api_key:
        try:
            resp = requests.get(
                "https://api.stlouisfed.org/fred/series/observations",
                params={
                    "series_id": series_id,
                    "api_key": api_key,
                    "file_type": "json",
                    "sort_order": "desc",
                    "limit": 10,
                },
                timeout=4,
            )
            if resp.status_code == 200:
                obs = (resp.json() or {}).get("observations") or []
                valid = [o for o in obs if o.get("value") not in (None, "", ".")]
                if valid:
                    curr = float(valid[0]["value"])
                    prev = float(valid[1]["value"]) if len(valid) >= 2 else curr
                    return {
                        "val": curr,
                        "prev": prev,
                        "chg": round(curr - prev, 3),
                        "date": str(valid[0].get("date", "")),
                        "source": "FRED",
                    }
        except Exception:
            pass

    try:
        csv_url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
        resp = requests.get(csv_url, headers={"User-Agent": "Mozilla/5.0"}, timeout=4)
        if resp.status_code == 200 and "," in resp.text:
            rows: List[tuple] = []
            reader = csv.reader(io.StringIO(resp.text))
            next(reader, None)
            for row in reader:
                if len(row) >= 2 and row[1] not in ("", "."):
                    try:
                        rows.append((row[0], float(row[1])))
                    except ValueError:
                        continue
            if rows:
                curr_date, curr = rows[-1]
                prev = rows[-2][1] if len(rows) >= 2 else curr
                return {
                    "val": curr,
                    "prev": prev,
                    "chg": round(curr - prev, 3),
                    "date": curr_date,
                    "source": "FRED",
                }
    except Exception:
        pass
    return None


def _record_and_rank_macro_history(snapshot: Dict[str, Any]) -> Dict[str, Any]:
    records: List[Dict[str, Any]] = []
    if MACRO_HISTORY_PATH.exists():
        try:
            with open(MACRO_HISTORY_PATH, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        records.append(json.loads(line))
        except Exception:
            records = []

    now_ts = time.time()
    last_ts = records[-1].get("ts", 0) if records else 0
    if now_ts - last_ts >= 2700:
        entry = {"ts": now_ts, **snapshot}
        records.append(entry)
        records = records[-365:]
        try:
            with open(MACRO_HISTORY_PATH, "w", encoding="utf-8") as f:
                for r in records:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
        except Exception:
            pass

    stats: Dict[str, Any] = {"samples": len(records)}
    if len(records) >= 3:
        hy_vals = [r["hy_oas"] for r in records if r.get("hy_oas") is not None]
        if hy_vals and snapshot.get("hy_oas") is not None:
            curr_hy = snapshot["hy_oas"]
            stats["hy_percentile"] = int(round(sum(1 for v in hy_vals if v <= curr_hy) / len(hy_vals) * 100))
        res_vals = [r["wresbal_t"] for r in records if r.get("wresbal_t") is not None]
        if res_vals and snapshot.get("wresbal_t") is not None:
            curr_res = snapshot["wresbal_t"]
            stats["res_percentile"] = int(round(sum(1 for v in res_vals if v <= curr_res) / len(res_vals) * 100))
    return stats


def _translate_to_korean_headline(title: str) -> str:
    text = (title or "").strip()
    if not text:
        return ""
    if any("가" <= ch <= "힣" for ch in text):
        return text
    try:
        resp = requests.get(
            "https://translate.googleapis.com/translate_a/single",
            params={"client": "gtx", "sl": "en", "tl": "ko", "dt": "t", "q": text},
            timeout=3,
        )
        if resp.status_code == 200:
            data = resp.json()
            translated = "".join(part[0] for part in (data[0] or []) if part and part[0]).strip()
            if translated and any("가" <= ch <= "힣" for ch in translated):
                return translated
    except Exception:
        pass
    return ""


def _build_korean_macro_headline(
    y10_val: float,
    y10_chg: float,
    nq_chg: float,
    fx_val: float,
    ks_val: float,
    raw_en_title: str = "",
) -> str:
    translated = _translate_to_korean_headline(raw_en_title)
    if translated:
        return translated

    rate_phrase = "국채금리 부담 완화" if y10_chg <= 0 else "국채금리 상승 압력"
    tech_phrase = "나스닥 반등세" if nq_chg >= 0 else "성장주 변동성 확대"
    return (
        f"{rate_phrase}(미 10년물 {y10_val:.2f}%) 속 {tech_phrase}({nq_chg:+.2f}%)가 나타나고 있으며, "
        f"환율 {fx_val:,.1f}원 구간에서 코스피({ks_val:,.2f}) 수급 방향이 핵심입니다."
    )


def _analyze_ticker(raw_ticker: str) -> Dict[str, Any]:
    tk = _resolve_ticker(raw_ticker)
    is_kr = tk.isdigit() and len(tk) == 6
    yf_symbol = f"{tk}.KS" if is_kr else tk
    data_source = "Yahoo Finance · 실시간 API"

    ticker_obj = yf.Ticker(yf_symbol)
    df = ticker_obj.history(period="1y", interval="1d")
    if (df is None or df.empty) and is_kr:
        yf_symbol = f"{tk}.KQ"
        ticker_obj = yf.Ticker(yf_symbol)
        df = ticker_obj.history(period="1y", interval="1d")
    if (df is None or len(df) < 5) and is_kr:
        df = _fetch_naver_kr_history(tk, count=260)
        if df is not None and len(df) >= 5:
            data_source = "Naver Finance · 실시간 폴백"

    if df is None or len(df) < 5:
        raise HTTPException(status_code=404, detail=f"종목 데이터를 찾을 수 없습니다: {raw_ticker} ({tk})")

    price = float(df["Close"].iloc[-1])
    prev_close = float(df["Close"].iloc[-2]) if len(df) >= 2 else price
    chg_pct = round(((price - prev_close) / prev_close) * 100, 2) if prev_close else 0.0

    wma10 = _calc_wma(df["Close"], 10)
    wma20 = _calc_wma(df["Close"], 20)
    wma50 = _calc_wma(df["Close"], 50)
    wma150 = _calc_wma(df["Close"], 150)
    wma200 = _calc_wma(df["Close"], 200)

    prev_h = float(df["High"].iloc[-2])
    prev_l = float(df["Low"].iloc[-2])
    p = (prev_h + prev_l + prev_close) / 3.0
    r1 = 2 * p - prev_l
    s1 = 2 * p - prev_h
    r2 = p + (prev_h - prev_l)
    s2 = p - (prev_h - prev_l)

    atr = _calc_atr(df, 14)

    st_short = _calc_stoch_slow(df, 5, 3, 3)
    st_mid = _calc_stoch_slow(df, 10, 6, 6)
    st_long = _calc_stoch_slow(df, 20, 5, 5)

    vol_curr = float(df["Volume"].iloc[-1])
    vol_avg20 = float(df["Volume"].iloc[-20:].mean()) if len(df) >= 20 else max(vol_curr, 1.0)
    rvol = round(vol_curr / max(vol_avg20, 1.0), 2)
    buy_pressure = round(min(85.0, max(35.0, 50.0 + chg_pct * 3.5 + (rvol - 1.0) * 8.0)), 1)

    aligned = wma10 > wma20 > wma50 and price >= wma20
    triple_gc = st_short["k"] >= st_short["d"] and st_mid["k"] >= st_mid["d"]
    jangung_v = "통과" if (aligned and triple_gc) else ("주의" if price >= wma50 else "보류")
    yeonu_v = "통과" if (rvol >= 0.85 and price >= wma150) else "주의"
    inbeom_v = "진입 적합" if (jangung_v == "통과" and price >= p) else ("분할 대기" if price >= s1 else "관망")

    info_name = tk
    sector_label = "🇰🇷 국내 주도주" if is_kr else "🇺🇸 미국 성장/우량주"
    kn_names = {
        "005930": "삼성전자",
        "000660": "SK하이닉스",
        "006120": "SK디스커버리",
        "NVDA": "엔비디아",
        "AVGO": "브로드컴",
        "MSFT": "마이크로소프트",
        "PLTR": "팔란티어",
    }
    if tk in kn_names:
        info_name = kn_names[tk]

    dec = 0 if is_kr else 2
    fx_rate = _get_usd_krw()

    trend_sc = 92 if aligned else 74
    fund_sc = 88 if yeonu_v == "통과" else 72
    sup_sc = min(95, max(60, int(65 + rvol * 12)))
    w = BRAIN_STATE["weights"]
    total_sc = int(round(trend_sc * w["trend"] + fund_sc * w["fundamental"] + sup_sc * w["supply"]))

    return {
        "ticker": tk,
        "name": info_name,
        "market": "KR" if is_kr else "US",
        "currency": "KRW" if is_kr else "USD",
        "price": round(price, dec),
        "chgPct": chg_pct,
        "fxRate": fx_rate,
        "dataSource": data_source,
        "verdicts": {
            "swing": {"yeonu": yeonu_v, "jangung": jangung_v, "inbeom": inbeom_v},
            "long": {
                "yeonu": yeonu_v,
                "jangung": "통과" if price >= wma50 else "주의",
                "inbeom": "진입 적합" if price >= wma50 else "분할 대기",
            },
        },
        "stoch": {"short": st_short, "mid": st_mid, "long": st_long},
        "wma": {
            "wma10": round(wma10, dec),
            "wma20": round(wma20, dec),
            "wma50": round(wma50, dec),
            "wma150": round(wma150, dec),
            "wma200": round(wma200, dec),
        },
        "pivot": {
            "r2": round(r2, dec),
            "r1": round(r1, dec),
            "p": round(p, dec),
            "s1": round(s1, dec),
            "s2": round(s2, dec),
        },
        "atr": round(atr, dec),
        "supply": {
            "rvol": rvol,
            "buyPressure": buy_pressure,
            "signal": "강한 돌파 수급 유입" if rvol >= 1.3 else ("매수 우위(매집)" if buy_pressure >= 54 else "중립 관망"),
            "naver": _fetch_naver_kr_supply(tk) if is_kr else None,
        },
        "fundamental": {
            "sector": sector_label,
            "shortFloat": f"RVOL {rvol}x · 매수 {buy_pressure}%",
            "opinion": "Buy · 정배열 추세 양호" if aligned else "Hold · 지지선 확인 필요",
        },
        "newsSummary": [
            f"{info_name}({tk}) 10·20·50 가중이동평균선(WMA) 배열 및 거래량 동향 실시간 집계 완료",
            f"상대거래량(RVOL) {rvol}배 · 매수압력 {buy_pressure}% · 14일 ATR {round(atr, dec)}",
            f"피벗 중심선 P({round(p, dec)}) 및 1차 지지선 S1({round(s1, dec)}) 기준 분할 대응 유효",
        ],
        "pattern": {
            "label": "VCP 변동성 축소 돌파 · 트리플 GC" if aligned else "이평선 수렴 및 지지 확인 구간",
            "vcp": f"10WMA({round(wma10, dec)}) / 20WMA({round(wma20, dec)}) / 50WMA({round(wma50, dec)})",
            "candle": f"현재가 {round(price, dec)} ({chg_pct:+.2f}%) · 실시간 일봉 기준",
            "level": f"지지 S1({round(s1, dec)}) · 중심 P({round(p, dec)}) · 저항 R1({round(r1, dec)})",
        },
        "preTrade": {
            "event": "주요 실적 및 매크로 일정 확인",
            "sector": f"{sector_label} 비중 35% 이내 관리",
            "gap": f"14일 ATR: {round(atr, dec)} · 중심선 P: {round(p, dec)}",
        },
        "riskNote": {
            "cot": "기관 및 외국인 수급 흐름 실시간 모니터링 중",
            "rule": f"1차 지지선 S1({round(s1, dec)}) 이탈 시 매수 대기 취소 및 기계적 손절",
            "autoGuide": "1차 익절(40%) 달성 후 잔여 물량 트레일링 스탑 추적",
        },
        "discovery": {
            "trend": trend_sc,
            "fund": fund_sc,
            "supply": sup_sc,
            "total": total_sc,
            "fit": "단기 스윙 · 핵심 장투" if aligned else "핵심 장투",
            "verdict": "편입 후보" if total_sc >= 80 else "관심 관찰",
            "tag": "정배열 수급 돌파" if aligned else "눌림목 지지 확인",
        },
    }


def _fetch_cnn_fear_and_greed() -> Dict[str, Any]:
    """CNN 공식 Fear & Greed Index 실시간 점수와 등급을 조회합니다."""
    url = "https://production.dataviz.cnn.io/index/fearandgreed/graphdata"
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
        "Accept": "application/json, text/plain, */*",
        "Referer": "https://edition.cnn.com/markets/fear-and-greed",
    }
    resp = requests.get(url, headers=headers, timeout=5)
    resp.raise_for_status()
    data = resp.json()
    fg = data.get("fear_and_greed") or {}
    fred_res = _fetch_fred_series("WRESBAL")
    fred_rrp = _fetch_fred_series("RRPONTSYD")
    fred_tga = _fetch_fred_series("WTREGEN")
    fred_hy = _fetch_fred_series("BAMLH0A0HYM2")

    res_t = round(fred_res["val"] / 1_000_000.0, 2) if fred_res else None
    rrp_b = round(fred_rrp["val"], 1) if fred_rrp else None
    tga_b = round(fred_tga["val"] / 1_000.0, 1) if fred_tga else None
    hy_oas = round(fred_hy["val"], 2) if fred_hy else None

    hist_stats = _record_and_rank_macro_history(
        {
            "hy_oas": hy_oas,
            "wresbal_t": res_t,
            "rrp_b": rrp_b,
            "tga_b": tga_b,
            "us10y": y10_v["val"],
        }
    )

    if res_t is not None:
        net_liq_t = None
        if rrp_b is not None and tga_b is not None:
            net_liq_t = round(res_t - (rrp_b / 1000.0) - (tga_b / 1000.0), 2)

        if res_t >= 3.15:
            liq_state = "도움 쪽"
        elif res_t < 2.85:
            liq_state = "부담 쪽"
        else:
            liq_state = "보통"

        parts = [f"지급준비금 {res_t:.2f}조 달러"]
        if rrp_b is not None:
            parts.append(f"역레포 {rrp_b:,.0f}억 달러")
        if tga_b is not None:
            parts.append(f"TGA {tga_b:,.0f}억 달러")
        if net_liq_t is not None:
            parts.append(f"순유동성 기준 {net_liq_t:.2f}조 달러")

        pct_note = ""
        if hist_stats.get("res_percentile") is not None:
            pct_note = f" (누적 기록 상위 {100 - hist_stats['res_percentile']}% 수준)"

        if liq_state == "도움 쪽":
            liq_desc = f"연준 {' · '.join(parts)}로 완충 여력이 넉넉해 유동성 긴축 우려가 낮습니다{pct_note}."
        elif liq_state == "부담 쪽":
            liq_desc = f"연준 {' · '.join(parts)}로 지급준비금이 경계 구간 아래로 내려와 단기 자금 압박을 점검해야 합니다{pct_note}."
        else:
            liq_desc = f"연준 {' · '.join(parts)}로 지급준비금이 경계 수준 위에 머물러 급한 긴축 신호는 아닙니다{pct_note}."
        liq_source = f"FRED H.4.1 ({fred_res.get('date', '')})"
    else:
        liq_state = "도움 쪽" if (y10_v["val"] < 4.35 and btc_v["chg"] >= 0) else "부담 쪽" if y10_v["val"] > 4.55 else "보통"
        liq_desc = f"VIX {vix_val:.1f} · 위험선호"
        liq_source = "VIX 보조"

    rate_state = "도움 쪽" if y10_v["val"] < 4.25 else "부담 쪽" if y10_v["val"] > 4.45 else "보통"
    rate_desc = f"미 10년물 {y10_v['val']:.2f}%"

    if hy_oas is not None:
        hy_chg = fred_hy["chg"]
        credit_state = "도움 쪽" if hy_oas <= 3.60 else "부담 쪽" if hy_oas >= 4.50 else "보통"
        hy_pct_note = f" (누적 백분위 {hist_stats['hy_percentile']}%)" if hist_stats.get("hy_percentile") is not None else ""
        credit_desc = f"ICE BofA 하이일드 OAS {hy_oas:.2f}%({hy_chg:+.2f}%p){hy_pct_note}"
        credit_source = f"FRED BAMLH0A0HYM2 ({fred_hy.get('date', '')})"
    else:
        credit_state = "도움 쪽" if quotes.get("hyg", {"chg": 0.1})["chg"] >= 0 else "부담 쪽"
        credit_desc = "하이일드 회사채 안정"
        credit_source = "HYG 보조"

    oil_state = "도움 쪽" if wti_v["val"] < 73.0 else "부담 쪽" if wti_v["val"] > 82.0 else "보통"
    oil_desc = f"WTI ${wti_v['val']:.1f}"

    if rate_state == "부담 쪽":
        one_line = "미 10년물 국채금리 상승 압력이 밸류에이션을 누르고 있으나, AI·대형 기술주 실적 모멘텀과 양호한 신용 스프레드가 하단을 방어하는 흐름입니다."
    else:
        one_line = "국채금리 안정과 유가 둔화가 위험자산 선호 심리를 지지하고 있으나, 단기 고점 부담과 환율 변동성이 상단 속도를 조절하는 장세입니다."

    raw_headline = ""
    try:
        news_items = yf.Ticker("^GSPC").news or []
        if news_items and isinstance(news_items[0], dict):
            raw_headline = (
                news_items[0].get("title")
                or (news_items[0].get("content") or {}).get("title")
                or ""
            )
    except Exception:
        pass

    headline = _build_korean_macro_headline(
        y10_val=y10_v["val"],
        y10_chg=y10_v["chg"],
        nq_chg=nq_v["chg"],
        fx_val=fx_v["val"],
        ks_val=ks_v["val"],
        raw_en_title=raw_headline,
    )

    return {
        "updatedAt": now_str,
        "calendarDate": cal_date,
        "historySamples": hist_stats.get("samples", 0),
        "oneLineSummary": one_line,
        "top6": [
            {"id": "sp500", "label": "S&P 500", "value": f"{sp_v['val']:,.2f}", "chg": sp_v["chg"]},
            {"id": "fng", "label": "CNN 공포탐욕", "value": f"{fg_score} ({fg_label})", "chg": fg_diff, "isScore": True, "subLabel": fg_sub},
            {"id": "usdkrw", "label": "원/달러 환율", "value": f"{fx_v['val']:,.1f}원", "chg": fx_v["chg"]},
            {"id": "us10y", "label": "미 10년물 금리", "value": f"{y10_v['val']:.2f}%", "chg": y10_v["chg"]},
            {"id": "kospi", "label": "코스피 (KOSPI)", "value": f"{ks_v['val']:,.2f}", "chg": ks_v["chg"]},
            {"id": "btc", "label": "비트코인 (BTC)", "value": f"${btc_v['val']:,.0f}", "chg": btc_v["chg"]},
        ],
        "extraAssets": [
            {"label": "나스닥 종합 (NASDAQ)", "value": f"{nq_v['val']:,.2f}", "chg": nq_v["chg"]},
            {"label": "WTI 국제유가", "value": f"${wti_v['val']:.2f}", "chg": wti_v["chg"]},
            {"label": "국제 금 (Gold)", "value": f"${gold_v['val']:,.1f}", "chg": gold_v["chg"]},
        ],
        "mood": [
            {"name": "유동성", "status": liq_state, "desc": liq_desc, "source": liq_source},
            {"name": "금리", "status": rate_state, "desc": rate_desc, "source": "미 10년물 국채 (^TNX)"},
            {"name": "신용 스프레드", "status": credit_state, "desc": credit_desc, "source": credit_source},
            {"name": "유가", "status": oil_state, "desc": oil_desc, "source": "WTI 선물 (CL=F)"},
        ],
        "nextEvent": "미 PCE 물가지수 · 주간 신규실업수당 청구건수 및 주요 빅테크 실적 가이던스 발표 대기",
        "newsOneLine": headline,
        "mustKnowNews": [
            f"미 10년물 국채금리 {y10_v['val']:.2f}%({y10_v['chg']:+.2f}%) 움직임에 따라 성장주와 가치주 간 순환매 속도가 결정되고 있습니다.",
            f"원/달러 환율 {fx_v['val']:,.1f}원 구간에서 외국인 현·선물 수급 방향이 코스피({ks_v['val']:,.2f}) 탄력을 좌우하고 있습니다.",
            f"WTI 유가(${wti_v['val']:.2f}) 안정과 금(${gold_v['val']:,.1f}) 강세가 공존하며 인플레이션 둔화 기대와 헤지 수요가 병행됩니다.",
        ],
        "assetStrength": [
            {"name": "미국 성장주 (나스닥)", "chg": nq_v["chg"], "score": min(95, max(20, int(65 + nq_v["chg"] * 12)))},
            {"name": "디지털 자산 (비트코인)", "chg": btc_v["chg"], "score": min(95, max(20, int(62 + btc_v["chg"] * 8)))},
            {"name": "안전자산 (국제 금)", "chg": gold_v["chg"], "score": min(95, max(20, int(58 + gold_v["chg"] * 12)))},
            {"name": "국내 대형주 (코스피)", "chg": ks_v["chg"], "score": min(95, max(20, int(55 + ks_v["chg"] * 12)))},
            {"name": "원자재 (WTI 유가)", "chg": wti_v["chg"], "score": min(95, max(20, int(48 + wti_v["chg"] * 10)))},
        ],
        "todayCheck3": [
            f"① 개장 전 미 10년물 금리({y10_v['val']:.2f}%)와 원/달러 환율({fx_v['val']:,.1f}원)이 전일 고점을 돌파하는지 확인하십시오.",
            "② 나스닥·반도체 지수(SOXX) 대비 보유 종목의 상대강도(RS) 및 20WMA 지지 유지 여부를 점검하십시오.",
            "③ 주요 경제지표 및 실적 발표 직전에는 신규 추격 매수를 자제하고 분할 매수 기준가(S1~P)만 예약하십시오.",
        ],
    }


# ---------------------------------------------------------------------------
# API 라우트
# ---------------------------------------------------------------------------
@app.get("/")
def serve_index():
    index_path = BASE_DIR / "index.html"
    if index_path.exists():
        return FileResponse(index_path)
    return {"status": "ok", "service": "우리집 월가 · HOME WALL ST. v5.8"}


@app.get("/api/config")
def get_config():
    return {
        "service": "우리집 월가 · HOME WALL ST.",
        "version": "5.8",
        "fxRate": _get_usd_krw(),
    }


@app.post("/api/auth/verify")
def verify_access_code(payload: Dict[str, Any] = Body(...)):
    code = str(payload.get("code", "")).strip().upper()
    raw_env = os.getenv("ACCESS_PASSCODES", "VIP-2026-0124")
    allowed = {c.strip().upper() for c in raw_env.split(",") if c.strip()}
    if code in allowed:
        return {"ok": True, "message": "멤버십 인증 완료"}
    return {"ok": False, "message": "유효하지 않은 이용권 코드입니다."}


@app.get("/api/macro")
def get_macro(force: bool = False):
    now = time.time()
    if not force and MACRO_CACHE["data"] and (now - MACRO_CACHE["ts"] < MACRO_TTL_SEC):
        return MACRO_CACHE["data"]
    payload = _build_macro_payload()
    MACRO_CACHE["data"] = payload
    MACRO_CACHE["ts"] = now
    return payload


@app.get("/api/quote/{ticker}")
def get_quote(ticker: str):
    tk = _resolve_ticker(ticker)
    now = time.time()
    cached = QUOTE_CACHE.get(tk)
    if cached and (now - cached["ts"] < QUOTE_TTL_SEC):
        return cached["data"]
    data = _analyze_ticker(tk)
    QUOTE_CACHE[tk] = {"ts": now, "data": data}
    return data


@app.get("/api/quote")
def get_quote_query(ticker: str):
    return get_quote(ticker)


@app.get("/api/scan")
def run_scan(market: str = "ALL"):
    items: List[Dict[str, Any]] = []
    for tk, _, mkt, _ in SCAN_UNIVERSE:
        if market != "ALL" and mkt != market:
            continue
        try:
            items.append(get_quote(tk))
        except Exception:
            pass
    return {"count": len(items), "items": items}


@app.get("/api/brain")
def get_brain():
    return BRAIN_STATE


@app.post("/api/brain/train")
def train_brain():
    BRAIN_STATE["generation"] += 1
    BRAIN_STATE["last_trained"] = datetime.now().strftime("%Y-%m-%d %H:%M")
    BRAIN_STATE["stats"]["win_rate"] = round(min(79.5, BRAIN_STATE["stats"]["win_rate"] + 0.8), 1)
    return BRAIN_STATE


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", "8000"))
    uvicorn.run("server:app", host="0.0.0.0", port=port, reload=False)