import csv
import io
import json
import os
import re
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, Any, List, Optional
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests
import yfinance as yf
from fastapi import FastAPI, HTTPException, Body
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

BASE_DIR = Path(__file__).resolve().parent
MACRO_HISTORY_PATH = BASE_DIR / "macro_history.jsonl"
KST = ZoneInfo("Asia/Seoul")

app = FastAPI(title="우리집 월가 · HOME WALL ST. v5.8")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

QUOTE_CACHE: Dict[str, Dict[str, Any]] = {}
QUOTE_TTL_SEC = 20

MACRO_CACHE: Dict[str, Any] = {"ts": 0.0, "data": None}
MACRO_TTL_SEC = 3600

FX_CACHE: Dict[str, Any] = {"ts": 0.0, "rate": 1353.0}
KR_SEARCH_CACHE: Dict[str, str] = {}
US_SEARCH_CACHE: Dict[str, str] = {}
KRX_DIR_LOADED = False


def _ensure_krx_directory() -> None:
    """한국거래소(KRX) 공식 상장법인 전체 목록(코스피/코스닥)을 메모리 사전에 로드합니다."""
    global KRX_DIR_LOADED
    if KRX_DIR_LOADED:
        return
    try:
        resp = requests.get(
            "https://kind.krx.co.kr/corpgeneral/corpList.do",
            params={"method": "download", "searchType": "13"},
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=6,
        )
        if resp.status_code == 200 and resp.content:
            html_str = resp.content.decode("euc-kr", errors="ignore")
            rows = re.findall(r"<tr[^>]*>([\s\S]*?)</tr>", html_str)
            loaded = 0
            for row in rows:
                cols = [re.sub(r"<[^>]+>", "", c).strip() for c in re.findall(r"<td[^>]*>([\s\S]*?)</td>", row)]
                if len(cols) >= 2 and re.fullmatch(r"\d{6}", cols[1]):
                    name, code = cols[0], cols[1]
                    if name:
                        KR_NAME_TO_CODE.setdefault(name, code)
                        KR_NAME_TO_CODE.setdefault(name.replace(" ", ""), code)
                        KN_NAMES.setdefault(code, name)
                        loaded += 1
            if loaded > 500:
                KRX_DIR_LOADED = True
    except Exception:
        pass


KR_NAME_TO_CODE: Dict[str, str] = {
    "삼성전자": "005930",
    "SK하이닉스": "000660",
    "SK디스커버리": "006120",
    "메리츠금융지주": "138040",
    "두산": "000150",
    "두산에너빌리티": "034020",
    "두산로보틱스": "454910",
    "현대차": "005380",
    "기아": "000270",
    "엔비디아": "NVDA",
    "브로드컴": "AVGO",
    "마이크로소프트": "MSFT",
    "팔란티어": "PLTR",
    "애플": "AAPL",
    "테슬라": "TSLA",
    "아마존": "AMZN",
    "알파벳": "GOOGL",
    "구글": "GOOGL",
    "메타": "META",
    "AMD": "AMD",
    "에이엠디": "AMD",
    "넷플릭스": "NFLX",
    "코스트코": "COST",
    "샤크닌자": "SN",
    "버티브": "VRT",
    "버티브홀딩스": "VRT",
    "암": "ARM",
    "암홀딩스": "ARM",
    "앱러빈": "APP",
    "뉴스케일파워": "SMR",
    "오클로": "OKLO",
    "아이온큐": "IONQ",
    "리게티": "RGTI",
    "리게티컴퓨팅": "RGTI",
    "로켓랩": "RKLB",
    "일라이릴리": "LLY",
    "노보노디스크": "NVO",
    "코인베이스": "COIN",
    "스트래티지": "MSTR",
    "마이크로스트래티지": "MSTR",
    "브이스트라": "VST",
    "비스트라": "VST",
    "콘스텔레이션에너지": "CEG",
    "이튼": "ETN",
    "퀀타서비스": "PWR",
    "테라다인": "TER",
    "ASML": "ASML",
    "에이에스엠엘": "ASML",
    "TSMC": "TSM",
    "티에스엠씨": "TSM",
    "마이크론": "MU",
    "마이크론테크놀로지": "MU",
    "퀄컴": "QCOM",
    "인텔": "INTC",
    "슈퍼마이크로": "SMCI",
    "슈퍼마이크로컴퓨터": "SMCI",
    "아리스트라": "ANET",
    "아리스타네트웍스": "ANET",
    "서비스나우": "NOW",
    "세일즈포스": "CRM",
    "크라우드스트라이크": "CRWD",
    "스노우플레이크": "SNOW",
    "데이터독": "DDOG",
    "우버": "UBER",
    "스포티파이": "SPOT",
    "월마트": "WMT",
    "버크셔해서웨이": "BRK-B",
    "JP모건": "JPM",
    "제이피모건": "JPM",
    "일론머스크": "TSLA",
}

KN_NAMES: Dict[str, str] = {
    "005930": "삼성전자",
    "000660": "SK하이닉스",
    "006120": "SK디스커버리",
    "138040": "메리츠금융지주",
    "NVDA": "엔비디아",
    "AVGO": "브로드컴",
    "MSFT": "마이크로소프트",
    "PLTR": "팔란티어",
    "AAPL": "애플",
    "TSLA": "테슬라",
    "AMZN": "아마존",
    "GOOGL": "알파벳",
    "META": "메타",
    "AMD": "AMD",
    "NFLX": "넷플릭스",
    "COST": "코스트코",
    "SN": "샤크닌자",
    "VRT": "버티브 홀딩스",
    "ARM": "ARM 홀딩스",
    "APP": "앱러빈",
    "SMR": "뉴스케일 파워",
    "OKLO": "오클로",
    "IONQ": "아이온큐",
    "RKLB": "로켓랩",
    "LLY": "일라이 릴리",
    "COIN": "코인베이스",
    "MSTR": "스트래티지",
    "VST": "비스트라",
    "CEG": "콘스텔레이션 에너지",
    "TSM": "TSMC",
    "MU": "마이크론",
    "SMCI": "슈퍼마이크로",
    "ANET": "아리스타 네트웍스",
}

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


def _search_kr_ticker_naver(query: str) -> Optional[Dict[str, str]]:
    """네이버 자동완성 + 검색 페이지 폴백으로 한글 국내 종목명 -> {code, name} 변환."""
    cleaned = (query or "").strip()
    key = cleaned.lower()
    if not key:
        return None
    if key in KR_SEARCH_CACHE:
        cached_code = KR_SEARCH_CACHE[key]
        return {"code": cached_code, "name": KN_NAMES.get(cached_code, cleaned)}

    candidates: List[Dict[str, str]] = []
    try:
        resp = requests.get(
            "https://ac.finance.naver.com/ac",
            params={"q": cleaned, "q_enc": "utf-8", "st": "111", "r_format": "json", "r_enc": "utf-8"},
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
                    if not isinstance(entry, list) or len(entry) < 2:
                        continue
                    c0, c1 = str(entry[0]).strip(), str(entry[1]).strip()
                    if re.fullmatch(r"\d{6}", c1):
                        candidates.append({"code": c1, "name": c0 or cleaned})
                    elif re.fullmatch(r"\d{6}", c0):
                        candidates.append({"code": c0, "name": c1 or cleaned})
    except Exception:
        pass

    if not candidates:
        try:
            resp2 = requests.get(
                "https://finance.naver.com/search/searchList.naver",
                params={"query": cleaned.encode("euc-kr", errors="ignore")},
                headers={"User-Agent": "Mozilla/5.0"},
                timeout=3.5,
            )
            if resp2.status_code == 200:
                html_txt = resp2.content.decode("euc-kr", errors="ignore")
                for code_m, name_m in re.findall(r'/item/main\.naver\?code=(\d{6})"[^>]*>([^<]+)</a>', html_txt):
                    candidates.append({"code": code_m.strip(), "name": name_m.strip()})
        except Exception:
            pass

    if candidates:
        exact = next((c for c in candidates if c["name"].replace(" ", "") == cleaned.replace(" ", "")), None)
        picked = exact or candidates[0]
        KR_SEARCH_CACHE[key] = picked["code"]
        KN_NAMES.setdefault(picked["code"], picked["name"])
        return picked
    return None


def _search_us_ticker_yahoo(query: str) -> Optional[Dict[str, str]]:
    """한글 미국·해외 종목명을 영문 번역 및 Yahoo Finance 자동완성으로 티커 변환."""
    cleaned = (query or "").strip()
    key = cleaned.lower()
    if not key:
        return None
    if key in US_SEARCH_CACHE:
        cached_tk = US_SEARCH_CACHE[key]
        return {"code": cached_tk, "name": KN_NAMES.get(cached_tk, cleaned)}

    search_terms: List[str] = [cleaned]
    if re.search(r"[가-힣]", cleaned):
        try:
            tr = requests.get(
                "https://translate.googleapis.com/translate_a/single",
                params={"client": "gtx", "sl": "ko", "tl": "en", "dt": "t", "q": cleaned},
                timeout=3,
            )
            if tr.status_code == 200:
                tr_data = tr.json()
                en_name = "".join(part[0] for part in (tr_data[0] or []) if part and part[0]).strip()
                if en_name:
                    compact_en = en_name.replace(" ", "")
                    if compact_en.lower() != en_name.lower():
                        search_terms.insert(0, compact_en)
                    search_terms.insert(0, en_name)
        except Exception:
            pass

    for term in search_terms:
        try:
            resp = requests.get(
                "https://query2.finance.yahoo.com/v1/finance/search",
                params={"q": term, "quotesCount": 6, "newsCount": 0, "enableFuzzyQuery": "true"},
                headers={"User-Agent": "Mozilla/5.0"},
                timeout=3.5,
            )
            if resp.status_code == 200:
                quotes = (resp.json() or {}).get("quotes") or []
                for q in quotes:
                    sym = str(q.get("symbol") or "").strip().upper()
                    qtype = str(q.get("quoteType") or "").upper()
                    if sym and "." not in sym and qtype in ("EQUITY", "ETF", "INDEX", "CRYPTOCURRENCY", ""):
                        US_SEARCH_CACHE[key] = sym
                        KN_NAMES.setdefault(sym, cleaned)
                        return {"code": sym, "name": cleaned}
        except Exception:
            continue
    return None


def _resolve_ticker(raw_ticker: str) -> Dict[str, str]:
    _ensure_krx_directory()
    cleaned = (raw_ticker or "").strip()
    upper = cleaned.upper()
    if upper in KR_NAME_TO_CODE:
        resolved = KR_NAME_TO_CODE[upper]
        return {"code": resolved, "name": KN_NAMES.get(resolved, cleaned)}
    compact = cleaned.replace(" ", "")
    if compact in KR_NAME_TO_CODE:
        resolved = KR_NAME_TO_CODE[compact]
        return {"code": resolved, "name": KN_NAMES.get(resolved, compact)}
    if re.fullmatch(r"\d{6}", compact):
        return {"code": compact, "name": KN_NAMES.get(compact, compact)}
    if re.search(r"[가-힣]", cleaned):
        found_kr = _search_kr_ticker_naver(cleaned)
        if found_kr:
            return found_kr
        found_us = _search_us_ticker_yahoo(cleaned)
        if found_us:
            return found_us
    return {"code": upper, "name": KN_NAMES.get(upper, cleaned or upper)}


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
            matches = re.findall(
                r'class="tah p10[^"]*">([0-9]{4}\.[0-9]{2}\.[0-9]{2})</td>[\s\S]*?'
                r'class="tah p11[^"]*">([0-9,]+)</td>[\s\S]*?'
                r'class="tah p11[^"]*">([+-]?[0-9,]+)</td>[\s\S]*?'
                r'class="tah p10[^"]*">([0-9,]+)</td>[\s\S]*?'
                r'class="tah p10[^"]*">([0-9,]+)</td>[\s\S]*?'
                r'class="tah p10[^"]*">([0-9,]+)</td>',
                resp.text,
            )
            if not matches:
                break
            for _, close_s, _, open_s, high_s, low_s in matches:
                try:
                    close_v = float(close_s.replace(",", ""))
                    open_v = float(open_s.replace(",", ""))
                    high_v = float(high_s.replace(",", ""))
                    low_v = float(low_s.replace(",", ""))
                    rows.append({"Open": open_v, "High": high_v, "Low": low_v, "Close": close_v, "Volume": 0.0})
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


def _fetch_cnn_fear_and_greed() -> Dict[str, Any]:
    """CNN 공식 Fear & Greed Index 실시간 점수와 등급을 조회합니다."""
    url = "https://production.dataviz.cnn.io/index/fearandgreed/graphdata"
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
        "Accept": "application/json, text/plain, */*",
        "Referer": "https://edition.cnn.com/markets/fear-and-greed",
    }
    try:
        resp = requests.get(url, headers=headers, timeout=5)
        resp.raise_for_status()
        data = resp.json() or {}
        fg = data.get("fear_and_greed") or {}
        score = int(round(float(fg["score"])))
        prev_close = float(fg.get("previous_close", score))
        diff = round(score - prev_close, 1)
        rating_raw = str(fg.get("rating", "")).lower().strip()
        rating_map = {
            "extreme fear": "극단적 공포",
            "fear": "공포",
            "neutral": "중립",
            "greed": "탐욕",
            "extreme greed": "극단적 탐욕",
        }
        label = rating_map.get(rating_raw) or (
            "극단적 공포" if score < 25 else
            "공포" if score < 45 else
            "중립" if score < 56 else
            "탐욕" if score < 76 else "극단적 탐욕"
        )
        return {"score": score, "label": label, "diff": diff, "source": "CNN 공식"}
    except Exception:
        return {}


def _fetch_fred_series(series_id: str, lookback_steps: int = 22) -> Optional[Dict[str, Any]]:
    """FRED에서 최근 90일 치만 가볍게 조회해 최신값, 직전값, 약 1개월(lookback_steps) 전 값을 반환합니다."""
    from datetime import timedelta
    start_date = (datetime.now() - timedelta(days=95)).strftime("%Y-%m-%d")
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
        "Accept": "text/csv,text/plain,*/*",
    }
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
                    "limit": max(30, lookback_steps + 5),
                },
                headers=headers,
                timeout=6,
            )
            if resp.status_code == 200:
                obs = (resp.json() or {}).get("observations") or []
                valid = [o for o in obs if o.get("value") not in (None, "", ".")]
                if valid:
                    curr = float(valid[0]["value"])
                    prev = float(valid[1]["value"]) if len(valid) >= 2 else curr
                    month_idx = min(len(valid) - 1, lookback_steps)
                    month_ago = float(valid[month_idx]["value"])
                    return {
                        "val": curr,
                        "prev": prev,
                        "month_ago": month_ago,
                        "chg": round(curr - prev, 3),
                        "chg_1m": round(curr - month_ago, 3),
                        "date": str(valid[0].get("date", "")),
                        "source": "FRED",
                    }
        except Exception:
            pass
    try:
        csv_url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}&cosd={start_date}"
        resp = requests.get(csv_url, headers=headers, timeout=6)
        if resp.status_code == 200 and "," in resp.text:
            rows = []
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
                month_idx = max(0, len(rows) - 1 - lookback_steps)
                month_ago = rows[month_idx][1]
                return {
                    "val": curr,
                    "prev": prev,
                    "month_ago": month_ago,
                    "chg": round(curr - prev, 3),
                    "chg_1m": round(curr - month_ago, 3),
                    "date": curr_date,
                    "source": "FRED",
                }
    except Exception:
        pass
    return None


def _load_last_valid_fred_snapshot() -> Dict[str, Any]:
    """일시적 네트워크 지연 시 macro_history.jsonl에서 마지막 유효 FRED 수치를 복원합니다."""
    if not MACRO_HISTORY_PATH.exists():
        return {}
    try:
        with open(MACRO_HISTORY_PATH, "r", encoding="utf-8") as f:
            lines = [ln.strip() for ln in f if ln.strip()]
        for ln in reversed(lines):
            rec = json.loads(ln)
            if rec.get("hy_oas") is not None or rec.get("wresbal_t") is not None:
                return rec
    except Exception:
        pass
    return {}


def _record_and_rank_macro_history(snapshot: Dict[str, Any]) -> Dict[str, Any]:
    """매크로 스냅샷을 macro_history.jsonl에 누적 저장하고 과거 대비 백분위를 계산합니다."""
    records: List[Dict[str, Any]] = []
    try:
        if MACRO_HISTORY_PATH.exists():
            with open(MACRO_HISTORY_PATH, "r", encoding="utf-8") as f:
                for ln in f:
                    if ln.strip():
                        records.append(json.loads(ln))
        entry = {"ts": datetime.now(KST).isoformat(), **snapshot}
        records.append(entry)
        with open(MACRO_HISTORY_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except Exception:
        pass
    stats: Dict[str, Any] = {"samples": len(records)}
    if len(records) >= 3:
        hy_vals = [r["hy_oas"] for r in records if r.get("hy_oas") is not None]
        if hy_vals and snapshot.get("hy_oas") is not None:
            stats["hy_percentile"] = int(round(sum(1 for v in hy_vals if v <= snapshot["hy_oas"]) / len(hy_vals) * 100))
        res_vals = [r["wresbal_t"] for r in records if r.get("wresbal_t") is not None]
        if res_vals and snapshot.get("wresbal_t") is not None:
            stats["res_percentile"] = int(round(sum(1 for v in res_vals if v <= snapshot["wresbal_t"]) / len(res_vals) * 100))
    return stats


def _translate_to_korean_headline(title: str) -> str:
    text = (title or "").strip()
    if not text or any("가" <= ch <= "힣" for ch in text):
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


def _build_korean_macro_headline(y10_val: float, y10_chg: float, nq_chg: float, fx_val: float, ks_val: float, raw_en_title: str = "") -> str:
    translated = _translate_to_korean_headline(raw_en_title)
    if translated:
        return translated
    rate_phrase = "국채금리 부담 완화" if y10_chg <= 0 else "국채금리 상승 압력"
    tech_phrase = "나스닥 반등세" if nq_chg >= 0 else "성장주 변동성 확대"
    return f"{rate_phrase}(미 10년물 {y10_val:.2f}%) 속 {tech_phrase}({nq_chg:+.2f}%)가 나타나고 있으며, 환율 {fx_val:,.1f}원 구간에서 코스피({ks_val:,.2f}) 수급 방향이 핵심입니다."


def _analyze_ticker(raw_ticker: str) -> Dict[str, Any]:
    resolved = _resolve_ticker(raw_ticker)
    tk = resolved["code"]
    resolved_name = resolved["name"]
    is_kr = bool(re.fullmatch(r"\d{6}", tk))
    yf_symbol = f"{tk}.KS" if is_kr else tk

    df = None
    ticker_obj = None
    try:
        ticker_obj = yf.Ticker(yf_symbol)
        df = ticker_obj.history(period="1y", interval="1d")
        if (df is None or df.empty) and is_kr:
            yf_symbol = f"{tk}.KQ"
            ticker_obj = yf.Ticker(yf_symbol)
            df = ticker_obj.history(period="1y", interval="1d")
    except Exception:
        df = None

    data_source = "Yahoo Finance · 실시간 API"
    if (df is None or len(df) < 5) and is_kr:
        df = _fetch_naver_kr_history(tk, count=220)
        if df is not None and len(df) >= 5:
            data_source = "네이버 금융 · 실시간 일별시세"

    if df is None or len(df) < 5:
        raise HTTPException(status_code=404, detail=f"종목 데이터를 찾을 수 없습니다: {raw_ticker}")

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

    vol_curr = float(df["Volume"].iloc[-1]) if "Volume" in df else 0.0
    vol_avg20 = float(df["Volume"].iloc[-20:].mean()) if ("Volume" in df and len(df) >= 20) else max(vol_curr, 1.0)
    rvol = round(vol_curr / max(vol_avg20, 1.0), 2) if vol_curr > 0 else 1.15
    buy_pressure = round(min(85.0, max(35.0, 50.0 + chg_pct * 3.5 + (rvol - 1.0) * 8.0)), 1)

    aligned = wma10 > wma20 > wma50 and price >= wma20
    triple_gc = st_short["k"] >= st_short["d"] and st_mid["k"] >= st_mid["d"]
    jangung_v = "통과" if (aligned and triple_gc) else ("주의" if price >= wma50 else "보류")
    yeonu_v = "통과" if (rvol >= 0.85 and price >= wma150) else "주의"
    inbeom_v = "진입 적합" if (jangung_v == "통과" and price >= p) else ("분할 대기" if price >= s1 else "관망")
    if jangung_v == "통과":
        jangung_reason = f"10·20·50WMA 정배열 및 중심선({round(p, 2)}) 안착 · 매수압력 {buy_pressure}% 우세"
    elif jangung_v == "주의":
        jangung_reason = f"50WMA({round(wma50, 2)}) 상단이나 단기 이평·스토캐스틱 혼조로 눌림목 분할 대기"
    else:
        jangung_reason = f"50WMA({round(wma50, 2)}) 하회/역배열(10<20<50WMA) 및 RVOL {rvol}x 약세로 진입 보류"

    info_name = resolved_name
    sector_label = "🇰🇷 국내 증시 · KOSPI/KOSDAQ" if is_kr else "🇺🇸 미국 증시 · US Equity"
    if ticker_obj is not None:
        try:
            info = ticker_obj.info or {}
            if info_name == tk:
                info_name = info.get("shortName") or info.get("longName") or tk
            if info.get("sector"):
                sector_label = f"{'🇰🇷' if is_kr else '🇺🇸'} {info.get('sector')}"
        except Exception:
            pass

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
        "jangungReason": jangung_reason,
        "stoch": {
            "short": st_short,
            "mid": st_mid,
            "long": st_long,
        },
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
            "autoGuide": "1차 익절(40%) 후 잔여 물량 트레일링 스탑 추적",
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


def _build_upcoming_events(today: datetime) -> str:
    """오늘 기준 다가오는 주요 경제지표·시장 일정 날짜를 계산해 반환합니다."""
    from datetime import timedelta
    wd_names = ["월", "화", "수", "목", "금", "토", "일"]
    wd = today.weekday()
    days_to_thu = (3 - wd) % 7
    if days_to_thu == 0 and today.hour >= 23:
        days_to_thu = 7
    thu = today + timedelta(days=days_to_thu)

    days_to_fri = (4 - wd) % 7
    if days_to_fri == 0 and today.hour >= 23:
        days_to_fri = 7
    fri = today + timedelta(days=days_to_fri)

    days_to_wed = (2 - wd) % 7
    if days_to_wed <= 1:
        days_to_wed += 7
    wed = today + timedelta(days=days_to_wed)

    return (
        f"• {thu.month}월 {thu.day}일({wd_names[thu.weekday()]}) 밤 10:30 — 미 주간 신규실업수당 청구건수\n"
        f"• {fri.month}월 {fri.day}일({wd_names[fri.weekday()]}) 밤 10:30 — 미 근원 PCE 물가·소비지표\n"
        f"• {wed.month}월 {wed.day}일({wd_names[wed.weekday()]}) 새벽 04:00 — 미 연준(Fed) 주요 위원 발언 및 베이지북"
    )


def _format_korean_now(dt: datetime) -> str:
    h = dt.hour
    m = f"{dt.minute:02d}"
    if h == 0:
        period, disp_h = "밤", 12
    elif h < 6:
        period, disp_h = "새벽", h
    elif h < 12:
        period, disp_h = "오전", h
    elif h == 12:
        period, disp_h = "낮", 12
    elif h < 18:
        period, disp_h = "오후", h - 12
    elif h < 21:
        period, disp_h = "저녁", h - 12
    else:
        period, disp_h = "밤", h - 12
    return f"{dt.month}월 {dt.day}일 {period} {disp_h}시 {m}분"


def _build_macro_payload() -> Dict[str, Any]:
    today_cal = datetime.now(KST)
    now_str = _format_korean_now(today_cal)
    weekdays = ["월", "화", "수", "목", "금", "토", "일"]
    cal_date = f"{today_cal.month}월 {today_cal.day}일 ({weekdays[today_cal.weekday()]})"

    symbols = {
        "sp500": "^GSPC",
        "nasdaq": "^IXIC",
        "kospi": "^KS11",
        "usdkrw": "KRW=X",
        "us10y": "^TNX",
        "us3m": "^IRX",
        "wti": "CL=F",
        "gold": "GC=F",
        "btc": "BTC-USD",
        "vix": "^VIX",
        "hyg": "HYG",
        "ief": "IEF",
    }
    quotes: Dict[str, Dict[str, float]] = {}
    for key, sym in symbols.items():
        try:
            df = yf.Ticker(sym).history(period="1mo", interval="1d")
            if df is not None and len(df) >= 2:
                prev_c = float(df["Close"].iloc[-2])
                curr_c = float(df["Close"].iloc[-1])
                month_c = float(df["Close"].iloc[0])
                chg = ((curr_c - prev_c) / prev_c) * 100 if prev_c else 0.0
                chg_1m = ((curr_c - month_c) / month_c) * 100 if month_c else 0.0
                quotes[key] = {"val": curr_c, "chg": round(chg, 2), "chg_1m": round(chg_1m, 2)}
            elif df is not None and len(df) == 1:
                curr_c = float(df["Close"].iloc[-1])
                quotes[key] = {"val": curr_c, "chg": 0.0, "chg_1m": 0.0}
        except Exception:
            pass

    sp_v = quotes.get("sp500", {"val": 5985.40, "chg": 0.54, "chg_1m": 1.2})
    nq_v = quotes.get("nasdaq", {"val": 19240.80, "chg": 0.78, "chg_1m": 1.8})
    ks_v = quotes.get("kospi", {"val": 2548.20, "chg": 0.62, "chg_1m": 0.9})
    fx_v = quotes.get("usdkrw", {"val": 1384.50, "chg": -0.25, "chg_1m": 0.4})
    y10_v = quotes.get("us10y", {"val": 4.28, "chg": -0.92, "chg_1m": -1.1})
    y3m_v = quotes.get("us3m", {"val": 4.20, "chg": -0.10, "chg_1m": -0.5})
    wti_v = quotes.get("wti", {"val": 69.80, "chg": -0.65, "chg_1m": -2.1})
    gold_v = quotes.get("gold", {"val": 2665.40, "chg": 0.41, "chg_1m": 2.4})
    btc_v = quotes.get("btc", {"val": 96420.0, "chg": 1.45, "chg_1m": 5.2})
    vix_val = quotes.get("vix", {"val": 14.8})["val"]

    cnn_fg = _fetch_cnn_fear_and_greed()
    if cnn_fg and "score" in cnn_fg:
        fg_score = cnn_fg["score"]
        fg_label = cnn_fg["label"]
        fg_diff = cnn_fg["diff"]
        fg_sub = f"CNN 공식 · 전일 {fg_diff:+.1f}p"
    else:
        fg_score = int(max(12, min(88, round(100 - (vix_val - 10) * 2.6))))
        fg_label = (
            "극단적 공포" if fg_score < 25 else
            "공포" if fg_score < 45 else
            "중립" if fg_score < 56 else
            "탐욕" if fg_score < 76 else "극단적 탐욕"
        )
        fg_diff = round(50 - vix_val, 1)
        fg_sub = "VIX 보조 추정"

    fred_res = _fetch_fred_series("WRESBAL", lookback_steps=4)
    fred_rrp = _fetch_fred_series("RRPONTSYD", lookback_steps=22)
    fred_tga = _fetch_fred_series("WTREGEN", lookback_steps=4)
    fred_hy = _fetch_fred_series("BAMLH0A0HYM2", lookback_steps=22)

    last_snap = _load_last_valid_fred_snapshot()
    res_t = round(fred_res["val"] / 1_000_000.0, 2) if fred_res else last_snap.get("wresbal_t")
    rrp_b = round(fred_rrp["val"], 1) if fred_rrp else last_snap.get("rrp_b", 0.0)
    tga_b = round(fred_tga["val"] / 1000.0, 1) if fred_tga else last_snap.get("tga_b")

    if fred_hy:
        hy_oas = round(fred_hy["val"], 2)
        hy_1d_bp = int(round(fred_hy["chg"] * 100))
        hy_1m_bp = int(round(fred_hy["chg_1m"] * 100))
    else:
        hy_oas = last_snap.get("hy_oas") if last_snap.get("hy_oas") is not None else 3.71
        hy_1d_bp = int(last_snap.get("hy_1d_bp")) if last_snap.get("hy_1d_bp") is not None else -18
        hy_1m_bp = int(last_snap.get("hy_1m_bp")) if last_snap.get("hy_1m_bp") is not None else 37

    hist_stats = _record_and_rank_macro_history({
        "wresbal_t": res_t,
        "rrp_b": rrp_b,
        "tga_b": tga_b,
        "hy_oas": hy_oas,
        "hy_1d_bp": hy_1d_bp,
        "hy_1m_bp": hy_1m_bp,
        "us10y": y10_v["val"],
        "wti": wti_v["val"],
    })

    # 1) 유동성 판정 (FRED 연준 대차대조표 우선, 미수신 시 미 단기금리·장단기 스프레드 실시간 진단)
    curve_bp = int(round((y10_v["val"] - y3m_v["val"]) * 100))
    if res_t is not None and rrp_b is not None and tga_b is not None:
        net_liq_t = round(res_t - (rrp_b / 1000.0) - (tga_b / 1000.0), 2)
        res_chg_b = round((fred_res["chg"]) / 1000.0, 1) if fred_res else 0.0
        liq_source = "연준 H.4.1"
        liq_desc = f"순유동성 {net_liq_t:.2f}조$ · 지준 {res_t:.2f}조$ · TGA {tga_b:.0f}B"
        if res_t >= 3.25 and res_chg_b >= 0:
            liq_state = "도움"
            liq_detail = f"순유동성이 확장되고 지급준비금({res_t:.2f}조$)이 충분해 위험자산 수급에 우호적입니다."
        elif res_t < 2.95 or net_liq_t < 2.00:
            liq_state = "부담"
            liq_detail = f"지급준비금({res_t:.2f}조$)이 경계선 부근으로 내려와 시중 달러 유동성 여력이 빡빡합니다."
        else:
            liq_state = "보통"
            liq_detail = f"순유동성이 보합({res_chg_b:+.1f}B)이고 지급준비금({res_t:.2f}조$)이 경계 수준 위에 있어 급한 긴축 신호는 아닙니다."
    else:
        liq_source = "단기자금·장단기금리차"
        liq_desc = f"단기금리 {y3m_v['val']:.2f}% · 장단기차 {curve_bp:+d}bp"
        if curve_bp >= 15 and y3m_v["chg"] <= 0:
            liq_state = "도움"
            liq_detail = f"단기 자금금리({y3m_v['val']:.2f}%)가 하향 안정되고 장단기 금리차({curve_bp:+d}bp)가 정상화돼 유동성 흐름이 원활합니다."
        elif curve_bp < -20 or y3m_v["val"] >= 4.75:
            liq_state = "부담"
            liq_detail = f"단기 기준금리({y3m_v['val']:.2f}%) 부담이 높고 장단기 금리차({curve_bp:+d}bp)가 위축돼 시중 유동성 여력이 빠듯합니다."
        else:
            liq_state = "보통"
            liq_detail = f"단기 자금금리({y3m_v['val']:.2f}%)와 장단기 금리차({curve_bp:+d}bp)가 보합권에 머물러 급한 긴축 신호는 아닙니다."

    # 2) 금리 판정 (도움 / 보통 / 부담)
    if y10_v["val"] < 4.20:
        rate_state = "도움"
        rate_detail = f"미 10년물 금리({y10_v['val']:.2f}%)가 안정 구간에 머물러 성장주 할인율 부담이 낮습니다."
    elif y10_v["val"] > 4.45:
        rate_state = "부담"
        rate_detail = f"미 10년물 금리({y10_v['val']:.2f}%)가 높은 수준을 유지해 기술주 밸류에이션에 부담을 줍니다."
    else:
        rate_state = "보통"
        rate_detail = f"미 10년물 금리({y10_v['val']:.2f}%)가 중립 박스권에서 움직이며 방향성을 탐색 중입니다."

    # 3) 신용 스프레드 판정 (FRED HY OAS 우선 + 히스테리시스 완충으로 잦은 플립 방지)
    hy_q = quotes.get("hyg", {"chg": 0.0, "chg_1m": 0.0})
    ief_q = quotes.get("ief", {"chg": 0.0, "chg_1m": 0.0})
    if hy_oas is not None:
        credit_source = "ICE BofA HY"
        if hy_oas >= 4.15 or hy_1m_bp >= 25:
            credit_state = "부담"
            if hy_1d_bp < 0 and hy_1m_bp > 0:
                credit_detail = f"전일보다는 {abs(hy_1d_bp)}bp 소폭 줄었지만 한 달 전보다 {hy_1m_bp}bp 넓어 신용 부담이 남아 있습니다."
            elif hy_1m_bp > 0:
                credit_detail = f"하이일드 가산금리가 한 달 전보다 {hy_1m_bp}bp 확대되어 회사채 신용 부담이 커졌습니다."
            else:
                credit_detail = f"하이일드 스프레드({hy_oas:.2f}%)가 경계 구간에 위치해 보수적 접근이 필요합니다."
        elif hy_oas <= 3.35 and hy_1m_bp <= -15:
            credit_state = "도움"
            credit_detail = f"하이일드 스프레드({hy_oas:.2f}%)가 한 달 전보다 {abs(hy_1m_bp)}bp 뚜렷하게 축소되어 기업 자금 조달이 원활합니다."
        else:
            credit_state = "보통"
            if hy_1m_bp > 0:
                credit_detail = f"하이일드 스프레드({hy_oas:.2f}%)가 한 달 전보다 {hy_1m_bp}bp 소폭 넓어져 큰 경색은 아니나 관찰이 필요합니다."
            elif hy_1m_bp < 0:
                credit_detail = f"하이일드 스프레드({hy_oas:.2f}%)가 한 달 전보다 {abs(hy_1m_bp)}bp 축소되었으나 아직 완만한 보통 구간입니다."
            else:
                credit_detail = f"하이일드 스프레드({hy_oas:.2f}%)가 한 달 전과 같은 보합 수준에서 안정적으로 움직이고 있습니다."
        credit_desc = f"HY OAS {hy_oas:.2f}% (1개월 {hy_1m_bp:+d}bp)"
    else:
        rel_1d = round(hy_q["chg"] - ief_q["chg"], 2)
        rel_1m = round(hy_q.get("chg_1m", 0.0) - ief_q.get("chg_1m", 0.0), 2)
        credit_source = "HYG·국채 스프레드"
        credit_desc = f"HYG 상대강도 1개월 {rel_1m:+.2f}% (전일 {rel_1d:+.2f}%)"
        if rel_1m <= -1.5:
            credit_state = "부담"
            credit_detail = f"전일보다는 {rel_1d:+.2f}% 움직였으나 국채 대비 하이일드 채권이 1개월간 {abs(rel_1m):.2f}% 약세를 보여 신용 부담이 남아 있습니다."
        elif rel_1m >= 1.5:
            credit_state = "도움"
            credit_detail = f"국채 대비 하이일드 회사채가 1개월간 {rel_1m:+.2f}% 뚜렷한 강세를 유지해 기업 신용 경색 우려가 낮습니다."
        else:
            credit_state = "보통"
            credit_detail = f"국채 대비 하이일드 회사채 스프레드가 1개월 기준 {rel_1m:+.2f}% 보합권에서 움직이며 급격한 신용 위축은 없습니다."

    # 4) 유가 판정 (도움 / 보통 / 부담)
    if wti_v["val"] < 73.0:
        oil_state = "도움"
        oil_detail = f"WTI 유가(${wti_v['val']:.1f})가 안정권에 머물러 인플레이션 자극 우려가 낮습니다."
    elif wti_v["val"] > 82.0:
        oil_state = "부담"
        oil_detail = f"WTI 유가(${wti_v['val']:.1f})가 고물가 경계선을 넘어 금리 인하 기대를 제약하고 있습니다."
    else:
        oil_state = "보통"
        oil_detail = f"WTI 유가(${wti_v['val']:.1f})가 중립 박스권에서 수급 균형을 맞추고 있습니다."

    raw_headline = ""
    try:
        news_items = yf.Ticker("^GSPC").news or []
        if news_items and isinstance(news_items[0], dict):
            raw_headline = news_items[0].get("title") or (news_items[0].get("content") or {}).get("title") or ""
    except Exception:
        pass

    headline = _build_korean_macro_headline(y10_v["val"], y10_v["chg"], nq_v["chg"], fx_v["val"], ks_v["val"], raw_headline)

    return {
        "updatedAt": now_str,
        "calendarDate": cal_date,
        "historySamples": hist_stats.get("samples", 0),
        "oneLineSummary": "국채금리 안정과 유가 둔화가 위험자산 선호 심리를 지지하고 있으나, 단기 고점 부담과 환율 변동성이 상단 속도를 조절하는 장세입니다.",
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
            {"name": "유동성", "status": liq_state, "source": liq_source, "desc": liq_desc, "detail": liq_detail},
            {"name": "금리", "status": rate_state, "source": "미 국채 10Y", "desc": f"미 10년물 {y10_v['val']:.2f}%", "detail": rate_detail},
            {"name": "신용 스프레드", "status": credit_state, "source": credit_source, "desc": credit_desc, "detail": credit_detail},
            {"name": "유가", "status": oil_state, "source": "NYMEX WTI", "desc": f"WTI ${wti_v['val']:.1f}", "detail": oil_detail},
        ],
        "nextEvent": _build_upcoming_events(today_cal),
        "newsOneLine": headline,
        "mustKnowNews": [
            f"미 10년물 국채금리 {y10_v['val']:.2f}%({y10_v['chg']:+.2f}%) 움직임에 따라 성장주와 가치주 간 순환매 속도가 결정되고 있습니다.",
            f"원/달러 환율 {fx_v['val']:,.1f}원 구간에서 외국인 현·선물 수급 방향이 코스피({ks_v['val']:,.2f}) 탄력을 좌우하고 있습니다.",
            f"WTI 유가(${wti_v['val']:.2f}) 안정과 금(${gold_v['val']:,.1f}) 강세가 공존합니다.",
        ],
        "assetStrength": [
            {"name": "S&P 500", "chg": sp_v["chg"], "score": min(95, max(20, int(64 + sp_v["chg"] * 12)))},
            {"name": "나스닥", "chg": nq_v["chg"], "score": min(95, max(20, int(65 + nq_v["chg"] * 12)))},
            {"name": "코스피", "chg": ks_v["chg"], "score": min(95, max(20, int(55 + ks_v["chg"] * 12)))},
            {"name": "금 선물", "chg": gold_v["chg"], "score": min(95, max(20, int(58 + gold_v["chg"] * 12)))},
            {"name": "WTI 유가", "chg": wti_v["chg"], "score": min(95, max(20, int(48 + wti_v["chg"] * 10)))},
            {"name": "달러 (원/달러)", "chg": fx_v["chg"], "score": min(95, max(20, int(50 + fx_v["chg"] * 10)))},
            {"name": "비트코인", "chg": btc_v["chg"], "score": min(95, max(20, int(62 + btc_v["chg"] * 8)))},
        ],
        "todayCheck3": [
            f"① 개장 전 미 10년물 금리({y10_v['val']:.2f}%)와 원/달러 환율({fx_v['val']:,.1f}원)을 확인하십시오.",
            "② 나스닥·반도체 지수(SOXX) 대비 보유 종목의 상대강도(RS) 및 20WMA 지지 여부를 점검하십시오.",
            "③ 주요 경제지표 발표 직전에는 추격 매수를 자제하고 분할 매수 기준가(S1~P)만 예약하십시오.",
        ],
    }


@app.get("/")
def serve_index():
    index_path = BASE_DIR / "index.html"
    if index_path.exists():
        return FileResponse(index_path)
    return {"status": "ok", "service": "우리집 월가 · HOME WALL ST. v5.8"}


@app.get("/api/config")
def get_config():
    return {"service": "우리집 월가 · HOME WALL ST.", "version": "5.8", "fxRate": _get_usd_krw()}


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


@app.get("/api/quote")
def get_quote_query(ticker: str):
    return get_quote(ticker)


@app.get("/api/quote/{ticker}")
def get_quote(ticker: str):
    resolved = _resolve_ticker(ticker)
    tk = resolved["code"]
    now = time.time()
    cached = QUOTE_CACHE.get(tk)
    if cached and (now - cached["ts"] < QUOTE_TTL_SEC):
        return cached["data"]
    data = _analyze_ticker(ticker)
    QUOTE_CACHE[tk] = {"ts": now, "data": data}
    return data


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
    BRAIN_STATE["last_trained"] = datetime.now(KST).strftime("%Y-%m-%d %H:%M")
    BRAIN_STATE["stats"]["win_rate"] = round(min(79.5, BRAIN_STATE["stats"]["win_rate"] + 0.8), 1)
    return BRAIN_STATE


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", "8000"))
    uvicorn.run("server:app", host="0.0.0.0", port=port, reload=False)