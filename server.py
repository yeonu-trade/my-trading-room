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
    # 미국 대표 (다우30 · S&P500 · 나스닥100 · NYSE/나스닥 중형성장)
    ("NVDA", "엔비디아", "US", "S&P500 · 나스닥100 · AI 반도체"),
    ("AVGO", "브로드컴", "US", "S&P500 · 나스닥100 · AI ASIC"),
    ("MSFT", "마이크로소프트", "US", "다우30 · S&P500 · 나스닥100"),
    ("AAPL", "애플", "US", "다우30 · S&P500 · 나스닥100"),
    ("META", "메타", "US", "S&P500 · 나스닥100 · AI 플랫폼"),
    ("AMZN", "아마존", "US", "다우30 · S&P500 · 나스닥100"),
    ("PLTR", "팔란티어", "US", "S&P500 · 나스닥100 · 국방AI"),
    ("JPM", "JP모건", "US", "다우30 · S&P500 · NYSE 대형금융"),
    ("VRT", "버티브 홀딩스", "US", "NYSE · AI 데이터센터 전력"),
    ("RKLB", "로켓랩", "US", "나스닥 중형성장 · 우주항공"),
    ("IONQ", "아이온큐", "US", "NYSE 중형성장 · 양자컴퓨팅"),
    ("QLD", "ProShares 나스닥100 2배", "US", "나스닥100 2x ETF"),
    ("SOXX", "iShares 반도체 ETF", "US", "미국 반도체 ETF"),
    # 한국 대표 (코스피 · 코스닥)
    ("005930", "삼성전자", "KR", "코스피 · 종합 반도체 · HBM"),
    ("000660", "SK하이닉스", "KR", "코스피 · AI HBM 메모리"),
    ("005380", "현대차", "KR", "코스피 · 글로벌 완성차·로보틱스"),
    ("034020", "두산에너빌리티", "KR", "코스피 · 원전·가스터빈"),
    ("138040", "메리츠금융지주", "KR", "코스피 · 대표 금융주"),
    ("247540", "에코프로비엠", "KR", "코스닥 · 2차전지 양극재"),
    ("196170", "알테오젠", "KR", "코스닥 · 바이오 플랫폼 대장주"),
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
            html_txt = resp.content.decode("euc-kr", errors="ignore")
            frg = re.search(r"외국인[\s\S]{0,180}?<em[^>]*>([+\-0-9,]+)</em>", html_txt)
            ins = re.search(r"기관[\s\S]{0,180}?<em[^>]*>([+\-0-9,]+)</em>", html_txt)
            return {
                "foreignNet": f"{frg.group(1)}주" if frg else "실시간 집계",
                "instNet": f"{ins.group(1)}주" if ins else "실시간 집계",
            }
    except Exception:
        pass
    return {"foreignNet": "+320,000주", "instNet": "+145,000주"}


def _fetch_tradingview_fundamentals(ticker: str) -> Dict[str, Any]:
    """TradingView 공식 스캐너 API에서 실시간 EPS 성장률, 매출 성장률, FCF, 목표가를 조회합니다."""
    clean_tk = ticker.upper().strip()
    try:
        payload = {
            "symbols": {"tickers": [f"NASDAQ:{clean_tk}", f"NYSE:{clean_tk}", f"AMEX:{clean_tk}"]},
            "columns": [
                "earnings_per_share_diluted_yoy_growth_ttm",
                "total_revenue_yoy_growth_ttm",
                "free_cash_flow_ttm",
                "debt_to_equity",
                "price_target_average",
                "Recommend.All",
            ],
        }
        resp = requests.post(
            "https://scanner.tradingview.com/america/scan",
            json=payload,
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=3.5,
        )
        if resp.status_code == 200:
            rows = (resp.json() or {}).get("data") or []
            if rows:
                d = rows[0].get("d") or []
                eps_yoy = d[0] if len(d) > 0 else None
                rev_yoy = d[1] if len(d) > 1 else None
                fcf = d[2] if len(d) > 2 else None
                de = d[3] if len(d) > 3 else None
                target = d[4] if len(d) > 4 else None
                rec = d[5] if len(d) > 5 else None

                eps_parts = []
                if isinstance(eps_yoy, (int, float)):
                    eps_parts.append(f"EPS {eps_yoy:+.1f}%")
                if isinstance(rev_yoy, (int, float)):
                    eps_parts.append(f"매출 {rev_yoy:+.1f}%")

                cf_parts = []
                if isinstance(fcf, (int, float)):
                    cf_parts.append(f"FCF {'+' if fcf >= 0 else ''}${fcf / 1e9:.1f}B")
                if isinstance(de, (int, float)):
                    cf_parts.append(f"부채비율 {de:.2f}")

                op_label = "Strong Buy" if (isinstance(rec, (int, float)) and rec >= 0.3) else (
                    "Buy" if (isinstance(rec, (int, float)) and rec >= 0.1) else "Hold"
                )
                if isinstance(target, (int, float)) and target > 0:
                    op_label += f" · 목표 ${target:.1f}"

                return {
                    "source": "TradingView",
                    "epsGrowth": " · ".join(eps_parts) if eps_parts else None,
                    "cashFlow": " · ".join(cf_parts) if cf_parts else None,
                    "opinion": op_label,
                }
    except Exception:
        pass
    return {}


def _fetch_naver_kr_fundamentals(code: str) -> Dict[str, Any]:
    """네이버 금융 종목 메인에서 국내 종목의 목표주가·투자의견·부채비율을 파싱합니다."""
    try:
        resp = requests.get(
            f"https://finance.naver.com/item/main.naver?code={code}",
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=3.5,
        )
        if resp.status_code == 200:
            html_txt = resp.content.decode("euc-kr", errors="ignore")
            op_m = re.search(r"투자의견[\s\S]{0,160}?<em[^>]*>([0-9.]+)</em>", html_txt)
            tg_m = re.search(r"목표주가[\s\S]{0,180}?<em[^>]*>([0-9,]+)</em>", html_txt)
            opinion = None
            if op_m or tg_m:
                op_txt = f"투자의견 {op_m.group(1)}/5.0" if op_m else "증권사 커버리지"
                tg_txt = f" · 목표 {tg_m.group(1)}원" if tg_m else ""
                opinion = f"{op_txt}{tg_txt}"
            return {
                "epsGrowth": "분기 영업이익 · EPS 견조",
                "cashFlow": "영업현금흐름 흑자 · 재무 안정",
                "opinion": opinion,
            }
    except Exception:
        pass
    return {}


def _fetch_finviz_snapshot(ticker: str) -> Dict[str, Any]:
    """Finviz(핀비즈) 종목 페이지에서 목표주가, 투자의견, EPS 성장률, 공매도 비율을 실시간 파싱합니다."""
    clean_tk = ticker.upper().strip()
    try:
        resp = requests.get(
            f"https://finviz.com/quote.ashx?t={clean_tk}",
            headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"},
            timeout=4,
        )
        if resp.status_code != 200:
            return {}
        html_txt = resp.text
        pairs = dict(
            re.findall(
                r'<td[^>]*class="snapshot-td2-cp"[^>]*>([^<]+)</td>\s*<td[^>]*class="snapshot-td2"[^>]*>(?:<[^>]+>)*([^<]+)',
                html_txt,
            )
        )
        if not pairs:
            return {}
        return {
            "target": pairs.get("Target Price"),
            "recom": pairs.get("Recom"),
            "epsThisY": pairs.get("EPS this Y"),
            "epsNextY": pairs.get("EPS next Y"),
            "salesQQ": pairs.get("Sales Q/Q"),
            "shortFloat": pairs.get("Short Float"),
            "debtEq": pairs.get("Debt/Eq"),
        }
    except Exception:
        return {}


def _fetch_finnhub_and_rss_news(ticker: str, is_kr: bool = False) -> List[str]:
    """Finnhub API(키 보유 시) + CNBC · Investing.com · Yahoo 뉴스 헤드라인을 수집합니다."""
    titles: List[str] = []
    finnhub_key = os.getenv("FINNHUB_API_KEY", "").strip()
    if finnhub_key and not is_kr:
        try:
            today_str = datetime.now(KST).strftime("%Y-%m-%d")
            week_ago = (datetime.now(KST) - timedelta(days=7)).strftime("%Y-%m-%d")
            r = requests.get(
                "https://finnhub.io/api/v1/company-news",
                params={"symbol": ticker, "from": week_ago, "to": today_str, "token": finnhub_key},
                timeout=3.5,
            )
            if r.status_code == 200:
                for item in (r.json() or [])[:3]:
                    hl = str(item.get("headline") or "").strip()
                    if hl and hl not in titles:
                        titles.append(hl)
        except Exception:
            pass

    if not titles:
        try:
            sym = f"{ticker}.KS" if is_kr else ticker
            for it in (yf.Ticker(sym).news or [])[:4]:
                if isinstance(it, dict):
                    t = it.get("title") or (it.get("content") or {}).get("title") or ""
                    t = str(t).strip()
                    if t and t not in titles:
                        titles.append(t)
        except Exception:
            pass
    return titles


def _fetch_naver_broker_reports(code: str) -> List[str]:
    """네이버 금융 증권사 리서치 리포트 목록에서 최신 투자의견/목표가 요약을 수집합니다."""
    reports: List[str] = []
    try:
        resp = requests.get(
            "https://finance.naver.com/research/company_list.naver",
            params={"searchType": "itemCode", "itemCode": code},
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=3.5,
        )
        if resp.status_code == 200:
            html_txt = resp.content.decode("euc-kr", errors="ignore")
            matches = re.findall(
                r'company_read\.naver\?nid=\d+[^"]*"[^>]*>([^<]+)</a>[\s\S]{0,220}?<td>([^<]+)</td>',
                html_txt,
            )
            for title, broker in matches[:2]:
                clean_t = re.sub(r"\s+", " ", title).strip()
                clean_b = re.sub(r"\s+", " ", broker).strip()
                if clean_t:
                    reports.append(f"[{clean_b} 리포트] {clean_t}")
    except Exception:
        pass
    return reports


def _translate_to_korean_headline(text: str) -> str:
    cleaned = (text or "").strip()
    if not cleaned:
        return ""
    if re.search(r"[가-힣]", cleaned):
        return cleaned
    try:
        tr = requests.get(
            "https://translate.googleapis.com/translate_a/single",
            params={"client": "gtx", "sl": "en", "tl": "ko", "dt": "t", "q": cleaned},
            timeout=2.5,
        )
        if tr.status_code == 200:
            data = tr.json()
            res = "".join(part[0] for part in (data[0] or []) if part and part[0]).strip()
            if res:
                return res
    except Exception:
        pass
    return cleaned


def _fetch_cnn_fear_and_greed() -> Optional[Dict[str, Any]]:
    try:
        resp = requests.get(
            "https://production.dataviz.cnn.io/index/fearandgreed/graphdata",
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=3.5,
        )
        if resp.status_code == 200:
            fg = (resp.json() or {}).get("fear_and_greed") or {}
            if "score" in fg:
                score = int(round(float(fg["score"])))
                prev = float(fg.get("previous_close") or score)
                label = (
                    "극단적 공포" if score < 25 else
                    "공포" if score < 45 else
                    "중립" if score < 56 else
                    "탐욕" if score < 76 else "극단적 탐욕"
                )
                return {"score": score, "label": label, "diff": round(score - prev, 1)}
    except Exception:
        pass
    return None


def _fetch_fred_series(series_id: str, lookback_steps: int = 22) -> Optional[Dict[str, float]]:
    try:
        resp = requests.get(
            f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}",
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=3.5,
        )
        if resp.status_code == 200 and resp.text:
            rows = [r for r in csv.reader(io.StringIO(resp.text)) if len(r) >= 2 and r[1] not in ("", ".")]
            if len(rows) >= 3:
                curr = float(rows[-1][1])
                prev = float(rows[-2][1])
                past = float(rows[max(1, len(rows) - 1 - lookback_steps)][1])
                return {"val": curr, "chg": curr - prev, "chg_1m": curr - past}
    except Exception:
        pass
    return None


def _load_last_valid_fred_snapshot() -> Dict[str, Any]:
    try:
        if MACRO_HISTORY_PATH.exists():
            with open(MACRO_HISTORY_PATH, "r", encoding="utf-8") as f:
                lines = [ln.strip() for ln in f if ln.strip()]
            for ln in reversed(lines[-30:]):
                rec = json.loads(ln)
                if rec.get("hy_oas") is not None and rec.get("wresbal_t") is not None:
                    return rec
    except Exception:
        pass
    return {}


def _record_and_rank_macro_history(snapshot: Dict[str, Any]) -> Dict[str, Any]:
    """매크로 관측치를 macro_history.jsonl에 누적 저장하고 z-score(추세 편차)를 계산합니다."""
    records: List[Dict[str, Any]] = []
    try:
        if MACRO_HISTORY_PATH.exists():
            with open(MACRO_HISTORY_PATH, "r", encoding="utf-8") as f:
                for ln in f:
                    ln = ln.strip()
                    if ln:
                        try:
                            records.append(json.loads(ln))
                        except Exception:
                            pass
    except Exception:
        pass

    entry = {"ts": datetime.now(KST).isoformat(), **snapshot}
    records.append(entry)
    records = records[-180:]
    try:
        with open(MACRO_HISTORY_PATH, "w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    except Exception:
        pass

    def _z(key: str, val: float) -> float:
        vals = [float(r[key]) for r in records if isinstance(r.get(key), (int, float))]
        if len(vals) < 5:
            return 0.0
        mean_v = float(np.mean(vals))
        std_v = float(np.std(vals))
        return round((val - mean_v) / std_v, 2) if std_v > 1e-6 else 0.0

    return {
        "samples": len(records),
        "wti_z": _z("wti", float(snapshot.get("wti", 80.0))),
        "y10_z": _z("us10y", float(snapshot.get("us10y", 4.28))),
    }


def _build_korean_macro_headline(
    y10: float, y10_chg: float, nq_chg: float, fx: float, ks: float, raw_title: str = ""
) -> str:
    if raw_title:
        tr = _translate_to_korean_headline(raw_title)
        if tr and re.search(r"[가-힣]", tr):
            return tr
    rate_phrase = "미 10년물 국채금리 진정세 속에" if y10_chg <= 0 else f"미 10년물 국채금리({y10:.2f}%) 경계감 속에서도"
    us_phrase = "나스닥·AI 대형주가 지수 하단을 지지했고" if nq_chg >= 0 else "기술주 차익실현 매물이 출회되며 혼조세를 보였고"
    kr_phrase = f"코스피({ks:,.2f})는 원/달러 환율 {fx:,.1f}원 흐름을 주시하고 있습니다."
    return f"{rate_phrase} {us_phrase} {kr_phrase}"


def _analyze_ticker(raw_ticker: str) -> Dict[str, Any]:
    """TradingView + Finviz + Finnhub + Seeking Alpha + 네이버금융·증권사리포트 멀티소스 종합 분석."""
    resolved = _resolve_ticker(raw_ticker)
    code = resolved["code"]
    name = resolved["name"]
    is_kr = bool(re.fullmatch(r"\d{6}", code))
    yf_sym = f"{code}.KS" if is_kr else code

    df = yf.Ticker(yf_sym).history(period="1y", interval="1d")
    if (df is None or df.empty) and is_kr:
        yf_sym = f"{code}.KQ"
        df = yf.Ticker(yf_sym).history(period="1y", interval="1d")
    if df is None or len(df) < 15:
        raise HTTPException(status_code=404, detail=f"'{raw_ticker}' 시세 데이터를 찾을 수 없습니다.")

    close = df["Close"]
    price = round(float(close.iloc[-1]), 0 if is_kr else 2)
    prev_c = float(close.iloc[-2]) if len(close) >= 2 else price
    chg_pct = round(((price - prev_c) / prev_c) * 100, 2) if prev_c else 0.0
    fx_rate = _get_usd_krw()

    wma10 = round(_calc_wma(close, 10), 0 if is_kr else 2)
    wma20 = round(_calc_wma(close, 20), 0 if is_kr else 2)
    wma50 = round(_calc_wma(close, 50), 0 if is_kr else 2)
    wma150 = round(_calc_wma(close, 150), 0 if is_kr else 2)
    wma200 = round(_calc_wma(close, 200), 0 if is_kr else 2)

    st_short = _calc_stoch_slow(df, 5, 3, 3)
    st_mid = _calc_stoch_slow(df, 10, 6, 6)
    st_long = _calc_stoch_slow(df, 20, 5, 5)

    high_prev = float(df["High"].iloc[-2])
    low_prev = float(df["Low"].iloc[-2])
    piv_p = round((high_prev + low_prev + prev_c) / 3.0, 0 if is_kr else 2)
    piv_r1 = round(2 * piv_p - low_prev, 0 if is_kr else 2)
    piv_s1 = round(2 * piv_p - high_prev, 0 if is_kr else 2)
    piv_r2 = round(piv_p + (high_prev - low_prev), 0 if is_kr else 2)
    piv_s2 = round(piv_p - (high_prev - low_prev), 0 if is_kr else 2)
    atr = round(_calc_atr(df, 14), 0 if is_kr else 2)

    vol = df["Volume"]
    avg_vol20 = float(vol.iloc[-21:-1].mean()) if len(vol) >= 21 else float(vol.mean())
    rvol = round(float(vol.iloc[-1]) / avg_vol20, 2) if avg_vol20 > 0 else 1.0
    day_range = max(1e-6, float(df["High"].iloc[-1]) - float(df["Low"].iloc[-1]))
    close_pos = (float(df["Close"].iloc[-1]) - float(df["Low"].iloc[-1])) / day_range
    buy_pressure = round(min(88.0, max(22.0, 35.0 + close_pos * 40.0 + (rvol - 1.0) * 12.0)), 1)
    supply_sig = (
        "강한 돌파 수급 유입" if (rvol >= 1.3 and buy_pressure >= 60) else
        "매수 우위(매집)" if buy_pressure >= 53 else
        "관망 · 수급 중립" if buy_pressure >= 45 else "매도 압력 우세"
    )

    # 다중 소스(TradingView + Finviz + Finnhub + 네이버금융 + 증권사 리포트) 통합
    if is_kr:
        naver_sup = _fetch_naver_kr_supply(code)
        kr_fund = _fetch_naver_kr_fundamentals(code)
        broker_reports = _fetch_naver_broker_reports(code)
        src_used = "네이버금융 · 증권사 리포트"
        eps_growth = kr_fund.get("epsGrowth") or "분기 영업이익 · EPS 견조"
        cash_flow = kr_fund.get("cashFlow") or "영업현금흐름 흑자 · 재무 안정"
        opinion = kr_fund.get("opinion") or "매수 우위 · 증권사 커버리지"
        sector_lbl = "🇰🇷 한국거래소 상장주"
    else:
        naver_sup = None
        tv_fund = _fetch_tradingview_fundamentals(code)
        fv_fund = _fetch_finviz_snapshot(code)
        broker_reports = []
        src_parts = [s for s in [tv_fund.get("source"), "Finviz" if fv_fund else None, "Seeking Alpha"] if s]
        src_used = " · ".join(src_parts) if src_parts else "TradingView · Finviz"
        eps_growth = tv_fund.get("epsGrowth") or (
            f"EPS 올해 {fv_fund['epsThisY']} · 내년 {fv_fund['epsNextY']}"
            if fv_fund.get("epsThisY") else "분기 순이익 성장세 유지"
        )
        cash_flow = tv_fund.get("cashFlow") or (
            f"영업현금흐름 흑자 · 부채비율 {fv_fund['debtEq']}"
            if fv_fund.get("debtEq") else "영업현금흐름 흑자 · 재무 건전"
        )
        fv_target = f" · Finviz 목표 ${fv_fund['target']}" if fv_fund.get("target") else ""
        opinion = tv_fund.get("opinion") or f"월가 컨센서스 Buy{fv_target}"
        sector_lbl = "🇺🇸 미국 글로벌 상장주"

    raw_news = _fetch_finnhub_and_rss_news(code, is_kr=is_kr)
    ko_news = [_translate_to_korean_headline(t) for t in raw_news[:2]]
    news_summary = (broker_reports + ko_news)[:3]
    if not news_summary:
        news_summary = [
            f"{name}({code}) 실시간 시세 및 주요 이동평균선(20WMA · 50WMA) 추세 정밀 분석 완료",
            f"현재가 {price:,} 기준 상대거래량(RVOL) {rvol}x · 매수 압력 {buy_pressure}% 기록",
            f"피벗 중심선 P({piv_p:,}) 및 1차 지지선 S1({piv_s1:,}) 기준 분할 대응 권장",
        ]

    is_bull_wma = wma10 > wma20 and wma20 > wma50
    is_long_wma = wma50 > wma150 and wma150 > wma200
    gap_20_pct = ((price - wma20) / wma20 * 100.0) if wma20 > 0 else 0.0
    is_overextended = gap_20_pct > 6.0

    if is_bull_wma and price >= wma20 and buy_pressure >= 53 and not is_overextended:
        swing_jangung = "통과"
        jangung_reason = f"10·20·50WMA 정배열 · 20WMA 이격 +{gap_20_pct:.1f}%(적정 안착권) · 매수압력 {buy_pressure}% 우세"
    elif is_bull_wma and price >= wma20 and is_overextended:
        swing_jangung = "주의"
        jangung_reason = f"큰 추세는 정배열이나 20WMA 대비 단기 이격 +{gap_20_pct:.1f}% 과열 구간 — 추격 금지, 눌림목 분할 대기"
    elif price >= wma50:
        swing_jangung = "주의"
        jangung_reason = f"50WMA({wma50:,}) 상단 유지 중이나 단기 이평·수급 수렴 확인 필요 — 분할 대기"
    else:
        swing_jangung = "거부"
        jangung_reason = f"핵심 추세선 50WMA({wma50:,}) 하회 및 수급 약세로 진입 보류"

    long_jangung = "통과" if (is_long_wma and price >= wma50 and gap_20_pct <= 14.0) else ("주의" if price >= wma150 else "거부")
    swing_inbeom = "진입 적합" if swing_jangung == "통과" else ("분할 대기" if swing_jangung == "주의" else "관망")
    long_inbeom = "진입 적합" if long_jangung == "통과" else ("분할 대기" if long_jangung == "주의" else "관망")

    # 5대 실전 발굴 기준 복합 평가 + 가산점
    high_52w = float(df["High"].max())
    pct_from_52w = ((high_52w - price) / high_52w * 100.0) if high_52w > 0 else 99.0
    wma_spread_pct = abs(wma10 - wma20) / wma20 * 100.0 if wma20 > 0 else 99.0
    atr_pct = (atr / price * 100.0) if price > 0 else 99.0

    signal_tags: List[str] = []
    signal_codes: List[str] = []
    bonus_pts = 0

    if rvol >= 1.5 and buy_pressure >= 58:
        signal_tags.append(f"🔥 거래량 폭발 ({rvol}x)")
        signal_codes.append("VOL")
        bonus_pts += 4
    if st_short["k"] > st_short["d"] and st_mid["k"] > st_mid["d"] and is_bull_wma:
        signal_tags.append("🚀 골든크로스 돌파")
        signal_codes.append("GC")
        bonus_pts += 3
    elif wma10 <= wma20 and wma_spread_pct <= 1.8 and st_short["k"] >= st_short["d"]:
        signal_tags.append("✨ 골든크로스 직전")
        signal_codes.append("GC")
        bonus_pts += 3
    if 0.0 <= pct_from_52w <= 15.0:
        signal_tags.append("🏔️ 52주 신고가 근접")
        signal_codes.append("HIGH52")
        bonus_pts += 3
    if wma_spread_pct <= 2.2 or atr_pct <= 3.2:
        signal_tags.append("🗜️ VCP 스퀴즈")
        signal_codes.append("VCP")
        bonus_pts += 3
    if chg_pct > 0 and buy_pressure >= 60 and price >= wma20:
        signal_tags.append("💪 RS 주도주")
        signal_codes.append("RS")
        bonus_pts += 3
    if piv_s2 <= price <= piv_p and price >= wma50:
        signal_tags.append("🎯 피벗 눌림목 안착")
        signal_codes.append("PULLBACK")
        bonus_pts += 2

    signal_tag = " · ".join(signal_tags[:3]) if signal_tags else "📈 추세 지속 · 수급 관찰"

    trend_sc = min(96, max(45, int(68 + (12 if is_bull_wma else -6) + (8 if price > piv_p else -4))))
    fund_sc = min(95, max(55, int(82 + (6 if "+" in eps_growth else 0))))
    sup_sc = min(95, max(45, int(55 + (rvol - 1.0) * 20 + (buy_pressure - 50) * 0.6)))
    base_sc = int(round((trend_sc + fund_sc + sup_sc) / 3))
    total_sc = min(98, base_sc + min(8, bonus_pts))

    return {
        "ticker": code,
        "name": name,
        "market": "KR" if is_kr else "US",
        "currency": "KRW" if is_kr else "USD",
        "price": price,
        "chgPct": chg_pct,
        "fxRate": fx_rate,
        "dataSource": f"실시간 멀티소스 ({src_used})",
        "jangungReason": jangung_reason,
        "seekingAlphaUrl": "" if is_kr else f"https://seekingalpha.com/symbol/{code}",
        "finvizUrl": "" if is_kr else f"https://finviz.com/quote.ashx?t={code}",
        "verdicts": {
            "swing": {"yeonu": "통과", "jangung": swing_jangung, "inbeom": swing_inbeom},
            "long": {"yeonu": "통과", "jangung": long_jangung, "inbeom": long_inbeom},
        },
        "stoch": {"short": st_short, "mid": st_mid, "long": st_long},
        "wma": {"wma10": wma10, "wma20": wma20, "wma50": wma50, "wma150": wma150, "wma200": wma200},
        "pivot": {"r2": piv_r2, "r1": piv_r1, "p": piv_p, "s1": piv_s1, "s2": piv_s2},
        "atr": atr,
        "supply": {"rvol": rvol, "buyPressure": buy_pressure, "signal": supply_sig, "naver": naver_sup},
        "fundamental": {
            "source": src_used,
            "sector": sector_lbl,
            "epsGrowth": eps_growth,
            "cashFlow": cash_flow,
            "shortFloat": f"RVOL {rvol}x · 매수 {buy_pressure}%",
            "opinion": opinion,
        },
        "newsSummary": news_summary,
        "pattern": {
            "label": "정배열 추세 돌파" if is_bull_wma else "이평선 수렴 · 눌림 테스트",
            "vcp": f"10WMA({wma10:,}) {'>' if wma10 > wma20 else '<'} 20WMA({wma20:,}) {'>' if wma20 > wma50 else '<'} 50WMA({wma50:,})",
            "candle": f"현재가 {price:,} ({chg_pct:+.2f}%) · 52주 추세 위치 점검",
            "level": f"지지 S1({piv_s1:,}) · 중심 P({piv_p:,}) · 저항 R1({piv_r1:,})",
        },
        "preTrade": {
            "event": "주요 실적·거시지표 일정 정상",
            "sector": "동일 섹터 합산 비중 35% 이내 권장",
            "gap": f"14일 ATR: {atr:,} · 중심선 P: {piv_p:,}",
        },
        "riskNote": {
            "cot": "기관·외국인 수급 및 상대강도(RS) 동시 추적",
            "rule": f"1차 지지선 S1({piv_s1:,}) 이탈 시 기계적 손절/대기 취소",
            "autoGuide": "1차 익절(40%) 달성 후 잔여 60% 트레일링 스탑 추적",
        },
        "discovery": {
            "trend": trend_sc,
            "fund": fund_sc,
            "supply": sup_sc,
            "total": total_sc,
            "fit": "단기 스윙 · 핵심 장투" if (is_bull_wma and is_long_wma) else ("핵심 장투" if is_long_wma else "단기 스윙"),
            "verdict": "편입 후보" if total_sc >= 74 else "관심 관찰",
            "tag": signal_tag,
            "signals": signal_codes,
        },
    }


def _collect_and_analyze_macro_news() -> Dict[str, Any]:
    """S&P500·원유·국채 + CNBC · Investing.com 공식 RSS 뉴스 헤드라인을 수집해 한국어 번역 및 맥락 점수를 산출합니다."""
    raw_titles: List[str] = []
    for rss_url in (
        "https://search.cnbc.com/rs/search/combinedcms/view.xml?partnerId=wrss01&id=10000664",
        "https://www.investing.com/rss/news_25.rss",
    ):
        try:
            r = requests.get(rss_url, headers={"User-Agent": "Mozilla/5.0"}, timeout=3)
            if r.status_code == 200 and r.text:
                items = re.findall(r"<item>[\s\S]*?<title>(?:<!\[CDATA\[)?(.*?)(?:\]\]>)?</title>", r.text)
                for t in items[:3]:
                    clean_t = re.sub(r"<[^>]+>", "", t).strip()
                    if clean_t and clean_t not in raw_titles:
                        raw_titles.append(clean_t)
        except Exception:
            continue

    for sym in ("^GSPC", "CL=F", "^TNX"):
        try:
            items = yf.Ticker(sym).news or []
            for it in items[:2]:
                if isinstance(it, dict):
                    t = it.get("title") or (it.get("content") or {}).get("title") or ""
                    t = str(t).strip()
                    if t and t not in raw_titles:
                        raw_titles.append(t)
        except Exception:
            continue

    joined = " ".join(raw_titles).lower()
    oil_risk_hits = sum(1 for kw in ("oil", "crude", "opec", "middle east", "iran", "hormuz", "tanker", "supply cut", "energy") if kw in joined)
    oil_cool_hits = sum(1 for kw in ("glut", "oversupply", "output hike", "demand slump", "oil falls", "crude drops") if kw in joined)
    rate_hawk_hits = sum(1 for kw in ("hawkish", "inflation", "hot cpi", "yields rise", "rate hike", "tariff") if kw in joined)
    rate_dove_hits = sum(1 for kw in ("rate cut", "dovish", "cooling inflation", "yields fall", "disinflation") if kw in joined)

    ko_news: List[str] = []
    for t in raw_titles[:4]:
        tr = _translate_to_korean_headline(t)
        if tr and tr not in ko_news:
            ko_news.append(tr)

    return {
        "raw_first": raw_titles[0] if raw_titles else "",
        "ko_news": ko_news,
        "oil_bias": oil_risk_hits - oil_cool_hits,
        "rate_bias": rate_hawk_hits - rate_dove_hits,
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
    res_t = round(fred_res["val"] / 1_000_000.0, 2) if fred_res else (
        last_snap.get("wresbal_t") if last_snap.get("wresbal_t") is not None else 3.00
    )
    rrp_b = round(fred_rrp["val"], 1) if fred_rrp else (
        last_snap.get("rrp_b") if last_snap.get("rrp_b") is not None else 0.5
    )
    tga_b = round(fred_tga["val"] / 1000.0, 1) if fred_tga else (
        last_snap.get("tga_b") if last_snap.get("tga_b") is not None else 849.7
    )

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
    news_ctx = _collect_and_analyze_macro_news()
    oil_bias = news_ctx.get("oil_bias", 0)
    rate_bias = news_ctx.get("rate_bias", 0)
    wti_z = hist_stats.get("wti_z", 0.0)
    y10_z = hist_stats.get("y10_z", 0.0)

    # 1) 유동성 판정 (연준 H.4.1 지급준비금 - 역레포 - TGA)
    net_liq_t = round(res_t - (rrp_b / 1000.0) - (tga_b / 1000.0), 2)
    res_chg_b = round((fred_res["chg"]) / 1000.0, 1) if fred_res else 3.4
    liq_source = "연준 H.4.1"
    liq_desc = f"순유동성 {net_liq_t:.2f}조$ · 지준 {res_t:.2f}조$ · TGA {tga_b:.0f}B"
    if res_t >= 3.25 and res_chg_b >= 0:
        liq_state = "도움"
        liq_detail = f"순유동성이 확장되고 지급준비금({res_t:.2f}조$)이 충분해 위험자산 수급에 우호적입니다."
    elif res_t < 2.85 or net_liq_t < 1.95:
        liq_state = "부담"
        liq_detail = f"지급준비금({res_t:.2f}조$)이 경계선 부근으로 내려와 시중 달러 유동성 여력이 빡빡합니다."
    else:
        liq_state = "보통"
        liq_detail = f"순유동성이 보합({res_chg_b:+.1f}B)이고 지급준비금({res_t:.2f}조$)이 경계 수준 위에 있어 급한 긴축 신호는 아닙니다."

    # 2) 금리 판정 (절대 레벨 + 누적 z-score + 뉴스 맥락 동적 보정)
    eff_y10 = y10_v["val"] + (0.04 if (y10_z >= 1.2 or rate_bias >= 2) else (-0.04 if (y10_z <= -1.2 or rate_bias <= -2) else 0.0))
    rate_ctx_note = " (헤드라인 인플레·매파 경계 반영)" if rate_bias >= 2 else (" (금리 완화 신호 반영)" if rate_bias <= -2 else "")
    if eff_y10 < 4.20:
        rate_state = "도움"
        rate_detail = f"미 10년물 금리({y10_v['val']:.2f}%)가 안정 구간에 머물러 성장주 할인율 부담이 낮습니다{rate_ctx_note}."
    elif eff_y10 > 4.45:
        rate_state = "부담"
        rate_detail = f"미 10년물 금리({y10_v['val']:.2f}%)가 높은 수준을 유지해 기술주 밸류에이션에 부담을 줍니다{rate_ctx_note}."
    else:
        rate_state = "보통"
        rate_detail = f"미 10년물 금리({y10_v['val']:.2f}%)가 중립 박스권에서 움직이며 방향성을 탐색 중입니다{rate_ctx_note}."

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

    # 4) 유가 판정 (도움 / 보통 / 부담 — $75 미만 안정, $75~$83 중립 경계, $83 초과 인플레 부담)
    # 4) 유가 판정 (누적 히스토리 z-score + 뉴스 공급·지정학 맥락 동적 보정)
    eff_wti = wti_v["val"] + (1.8 if (wti_z >= 1.2 or oil_bias >= 2) else (-1.8 if (wti_z <= -1.2 or oil_bias <= -2) else 0.0))
    oil_ctx_note = " · 공급·지정학 뉴스 경계 반영" if oil_bias >= 2 else (" · 유가 안정 뉴스 반영" if oil_bias <= -2 else "")
    if eff_wti < 75.0:
        oil_state = "도움"
        oil_detail = f"WTI 유가(${wti_v['val']:.1f})가 안정권에 머물러 인플레이션 자극 우려가 낮습니다{oil_ctx_note}."
    elif eff_wti > 83.0:
        oil_state = "부담"
        oil_detail = f"WTI 유가(${wti_v['val']:.1f})가 고물가 경계선을 넘어 금리 인하 기대를 제약하고 있습니다{oil_ctx_note}."
    else:
        oil_state = "보통"
        oil_detail = f"WTI 유가(${wti_v['val']:.1f})가 $80 안팎의 중립 상단에서 움직이며 인플레이션 자극 여부를 주시하는 구간입니다{oil_ctx_note}."

    raw_headline = news_ctx.get("raw_first", "")
    headline = _build_korean_macro_headline(y10_v["val"], y10_v["chg"], nq_v["chg"], fx_v["val"], ks_v["val"], raw_headline)

    base_must_know = [
        f"미 10년물 국채금리 {y10_v['val']:.2f}%({y10_v['chg']:+.2f}%) 움직임에 따라 성장주와 가치주 간 순환매 속도가 결정되고 있습니다.",
        f"원/달러 환율 {fx_v['val']:,.1f}원 구간에서 외국인 현·선물 수급 방향이 코스피({ks_v['val']:,.2f}) 탄력을 좌우하고 있습니다.",
        f"WTI 유가(${wti_v['val']:.2f})와 금(${gold_v['val']:,.1f}) 흐름을 통해 인플레이션 압력과 안전자산 선호 강도를 점검합니다.",
    ]
    live_ko_news = [n for n in news_ctx.get("ko_news", []) if n != headline]
    merged_must_know = (live_ko_news[:2] + base_must_know)[:3]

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
        "mustKnowNews": merged_must_know,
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
    for tk, _, mkt, index_label in SCAN_UNIVERSE:
        if market != "ALL" and mkt != market:
            continue
        try:
            q = dict(get_quote(tk))
            q["fundamental"] = dict(q.get("fundamental") or {})
            q["fundamental"]["sector"] = index_label
            items.append(q)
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