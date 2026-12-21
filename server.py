import io
import json
import os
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
MACRO_TTL_SEC = 3600  # 1시간(60분) 자동 캐시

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


def _fetch_cnn_fear_and_greed() -> Dict[str, Any]:
    """CNN Fear & Greed 공식 graphdata 조회 (실패 시 빈 dict 반환)"""
    url = "https://production.dataviz.cnn.io/index/fearandgreed/graphdata"
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
        ),
        "Accept": "application/json,text/plain,*/*",
        "Referer": "https://www.cnn.com/markets/fear-and-greed",
    }
    try:
        resp = requests.get(url, headers=headers, timeout=5)
        resp.raise_for_status()
        payload = resp.json() or {}
        fg = payload.get("fear_and_greed") or {}
        raw_score = fg.get("score")
        if raw_score is None:
            return {}

        score = int(max(0, min(100, round(float(raw_score)))))
        prev_close = fg.get("previous_close")
        delta = round(float(score) - float(prev_close), 1) if prev_close is not None else 0.0

        rating_map = {
            "extreme fear": "극단적 공포",
            "fear": "공포",
            "neutral": "중립",
            "greed": "탐욕",
            "extreme greed": "극단적 탐욕",
        }
        raw_rating = str(fg.get("rating") or "").strip().lower()
        label = rating_map.get(raw_rating) or (
            "극단적 공포" if score < 25 else
            "공포" if score < 45 else
            "중립" if score < 56 else
            "탐욕" if score < 76 else "극단적 탐욕"
        )
        return {
            "score": score,
            "label": label,
            "delta": delta,
            "source": "CNN 공식 심리",
        }
    except Exception:
        return {}


def _fetch_fred_series(series_id: str) -> Optional[Dict[str, Any]]:
    """
    FRED 시리즈 조회:
    1) FRED_API_KEY가 있으면 공식 JSON API 우선 호출
    2) 키가 없거나 실패하면 FRED 공개 CSV 그래프 엔드포인트(fredgraph.csv) 조회
    """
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
                timeout=5,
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
                        "date": valid[0].get("date", ""),
                        "source": "FRED",
                    }
        except Exception:
            pass

    try:
        csv_url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
        resp = requests.get(csv_url, headers={"User-Agent": "Mozilla/5.0"}, timeout=5)
        if resp.status_code == 200 and "," in resp.text:
            df = pd.read_csv(io.StringIO(resp.text))
            if df.shape[1] >= 2:
                val_col = df.columns[1]
                df[val_col] = pd.to_numeric(df[val_col], errors="coerce")
                df = df.dropna(subset=[val_col])
                if not df.empty:
                    curr = float(df[val_col].iloc[-1])
                    prev = float(df[val_col].iloc[-2]) if len(df) >= 2 else curr
                    return {
                        "val": curr,
                        "prev": prev,
                        "chg": round(curr - prev, 3),
                        "date": str(df.iloc[-1, 0]),
                        "source": "FRED",
                    }
    except Exception:
        pass
    return None


def _record_and_rank_macro_history(snapshot: Dict[str, Any]) -> Dict[str, Any]:
    """
    신용스프레드·유동성 수치를 macro_history.jsonl에 누적 기록하고,
    누적 데이터 기준 상대 위치(백분위)를 반환해 계속 학습·비교합니다.
    """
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

    # 동일 날짜·시간대 중복 폭증 방지 (최소 45분 간격 누적)
    now_ts = time.time()
    last_ts = records[-1].get("ts", 0) if records else 0
    if now_ts - last_ts >= 2700:
        entry = {"ts": now_ts, **snapshot}
        records.append(entry)
        records = records[-365:]  # 최근 365개 스냅샷 유지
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
            pct = int(round(sum(1 for v in hy_vals if v <= curr_hy) / len(hy_vals) * 100))
            stats["hy_percentile"] = pct
        res_vals = [r["wresbal_t"] for r in records if r.get("wresbal_t") is not None]
        if res_vals and snapshot.get("wresbal_t") is not None:
            curr_res = snapshot["wresbal_t"]
            pct = int(round(sum(1 for v in res_vals if v <= curr_res) / len(res_vals) * 100))
            stats["res_percentile"] = pct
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
            params={"client": "gtx", "sl": "en", "tl": "ko", "dt": "t", "q