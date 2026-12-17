from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError, as_completed
import math
import os
import urllib.parse
import xml.etree.ElementTree as ET

from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse
from google import genai
import numpy as np
import pandas as pd
import requests
import yfinance as yf

app = FastAPI(title="Stock AI Research API (yfinance + NSE Fallback + Gemini & OpenRouter)")

# --- API Keys (Render Environment Variables માંથી લેવાશે) ---
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY", "").strip()

gemini_client = genai.Client(api_key=GEMINI_API_KEY) if GEMINI_API_KEY else None

NSE_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "en-US,en;q=0.9",
    "Connection": "keep-alive",
}


def clean_nse_symbol(symbol: str) -> str:
    s = symbol.strip().upper()
    if s.endswith(".NS") or s.endswith(".BO"):
        s = s[:-3]
    return s


def fetch_nse_quote(symbol: str) -> dict:
    """NSE India session અને quote-equity endpoint પરથી fallback ડેટા લાવે છે."""
    nse_sym = clean_nse_symbol(symbol)
    if not nse_sym or nse_sym.startswith("^"):
        return {}
    sess = requests.Session()
    try:
        sess.get("https://www.nseindia.com", headers=NSE_HEADERS, timeout=5)
        q_headers = dict(NSE_HEADERS)
        q_headers["Referer"] = f"https://www.nseindia.com/get-quotes/equity?symbol={urllib.parse.quote(nse_sym)}"
        url = f"https://www.nseindia.com/api/quote-equity?symbol={urllib.parse.quote(nse_sym)}"
        resp = sess.get(url, headers=q_headers, timeout=6)
        if resp.status_code != 200:
            return {}
        payload = resp.json()
        price_info = payload.get("priceInfo") or {}
        info = payload.get("info") or {}
        industry_info = payload.get("industryInfo") or {}

        last_price = price_info.get("lastPrice")
        prev_close = price_info.get("previousClose")
        open_p = price_info.get("open")
        high_p = price_info.get("intraDayHighLow", {}).get("max") or price_info.get("high")
        low_p = price_info.get("intraDayHighLow", {}).get("min") or price_info.get("low")
        week52_high = price_info.get("weekHighLow", {}).get("max")
        week52_low = price_info.get("weekHighLow", {}).get("min")

        if last_price is None:
            return {}

        return {
            "source": "NSE India",
            "company_name": info.get("companyName") or nse_sym,
            "sector": industry_info.get("sector") or industry_info.get("industry") or "NSE Equity",
            "price": round(float(last_price), 2),
            "prev_close": float(prev_close) if prev_close is not None else None,
            "open": float(open_p) if open_p is not None else float(last_price),
            "high": float(high_p) if high_p is not None else float(last_price),
            "low": float(low_p) if low_p is not None else float(last_price),
            "high_52w": round(float(week52_high), 2) if week52_high is not None else None,
            "low_52w": round(float(week52_low), 2) if week52_low is not None else None,
        }
    except Exception:
        return {}
    finally:
        sess.close()


def pct_change_safe(series: pd.Series, lookback: int) -> float:
    if series is None or len(series.dropna()) <= lookback:
        return 0.0
    s = series.dropna()
    prev = float(s.iloc[-(lookback + 1)])
    curr = float(s.iloc[-1])
    if prev == 0:
        return 0.0
    return round(((curr - prev) / prev) * 100, 2)


def fetch_single_macro(key: str, sym: str) -> tuple[str, dict]:
    try:
        hist = yf.Ticker(sym).history(period="1y", interval="1d")
        if hist is not None and not hist.empty and "Close" in hist:
            close = hist["Close"].dropna()
            if not close.empty:
                return key, {
                    "symbol": sym,
                    "last": round(float(close.iloc[-1]), 2),
                    "chg_15d_pct": pct_change_safe(close, 11),
                    "chg_1m_pct": pct_change_safe(close, 21),
                    "chg_12m_pct": pct_change_safe(close, 250),
                }
    except Exception:
        pass
    return key, {
        "symbol": sym,
        "last": None,
        "chg_15d_pct": 0.0,
        "chg_1m_pct": 0.0,
        "chg_12m_pct": 0.0,
    }


def fetch_macro_indicators() -> dict:
    macro_symbols = {
        "crude_oil_wti": "CL=F",
        "us_dollar_index": "DX-Y.NYB",
        "sp500": "^GSPC",
        "usd_inr": "INR=X",
        "nifty_50": "^NSEI",
        "india_vix": "^INDIAVIX",
    }
    result = {}
    pool = ThreadPoolExecutor(max_workers=6)
    try:
        futures = [
            pool.submit(fetch_single_macro, k, s) for k, s in macro_symbols.items()
        ]
        try:
            for fut in as_completed(futures, timeout=9):
                try:
                    k, val = fut.result(timeout=1)
                    result[k] = val
                except Exception:
                    pass
        except FuturesTimeoutError:
            pass
    finally:
        pool.shutdown(wait=False, cancel_futures=True)

    for k, s in macro_symbols.items():
        if k not in result:
            result[k] = {
                "symbol": s,
                "last": None,
                "chg_15d_pct": 0.0,
                "chg_1m_pct": 0.0,
                "chg_12m_pct": 0.0,
            }
    return result


def extract_company_fundamentals(info: dict, source_label: str = "Yahoo Finance") -> dict:
    info = info or {}
    debt_to_equity = info.get("debtToEquity")
    current_ratio = info.get("currentRatio")
    roe = info.get("returnOnEquity")
    profit_margins = info.get("profitMargins")
    pe_ratio = info.get("trailingPE")
    pb_ratio = info.get("priceToBook")

    dte_val = (
        round(float(debt_to_equity) / 100.0, 2)
        if isinstance(debt_to_equity, (int, float))
        else None
    )
    if dte_val is None:
        debt_status = f"ડેટા ઉપલબ્ધ નથી ({source_label})"
    elif dte_val < 0.5:
        debt_status = f"ખૂબ ઓછું દેવું / મજબૂત (D/E: {dte_val}x)"
    elif dte_val <= 1.5:
        debt_status = f"મધ્યમ દેવું (D/E: {dte_val}x)"
    else:
        debt_status = f"વધુ દેવું / સાવચેતી જરૂરી (D/E: {dte_val}x)"

    return {
        "debt_status": debt_status,
        "current_ratio": round(float(current_ratio), 2)
        if isinstance(current_ratio, (int, float))
        else None,
        "roe_pct": round(float(roe) * 100, 2)
        if isinstance(roe, (int, float))
        else None,
        "profit_margin_pct": round(float(profit_margins) * 100, 2)
        if isinstance(profit_margins, (int, float))
        else None,
        "pe_ratio": round(float(pe_ratio), 2)
        if isinstance(pe_ratio, (int, float))
        else None,
        "pb_ratio": round(float(pb_ratio), 2)
        if isinstance(pb_ratio, (int, float))
        else None,
    }


def fetch_news(symbol: str, company_name: str) -> list:
    items = []
    seen = set()
    headers = {"User-Agent": "Mozilla/5.0"}
    try:
        clean_name = company_name.replace("Limited", "").replace("Ltd.", "").strip()
        q = urllib.parse.quote(f"{clean_name} OR {symbol} share news India")
        url = f"https://news.google.com/rss/search?q={q}&hl=en-IN&gl=IN&ceid=IN:IN"
        resp = requests.get(url, headers=headers, timeout=4)
        if resp.status_code == 200:
            root = ET.fromstring(resp.content)
            for item in root.findall("./channel/item")[:5]:
                title = (item.findtext("title") or "").strip()
                src_el = item.find("source")
                pub = (
                    src_el.text.strip()
                    if src_el is not None and src_el.text
                    else "Market News"
                )
                if title and title not in seen:
                    seen.add(title)
                    items.append({"title": title, "publisher": pub})
    except Exception:
        pass
    return items[:5]


def compute_multi_horizon_projections(
    df: pd.DataFrame, price: float, rsi: float, macd_bullish: bool
) -> dict:
    close = df["Close"].dropna()
    daily_ret = close.pct_change().dropna()
    daily_vol = float(daily_ret.tail(60).std()) if len(daily_ret) >= 10 else 0.015
    daily_vol = max(0.008, min(0.05, daily_vol))

    bias = (0.35 if macd_bullish else -0.35) + (
        0.25 if rsi < 35 else (-0.25 if rsi > 70 else (0.15 if rsi >= 50 else -0.15))
    )

    horizons = {
        "15d": {"label": "15 દિવસ", "td": 11, "min_m": 2.5, "max_m": 25.0},
        "1m": {"label": "1 મહિનો", "td": 21, "min_m": 4.0, "max_m": 35.0},
        "3m": {"label": "3 મહિના", "td": 63, "min_m": 7.0, "max_m": 55.0},
        "6m": {"label": "6 મહિના", "td": 126, "min_m": 10.0, "max_m": 80.0},
        "12m": {"label": "12 મહિના", "td": 250, "min_m": 15.0, "max_m": 120.0},
    }

    out = {}
    for k, cfg in horizons.items():
        td = cfg["td"]
        move_pct = max(
            cfg["min_m"], min(cfg["max_m"], round(daily_vol * math.sqrt(td) * 100, 2))
        )
        up_pct = round(move_pct * (1.0 + max(0.0, bias * 0.45)), 2)
        down_pct = round(move_pct * (1.0 + max(0.0, -bias * 0.45)), 2)
        recent_low = (
            float(df["Low"].tail(td).min())
            if "Low" in df.columns
            else price * (1 - move_pct / 100.0)
        )
        target_pct = round(max(2.0, up_pct * 0.85), 2)
        sl_pct = round(
            max(
                1.8,
                min(
                    down_pct,
                    abs((price - recent_low) / price) * 100
                    if price > recent_low
                    else down_pct,
                ),
            ),
            2,
        )
        out[k] = {
            "label": cfg["label"],
            "up_pct": up_pct,
            "down_pct": down_pct,
            "up_price": round(price * (1 + up_pct / 100.0), 2),
            "down_price": round(price * (1 - down_pct / 100.0), 2),
            "target_pct": target_pct,
            "target_price": round(price * (1 + target_pct / 100.0), 2),
            "stoploss_pct": sl_pct,
            "stoploss_price": round(price * (1 - sl_pct / 100.0), 2),
        }
    return out


def get_stock_analysis_data(symbol: str = "BANKBARODA.NS", full_detail: bool = True) -> dict:
    ticker = yf.Ticker(symbol)
    df = None
    try:
        df = ticker.history(period="1y", interval="1d")
    except Exception:
        df = None

    nse_data = {}
    if df is None or df.empty or len(df.dropna(subset=["Close"])) < 5:
        nse_data = fetch_nse_quote(symbol)
        if not nse_data:
            return {"error": f"{symbol} માટે Yahoo Finance અને NSE બંને પરથી ડેટા મળ્યો નથી."}
        p_val = float(nse_data["price"])
        base_p = float(nse_data["prev_close"] or p_val)
        # Fallback synthetic series when Yahoo history is blocked
        idx = pd.date_range(end=pd.Timestamp.today(), periods=30, freq="B")
        closes = np.linspace(base_p, p_val, 30)
        df = pd.DataFrame(
            {
                "Open": closes,
                "High": closes * 1.005,
                "Low": closes * 0.995,
                "Close": closes,
                "Volume": np.full(30, 100000.0),
            },
            index=idx,
        )

    df = df.dropna(subset=["Close", "Open", "High", "Low"])
    close = df["Close"]
    if len(close) < 5:
        return {"error": f"{symbol} માટે પૂરતો ડેટા નથી."}

    sector = nse_data.get("sector") or "Unknown"
    company_name = nse_data.get("company_name") or symbol
    data_source = "NSE India (Fallback)" if nse_data else "Yahoo Finance"
    info = {}

    if full_detail:
        try:
            info = ticker.info or {}
            if info.get("sector"):
                sector = info.get("sector")
            if info.get("shortName") or info.get("longName"):
                company_name = info.get("shortName") or info.get("longName")
            if info:
                data_source = f"{data_source} + Yahoo Info"
        except Exception:
            if not nse_data:
                nse_fallback = fetch_nse_quote(symbol)
                if nse_fallback:
                    company_name = nse_fallback.get("company_name") or company_name
                    sector = nse_fallback.get("sector") or sector
                    data_source = "Yahoo History + NSE Quote"

    last_price = float(nse_data["price"]) if nse_data else float(close.iloc[-1])
    ret_5d = pct_change_safe(close, min(5, len(close) - 1))
    ret_15d = pct_change_safe(close, min(11, len(close) - 1))
    ret_1m = pct_change_safe(close, min(21, len(close) - 1))
    ret_3m = pct_change_safe(close, min(63, len(close) - 1))
    ret_6m = pct_change_safe(close, min(126, len(close) - 1))
    ret_12m = pct_change_safe(close, min(250, len(close) - 1))

    dma_20 = round(float(close.tail(min(20, len(close))).mean()), 2)
    dma_50 = round(float(close.tail(min(50, len(close))).mean()), 2)

    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi_series = 100 - (100 / (1 + rs))
    rsi = (
        round(float(rsi_series.iloc[-1]), 2)
        if len(rsi_series) > 0 and pd.notna(rsi_series.iloc[-1])
        else 50.0
    )

    macd = close.ewm(span=12, adjust=False).mean() - close.ewm(
        span=26, adjust=False
    ).mean()
    signal = macd.ewm(span=9, adjust=False).mean()
    macd_bullish = bool(macd.iloc[-1] > signal.iloc[-1])

    fundamentals = extract_company_fundamentals(info, source_label=data_source)
    projections = compute_multi_horizon_projections(df, last_price, rsi, macd_bullish)

    news_items = []
    macro = {}
    if full_detail:
        pool = ThreadPoolExecutor(max_workers=2)
        try:
            f_news = pool.submit(fetch_news, symbol, company_name)
            f_macro = pool.submit(fetch_macro_indicators)
            try:
                news_items = f_news.result(timeout=6)
            except Exception:
                news_items = []
            try:
                macro = f_macro.result(timeout=10)
            except Exception:
                macro = {}
        finally:
            pool.shutdown(wait=False, cancel_futures=True)

    score = 5.0
    score += 1.0 if rsi < 30 else (-1.0 if rsi > 70 else (0.5 if rsi >= 50 else -0.4))
    score += 0.9 if macd_bullish else -0.9
    score += 0.7 if last_price >= dma_20 else -0.7
    score = round(max(0.0, min(10.0, score)), 1)

    return {
        "symbol": symbol,
        "company_name": company_name,
        "sector": sector,
        "data_source": data_source,
        "price": round(last_price, 2),
        "return_5d_pct": ret_5d,
        "return_15d_pct": ret_15d,
        "return_1m_pct": ret_1m,
        "return_3m_pct": ret_3m,
        "return_6m_pct": ret_6m,
        "return_12m_pct": ret_12m,
        "dma_20": dma_20,
        "dma_50": dma_50,
        "rsi": rsi,
        "macd_bullish": macd_bullish,
        "fundamentals": fundamentals,
        "news": news_items,
        "macro": macro,
        "projections": projections,
        "preliminary_score_out_of_10": score,
    }


def build_prompt(data: dict) -> str:
    proj = data.get("projections", {})
    f = data.get("fundamentals", {})
    m = data.get("macro", {})
    news_txt = "\n".join(
        [f"- {n.get('title', '')} ({n.get('publisher', '')})" for n in data.get("news", [])]
    ) or "સમાચાર મળ્યા નથી."

    h_lines = "\n".join(
        [
            f"- {proj.get(k, {}).get('label', k)}: Range +{proj.get(k, {}).get('up_pct')}% (₹{proj.get(k, {}).get('up_price')}) / -{proj.get(k, {}).get('down_pct')}% (₹{proj.get(k, {}).get('down_price')}), Target ₹{proj.get(k, {}).get('target_price')}, SL ₹{proj.get(k, {}).get('stoploss_price')}"
            for k in ["15d", "1m", "3m", "6m", "12m"]
        ]
    )

    return f"""
શેરબજાર વિશ્લેષક તરીકે નાણાકીય સલાહ (buy/sell call) આપ્યા વગર {data['company_name']} ({data['symbol']}) માટે **15 દિવસ, 1 મહિનો, 3 મહિના, 6 મહિના અને 12 મહિના** તથા **કંપનીની સ્થિતિ/દેવાદાર** પર સ્પષ્ટ ગુજરાતી વિશ્લેષણ આપો:
1) **કંપનીની સ્થિતિ અને દેવાદાર:** {f.get('debt_status')} | ROE {f.get('roe_pct')}% | P/E {f.get('pe_ratio')} | Current Ratio {f.get('current_ratio')}
2) **સમયગાળા મુજબ અંદાજ (15D, 1M, 3M, 6M, 12M):**
{h_lines}
3) **ટેકનિકલ અને મેક્રો:** ભાવ ₹{data['price']} (Source: {data.get('data_source')}), 20-DMA ₹{data['dma_20']}, 50-DMA ₹{data['dma_50']}, RSI {data['rsi']}, MACD Bullish {data['macd_bullish']}, Nifty 15D {m.get('nifty_50', {}).get('chg_15d_pct')}%
4) **સમાચાર અને સ્કોર (0–10):** (પ્રારંભિક સ્કોર {data['preliminary_score_out_of_10']}/10)
{news_txt}
"""


def call_gemini(prompt: str) -> str:
    if not gemini_client:
        return "GEMINI_API_KEY સેટ કરેલી નથી."
    last_err = None
    for m_name in ["gemini-3.5-flash-lite", "gemini-2.5-flash"]:
        try:
            res = gemini_client.models.generate_content(model=m_name, contents=prompt)
            if getattr(res, "text", None):
                return res.text
        except Exception as e:
            last_err = e
    return f"Gemini Error: {last_err}"


def call_openrouter(prompt: str) -> str:
    if not OPENROUTER_API_KEY:
        return "OPENROUTER_API_KEY સેટ કરેલી નથી."
    last_err = None
    for m_name in ["openrouter/free", "meta-llama/llama-3.3-70b-instruct:free"]:
        try:
            r = requests.post(
                "https://openrouter.ai/api/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {OPENROUTER_API_KEY}",
                    "Content-Type": "application/json",
                    "HTTP-Referer": "https://render.com",
                    "X-Title": "Stock AI Research",
                },
                json={
                    "model": m_name,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.3,
                },
                timeout=22,
            )
            if r.status_code == 200:
                return r.json()["choices"][0]["message"]["content"]
            last_err = f"{r.status_code} ({m_name})"
        except Exception as e:
            last_err = e
    return f"OpenRouter Error: {last_err}"


def get_ai_report(data: dict) -> dict:
    if "error" in data:
        return {"error": data["error"]}
    prompt = build_prompt(data)
    res = {
        "gemini": "Gemini Timeout",
        "openrouter": "OpenRouter Timeout",
    }
    pool = ThreadPoolExecutor(max_workers=2)
    try:
        futs = {
            pool.submit(call_gemini, prompt): "gemini",
            pool.submit(call_openrouter, prompt): "openrouter",
        }
        try:
            for fut in as_completed(futs, timeout=26):
                k = futs[fut]
                try:
                    res[k] = fut.result(timeout=1)
                except Exception as e:
                    res[k] = f"{k} Error: {e}"
        except FuturesTimeoutError:
            pass
    finally:
        pool.shutdown(wait=False, cancel_futures=True)

    summary_prompt = f"""
{data['symbol']} માટે Gemini અને OpenRouter ના વિશ્લેષણોનો એક ટૂંકો સંયુક્ત સારાંશ (Consensus, દેવા/પોઝિશન, 15D–12M ટ્રેન્ડ, સ્કોર 0–10) ગુજરાતીમાં આપો:
Gemini: {res['gemini'][:2200]}
OpenRouter: {res['openrouter'][:2200]}
"""
    res["combined_summary"] = call_gemini(summary_prompt)
    return res


@app.get("/", response_class=HTMLResponse)
def home():
    return r"""
<!DOCTYPE html>
<html lang="gu">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Stock AI Research - Yahoo + NSE Fallback + 15D Table</title>
  <style>
    body { font-family: Arial, sans-serif; background: #eef3f8; color: #000000; font-size: 12px; margin: 0; padding: 14px; }
    .card { max-width: 920px; margin: auto; background: #ffffff; color: #000000; font-size: 12px; padding: 16px; border: 1px solid #cbd5e1; border-radius: 8px; }
    h2 { margin: 0 0 12px 0; padding: 10px 12px; font-size: 12px; color: #ffffff; background: linear-gradient(90deg, #1d4ed8, #0284c7); border-radius: 6px; }
    textarea { width: 100%; padding: 8px; margin: 8px 0 12px; border-radius: 6px; border: 1px solid #94a3b8; background: #f8fafc; color: #000000; font-size: 12px; box-sizing: border-box; }
    .row { display: flex; gap: 10px; flex-wrap: wrap; }
    button { flex: 1; min-width: 180px; padding: 10px 12px; border: none; border-radius: 6px; font-weight: bold; font-size: 12px; cursor: pointer; color: #ffffff; }
    .row button:nth-child(1) { background: #15803d; }
    .row button:nth-child(2) { background: #1d4ed8; }
    .box { margin-top: 12px; white-space: pre-wrap; line-height: 1.5; background: #f8fafc; color: #000000; font-size: 12px; padding: 10px; border: 1px solid #cbd5e1; border-radius: 6px; }
    .ai-card { margin-top: 12px; color: #000000; font-size: 12px; border: 1px solid #cbd5e1; padding: 10px; border-radius: 6px; white-space: pre-wrap; line-height: 1.5; background: #ffffff; }
    #detailBox .ai-card:nth-of-type(2) { background: #eff6ff; border-left: 5px solid #2563eb; }
    #detailBox .ai-card:nth-of-type(3) { background: #f0fdfa; border-left: 5px solid #0d9488; }
    #detailBox .ai-card:nth-of-type(4) { background: #f0fdf4; border-left: 5px solid #16a34a; }
    .ai-title { font-weight: bold; color: #000000; font-size: 12px; border-bottom: 1px solid #cbd5e1; padding-bottom: 4px; margin-bottom: 6px; }
    table { width: 100%; border-collapse: collapse; font-size: 12px; color: #000000; background: #ffffff; margin-top: 8px; }
    th { background: #dbeafe; color: #000000; padding: 7px 6px; text-align: left; font-size: 12px; }
    td { padding: 6px; text-align: left; border-top: 1px solid #e2e8f0; color: #000000; font-size: 12px; }
    td button { background: #0284c7; color: #ffffff; padding: 4px 8px; min-width: auto; border-radius: 4px; }
    .click-sym { color: #1d4ed8; font-weight: bold; cursor: pointer; text-decoration: underline; }
    .tgt-cell { color: #15803d; font-weight: bold; }
    .sl-cell { color: #b91c1c; font-weight: bold; }
  </style>
</head>
<body>
  <div class="card">
    <h2>Stock AI Research (Yahoo + NSE Fallback + 15D Target/SL Table + Gemini & OpenRouter)</h2>
    <label>100 સુધીના શેર સિમ્બોલ (નવી લાઈન અથવા કોમાથી અલગ કરો):</label>
    <textarea id="symList" rows="5">BANKBARODA.NS
RELIANCE.NS
TCS.NS
HDFCBANK.NS
INFY.NS</textarea>
    <div class="row">
      <button onclick="scanBatch()">100 શેર સ્કેન કરો (Fast Score)</button>
      <button onclick="analyzeFirstDetail()">પહેલા શેરનું વિશ્લેષણ (15D Target/SL + 15D-12M)</button>
    </div>
    <div id="status" class="box" style="display:none;"></div>
    <div id="tableBox" class="box" style="display:none; overflow-x:auto;"></div>
    <div id="detailBox" style="display:none;"></div>
  </div>

  <script>
    function getSymbols() {
      const raw = document.getElementById("symList").value || "";
      return [...new Set(raw.split(/[\n,]+/).map(s => s.trim().toUpperCase()).filter(Boolean))].slice(0, 100);
    }

    function renderTable(rows) {
      const tableEl = document.getElementById("tableBox");
      rows.sort((a, b) => (b.score ?? -99) - (a.score ?? -99));
      let html = "<table><thead><tr><th>#</th><th>Share</th><th>Price</th><th>15D %</th><th>12M %</th><th>RSI</th><th>Score</th><th>AI</th></tr></thead><tbody>";
      rows.forEach((r, idx) => {
        html += `<tr>
          <td>${idx + 1}</td>
          <td><span class="click-sym" onclick="analyzeDetail('${r.symbol}')">${r.symbol}</span></td>
          <td>${r.price !== null ? "₹" + r.price : "Err"}</td>
          <td>${r.ret15 !== undefined ? r.ret15 + "%" : "-"}</td>
          <td>${r.ret12m !== undefined ? r.ret12m + "%" : "-"}</td>
          <td>${r.rsi ?? "-"}</td>
          <td><b>${r.score ?? "-"}</b></td>
          <td><button onclick="analyzeDetail('${r.symbol}')">Detail</button></td>
        </tr>`;
      });
      html += "</tbody></table>";
      tableEl.style.display = "block";
      tableEl.innerHTML = html;
    }

    async function scanBatch() {
      const symbols = getSymbols();
      if (!symbols.length) return;
      const statusEl = document.getElementById("status");
      statusEl.style.display = "block";
      const rows = [];

      for (let i = 0; i < symbols.length; i++) {
        const sym = symbols[i];
        statusEl.textContent = `સ્કેન ચાલુ છે: ${i + 1} / ${symbols.length} (${sym})...`;
        try {
          const res = await fetch(`/analyze-fast?symbol=${encodeURIComponent(sym)}`);
          const txt = await res.text();
          let d = {};
          try { d = JSON.parse(txt); } catch (e) { d = { error: txt }; }
          if (d.error) {
            rows.push({ symbol: sym, price: null, ret15: "-", ret12m: "-", rsi: "-", score: -1 });
          } else {
            rows.push({
              symbol: d.symbol,
              price: d.price,
              ret15: d.return_15d_pct,
              ret12m: d.return_12m_pct,
              rsi: d.rsi,
              score: d.preliminary_score_out_of_10
            });
          }
        } catch (e) {
          rows.push({ symbol: sym, price: null, ret15: "-", ret12m: "-", rsi: "-", score: -1 });
        }
        renderTable(rows);
      }
      statusEl.textContent = `પૂર્ણ થયું: ${symbols.length} શેર સ્કેન થયા.`;
    }

    async function analyzeFirstDetail() {
      const symbols = getSymbols();
      if (!symbols.length) return;
      await analyzeDetail(symbols[0]);
    }

    async function analyzeDetail(sym) {
      const statusEl = document.getElementById("status");
      const detailEl = document.getElementById("detailBox");
      statusEl.style.display = "block";
      detailEl.style.display = "block";
      statusEl.textContent = `${sym} માટે 15D Target & Stop-Loss કોષ્ટક અને વિશ્લેષણ તૈયાર થઈ રહ્યું છે...`;
      detailEl.innerHTML = "<div class='box'>કૃપા કરીને થોડી રાહ જુઓ...</div>";

      try {
        const res = await fetch(`/analyze?symbol=${encodeURIComponent(sym)}`);
        const rawText = await res.text();
        let payload = null;
        try {
          payload = JSON.parse(rawText);
        } catch (jsonErr) {
          statusEl.textContent = "સર્વર તરફથી ભૂલ આવી.";
          detailEl.innerHTML = `<div class='box'>સર્વર રિસ્પોન્સ: ${rawText}</div>`;
          return;
        }

        const d = payload.data || {};
        const ai = payload.ai_analyses || {};
        if (d.error) {
          statusEl.textContent = d.error;
          detailEl.innerHTML = `<div class='box'>${d.error}</div>`;
          return;
        }
        const f = d.fundamentals || {};
        const proj = d.projections || {};
        const p15 = proj["15d"] || {};

        const hLines = ["15d", "1m", "3m", "6m", "12m"].map(k => {
          const item = proj[k] || {};
          return `• ${item.label || k}: Range +${item.up_pct}% (₹${item.up_price}) / -${item.down_pct}% (₹${item.down_price}) | Target ₹${item.target_price} (+${item.target_pct}%) | SL ₹${item.stoploss_price} (-${item.stoploss_pct}%)`;
        }).join("\n");
        const newsStr = (d.news || []).map(n => `• ${n.title} (${n.publisher})`).join("\n") || "સમાચાર મળ્યા નથી.";

        const t15Table = `
          <table>
            <thead>
              <tr>
                <th>સમયગાળો</th>
                <th>હાલનો ભાવ</th>
                <th>15D રેન્જ</th>
                <th>15D Target</th>
                <th>15D Stop-Loss</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td><b>15 દિવસ (15D)</b></td>
                <td>₹${d.price}</td>
                <td>₹${p15.down_price ?? "-"} (-${p15.down_pct ?? "-"}%) થી ₹${p15.up_price ?? "-"} (+${p15.up_pct ?? "-"}%)</td>
                <td class="tgt-cell">₹${p15.target_price ?? "-"} (+${p15.target_pct ?? "-"}%)</td>
                <td class="sl-cell">₹${p15.stoploss_price ?? "-"} (-${p15.stoploss_pct ?? "-"}%)</td>
              </tr>
            </tbody>
          </table>
        `;

        statusEl.textContent = `${d.company_name} (${d.symbol}) નું વિશ્લેષણ પૂર્ણ [${d.data_source || ""}].`;
        detailEl.innerHTML = `
          <div class="box"><b>કંપની:</b> ${d.company_name} (${d.symbol}) | <b>સેક્ટર:</b> ${d.sector} | <b>ભાવ:</b> ₹${d.price} | <b>સ્રોત:</b> ${d.data_source || "-"}
<b>દેવા સ્થિતિ:</b> ${f.debt_status || "-"} | Current Ratio: ${f.current_ratio ?? "-"} | ROE: ${f.roe_pct ?? "-"}% | Profit Margin: ${f.profit_margin_pct ?? "-"}% | P/E: ${f.pe_ratio ?? "-"}
<b>Returns:</b> 5D ${d.return_5d_pct}% | 15D ${d.return_15d_pct}% | 1M ${d.return_1m_pct}% | 3M ${d.return_3m_pct}% | 6M ${d.return_6m_pct}% | 12M ${d.return_12m_pct}% | RSI: ${d.rsi}

<b>15 દિવસ માટે Target અને Stop-Loss કોષ્ટક:</b>
${t15Table}

<b>બધા સમયગાળા (15D થી 12M) નો અંદાજ:</b>
${hLines}

<b>મળેલા સમાચાર:</b>
${newsStr}</div>
          <div class="ai-card"><div class="ai-title">1. Gemini View (15D, 1M, 3M, 6M, 12M + Position)</div>${ai.gemini || ""}</div>
          <div class="ai-card"><div class="ai-title">2. OpenRouter View (15D, 1M, 3M, 6M, 12M + Position)</div>${ai.openrouter || ""}</div>
          <div class="ai-card"><div class="ai-title">3. સંયુક્ત સારાંશ (Combined Summary)</div>${ai.combined_summary || ""}</div>
        `;
      } catch (e) {
        statusEl.textContent = "ભૂલ આવી: " + e;
        detailEl.innerHTML = `<div class='box'>ભૂલ આવી: ${e}</div>`;
      }
    }
  </script>
</body>
</html>
"""


@app.get("/analyze-fast")
def analyze_fast(symbol: str = "BANKBARODA.NS"):
    try:
        return get_stock_analysis_data(symbol.strip().upper(), full_detail=False)
    except Exception as e:
        return JSONResponse(status_code=200, content={"error": f"Fast Scan Error: {e}"})


@app.get("/analyze")
def analyze_stock(symbol: str = "BANKBARODA.NS"):
    try:
        stock_data = get_stock_analysis_data(symbol.strip().upper(), full_detail=True)
        ai_analyses = get_ai_report(stock_data)
        return {
            "data": stock_data,
            "ai_analyses": ai_analyses,
        }
    except Exception as e:
        return JSONResponse(
            status_code=200,
            content={"data": {"error": f"Analysis Error: {e}"}, "ai_analyses": {}},
        )
