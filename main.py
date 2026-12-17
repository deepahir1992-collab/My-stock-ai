from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError, as_completed
import math
import os
import urllib.parse
import xml.etree.ElementTree as ET

from bs4 import BeautifulSoup
from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse
from google import genai
import numpy as np
import pandas as pd
import requests
import yfinance as yf

app = FastAPI(title="Stock AI Research API (Multi-Horizon + Fundamentals - 4 AI)")

# --- API Keys (Render Environment Variables માંથી લેવાશે) ---
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "").strip()
OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY", "").strip()
MISTRAL_API_KEY = os.environ.get("MISTRAL_API_KEY", "").strip()

gemini_client = genai.Client(api_key=GEMINI_API_KEY) if GEMINI_API_KEY else None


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
                    "chg_5d_pct": pct_change_safe(close, 5),
                    "chg_15d_pct": pct_change_safe(close, 11),
                    "chg_1m_pct": pct_change_safe(close, 21),
                    "chg_3m_pct": pct_change_safe(close, 63),
                    "chg_6m_pct": pct_change_safe(close, 126),
                    "chg_12m_pct": pct_change_safe(close, 250),
                }
    except Exception:
        pass
    return key, {
        "symbol": sym,
        "last": None,
        "chg_5d_pct": 0.0,
        "chg_15d_pct": 0.0,
        "chg_1m_pct": 0.0,
        "chg_3m_pct": 0.0,
        "chg_6m_pct": 0.0,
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
            for fut in as_completed(futures, timeout=10):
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
                "chg_5d_pct": 0.0,
                "chg_15d_pct": 0.0,
                "chg_1m_pct": 0.0,
                "chg_3m_pct": 0.0,
                "chg_6m_pct": 0.0,
                "chg_12m_pct": 0.0,
            }
    return result


def analyze_candles(df: pd.DataFrame) -> dict:
    recent = df.tail(5).copy()
    last = recent.iloc[-1]
    prev = recent.iloc[-2] if len(recent) >= 2 else last

    open_p = float(last["Open"])
    high_p = float(last["High"])
    low_p = float(last["Low"])
    close_p = float(last["Close"])
    prev_close = float(prev["Close"])

    candle_type = (
        "Bullish (લીલી કેન્ડલ)" if close_p >= open_p else "Bearish (લાલ કેન્ડલ)"
    )
    body = abs(close_p - open_p)
    full_range = max(high_p - low_p, 1e-6)
    upper_wick = high_p - max(open_p, close_p)
    lower_wick = min(open_p, close_p) - low_p

    pattern_hint = "સામાન્ય કેન્ડલ"
    if lower_wick > body * 2 and upper_wick <= body:
        pattern_hint = "Hammer / નીચેથી ખરીદીનો સંકેત"
    elif upper_wick > body * 2 and lower_wick <= body:
        pattern_hint = "Shooting Star / ઉપરથી વેચાણનું દબાણ"
    elif body / full_range < 0.15:
        pattern_hint = "Doji / બજારમાં અનિર્ણયની સ્થિતિ"

    gap_pct = (
        round(((open_p - prev_close) / prev_close) * 100, 2) if prev_close else 0.0
    )
    vol_avg_20 = (
        float(df["Volume"].tail(20).mean()) if "Volume" in df.columns else 0.0
    )
    last_vol = float(last["Volume"]) if "Volume" in df.columns else 0.0
    vol_ratio = round(last_vol / vol_avg_20, 2) if vol_avg_20 > 0 else 1.0

    return {
        "last_candle": candle_type,
        "pattern_hint": pattern_hint,
        "day_open": round(open_p, 2),
        "day_high": round(high_p, 2),
        "day_low": round(low_p, 2),
        "day_close": round(close_p, 2),
        "gap_vs_prev_close_pct": gap_pct,
        "volume_vs_20d_avg": vol_ratio,
    }


def extract_company_fundamentals(info: dict) -> dict:
    info = info or {}
    debt_to_equity = info.get("debtToEquity")
    total_debt = info.get("totalDebt")
    total_cash = info.get("totalCash")
    current_ratio = info.get("currentRatio")
    roe = info.get("returnOnEquity")
    roa = info.get("returnOnAssets")
    profit_margins = info.get("profitMargins")
    pe_ratio = info.get("trailingPE")
    pb_ratio = info.get("priceToBook")
    market_cap = info.get("marketCap")

    dte_val = (
        round(float(debt_to_equity) / 100.0, 2)
        if isinstance(debt_to_equity, (int, float))
        else None
    )
    if dte_val is None:
        debt_status = "ડેટા ઉપલબ્ધ નથી"
    elif dte_val < 0.5:
        debt_status = f"ખૂબ ઓછું દેવું / મજબૂત (D/E: {dte_val}x)"
    elif dte_val <= 1.5:
        debt_status = f"મધ્યમ દેવું (D/E: {dte_val}x)"
    else:
        debt_status = f"વધુ દેવું / સાવચેતી જરૂરી (D/E: {dte_val}x)"

    return {
        "debt_to_equity_x": dte_val,
        "debt_status": debt_status,
        "total_debt": total_debt,
        "total_cash": total_cash,
        "current_ratio": round(float(current_ratio), 2)
        if isinstance(current_ratio, (int, float))
        else None,
        "roe_pct": round(float(roe) * 100, 2)
        if isinstance(roe, (int, float))
        else None,
        "roa_pct": round(float(roa) * 100, 2)
        if isinstance(roa, (int, float))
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
        "market_cap": market_cap,
    }


def fetch_multi_source_news(
    symbol: str,
    company_name: str,
    website: str = "",
    include_company_site: bool = True,
) -> list:
    items = []
    seen_titles = set()
    headers = {"User-Agent": "Mozilla/5.0"}

    try:
        clean_name = company_name.replace("Limited", "").replace("Ltd.", "").strip()
        query = urllib.parse.quote(f"{clean_name} OR {symbol} share news India")
        rss_url = (
            f"https://news.google.com/rss/search?q={query}&hl=en-IN&gl=IN&ceid=IN:IN"
        )
        resp = requests.get(rss_url, headers=headers, timeout=4)
        if resp.status_code == 200:
            root = ET.fromstring(resp.content)
            for item in root.findall("./channel/item")[:5]:
                title = (item.findtext("title") or "").strip()
                source_el = item.find("source")
                pub = (
                    source_el.text.strip()
                    if source_el is not None and source_el.text
                    else "Market News"
                )
                if title and title not in seen_titles:
                    seen_titles.add(title)
                    items.append(
                        {"title": title, "publisher": pub, "source": "Market Site"}
                    )
    except Exception:
        pass

    if include_company_site and website and website.startswith("http"):
        try:
            resp = requests.get(website, headers=headers, timeout=3)
            if resp.status_code == 200:
                soup = BeautifulSoup(resp.text, "html.parser")
                count = 0
                for tag in soup.find_all(["a", "h2", "h3"]):
                    text = " ".join(tag.get_text().split())
                    if 25 < len(text) < 140:
                        low = text.lower()
                        if any(
                            k in low
                            for k in [
                                "result",
                                "quarter",
                                "dividend",
                                "board",
                                "press",
                                "news",
                                "announce",
                                "report",
                                "growth",
                                "investor",
                            ]
                        ):
                            if text not in seen_titles:
                                seen_titles.add(text)
                                items.append(
                                    {
                                        "title": text,
                                        "publisher": "Company Website",
                                        "source": "Official Site",
                                    }
                                )
                                count += 1
                                if count >= 3:
                                    break
        except Exception:
            pass

    return items[:6]


def compute_multi_horizon_projections(
    df: pd.DataFrame, price: float, rsi: float, macd_bullish: bool
) -> dict:
    close = df["Close"].dropna()
    daily_ret = close.pct_change().dropna()
    daily_vol = float(daily_ret.tail(60).std()) if len(daily_ret) >= 10 else 0.015
    daily_vol = max(0.008, min(0.05, daily_vol))

    bias = 0.0
    bias += 0.35 if macd_bullish else -0.35
    if rsi < 35:
        bias += 0.25
    elif rsi > 70:
        bias -= 0.25
    elif rsi >= 50:
        bias += 0.15
    else:
        bias -= 0.15

    horizons = {
        "15d": {"label": "15 દિવસ", "trading_days": 11, "min_m": 2.5, "max_m": 25.0},
        "1m": {"label": "1 મહિનો", "trading_days": 21, "min_m": 4.0, "max_m": 35.0},
        "3m": {"label": "3 મહિના", "trading_days": 63, "min_m": 7.0, "max_m": 55.0},
        "6m": {"label": "6 મહિના", "trading_days": 126, "min_m": 10.0, "max_m": 80.0},
        "12m": {"label": "12 મહિના", "trading_days": 250, "min_m": 15.0, "max_m": 120.0},
    }

    out = {}
    for key, cfg in horizons.items():
        td = cfg["trading_days"]
        move_pct = round(daily_vol * math.sqrt(td) * 100, 2)
        move_pct = max(cfg["min_m"], min(cfg["max_m"], move_pct))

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

        out[key] = {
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


def get_stock_analysis_data(
    symbol: str = "BANKBARODA.NS",
    include_macro: bool = True,
    include_company_site: bool = True,
) -> dict:
    ticker = yf.Ticker(symbol)
    df = ticker.history(period="1y", interval="1d")
    if df is None or df.empty:
        return {"error": f"{symbol} માટે હિસ્ટોરિકલ ડેટા મળ્યો નથી."}

    df = df.dropna(subset=["Close", "Open", "High", "Low"])
    close = df["Close"]
    if len(close) < 26:
        return {"error": f"{symbol} માટે પૂરતો ઐતિહાસિક ડેટા નથી."}

    sector = "Unknown"
    company_name = symbol
    website = ""
    info = {}
    if include_macro:
        try:
            info = ticker.info or {}
            sector = info.get("sector") or "Unknown"
            company_name = info.get("shortName") or info.get("longName") or symbol
            website = info.get("website") or ""
        except Exception:
            pass

    last_price = float(close.iloc[-1])
    ret_5d = pct_change_safe(close, 5)
    ret_15d = pct_change_safe(close, 11)
    ret_1m = pct_change_safe(close, 21)
    ret_3m = pct_change_safe(close, 63)
    ret_6m = pct_change_safe(close, 126)
    ret_12m = pct_change_safe(close, 250)

    high_52w = round(float(df["High"].max()), 2)
    low_52w = round(float(df["Low"].min()), 2)
    dma_20 = round(float(close.tail(20).mean()), 2)
    dma_50 = round(float(close.tail(50).mean()), 2) if len(close) >= 50 else dma_20

    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi_series = 100 - (100 / (1 + rs))
    rsi = (
        round(float(rsi_series.iloc[-1]), 2)
        if pd.notna(rsi_series.iloc[-1])
        else 50.0
    )

    macd = close.ewm(span=12, adjust=False).mean() - close.ewm(
        span=26, adjust=False
    ).mean()
    signal = macd.ewm(span=9, adjust=False).mean()
    macd_bullish = bool(macd.iloc[-1] > signal.iloc[-1])

    candle_info = analyze_candles(df)
    fundamentals = extract_company_fundamentals(info)

    if include_macro:
        pool = ThreadPoolExecutor(max_workers=2)
        try:
            f_news = pool.submit(
                fetch_multi_source_news,
                symbol,
                company_name,
                website,
                include_company_site,
            )
            f_macro = pool.submit(fetch_macro_indicators)
            try:
                news_items = f_news.result(timeout=7)
            except Exception:
                news_items = []
            try:
                macro = f_macro.result(timeout=11)
            except Exception:
                macro = {}
        finally:
            pool.shutdown(wait=False, cancel_futures=True)
    else:
        news_items = []
        macro = {}

    projections = compute_multi_horizon_projections(df, last_price, rsi, macd_bullish)

    score = 5.0
    if rsi < 30:
        score += 1.2
    elif rsi > 70:
        score -= 1.2
    elif rsi >= 50:
        score += 0.6
    else:
        score -= 0.4

    score += 0.9 if macd_bullish else -0.9
    score += 0.7 if last_price >= dma_20 else -0.7

    if (
        "Bullish" in candle_info["last_candle"]
        or "Hammer" in candle_info["pattern_hint"]
    ):
        score += 0.5
    elif (
        "Bearish" in candle_info["last_candle"]
        or "Shooting Star" in candle_info["pattern_hint"]
    ):
        score -= 0.5

    if len(news_items) >= 3:
        score += 0.2

    if include_macro and macro:
        nifty_15d = macro.get("nifty_50", {}).get("chg_15d_pct", 0.0)
        vix_5d = macro.get("india_vix", {}).get("chg_5d_pct", 0.0)
        if nifty_15d > 1.0:
            score += 0.4
        elif nifty_15d < -1.0:
            score -= 0.4
        if vix_5d > 10.0:
            score -= 0.4

    score = round(max(0.0, min(10.0, score)), 1)

    return {
        "symbol": symbol,
        "company_name": company_name,
        "sector": sector,
        "price": round(last_price, 2),
        "return_5d_pct": ret_5d,
        "return_15d_pct": ret_15d,
        "return_1m_pct": ret_1m,
        "return_3m_pct": ret_3m,
        "return_6m_pct": ret_6m,
        "return_12m_pct": ret_12m,
        "high_52w": high_52w,
        "low_52w": low_52w,
        "dma_20": dma_20,
        "dma_50": dma_50,
        "rsi": rsi,
        "macd_bullish": macd_bullish,
        "candle": candle_info,
        "fundamentals": fundamentals,
        "news": news_items,
        "macro": macro,
        "projections": projections,
        "preliminary_score_out_of_10": score,
    }


def build_prompt_multi_horizon(data: dict) -> str:
    news_text = (
        "\n".join(
            [
                f"- [{n.get('source', '')} | {n.get('publisher', '')}] {n.get('title', '')}"
                for n in data.get("news", [])
            ]
        )
        or "તાજા સમાચાર મળ્યા નથી."
    )
    m = data.get("macro", {})
    c = data["candle"]
    f = data.get("fundamentals", {})
    proj = data.get("projections", {})

    def fmt_p(k: str) -> str:
        item = proj.get(k, {})
        return (
            f"{item.get('label', k)}: Range +{item.get('up_pct')}% (₹{item.get('up_price')}) / "
            f"-{item.get('down_pct')}% (₹{item.get('down_price')}), "
            f"Target ₹{item.get('target_price')} (+{item.get('target_pct')}%), "
            f"SL ₹{item.get('stoploss_price')} (-{item.get('stoploss_pct')}%)"
        )

    horizons_block = "\n".join(
        [fmt_p("15d"), fmt_p("1m"), fmt_p("3m"), fmt_p("6m"), fmt_p("12m")]
    )

    return f"""
તમે એક શેરબજાર અને કંપની ફંડામેન્ટલ વિશ્લેષક છો. નાણાકીય સલાહ (buy/sell call) આપ્યા વગર **15 દિવસ, 1 મહિનો, 3 મહિના, 6 મહિના અને 12 મહિના** માટે ટૂંકું અને સ્પષ્ટ ગુજરાતી વિશ્લેષણ આપો:
1) **કંપનીની સ્થિતિ અને દેવાદાર:** Debt-to-Equity, Current Ratio, ROE, Profit Margin, P/E અને બિઝનેસ પોઝિશન.
2) **સમાચાર અને મેક્રો અસર:** સમાચાર, Nifty 50, VIX, USD/INR, Crude Oil, DXY, S&P 500.
3) **ટેકનિકલ અને કેન્ડલ:** Returns (5D–12M), 20-DMA/50-DMA, RSI, MACD, Candle, Volume.
4) **સમયગાળા મુજબ અંદાજ (15D, 1M, 3M, 6M, 12M):** Range, Target, Stop-Loss.
5) **સ્કોર (0–10) અને ટૂંકું કારણ** (પ્રારંભિક સ્કોર {data['preliminary_score_out_of_10']}/10).

ડેટા ({data['company_name']} / {data['symbol']} | Sector: {data['sector']}):
- ભાવ: ₹{data['price']} | 52W High/Low: ₹{data['high_52w']} / ₹{data['low_52w']}
- Returns: 5D {data['return_5d_pct']}% | 15D {data['return_15d_pct']}% | 1M {data['return_1m_pct']}% | 3M {data['return_3m_pct']}% | 6M {data['return_6m_pct']}% | 12M {data['return_12m_pct']}%
- Technical: 20-DMA ₹{data['dma_20']} | 50-DMA ₹{data['dma_50']} | RSI {data['rsi']} | MACD Bullish {data['macd_bullish']} | Candle: {c['last_candle']}, {c['pattern_hint']} | Vol: {c['volume_vs_20d_avg']}x
- Fundamentals: {f.get('debt_status')} | Total Debt: {f.get('total_debt')} | Total Cash: {f.get('total_cash')} | Current Ratio: {f.get('current_ratio')} | ROE: {f.get('roe_pct')}% | Profit Margin: {f.get('profit_margin_pct')}% | P/E: {f.get('pe_ratio')} | P/B: {f.get('pb_ratio')}
- Macro: Nifty {m.get('nifty_50', {}).get('last')} (15d {m.get('nifty_50', {}).get('chg_15d_pct')}%, 12m {m.get('nifty_50', {}).get('chg_12m_pct')}%), VIX {m.get('india_vix', {}).get('last')}, USD/INR {m.get('usd_inr', {}).get('last')}, Crude {m.get('crude_oil_wti', {}).get('last')}, DXY {m.get('us_dollar_index', {}).get('last')}, S&P 500 {m.get('sp500', {}).get('last')}
- Projections:
{horizons_block}
- સમાચાર:
{news_text}
"""


def call_gemini(prompt: str) -> str:
    if not gemini_client:
        return "GEMINI_API_KEY સેટ કરેલી નથી."
    candidate_models = ["gemini-3.5-flash-lite", "gemini-2.5-flash"]
    last_err = None
    for model_name in candidate_models:
        try:
            res = gemini_client.models.generate_content(
                model=model_name, contents=prompt
            )
            if getattr(res, "text", None):
                return res.text
        except Exception as e:
            last_err = e
    return f"Gemini Error: {last_err}"


def call_groq(prompt: str) -> str:
    if not GROQ_API_KEY:
        return "GROQ_API_KEY સેટ કરેલી નથી."
    models = ["llama-3.3-70b-versatile", "llama-3.1-8b-instant"]
    last_err = None
    for model_name in models:
        try:
            r = requests.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {GROQ_API_KEY}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": model_name,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.3,
                },
                timeout=22,
            )
            if r.status_code != 200:
                last_err = f"{r.status_code} ({model_name}): {r.text[:140]}"
                continue
            return r.json()["choices"][0]["message"]["content"]
        except Exception as e:
            last_err = e
    return f"Groq Error: {last_err}"


def call_openrouter(prompt: str) -> str:
    if not OPENROUTER_API_KEY:
        return "OPENROUTER_API_KEY સેટ કરેલી નથી."
    models = [
        "openrouter/free",
        "meta-llama/llama-3.3-70b-instruct:free",
    ]
    last_err = None
    for model_name in models:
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
                    "model": model_name,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.3,
                },
                timeout=25,
            )
            if r.status_code != 200:
                last_err = f"{r.status_code} ({model_name})"
                continue
            return r.json()["choices"][0]["message"]["content"]
        except Exception as e:
            last_err = e
    return f"OpenRouter Error: {last_err}"


def call_mistral(prompt: str) -> str:
    if not MISTRAL_API_KEY:
        return "MISTRAL_API_KEY સેટ કરેલી નથી."
    try:
        r = requests.post(
            "https://api.mistral.ai/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {MISTRAL_API_KEY}",
                "Content-Type": "application/json",
            },
            json={
                "model": "mistral-small-latest",
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.3,
            },
            timeout=20,
        )
        if r.status_code == 402:
            return (
                "Mistral 402 (Payment Required): તમારા Mistral API એકાઉન્ટમાં billing/credit "
                "સક્રિય નથી. બાકીના AI અને Combined Summary નીચે ઉપલબ્ધ છે."
            )
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"]
    except Exception as e:
        return f"Mistral Error: {e}"


def build_combined_summary(
    symbol: str,
    gemini_txt: str,
    groq_txt: str,
    openrouter_txt: str,
    mistral_txt: str,
) -> str:
    summary_prompt = f"""
{symbol} માટે 15D, 1M, 3M, 6M અને 12M ના AI વિશ્લેષણોનો **એક જ સંયુક્ત સારાંશ (Combined Summary)** સરળ ગુજરાતીમાં આપો (Error કે 402/404/Timeout નોંધ હોય તો તેને અવગણીને સફળ AI ના આધારે આપો):
1) **એકંદર મત:** Positive / Neutral / Negative
2) **કંપનીની દેવાદાર અને આર્થિક સ્થિતિ**
3) **15D થી 12M નો મુખ્ય ટ્રેન્ડ**
4) **મુખ્ય જોખમ અને સંયુક્ત સ્કોર (0–10)**

Gemini: {gemini_txt[:2200]}
Groq: {groq_txt[:2200]}
OpenRouter: {openrouter_txt[:2200]}
Mistral: {mistral_txt[:1200]}
"""
    if not gemini_txt.startswith("Gemini Error") and not gemini_txt.startswith("Gemini Timeout"):
        return call_gemini(summary_prompt)
    if not groq_txt.startswith("Groq Error") and not groq_txt.startswith("Groq Timeout"):
        return call_groq(summary_prompt)
    if not openrouter_txt.startswith("OpenRouter Error") and not openrouter_txt.startswith("OpenRouter Timeout"):
        return call_openrouter(summary_prompt)
    return call_gemini(summary_prompt)


def get_four_ai_analysis(data: dict) -> dict:
    if "error" in data:
        return {"error": data["error"]}
    prompt = build_prompt_multi_horizon(data)

    results = {
        "gemini": "Gemini Timeout (સમયમર્યાદા પૂરી થઈ)",
        "groq": "Groq Timeout (સમયમર્યાદા પૂરી થઈ)",
        "openrouter": "OpenRouter Timeout (સમયમર્યાદા પૂરી થઈ)",
        "mistral": "Mistral Timeout (સમયમર્યાદા પૂરી થઈ)",
    }

    pool = ThreadPoolExecutor(max_workers=4)
    try:
        futs = {
            pool.submit(call_gemini, prompt): "gemini",
            pool.submit(call_groq, prompt): "groq",
            pool.submit(call_openrouter, prompt): "openrouter",
            pool.submit(call_mistral, prompt): "mistral",
        }
        try:
            for fut in as_completed(futs, timeout=32):
                key = futs[fut]
                try:
                    results[key] = fut.result(timeout=1)
                except Exception as e:
                    results[key] = f"{key.capitalize()} Error: {e}"
        except FuturesTimeoutError:
            pass
    finally:
        pool.shutdown(wait=False, cancel_futures=True)

    combined_summary = build_combined_summary(
        data["symbol"],
        results["gemini"],
        results["groq"],
        results["openrouter"],
        results["mistral"],
    )
    return {
        "gemini": results["gemini"],
        "groq": results["groq"],
        "openrouter": results["openrouter"],
        "mistral": results["mistral"],
        "combined_summary": combined_summary,
    }


@app.get("/", response_class=HTMLResponse)
def home():
    return r"""
<!DOCTYPE html>
<html lang="gu">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Stock AI Research - 15D, 1M, 3M, 6M, 12M (Gemini + Groq + OpenRouter + Mistral)</title>
  <style>
    body {
      font-family: Arial, sans-serif;
      background: #eef3f8;
      color: #000000;
      font-size: 12px;
      margin: 0;
      padding: 14px;
    }
    .card {
      max-width: 920px;
      margin: auto;
      background: #ffffff;
      color: #000000;
      font-size: 12px;
      padding: 16px;
      border: 1px solid #cbd5e1;
      border-radius: 8px;
    }
    h2 {
      margin: 0 0 12px 0;
      padding: 10px 12px;
      font-size: 12px;
      color: #ffffff;
      background: linear-gradient(90deg, #1d4ed8, #0284c7);
      border-radius: 6px;
    }
    label {
      font-size: 12px;
      color: #000000;
      font-weight: bold;
    }
    textarea {
      width: 100%;
      padding: 8px;
      margin: 8px 0 12px;
      border-radius: 6px;
      border: 1px solid #94a3b8;
      background: #f8fafc;
      color: #000000;
      font-size: 12px;
      box-sizing: border-box;
    }
    .row {
      display: flex;
      gap: 10px;
      flex-wrap: wrap;
    }
    button {
      flex: 1;
      min-width: 180px;
      padding: 10px 12px;
      border: none;
      border-radius: 6px;
      font-weight: bold;
      font-size: 12px;
      cursor: pointer;
      color: #ffffff;
    }
    .row button:nth-child(1) { background: #15803d; }
    .row button:nth-child(2) { background: #1d4ed8; }
    .box {
      margin-top: 12px;
      white-space: pre-wrap;
      line-height: 1.5;
      background: #f8fafc;
      color: #000000;
      font-size: 12px;
      padding: 10px;
      border: 1px solid #cbd5e1;
      border-radius: 6px;
    }
    .ai-card {
      margin-top: 12px;
      color: #000000;
      font-size: 12px;
      border: 1px solid #cbd5e1;
      padding: 10px;
      border-radius: 6px;
      white-space: pre-wrap;
      line-height: 1.5;
      background: #ffffff;
    }
    #detailBox .ai-card:nth-of-type(2) { background: #eff6ff; border-left: 5px solid #2563eb; }
    #detailBox .ai-card:nth-of-type(3) { background: #f5f3ff; border-left: 5px solid #7c3aed; }
    #detailBox .ai-card:nth-of-type(4) { background: #f0fdfa; border-left: 5px solid #0d9488; }
    #detailBox .ai-card:nth-of-type(5) { background: #fff7ed; border-left: 5px solid #ea580c; }
    #detailBox .ai-card:nth-of-type(6) { background: #f0fdf4; border-left: 5px solid #16a34a; }
    .ai-title {
      font-weight: bold;
      color: #000000;
      font-size: 12px;
      border-bottom: 1px solid #cbd5e1;
      padding-bottom: 4px;
      margin-bottom: 6px;
    }
    table {
      width: 100%;
      border-collapse: collapse;
      font-size: 12px;
      color: #000000;
      background: #ffffff;
    }
    th {
      background: #dbeafe;
      color: #000000;
      padding: 7px 6px;
      text-align: left;
      font-size: 12px;
    }
    td {
      padding: 6px;
      text-align: left;
      border-top: 1px solid #e2e8f0;
      color: #000000;
      font-size: 12px;
    }
    td button {
      background: #0284c7;
      color: #ffffff;
      padding: 4px 8px;
      min-width: auto;
      border-radius: 4px;
    }
    .click-sym {
      color: #1d4ed8;
      font-weight: bold;
      cursor: pointer;
      text-decoration: underline;
    }
  </style>
</head>
<body>
  <div class="card">
    <h2>Stock AI Research (15D, 1M, 3M, 6M, 12M + Company Position - Fast Parallel 4 AI)</h2>
    <label>100 સુધીના શેર સિમ્બોલ (નવી લાઈન અથવા કોમાથી અલગ કરો):</label>
    <textarea id="symList" rows="5">BANKBARODA.NS
RELIANCE.NS
TCS.NS
HDFCBANK.NS
INFY.NS</textarea>
    <div class="row">
      <button onclick="scanBatch()">100 શેર સ્કેન કરો (Fast Score)</button>
      <button onclick="analyzeFirstDetail()">પહેલા શેરનું 4-AI વિશ્લેષણ (15D-12M + દેવા સ્થિતિ)</button>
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
      let html = "<table><thead><tr><th>#</th><th>Share</th><th>Price</th><th>15D %</th><th>12M %</th><th>RSI</th><th>Score</th><th>4-AI</th></tr></thead><tbody>";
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
      statusEl.textContent = `${sym} માટે ઝડપી 4-AI વિશ્લેષણ (15D–12M + દેવા સ્થિતિ) તૈયાર થઈ રહ્યું છે...`;
      detailEl.innerHTML = "<div class='box'>કૃપા કરીને થોડી રાહ જુઓ...</div>";

      try {
        const res = await fetch(`/analyze?symbol=${encodeURIComponent(sym)}`);
        const rawText = await res.text();
        let payload = null;
        try {
          payload = JSON.parse(rawText);
        } catch (jsonErr) {
          statusEl.textContent = "સર્વર તરફથી ભૂલ આવી.";
          detailEl.innerHTML = `<div class='box'>સર્વર રિસ્પોન્સ (JSON નથી): ${rawText}</div>`;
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
        const hLines = ["15d", "1m", "3m", "6m", "12m"].map(k => {
          const item = proj[k] || {};
          return `• ${item.label || k}: Range +${item.up_pct}% (₹${item.up_price}) / -${item.down_pct}% (₹${item.down_price}) | Target ₹${item.target_price} (+${item.target_pct}%) | SL ₹${item.stoploss_price} (-${item.stoploss_pct}%)`;
        }).join("\n");
        const newsStr = (d.news || []).map(n => `• [${n.source}] ${n.title} (${n.publisher})`).join("\n") || "સમાચાર મળ્યા નથી.";

        statusEl.textContent = `${d.company_name} (${d.symbol}) નું વિશ્લેષણ પૂર્ણ.`;
        detailEl.innerHTML = `
          <div class="box"><b>કંપની:</b> ${d.company_name} (${d.symbol}) | <b>સેક્ટર:</b> ${d.sector} | <b>ભાવ:</b> ₹${d.price}
<b>દેવા સ્થિતિ:</b> ${f.debt_status || "-"} | Current Ratio: ${f.current_ratio ?? "-"} | ROE: ${f.roe_pct ?? "-"}% | Profit Margin: ${f.profit_margin_pct ?? "-"}% | P/E: ${f.pe_ratio ?? "-"}
<b>Returns:</b> 5D ${d.return_5d_pct}% | 15D ${d.return_15d_pct}% | 1M ${d.return_1m_pct}% | 3M ${d.return_3m_pct}% | 6M ${d.return_6m_pct}% | 12M ${d.return_12m_pct}% | RSI: ${d.rsi}

<b>સમયગાળા મુજબ અંદાજ:</b>
${hLines}

<b>મળેલા સમાચાર:</b>
${newsStr}</div>
          <div class="ai-card"><div class="ai-title">1. Gemini View (15D, 1M, 3M, 6M, 12M + Position)</div>${ai.gemini || ""}</div>
          <div class="ai-card"><div class="ai-title">2. Groq View (15D, 1M, 3M, 6M, 12M + Position)</div>${ai.groq || ""}</div>
          <div class="ai-card"><div class="ai-title">3. OpenRouter View (15D, 1M, 3M, 6M, 12M + Position)</div>${ai.openrouter || ""}</div>
          <div class="ai-card"><div class="ai-title">4. Mistral View (15D, 1M, 3M, 6M, 12M + Position)</div>${ai.mistral || ""}</div>
          <div class="ai-card"><div class="ai-title">5. ચારેય AI નો સારાંશ (Combined Summary)</div>${ai.combined_summary || ""}</div>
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
        return get_stock_analysis_data(
            symbol.strip().upper(), include_macro=False, include_company_site=False
        )
    except Exception as e:
        return JSONResponse(status_code=200, content={"error": f"Fast Scan Error: {e}"})


@app.get("/analyze")
def analyze_stock(symbol: str = "BANKBARODA.NS"):
    try:
        stock_data = get_stock_analysis_data(
            symbol.strip().upper(), include_macro=True, include_company_site=True
        )
        ai_analyses = get_four_ai_analysis(stock_data)
        return {
            "data": stock_data,
            "ai_analyses": ai_analyses,
        }
    except Exception as e:
        return JSONResponse(
            status_code=200,
            content={"data": {"error": f"Analysis Error: {e}"}, "ai_analyses": {}},
        )
