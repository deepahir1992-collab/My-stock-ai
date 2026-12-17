import math
import os
import time
import urllib.parse
import xml.etree.ElementTree as ET

from bs4 import BeautifulSoup
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from google import genai
import numpy as np
import pandas as pd
import requests
import yfinance as yf

app = FastAPI(title="Stock AI Research API (15 Days - 4 AI)")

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
    for key, sym in macro_symbols.items():
        try:
            hist = yf.Ticker(sym).history(period="2mo", interval="1d")
            if hist is not None and not hist.empty and "Close" in hist:
                close = hist["Close"].dropna()
                if not close.empty:
                    result[key] = {
                        "symbol": sym,
                        "last": round(float(close.iloc[-1]), 2),
                        "chg_5d_pct": pct_change_safe(close, 5),
                        "chg_15d_pct": pct_change_safe(close, 11),
                    }
                    continue
        except Exception:
            pass
        result[key] = {
            "symbol": sym,
            "last": None,
            "chg_5d_pct": 0.0,
            "chg_15d_pct": 0.0,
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
        resp = requests.get(rss_url, headers=headers, timeout=7)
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
            resp = requests.get(website, headers=headers, timeout=6)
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

    try:
        raw_news = yf.Ticker(symbol).news or []
        for n in raw_news[:3]:
            content = n.get("content") if isinstance(n, dict) else None
            if isinstance(content, dict):
                title = (content.get("title") or "").strip()
                pub = (content.get("provider") or {}).get(
                    "displayName"
                ) or "Yahoo Finance"
            else:
                title = (
                    (n.get("title") or "").strip() if isinstance(n, dict) else ""
                )
                pub = (
                    (n.get("publisher") or "Yahoo Finance")
                    if isinstance(n, dict)
                    else "Yahoo Finance"
                )
            if title and title not in seen_titles:
                seen_titles.add(title)
                items.append(
                    {"title": title, "publisher": pub, "source": "yfinance"}
                )
    except Exception:
        pass

    return items[:8]


def compute_15d_projections(
    df: pd.DataFrame, price: float, rsi: float, macd_bullish: bool
) -> dict:
    close = df["Close"].dropna()
    daily_ret = close.pct_change().dropna()
    daily_vol = float(daily_ret.tail(30).std()) if len(daily_ret) >= 10 else 0.015
    daily_vol = max(0.008, min(0.05, daily_vol))

    move_15d_pct = round(daily_vol * math.sqrt(11) * 100, 2)
    move_15d_pct = max(2.5, min(25.0, move_15d_pct))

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

    up_15d_pct = round(move_15d_pct * (1.0 + max(0.0, bias * 0.45)), 2)
    down_15d_pct = round(move_15d_pct * (1.0 + max(0.0, -bias * 0.45)), 2)

    recent_low_11 = (
        float(df["Low"].tail(11).min())
        if "Low" in df.columns
        else price * (1 - move_15d_pct / 100.0)
    )

    target_15d_pct = round(max(2.0, up_15d_pct * 0.85), 2)
    sl_15d_pct = round(
        max(
            1.8,
            min(
                down_15d_pct,
                abs((price - recent_low_11) / price) * 100
                if price > recent_low_11
                else down_15d_pct,
            ),
        ),
        2,
    )

    return {
        "horizon_days": 15,
        "range_15d": {
            "up_pct": up_15d_pct,
            "down_pct": down_15d_pct,
            "up_price": round(price * (1 + up_15d_pct / 100.0), 2),
            "down_price": round(price * (1 - down_15d_pct / 100.0), 2),
        },
        "target_15d": {
            "target_pct": target_15d_pct,
            "target_price": round(price * (1 + target_15d_pct / 100.0), 2),
        },
        "stoploss_15d": {
            "stoploss_pct": sl_15d_pct,
            "stoploss_price": round(price * (1 - sl_15d_pct / 100.0), 2),
        },
    }


def get_stock_analysis_data(
    symbol: str = "BANKBARODA.NS",
    include_macro: bool = True,
    include_company_site: bool = True,
) -> dict:
    ticker = yf.Ticker(symbol)
    df = ticker.history(period="6mo", interval="1d")
    if df is None or df.empty:
        return {"error": f"{symbol} માટે હિસ્ટોરિકલ ડેટા મળ્યો નથી."}

    df = df.dropna(subset=["Close", "Open", "High", "Low"])
    close = df["Close"]
    if len(close) < 26:
        return {"error": f"{symbol} માટે પૂરતો ઐતિહાસિક ડેટા નથી."}

    sector = "Unknown"
    company_name = symbol
    website = ""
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
    news_items = fetch_multi_source_news(
        symbol, company_name, website, include_company_site=include_company_site
    )
    macro = fetch_macro_indicators() if include_macro else {}
    projections = compute_15d_projections(df, last_price, rsi, macd_bullish)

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
        "high_52w": high_52w,
        "low_52w": low_52w,
        "dma_20": dma_20,
        "dma_50": dma_50,
        "rsi": rsi,
        "macd_bullish": macd_bullish,
        "candle": candle_info,
        "news": news_items,
        "macro": macro,
        "projections_15d": projections,
        "preliminary_score_out_of_10": score,
    }


def build_prompt_15d(data: dict) -> str:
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
    p = data["projections_15d"]
    r15 = p["range_15d"]
    t15 = p["target_15d"]
    sl15 = p["stoploss_15d"]

    return f"""
તમે એક શેરબજાર ડેટા વિશ્લેષક છો. નાણાકીય સલાહ (buy/sell call) આપ્યા વગર **માત્ર આગામી 15 દિવસ (15 Days Short-Term View)** ના આધારે બરાબર નીચેના ક્રમમાં ટૂંકું અને સ્પષ્ટ વિશ્લેષણ કરો (શૈક્ષણિક/વિશ્લેષણાત્મક માહિતી):
1) તાજા સમાચાર અને ઇવેન્ટ્સ (15 દિવસની Positive / Negative / Neutral અસર).
2) રાષ્ટ્રીય અને આંતરરાષ્ટ્રીય અર્થતંત્રની 15-દિવસીય અસર (Nifty 50, VIX, USD/INR, Crude Oil, DXY, S&P 500).
3) જૂનો ડેટા અને કેન્ડલ ચાર્ટ (5D/15D વળતર, 20-DMA/50-DMA, RSI, MACD, કેન્ડલ પેટર્ન, Volume).
4) 15D રેન્જ (Up +{r15['up_pct']}% ₹{r15['up_price']} / Down -{r15['down_pct']}% ₹{r15['down_price']}), 15D Target ₹{t15['target_price']} (+{t15['target_pct']}%), 15D Stop-Loss ₹{sl15['stoploss_price']} (-{sl15['stoploss_pct']}%).
5) 15-દિવસીય અંતિમ સ્કોર (Final Score - 0 થી 10 માંથી) અને ટૂંકું કારણ (પ્રારંભિક સ્કોર {data['preliminary_score_out_of_10']}/10).

ડેટા ({data['company_name']} / {data['symbol']} | Sector: {data['sector']}):
- ભાવ: ₹{data['price']} | 5D: {data['return_5d_pct']}% | 15D: {data['return_15d_pct']}%
- 52W High/Low: ₹{data['high_52w']} / ₹{data['low_52w']} | 20-DMA: ₹{data['dma_20']} | 50-DMA: ₹{data['dma_50']}
- RSI (14): {data['rsi']} | MACD Bullish: {data['macd_bullish']}
- કેન્ડલ: {c['last_candle']}, {c['pattern_hint']} | O: ₹{c['day_open']}, H: ₹{c['day_high']}, L: ₹{c['day_low']}, C: ₹{c['day_close']} | Vol: {c['volume_vs_20d_avg']}x
- Macro: Nifty ({m.get('nifty_50', {}).get('last')} | 15d: {m.get('nifty_50', {}).get('chg_15d_pct')}%), VIX ({m.get('india_vix', {}).get('last')} | 5d: {m.get('india_vix', {}).get('chg_5d_pct')}%), USD/INR ({m.get('usd_inr', {}).get('last')}), Crude ({m.get('crude_oil_wti', {}).get('last')} | 15d: {m.get('crude_oil_wti', {}).get('chg_15d_pct')}%), DXY ({m.get('us_dollar_index', {}).get('last')}), S&P 500 ({m.get('sp500', {}).get('last')})
- સમાચાર:
{news_text}

જવાબ સ્પષ્ટ અને સરળ ગુજરાતીમાં આપો.
"""


def call_gemini(prompt: str) -> str:
    if not gemini_client:
        return "GEMINI_API_KEY સેટ કરેલી નથી."
    candidate_models = [
        "gemini-2.5-flash",
        "gemini-2.5-flash-lite",
        "gemini-3.5-flash-lite",
    ]
    last_err = None
    for model_name in candidate_models:
        for attempt in range(2):
            try:
                res = gemini_client.models.generate_content(
                    model=model_name, contents=prompt
                )
                if getattr(res, "text", None):
                    return res.text
            except Exception as e:
                last_err = e
                err_str = str(e)
                if any(
                    code in err_str
                    for code in ["503", "429", "UNAVAILABLE", "RESOURCE_EXHAUSTED"]
                ):
                    time.sleep(1.5 * (attempt + 1))
                    continue
                break
    return f"Gemini Error: {last_err}"


def call_groq(prompt: str) -> str:
    if not GROQ_API_KEY:
        return "GROQ_API_KEY સેટ કરેલી નથી."
    urls = [
        "https://api.groq.com/openai/v1/chat/completions",
    ]
    models = ["llama-3.3-70b-versatile", "llama-3.1-8b-instant"]
    last_err = None
    for url in urls:
        for model_name in models:
            try:
                r = requests.post(
                    url,
                    headers={
                        "Authorization": f"Bearer {GROQ_API_KEY}",
                        "Content-Type": "application/json",
                    },
                    json={
                        "model": model_name,
                        "messages": [{"role": "user", "content": prompt}],
                        "temperature": 0.3,
                    },
                    timeout=35,
                )
                if r.status_code == 404:
                    last_err = f"404 for model {model_name} at {url}"
                    continue
                r.raise_for_status()
                return r.json()["choices"][0]["message"]["content"]
            except Exception as e:
                last_err = e
    return f"Groq Error: {last_err}"


def call_openrouter(prompt: str) -> str:
    if not OPENROUTER_API_KEY:
        return "OPENROUTER_API_KEY સેટ કરેલી નથી."
    models = [
        "meta-llama/llama-3.3-70b-instruct:free",
        "mistralai/mistral-small-3.1-24b-instruct:free",
        "openrouter/free",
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
                timeout=35,
            )
            if r.status_code in [404, 429]:
                last_err = f"{r.status_code} for model {model_name}"
                continue
            r.raise_for_status()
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
            timeout=35,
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
તમારી પાસે {symbol} માટે 15 દિવસના ચાર અલગ-અલગ AI વિશ્લેષણો છે.
કૃપા કરીને આ ચારેયનો **એક જ સંયુક્ત સારાંશ (Combined Summary)** સરળ ગુજરાતીમાં નીચેના મુદ્દાઓમાં આપો (જો કોઈ AI માં Error કે 402/404 નોંધ હોય તો તેને અવગણીને સફળ AI ના આધારે સારાંશ આપો):
1) **એકંદર મત (Consensus):** Positive / Neutral / Negative
2) **મુખ્ય સમાન મુદ્દાઓ:** AI વિશ્લેષણ શું કહે છે
3) **મુખ્ય જોખમ / ધ્યાનમાં રાખવા જેવી બાબતો**
4) **15-દિવસીય સંયુક્ત સ્કોર (0 થી 10)**

--- 1. Gemini View ---
{gemini_txt}

--- 2. Groq View ---
{groq_txt}

--- 3. OpenRouter View ---
{openrouter_txt}

--- 4. Mistral View ---
{mistral_txt}
"""
    return call_gemini(summary_prompt)


def get_four_ai_analysis(data: dict) -> dict:
    if "error" in data:
        return {"error": data["error"]}
    prompt = build_prompt_15d(data)
    gemini_txt = call_gemini(prompt)
    groq_txt = call_groq(prompt)
    openrouter_txt = call_openrouter(prompt)
    mistral_txt = call_mistral(prompt)
    combined_summary = build_combined_summary(
        data["symbol"], gemini_txt, groq_txt, openrouter_txt, mistral_txt
    )
    return {
        "gemini": gemini_txt,
        "groq": groq_txt,
        "openrouter": openrouter_txt,
        "mistral": mistral_txt,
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
  <title>Stock AI Research - 15 Days (Gemini + Groq + OpenRouter + Mistral)</title>
  <style>
    body {
      font-family: Arial, sans-serif;
      background: #f0f4f8;
      color: #000000;
      font-size: 12px;
      margin: 0;
      padding: 16px;
    }
    .card {
      max-width: 880px;
      margin: auto;
      background: #ffffff;
      color: #000000;
      font-size: 12px;
      padding: 18px;
      border: 1px solid #cbd5e1;
      border-radius: 10px;
      box-shadow: 0 4px 12px rgba(15, 23, 42, 0.08);
    }
    h2 {
      margin: 0 0 14px 0;
      padding: 10px 14px;
      font-size: 13px;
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
      padding: 10px;
      margin: 8px 0 12px;
      border-radius: 6px;
      border: 1px solid #94a3b8;
      background: #f8fafc;
      color: #000000;
      font-size: 12px;
      box-sizing: border-box;
    }
    textarea:focus {
      outline: none;
      border-color: #2563eb;
      background: #ffffff;
    }
    .row {
      display: flex;
      gap: 10px;
      flex-wrap: wrap;
    }
    button {
      flex: 1;
      min-width: 180px;
      padding: 10px 14px;
      border: none;
      border-radius: 6px;
      font-weight: bold;
      font-size: 12px;
      cursor: pointer;
      color: #ffffff;
      transition: opacity 0.2s;
    }
    button:hover {
      opacity: 0.9;
    }
    .row button:nth-child(1) {
      background: #16a34a;
    }
    .row button:nth-child(2) {
      background: #2563eb;
    }
    .box {
      margin-top: 12px;
      white-space: pre-wrap;
      line-height: 1.5;
      background: #f8fafc;
      color: #000000;
      font-size: 12px;
      padding: 12px;
      border: 1px solid #cbd5e1;
      border-radius: 6px;
    }
    .ai-card {
      margin-top: 12px;
      color: #000000;
      font-size: 12px;
      border: 1px solid #cbd5e1;
      padding: 12px;
      border-radius: 6px;
      white-space: pre-wrap;
      line-height: 1.55;
      background: #ffffff;
    }
    #detailBox .ai-card:nth-of-type(2) { background: #eff6ff; border-left: 5px solid #2563eb; }
    #detailBox .ai-card:nth-of-type(3) { background: #f5f3ff; border-left: 5px solid #7c3aed; }
    #detailBox .ai-card:nth-of-type(4) { background: #f0fdfa; border-left: 5px solid #0d9488; }
    #detailBox .ai-card:nth-of-type(5) { background: #fff7ed; border-left: 5px solid #ea580c; }
    #detailBox .ai-card:nth-of-type(6) { background: #f0fdf4; border-left: 5px solid #16a34a; border-color: #86efac; }
    .ai-title {
      font-weight: bold;
      color: #000000;
      font-size: 12px;
      border-bottom: 1px solid #cbd5e1;
      padding-bottom: 5px;
      margin-bottom: 8px;
    }
    table {
      width: 100%;
      border-collapse: collapse;
      font-size: 12px;
      color: #000000;
      background: #ffffff;
    }
    th {
      background: #e2e8f0;
      color: #000000;
      padding: 8px 6px;
      text-align: left;
      font-size: 12px;
    }
    td {
      padding: 7px 6px;
      text-align: left;
      border-top: 1px solid #e2e8f0;
      color: #000000;
      font-size: 12px;
    }
    tr:hover td {
      background: #f1f5f9;
    }
    td button {
      background: #0284c7 !important;
      color: #ffffff !important;
      padding: 4px 10px !important;
      min-width: auto !important;
      border-radius: 4px !important;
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
    <h2>Stock AI Research (15 Days View - Gemini + Groq + OpenRouter + Mistral)</h2>
    <label>100 સુધીના શેર સિમ્બોલ (નવી લાઈન અથવા કોમાથી અલગ કરો):</label>
    <textarea id="symList" rows="5">BANKBARODA.NS
RELIANCE.NS
TCS.NS
HDFCBANK.NS
INFY.NS</textarea>
    <div class="row">
      <button onclick="scanBatch()">100 શેર સ્કેન કરો (15D Fast Score)</button>
      <button onclick="analyzeFirstDetail()">પહેલા શેરનું 4-AI વિશ્લેષણ + સારાંશ</button>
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
      let html = "<table><thead><tr><th>#</th><th>Share</th><th>Price</th><th>15D %</th><th>RSI</th><th>Score</th><th>4-AI</th></tr></thead><tbody>";
      rows.forEach((r, idx) => {
        html += `<tr>
          <td>${idx + 1}</td>
          <td><span class="click-sym" onclick="analyzeDetail('${r.symbol}')">${r.symbol}</span></td>
          <td>${r.price !== null ? "₹" + r.price : "Err"}</td>
          <td>${r.ret15 !== undefined ? r.ret15 + "%" : "-"}</td>
          <td>${r.rsi ?? "-"}</td>
          <td><b>${r.score ?? "-"}</b></td>
          <td><button style="padding:4px 8px;min-width:auto;" onclick="analyzeDetail('${r.symbol}')">Detail</button></td>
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
        statusEl.textContent = `15-દિવસીય સ્કેન ચાલુ છે: ${i + 1} / ${symbols.length} (${sym})...`;
        try {
          const res = await fetch(`/analyze-fast?symbol=${encodeURIComponent(sym)}`);
          const d = await res.json();
          if (d.error) {
            rows.push({ symbol: sym, price: null, ret15: "-", rsi: "-", score: -1 });
          } else {
            rows.push({
              symbol: d.symbol,
              price: d.price,
              ret15: d.return_15d_pct,
              rsi: d.rsi,
              score: d.preliminary_score_out_of_10
            });
          }
        } catch (e) {
          rows.push({ symbol: sym, price: null, ret15: "-", rsi: "-", score: -1 });
        }
        renderTable(rows);
      }
      statusEl.textContent = `પૂર્ણ થયું: ${symbols.length} શેર સ્કેન થયા. 4-AI રિપોર્ટ અને સારાંશ માટે શેરના નામ પર ક્લિક કરો.`;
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
      statusEl.textContent = `${sym} માટે Gemini, Groq, OpenRouter અને Mistral નું 15-દિવસીય વિશ્લેષણ + સારાંશ તૈયાર થઈ રહ્યું છે...`;
      detailEl.innerHTML = "<div class='box'>કૃપા કરીને થોડી રાહ જુઓ...</div>";

      try {
        const res = await fetch(`/analyze?symbol=${encodeURIComponent(sym)}`);
        const payload = await res.json();
        const d = payload.data || {};
        const ai = payload.ai_analyses || {};
        if (d.error) {
          statusEl.textContent = d.error;
          detailEl.innerHTML = `<div class='box'>${d.error}</div>`;
          return;
        }
        const p = d.projections_15d || {};
        const r15 = p.range_15d || {};
        const t15 = p.target_15d || {};
        const sl15 = p.stoploss_15d || {};
        const newsStr = (d.news || []).map(n => `• [${n.source}] ${n.title} (${n.publisher})`).join("\n") || "સમાચાર મળ્યા નથી.";

        statusEl.textContent = `${d.company_name} (${d.symbol}) નું 4-AI વિશ્લેષણ અને સારાંશ પૂર્ણ.`;
        detailEl.innerHTML = `
          <div class="box"><b>કંપની:</b> ${d.company_name} (${d.symbol}) | <b>સેક્ટર:</b> ${d.sector}
<b>ભાવ:</b> ₹${d.price} | 5D: ${d.return_5d_pct}% | 15D: ${d.return_15d_pct}% | RSI: ${d.rsi} | MACD Bullish: ${d.macd_bullish}
<b>15D અંદાજિત રેન્જ:</b> Up +${r15.up_pct}% (₹${r15.up_price}) / Down -${r15.down_pct}% (₹${r15.down_price})
<b>15D Target:</b> ₹${t15.target_price} (+${t15.target_pct}%) | <b>15D Stop-Loss:</b> ₹${sl15.stoploss_price} (-${sl15.stoploss_pct}%)

<b>મળેલા સમાચાર:</b>
${newsStr}</div>
          <div class="ai-card"><div class="ai-title">1. Gemini View (15 Days)</div>${ai.gemini || ""}</div>
          <div class="ai-card"><div class="ai-title">2. Groq View (15 Days)</div>${ai.groq || ""}</div>
          <div class="ai-card"><div class="ai-title">3. OpenRouter View (15 Days)</div>${ai.openrouter || ""}</div>
          <div class="ai-card"><div class="ai-title">4. Mistral View (15 Days)</div>${ai.mistral || ""}</div>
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
    return get_stock_analysis_data(
        symbol.strip().upper(), include_macro=False, include_company_site=False
    )


@app.get("/analyze")
def analyze_stock(symbol: str = "BANKBARODA.NS"):
    stock_data = get_stock_analysis_data(
        symbol.strip().upper(), include_macro=True, include_company_site=True
    )
    ai_analyses = get_four_ai_analysis(stock_data)
    return {
        "data": stock_data,
        "ai_analyses": ai_analyses,
    }
