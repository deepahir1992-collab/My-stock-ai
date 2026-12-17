import math
import os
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

app = FastAPI(title="Stock AI Research API")

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
client = genai.Client(api_key=GEMINI_API_KEY) if GEMINI_API_KEY else None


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
                        "chg_1m_pct": pct_change_safe(close, 22),
                    }
                    continue
        except Exception:
            pass
        result[key] = {
            "symbol": sym,
            "last": None,
            "chg_5d_pct": 0.0,
            "chg_1m_pct": 0.0,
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
    symbol: str, company_name: str, website: str = "", include_company_site: bool = True
) -> list:
    items = []
    seen_titles = set()
    headers = {"User-Agent": "Mozilla/5.0"}

    # 1. Famous Market Websites (Google News RSS)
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

    # 2. Company Official Website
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

    # 3. yfinance News (Backup)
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


def compute_projections(
    df: pd.DataFrame, price: float, rsi: float, macd_bullish: bool
) -> dict:
    close = df["Close"].dropna()
    daily_ret = close.pct_change().dropna()
    daily_vol = float(daily_ret.tail(60).std()) if len(daily_ret) >= 10 else 0.015
    daily_vol = max(0.008, min(0.05, daily_vol))

    # 1 Month (~21 trading days) expected volatility range
    move_1m_pct = round(daily_vol * math.sqrt(21) * 100, 2)
    move_1m_pct = max(4.0, min(35.0, move_1m_pct))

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

    up_1m_pct = round(move_1m_pct * (1.0 + max(0.0, bias * 0.4)), 2)
    down_1m_pct = round(move_1m_pct * (1.0 + max(0.0, -bias * 0.4)), 2)

    recent_low_20 = (
        float(df["Low"].tail(20).min())
        if "Low" in df.columns
        else price * (1 - move_1m_pct / 100.0)
    )
    recent_low_60 = (
        float(df["Low"].tail(60).min())
        if "Low" in df.columns
        else price * 0.85
    )
    recent_low_120 = (
        float(df["Low"].tail(120).min())
        if "Low" in df.columns
        else price * 0.78
    )

    t_1m_pct = round(max(3.5, up_1m_pct * 0.85), 2)
    sl_1m_pct = round(
        max(
            2.5,
            min(
                down_1m_pct,
                abs((price - recent_low_20) / price) * 100
                if price > recent_low_20
                else down_1m_pct,
            ),
        ),
        2,
    )
    t_3m_pct = round(max(7.0, move_1m_pct * math.sqrt(3) * (1.0 + bias * 0.3)), 2)
    sl_3m_pct = round(
        max(
            5.0,
            min(
                25.0,
                abs((price - recent_low_60) / price) * 100
                if price > recent_low_60
                else move_1m_pct * 1.2,
            ),
        ),
        2,
    )
    t_6m_pct = round(max(12.0, move_1m_pct * math.sqrt(6) * (1.0 + bias * 0.35)), 2)
    sl_6m_pct = round(
        max(
            8.0,
            min(
                35.0,
                abs((price - recent_low_120) / price) * 100
                if price > recent_low_120
                else move_1m_pct * 1.5,
            ),
        ),
        2,
    )

    return {
        "one_month_range": {
            "up_pct": up_1m_pct,
            "down_pct": down_1m_pct,
            "up_price": round(price * (1 + up_1m_pct / 100.0), 2),
            "down_price": round(price * (1 - down_1m_pct / 100.0), 2),
        },
        "horizons": {
            "1_month": {
                "target_pct": t_1m_pct,
                "target_price": round(price * (1 + t_1m_pct / 100.0), 2),
                "stoploss_pct": sl_1m_pct,
                "stoploss_price": round(price * (1 - sl_1m_pct / 100.0), 2),
            },
            "3_months": {
                "target_pct": t_3m_pct,
                "target_price": round(price * (1 + t_3m_pct / 100.0), 2),
                "stoploss_pct": sl_3m_pct,
                "stoploss_price": round(price * (1 - sl_3m_pct / 100.0), 2),
            },
            "6_months": {
                "target_pct": t_6m_pct,
                "target_price": round(price * (1 + t_6m_pct / 100.0), 2),
                "stoploss_pct": sl_6m_pct,
                "stoploss_price": round(price * (1 - sl_6m_pct / 100.0), 2),
            },
        },
    }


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
    try:
        info = ticker.info or {}
        sector = info.get("sector") or "Unknown"
        company_name = info.get("shortName") or info.get("longName") or symbol
        website = info.get("website") or ""
    except Exception:
        pass

    last_price = float(close.iloc[-1])
    ret_1m = pct_change_safe(close, 22)
    ret_3m = pct_change_safe(close, 66)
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
    projections = compute_projections(df, last_price, rsi, macd_bullish)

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
    score += 0.5 if last_price >= dma_20 else -0.5
    score += 0.5 if last_price >= dma_50 else -0.5

    if "Bullish" in candle_info["last_candle"] or "Hammer" in candle_info["pattern_hint"]:
        score += 0.4
    elif (
        "Bearish" in candle_info["last_candle"]
        or "Shooting Star" in candle_info["pattern_hint"]
    ):
        score -= 0.4

    if include_macro and macro:
        nifty_1m = macro.get("nifty_50", {}).get("chg_1m_pct", 0.0)
        vix_5d = macro.get("india_vix", {}).get("chg_5d_pct", 0.0)
        if nifty_1m > 1.5:
            score += 0.4
        elif nifty_1m < -1.5:
            score -= 0.4
        if vix_5d > 10.0:
            score -= 0.4

    score = round(max(0.0, min(10.0, score)), 1)

    return {
        "symbol": symbol,
        "company_name": company_name,
        "sector": sector,
        "price": round(last_price, 2),
        "return_1m_pct": ret_1m,
        "return_3m_pct": ret_3m,
        "high_52w": high_52w,
        "low_52w": low_52w,
        "dma_20": dma_20,
        "dma_50": dma_50,
        "rsi": rsi,
        "macd_bullish": macd_bullish,
        "candle": candle_info,
        "news": news_items,
        "macro": macro,
        "projections": projections,
        "preliminary_score_out_of_10": score,
    }


def get_gujarati_analysis(data: dict) -> str:
    if "error" in data:
        return data["error"]
    if not client:
        return "GEMINI_API_KEY સેટ કરેલી નથી."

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
    p = data["projections"]
    r1m = p["one_month_range"]
    h = p["horizons"]

    prompt = f"""
તમે એક શેરબજાર ડેટા વિશ્લેષક છો. નાણાકીય સલાહ (buy/sell call) આપ્યા વગર બરાબર નીચેના ક્રમમાં વિશ્લેષણ કરો (માત્ર શૈક્ષણિક/વિશ્લેષણાત્મક માહિતી):
1) **તાજા સમાચાર અને ઇવેન્ટ્સ (Famous Websites + Company Website + yfinance):** શેર અને તેના સેક્ટરને લાગતા સમાચારની સંભવિત અસર (Positive / Negative / Neutral) સમજાવો.
2) **રાષ્ટ્રીય અને આંતરરાષ્ટ્રીય અર્થતંત્રની અસર:** Nifty 50, India VIX, USD/INR, Crude Oil (WTI), Dollar Index (DXY), S&P 500 અને સેક્ટર ({data['sector']}) પર સંભવિત અસર સમજાવો.
3) **જૂનો ઐતિહાસિક ડેટા અને કેન્ડલ ચાર્ટ:** 1M/3M વળતર, 52W High/Low, 20-DMA/50-DMA, RSI, MACD તથા કેન્ડલ (O/H/L/C, પેટર્ન, Volume ratio) નું વિશ્લેષણ કરો.
4) **1-મહિનાની સંભવિત Up/Down રેન્જ અને Target / Stop-Loss (1M, 3M, 6M):**
   - 1M Range: Up {r1m['up_pct']}% (₹{r1m['up_price']}) / Down {r1m['down_pct']}% (₹{r1m['down_price']})
   - 1M Target: ₹{h['1_month']['target_price']} (+{h['1_month']['target_pct']}%) | Stop-Loss: ₹{h['1_month']['stoploss_price']} (-{h['1_month']['stoploss_pct']}%)
   - 3M Target: ₹{h['3_months']['target_price']} (+{h['3_months']['target_pct']}%) | Stop-Loss: ₹{h['3_months']['stoploss_price']} (-{h['3_months']['stoploss_pct']}%)
   - 6M Target: ₹{h['6_months']['target_price']} (+{h['6_months']['target_pct']}%) | Stop-Loss: ₹{h['6_months']['stoploss_price']} (-{h['6_months']['stoploss_pct']}%)
5) **અંતિમ સ્કોર (Final Score - 0 થી 10):** બધા મુદ્દાના અંતે Final Score (X.X / 10) અને ટૂંકું કારણ આપો (આધારભૂત સ્કોર {data['preliminary_score_out_of_10']}/10).

ડેટા ({data['company_name']} / {data['symbol']} | Sector: {data['sector']}):
- ભાવ: ₹{data['price']} | 1M: {data['return_1m_pct']}% | 3M: {data['return_3m_pct']}%
- 52W High/Low: ₹{data['high_52w']} / ₹{data['low_52w']} | 20-DMA: ₹{data['dma_20']} | 50-DMA: ₹{data['dma_50']}
- RSI (14): {data['rsi']} | MACD Bullish: {data['macd_bullish']}
- કેન્ડલ: {c['last_candle']}, {c['pattern_hint']} | O: ₹{c['day_open']}, H: ₹{c['day_high']}, L: ₹{c['day_low']}, C: ₹{c['day_close']} | Vol: {c['volume_vs_20d_avg']}x
- Macro: Nifty ({m.get('nifty_50', {}).get('last')} | 1m: {m.get('nifty_50', {}).get('chg_1m_pct')}%), VIX ({m.get('india_vix', {}).get('last')} | 5d: {m.get('india_vix', {}).get('chg_5d_pct')}%), USD/INR ({m.get('usd_inr', {}).get('last')}), Crude ({m.get('crude_oil_wti', {}).get('last')} | 1m: {m.get('crude_oil_wti', {}).get('chg_1m_pct')}%), DXY ({m.get('us_dollar_index', {}).get('last')}), S&P 500 ({m.get('sp500', {}).get('last')})
- સમાચાર:
{news_text}

જવાબ સ્પષ્ટ અને સરળ ગુજરાતીમાં આપો.
"""
    try:
        response = client.models.generate_content(
            model="gemini-3.5-flash-lite", contents=prompt
        )
        return response.text
    except Exception as e:
        return f"Gemini વિશ્લેષણમાં એરર આવી: {e}"


@app.get("/", response_class=HTMLResponse)
def home():
    return """
<!DOCTYPE html>
<html lang="gu">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Stock AI Research - 100 Share Batch & Full Analysis</title>
  <style>
    body { font-family: Arial, sans-serif; background: #0f172a; color: #f8fafc; margin: 0; padding: 14px; }
    .card { max-width: 820px; margin: auto; background: #1e293b; padding: 16px; border-radius: 12px; }
    h2 { margin-top: 0; }
    textarea { width: 100%; padding: 10px; margin: 8px 0 12px; border-radius: 8px; border: 1px solid #475569; background: #0f172a; color: #fff; font-size: 14px; box-sizing: border-box; }
    .row { display: flex; gap: 10px; flex-wrap: wrap; }
    button { flex: 1; min-width: 180px; padding: 12px; border: none; border-radius: 8px; font-weight: bold; font-size: 15px; cursor: pointer; }
    .btn-batch { background: #22c55e; color: #052e16; }
    .btn-detail { background: #38bdf8; color: #082f49; }
    .box { margin-top: 14px; white-space: pre-wrap; line-height: 1.5; background: #0f172a; padding: 12px; border-radius: 8px; }
    table { width: 100%; border-collapse: collapse; font-size: 13px; }
    th, td { padding: 8px 6px; text-align: left; border-top: 1px solid #334155; }
    th { color: #94a3b8; }
    .click-sym { color: #38bdf8; cursor: pointer; text-decoration: underline; }
  </style>
</head>
<body>
  <div class="card">
    <h2>Stock AI Research (100 Share List + Gemini AI)</h2>
    <label>100 સુધીના શેર સિમ્બોલ (નવી લાઈન અથવા કોમાથી અલગ કરો):</label>
    <textarea id="symList" rows="5">BANKBARODA.NS
RELIANCE.NS
TCS.NS
HDFCBANK.NS
INFY.NS</textarea>
    <div class="row">
      <button class="btn-batch" onclick="scanBatch()">100 શેર સ્કેન કરો (Fast Score)</button>
      <button class="btn-detail" onclick="analyzeFirstDetail()">પહેલા શેરનું પૂર્ણ AI વિશ્લેષણ</button>
    </div>
    <div id="status" class="box" style="display:none;"></div>
    <div id="tableBox" class="box" style="display:none; overflow-x:auto;"></div>
    <div id="detailBox" class="box" style="display:none;"></div>
  </div>

  <script>
    function getSymbols() {
      const raw = document.getElementById("symList").value || "";
      return [...new Set(raw.split(/[\n,]+/).map(s => s.trim().toUpperCase()).filter(Boolean))].slice(0, 100);
    }

    function renderTable(rows) {
      const tableEl = document.getElementById("tableBox");
      rows.sort((a, b) => (b.score ?? -99) - (a.score ?? -99));
      let html = "<table><thead><tr><th>#</th><th>Share</th><th>Price</th><th>RSI</th><th>News</th><th>Score</th><th>AI</th></tr></thead><tbody>";
      rows.forEach((r, idx) => {
        html += `<tr>
          <td>${idx + 1}</td>
          <td><span class="click-sym" onclick="analyzeDetail('${r.symbol}')">${r.symbol}</span></td>
          <td>${r.price !== null ? "₹" + r.price : "Err"}</td>
          <td>${r.rsi ?? "-"}</td>
          <td>${r.newsCount ?? 0}</td>
          <td><b>${r.score ?? "-"}</b></td>
          <td><button style="padding:4px 8px;min-width:auto;font-size:12px;background:#334155;color:#fff;" onclick="analyzeDetail('${r.symbol}')">Detail</button></td>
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
          const d = await res.json();
          if (d.error) {
            rows.push({ symbol: sym, price: null, rsi: "-", newsCount: 0, score: -1 });
          } else {
            rows.push({
              symbol: d.symbol,
              price: d.price,
              rsi: d.rsi,
              newsCount: (d.news || []).length,
              score: d.preliminary_score_out_of_10
            });
          }
        } catch (e) {
          rows.push({ symbol: sym, price: null, rsi: "-", newsCount: 0, score: -1 });
        }
        renderTable(rows);
      }
      statusEl.textContent = `પૂર્ણ થયું: ${symbols.length} શેર સ્કેન થયા. વિગતવાર AI રિપોર્ટ માટે શેરના નામ પર ક્લિક કરો.`;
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
      statusEl.textContent = `${sym} માટે News (Sites + Company) + Macro + History + Candle + Target/SL તૈયાર થઈ રહ્યું છે...`;
      detailEl.textContent = "કૃપા કરીને થોડી રાહ જુઓ...";

      try {
        const res = await fetch(`/analyze?symbol=${encodeURIComponent(sym)}`);
        const payload = await res.json();
        const d = payload.data || {};
        if (d.error) {
          statusEl.textContent = d.error;
          detailEl.textContent = d.error;
          return;
        }
        const p = d.projections || {};
        const r1m = p.one_month_range || {};
        const h = p.horizons || {};
        const newsStr = (d.news || []).map(n => `• [${n.source}] ${n.title} (${n.publisher})`).join("\n") || "સમાચાર મળ્યા નથી.";

        statusEl.textContent = `${d.company_name} (${d.symbol}) નું વિશ્લેષણ પૂર્ણ.`;
        detailEl.textContent =
          `કંપની: ${d.company_name} (${d.symbol}) | સેક્ટર: ${d.sector}\n` +
          `ભાવ: ₹${d.price} | 1M: ${d.return_1m_pct}% | 3M: ${d.return_3m_pct}% | RSI: ${d.rsi} | MACD Bullish: ${d.macd_bullish}\n` +
          `1M અંદાજિત રેન્જ: Up +${r1m.up_pct}% (₹${r1m.up_price}) / Down -${r1m.down_pct}% (₹${r1m.down_price})\n` +
          `1M Target / SL: ₹${h["1_month"]?.target_price} / ₹${h["1_month"]?.stoploss_price}\n` +
          `3M Target / SL: ₹${h["3_months"]?.target_price} / ₹${h["3_months"]?.stoploss_price}\n` +
          `6M Target / SL: ₹${h["6_months"]?.target_price} / ₹${h["6_months"]?.stoploss_price}\n\n` +
          `મળેલા સમાચાર:\n${newsStr}\n\n` +
          `વિગતવાર ગુજરાતી વિશ્લેષણ અને Final Score:\n${payload.gujarati_summary || ""}`;
      } catch (e) {
        statusEl.textContent = "ભૂલ આવી: " + e;
        detailEl.textContent = "ભૂલ આવી: " + e;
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
    summary = get_gujarati_analysis(stock_data)
    return {
        "data": stock_data,
        "gujarati_summary": summary,
    }
