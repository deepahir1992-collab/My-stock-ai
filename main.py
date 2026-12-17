import os
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from google import genai
import numpy as np
import pandas as pd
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


def fetch_news_items(symbol: str) -> list:
  try:
    t = yf.Ticker(symbol)
    raw_news = t.news or []
    items = []
    for n in raw_news[:6]:
      content = n.get("content") if isinstance(n, dict) else None
      if isinstance(content, dict):
        title = content.get("title") or ""
        pub = (content.get("provider") or {}).get("displayName") or ""
        pub_date = content.get("pubDate") or ""
      else:
        title = n.get("title") or "" if isinstance(n, dict) else ""
        pub = n.get("publisher") or "" if isinstance(n, dict) else ""
        pub_date = ""
      if title:
        items.append({"title": title, "publisher": pub, "date": pub_date})
    return items
  except Exception:
    return []


def get_stock_analysis_data(symbol: str = "BANKBARODA.NS") -> dict:
  ticker = yf.Ticker(symbol)
  df = ticker.history(period="1y", interval="1d")

  if df is None or df.empty:
    return {"error": f"{symbol} માટે હિસ્ટોરિકલ ડેટા મળ્યો નથી."}

  df = df.dropna(subset=["Close", "Open", "High", "Low"])
  close = df["Close"]
  if len(close) < 26:
    return {"error": f"{symbol} માટે પૂરતો ઐતિહાસિક ડેટા નથી."}

  # Sector / company info if available
  sector = "Unknown"
  company_name = symbol
  try:
    info = ticker.info or {}
    sector = info.get("sector") or "Unknown"
    company_name = info.get("shortName") or info.get("longName") or symbol
  except Exception:
    pass

  # 1. Historical trends & moving averages
  last_price = float(close.iloc[-1])
  ret_1m = pct_change_safe(close, 22)
  ret_3m = pct_change_safe(close, 66)
  high_52w = round(float(df["High"].max()), 2)
  low_52w = round(float(df["Low"].min()), 2)
  dma_20 = round(float(close.tail(20).mean()), 2)
  dma_50 = round(float(close.tail(50).mean()), 2) if len(close) >= 50 else dma_20

  # 2. RSI & MACD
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

  # 3. Candle & Volume analysis
  candle_info = analyze_candles(df)

  # 4. News & Events
  news_items = fetch_news_items(symbol)

  # 5. National & International Macro indicators
  macro = fetch_macro_indicators()

  # 6. Pre-score from historical + candle + macro context (AI will refine after full analysis)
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
  elif "Bearish" in candle_info["last_candle"] or "Shooting Star" in candle_info["pattern_hint"]:
    score -= 0.4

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
              f"- [{n.get('publisher', '')}] {n.get('title', '')}"
              for n in data.get("news", [])
          ]
      )
      or "તાજા સીધા સમાચાર ઉપલબ્ધ નથી."
  )

  m = data.get("macro", {})
  c = data["candle"]

  prompt = f"""
    તમે એક શેર બજાર ડેટા વિશ્લેષક છો. નાણાકીય સલાહ (buy/sell call) આપ્યા વગર બરાબર નીચેના 5 ક્રમમાં વિશ્લેષણ કરો અને સૌથી છેલ્લે અંતિમ સ્કોર આપો:

    1) **તાજા સમાચાર અને ઇવેન્ટ્સ (News & Events):** શેર અને તેના સેક્ટરને લાગતા તાજા સમાચાર/ઇવેન્ટ્સની સંભવિત અસર (Positive / Negative / Neutral) સમજાવો.
    2) **રાષ્ટ્રીય અર્થતંત્રની અસર (National Economy Impact):** ભારતીય બજાર (Nifty 50), India VIX, USD/INR અને શેરના સેક્ટર ({data['sector']}) પર સ્થાનિક મેક્રો પરિબળો (વ્યાજદર/ફુગાવો/નીતિ/રૂપિયાના વલણ) ની સંભવિત અસર સમજાવો.
    3) **આંતરરાષ્ટ્રીય અર્થતંત્રની અસર (International Economy Impact):** ક્રૂડ ઓઈલ (WTI), US Dollar Index (DXY), S&P 500 અને વૈશ્વિક પરિબળોની {data['symbol']} ({data['sector']}) પર અસર સમજાવો.
    4) **જૂનો ઐતિહાસિક ડેટા અને કેન્ડલ ચાર્ટ (Historical Data & Candle Chart):** 1M/3M વળતર, 52W High/Low, 20-DMA/50-DMA, RSI, MACD તથા છેલ્લી કેન્ડલ (O/H/L/C, પેટર્ન, Volume ratio) નું વિશ્લેષણ કરો.
    5) **અંતિમ સ્કોર (Final Score - 0 થી 10):** ઉપરના 1 થી 4 મુદ્દાઓનું વિશ્લેષણ પૂરું કર્યા પછી જ અંતિમ સ્કોર (જેમ કે `Final Score: X.X / 10`) અને તેનું ટૂંકું કારણ આપો (આધારભૂત પ્રારંભિક સ્કોર {data['preliminary_score_out_of_10']}/10 છે).

    ડેટા ({data['company_name']} / {data['symbol']} | Sector: {data['sector']}):
    - હાલનો ભાવ: ₹{data['price']} | 1M: {data['return_1m_pct']}% | 3M: {data['return_3m_pct']}%
    - 52W High / Low: ₹{data['high_52w']} / ₹{data['low_52w']} | 20-DMA: ₹{data['dma_20']} | 50-DMA: ₹{data['dma_50']}
    - RSI (14): {data['rsi']} | MACD Bullish: {data['macd_bullish']}
    - કેન્ડલ: {c['last_candle']}, {c['pattern_hint']} | O: ₹{c['day_open']}, H: ₹{c['day_high']}, L: ₹{c['day_low']}, C: ₹{c['day_close']} | Gap: {c['gap_vs_prev_close_pct']}% | Vol vs 20d avg: {c['volume_vs_20d_avg']}x
    - National Macro: Nifty 50 ({m.get('nifty_50', {}).get('last')} | 5d: {m.get('nifty_50', {}).get('chg_5d_pct')}% | 1m: {m.get('nifty_50', {}).get('chg_1m_pct')}%), India VIX ({m.get('india_vix', {}).get('last')} | 5d: {m.get('india_vix', {}).get('chg_5d_pct')}%), USD/INR ({m.get('usd_inr', {}).get('last')} | 1m: {m.get('usd_inr', {}).get('chg_1m_pct')}%)
    - International Macro: Crude Oil WTI ({m.get('crude_oil_wti', {}).get('last')} | 5d: {m.get('crude_oil_wti', {}).get('chg_5d_pct')}% | 1m: {m.get('crude_oil_wti', {}).get('chg_1m_pct')}%), US Dollar Index ({m.get('us_dollar_index', {}).get('last')} | 1m: {m.get('us_dollar_index', {}).get('chg_1m_pct')}%), S&P 500 ({m.get('sp500', {}).get('last')} | 1m: {m.get('sp500', {}).get('chg_1m_pct')}%)
    - તાજા સમાચાર:
    {news_text}

    જવાબ સ્પષ્ટ, વ્યવસ્થિત અને સરળ ગુજરાતીમાં આપો.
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
      <title>Stock AI Research</title>
      <style>
        body { font-family: Arial, sans-serif; background: #0f172a; color: #f8fafc; margin: 0; padding: 16px; }
        .card { max-width: 720px; margin: auto; background: #1e293b; padding: 16px; border-radius: 12px; }
        h2 { margin-top: 0; }
        input { width: 100%; padding: 12px; margin: 8px 0 12px; border-radius: 8px; border: 1px solid #475569; background: #0f172a; color: #fff; font-size: 16px; box-sizing: border-box; }
        button { width: 100%; padding: 12px; border: none; border-radius: 8px; background: #22c55e; color: #052e16; font-weight: bold; font-size: 16px; cursor: pointer; }
        .box { margin-top: 14px; white-space: pre-wrap; line-height: 1.55; background: #0f172a; padding: 12px; border-radius: 8px; }
      </style>
    </head>
    <body>
      <div class="card">
        <h2>Stock AI Research</h2>
        <label>Stock Symbol (e.g. BANKBARODA.NS, RELIANCE.NS, TCS.NS)</label>
        <input id="sym" value="BANKBARODA.NS" />
        <button onclick="analyze()">Full Research & Final Score</button>
        <div id="status" class="box" style="display:none;"></div>
        <div id="metrics" class="box" style="display:none;"></div>
        <div id="macroBox" class="box" style="display:none;"></div>
        <div id="newsBox" class="box" style="display:none;"></div>
        <div id="summary" class="box" style="display:none;"></div>
      </div>

      <script>
        async function analyze() {
          const sym = document.getElementById("sym").value.trim().toUpperCase();
          const statusEl = document.getElementById("status");
          const metricsEl = document.getElementById("metrics");
          const macroEl = document.getElementById("macroBox");
          const newsEl = document.getElementById("newsBox");
          const summaryEl = document.getElementById("summary");

          if (!sym) return;

          statusEl.style.display = "block";
          statusEl.textContent = "સમાચાર, રાષ્ટ્રીય-આંતરરાષ્ટ્રીય અર્થતંત્ર, જૂનો ડેટા અને કેન્ડલ ચાર્ટ તપાસાઈ રહ્યા છે...";
          metricsEl.style.display = "none";
          macroEl.style.display = "none";
          newsEl.style.display = "none";
          summaryEl.style.display = "none";

          try {
            const res = await fetch(`/analyze?symbol=${encodeURIComponent(sym)}`);
            const payload = await res.json();
            const d = payload.data || {};
            if (d.error) {
              statusEl.textContent = d.error;
              return;
            }

            const c = d.candle || {};
            const m = d.macro || {};
            statusEl.textContent = "સંપૂર્ણ વિશ્લેષણ પૂર્ણ થયું";

            metricsEl.style.display = "block";
            metricsEl.textContent =
              `શેર: ${d.company_name} (${d.symbol}) | સેક્ટર: ${d.sector}\n` +
              `ભાવ: ₹${d.price} | 1M / 3M વળતર: ${d.return_1m_pct}% / ${d.return_3m_pct}%\n` +
              `52W High / Low: ₹${d.high_52w} / ₹${d.low_52w} | 20-DMA / 50-DMA: ₹${d.dma_20} / ₹${d.dma_50}\n` +
              `RSI (14): ${d.rsi} | MACD Bullish: ${d.macd_bullish}\n` +
              `કેન્ડલ: ${c.last_candle} (${c.pattern_hint})\n` +
              `O: ₹${c.day_open} | H: ₹${c.day_high} | L: ₹${c.day_low} | C: ₹${c.day_close} | Vol: ${c.volume_vs_20d_avg}x`;

            macroEl.style.display = "block";
            macroEl.textContent =
              `રાષ્ટ્રીય અને આંતરરાષ્ટ્રીય મેક્રો ડેટા:\n` +
              `• Nifty 50: ${m.nifty_50?.last ?? "N/A"} (5d: ${m.nifty_50?.chg_5d_pct ?? 0}%, 1m: ${m.nifty_50?.chg_1m_pct ?? 0}%)\n` +
              `• India VIX: ${m.india_vix?.last ?? "N/A"} (5d: ${m.india_vix?.chg_5d_pct ?? 0}%)\n` +
              `• USD/INR: ${m.usd_inr?.last ?? "N/A"} (1m: ${m.usd_inr?.chg_1m_pct ?? 0}%)\n` +
              `• Crude Oil (WTI): ${m.crude_oil_wti?.last ?? "N/A"} (5d: ${m.crude_oil_wti?.chg_5d_pct ?? 0}%, 1m: ${m.crude_oil_wti?.chg_1m_pct ?? 0}%)\n` +
              `• Dollar Index (DXY): ${m.us_dollar_index?.last ?? "N/A"} (1m: ${m.us_dollar_index?.chg_1m_pct ?? 0}%)\n` +
              `• S&P 500: ${m.sp500?.last ?? "N/A"} (1m: ${m.sp500?.chg_1m_pct ?? 0}%)`;

            const newsList = (d.news || []).map(n => `• ${n.title} (${n.publisher || "News"})`).join("\n");
            newsEl.style.display = "block";
            newsEl.textContent = `તાજા સમાચાર:\n${newsList || "તાજા સમાચાર મળ્યા નથી."}`;

            summaryEl.style.display = "block";
            summaryEl.textContent = `વિગતવાર ગુજરાતી વિશ્લેષણ અને અંતિમ સ્કોર:\n${payload.gujarati_summary || ""}`;
          } catch (e) {
            statusEl.textContent = "ભૂલ આવી: " + e;
          }
        }
      </script>
    </body>
    </html>
    """


@app.get("/analyze")
def analyze_stock(symbol: str = "BANKBARODA.NS"):
  stock_data = get_stock_analysis_data(symbol.strip().upper())
  summary = get_gujarati_analysis(stock_data)
  return {
      "data": stock_data,
      "gujarati_summary": summary,
  }
