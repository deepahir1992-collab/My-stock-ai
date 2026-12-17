import math
import os
import re
import time
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from google import genai
import numpy as np
import pandas as pd
import yfinance as yf

app = FastAPI(title="Stock AI Research API")

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
client = genai.Client(api_key=GEMINI_API_KEY) if GEMINI_API_KEY else None

DEFAULT_WATCHLIST = [
    "BANKBARODA.NS",
    "RELIANCE.NS",
    "TCS.NS",
    "HDFCBANK.NS",
    "ICICIBANK.NS",
    "INFY.NS",
]

_MACRO_CACHE = {"ts": 0.0, "data": None}


def clean_gujarati_text(text: str) -> str:
  if not text:
    return ""
  text = re.sub(r"^#{1,6}\s*", "", text, flags=re.MULTILINE)
  text = text.replace("**", "").replace("__", "")
  text = re.sub(r"^\s*\*\s+", "• ", text, flags=re.MULTILINE)
  return text.strip()


def pct_change_safe(series: pd.Series, lookback: int) -> float:
  if series is None:
    return 0.0
  s = series.dropna()
  if len(s) <= lookback:
    return 0.0
  prev = float(s.iloc[-(lookback + 1)])
  curr = float(s.iloc[-1])
  if prev == 0:
    return 0.0
  return round(((curr - prev) / prev) * 100, 2)


def fetch_macro_indicators() -> dict:
  now = time.time()
  if _MACRO_CACHE["data"] is not None and (now - _MACRO_CACHE["ts"]) < 300:
    return _MACRO_CACHE["data"]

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

  _MACRO_CACHE["ts"] = now
  _MACRO_CACHE["data"] = result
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
    for n in raw_news[:5]:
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


def compute_projections(
    df: pd.DataFrame, price: float, rsi: float, macd_bullish: bool
) -> dict:
  close = df["Close"].dropna()
  daily_ret = close.pct_change().dropna()
  daily_vol = float(daily_ret.tail(60).std()) if len(daily_ret) >= 10 else 0.015
  daily_vol = max(0.008, min(0.05, daily_vol))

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

  up_1m_price = round(price * (1 + up_1m_pct / 100.0), 2)
  down_1m_price = round(price * (1 - down_1m_pct / 100.0), 2)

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
              (
                  abs((price - recent_low_20) / price) * 100
                  if price > recent_low_20
                  else down_1m_pct
              ),
          ),
      ),
      2,
  )

  t_3m_pct = round(
      max(7.0, move_1m_pct * math.sqrt(3) * (1.0 + bias * 0.3)), 2
  )
  sl_3m_pct = round(
      max(
          5.0,
          min(
              25.0,
              (
                  abs((price - recent_low_60) / price) * 100
                  if price > recent_low_60
                  else move_1m_pct * 1.2
              ),
          ),
      ),
      2,
  )

  t_6m_pct = round(
      max(12.0, move_1m_pct * math.sqrt(6) * (1.0 + bias * 0.35)), 2
  )
  sl_6m_pct = round(
      max(
          8.0,
          min(
              35.0,
              (
                  abs((price - recent_low_120) / price) * 100
                  if price > recent_low_120
                  else move_1m_pct * 1.5
              ),
          ),
      ),
      2,
  )

  return {
      "one_month_range": {
          "up_pct": up_1m_pct,
          "down_pct": down_1m_pct,
          "up_price": up_1m_price,
          "down_price": down_1m_price,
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
    symbol: str = "BANKBARODA.NS", shared_macro=None
) -> dict:
  try:
    ticker = yf.Ticker(symbol)
    df = ticker.history(period="1y", interval="1d")
  except Exception as e:
    return {"error": f"{symbol} માટે ડેટા લાવવામાં ભૂલ: {e}"}

  if df is None or df.empty:
    return {"error": f"{symbol} માટે હિસ્ટોરિકલ ડેટા મળ્યો નથી."}

  df = df.dropna(subset=["Close", "Open", "High", "Low"])
  close = df["Close"]
  if len(close) < 26:
    return {"error": f"{symbol} માટે પૂરતો ઐતિહાસિક ડેટા નથી."}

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
  news_items = fetch_news_items(symbol)
  macro = shared_macro if shared_macro is not None else fetch_macro_indicators()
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

  if (
      "Bullish" in candle_info["last_candle"]
      or "Hammer" in candle_info["pattern_hint"]
  ):
    score += 0.4
  elif (
      "Bearish" in candle_info["last_candle"]
      or "Shooting Star" in candle_info["pattern_hint"]
  ):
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
      "company_name": symbol,
      "sector": "NSE Equity",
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


def find_best_stock(symbols=None) -> dict:
  raw_list = symbols if symbols else DEFAULT_WATCHLIST
  candidates = [s.strip().upper() for s in raw_list if s and s.strip()]
  if not candidates:
    candidates = DEFAULT_WATCHLIST

  shared_macro = fetch_macro_indicators()
  evaluated = []
  skipped = []

  for sym in candidates[:8]:
    item = get_stock_analysis_data(sym, shared_macro=shared_macro)
    if "error" in item:
      skipped.append({"symbol": sym, "reason": item["error"]})
      continue
    evaluated.append(item)

  if not evaluated:
    return {
        "error": "આપેલા શેરોમાંથી કોઈ પણ શેર માટે પૂરતો ડેટા મળ્યો નથી.",
        "skipped": skipped,
    }

  evaluated.sort(
      key=lambda x: (
          x.get("preliminary_score_out_of_10", 0.0),
          x.get("return_1m_pct", 0.0),
      ),
      reverse=True,
  )

  best = evaluated[0]
  ranking = [
      {
          "rank": idx + 1,
          "symbol": x["symbol"],
          "company_name": x["company_name"],
          "sector": x["sector"],
          "price": x["price"],
          "score_out_of_10": x["preliminary_score_out_of_10"],
          "return_1m_pct": x["return_1m_pct"],
          "up_1m_pct": x["projections"]["one_month_range"]["up_pct"],
          "down_1m_pct": x["projections"]["one_month_range"]["down_pct"],
      }
      for idx, x in enumerate(evaluated)
  ]

  summary = ""
  if client:
    ranking_lines = "\n".join(
        [
            f"{r['rank']}. {r['symbol']} - Score: {r['score_out_of_10']}/10, ભાવ: ₹{r['price']}, 1M: {r['return_1m_pct']}%, 1M Range: +{r['up_1m_pct']}% / -{r['down_1m_pct']}%"
            for r in ranking
        ]
    )
    h = best["projections"]["horizons"]
    prompt = f"""
        તમે એક શેર બજાર ડેટા વિશ્લેષક છો. નાણાકીય સલાહ આપ્યા વગર, તપાસાયેલા શેરોમાંથી સૌથી વધુ સ્કોર ધરાવતા Best Stock ({best['symbol']}) વિશે સાદા, ચોખ્ખા ગુજરાતીમાં સમજાવો (Markdown # કે ** ચિહ્નો ન વાપરો):
        1) Best Stock પસંદગીનું કારણ: {best['symbol']} કેમ {best['preliminary_score_out_of_10']}/10 સ્કોર સાથે ટોચ પર છે.
        2) 1-મહિનાની સંભવિત Up / Down રેન્જ: +{best['projections']['one_month_range']['up_pct']}% (₹{best['projections']['one_month_range']['up_price']}) થી -{best['projections']['one_month_range']['down_pct']}% (₹{best['projections']['one_month_range']['down_price']}).
        3) 1M / 3M / 6M Target અને Stop-Loss:
           - 1 મહિનો: Target ₹{h['1_month']['target_price']} | SL ₹{h['1_month']['stoploss_price']}
           - 3 મહિના: Target ₹{h['3_months']['target_price']} | SL ₹{h['3_months']['stoploss_price']}
           - 6 મહિના: Target ₹{h['6_months']['target_price']} | SL ₹{h['6_months']['stoploss_price']}
        4) બાકીના શેરોની સરખામણી અને નોંધ કે આ માત્ર ટેકનિકલ/મેક્રો/વોલેટિલિટી ડેટા આધારિત અંદાજ છે.

        રેન્કિંગ ડેટા:
        {ranking_lines}
        """
    try:
      resp = client.models.generate_content(
          model="gemini-3.5-flash-lite", contents=prompt
      )
      summary = clean_gujarati_text(resp.text)
    except Exception as e:
      summary = f"Gemini સમરીમાં એરર આવી: {e}"
  else:
    summary = "GEMINI_API_KEY સેટ કરેલી નથી."

  return {
      "best_stock": best,
      "ranking": ranking,
      "skipped": skipped,
      "gujarati_summary": summary,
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
  p = data.get("projections", {})
  r1m = p.get("one_month_range", {})
  h = p.get("horizons", {})
  h1 = h.get("1_month", {})
  h3 = h.get("3_months", {})
  h6 = h.get("6_months", {})

  prompt = f"""
    તમે એક શેર બજાર ડેટા વિશ્લેષક છો. નાણાકીય સલાહ આપ્યા વગર બરાબર નીચેના ક્રમમાં સાદા, ચોખ્ખા ગુજરાતીમાં વિશ્લેષણ કરો (Markdown # કે ** ચિહ્નો ન વાપરો):

    1) તાજા સમાચાર અને ઇવેન્ટ્સ: શેર અને સેક્ટરને લગતા તાજા સમાચાર/ઇવેન્ટ્સની અસર સમજાવો.
    2) રાષ્ટ્રીય અને આંતરરાષ્ટ્રીય અર્થતંત્રની અસર: Nifty 50, India VIX, USD/INR, Crude Oil, Dollar Index (DXY), S&P 500 અને સેક્ટર પર તેની અસર સમજાવો.
    3) જૂનો ઐતિહાસિક ડેટા અને કેન્ડલ ચાર્ટ: 1M/3M વળતર, 52W High/Low, 20-DMA/50-DMA, RSI, MACD અને છેલ્લી કેન્ડલ (O/H/L/C, પેટર્ન, Volume) સમજાવો.
    4) 1 મહિનામાં સંભવિત Up / Down રેન્જ: આગામી 1 મહિનામાં શેર આશરે કેટલો ઉપર (+{r1m.get('up_pct')}% / ₹{r1m.get('up_price')}) અથવા નીચે (-{r1m.get('down_pct')}% / ₹{r1m.get('down_price')}) જઈ શકે અને તેનું કારણ જણાવો.
    5) અલગ-અલગ સમયગાળા/મહિના મુજબ Target અને Stop-Loss:
       - 1 મહિનો: Target ₹{h1.get('target_price')} (+{h1.get('target_pct')}%) | Stop-Loss ₹{h1.get('stoploss_price')} (-{h1.get('stoploss_pct')}%)
       - 3 મહિના: Target ₹{h3.get('target_price')} (+{h3.get('target_pct')}%) | Stop-Loss ₹{h3.get('stoploss_price')} (-{h3.get('stoploss_pct')}%)
       - 6 મહિના: Target ₹{h6.get('target_price')} (+{h6.get('target_pct')}%) | Stop-Loss ₹{h6.get('stoploss_price')} (-{h6.get('stoploss_pct')}%)
       આ દરેક સ્તર કેમ નક્કી થયા તેનો ટૂંકો અર્થ સમજાવો અને નોંધ લખો કે આ માત્ર ટેકનિકલ/વોલેટિલિટી આધારિત અંદાજ છે.
    6) અંતિમ સ્કોર (Final Score - 0 થી 10): બધા વિશ્લેષણ પછી અંતે Final Score (0 થી 10 માંથી) આપો (પ્રારંભિક સ્કોર {data['preliminary_score_out_of_10']}/10 છે).

    ડેટા ({data['symbol']}):
    - હાલનો ભાવ: ₹{data['price']} | 1M: {data['return_1m_pct']}% | 3M: {data['return_3m_pct']}%
    - 52W High / Low: ₹{data['high_52w']} / ₹{data['low_52w']} | 20-DMA: ₹{data['dma_20']} | 50-DMA: ₹{data['dma_50']}
    - RSI (14): {data['rsi']} | MACD Bullish: {data['macd_bullish']}
    - કેન્ડલ: {c['last_candle']}, {c['pattern_hint']} | O: ₹{c['day_open']}, H: ₹{c['day_high']}, L: ₹{c['day_low']}, C: ₹{c['day_close']} | Vol vs 20d avg: {c['volume_vs_20d_avg']}x
    - National Macro: Nifty 50 ({m.get('nifty_50', {}).get('last')} | 5d: {m.get('nifty_50', {}).get('chg_5d_pct')}% | 1m: {m.get('nifty_50', {}).get('chg_1m_pct')}%), India VIX ({m.get('india_vix', {}).get('last')} | 5d: {m.get('india_vix', {}).get('chg_5d_pct')}%), USD/INR ({m.get('usd_inr', {}).get('last')} | 1m: {m.get('usd_inr', {}).get('chg_1m_pct')}%)
    - International Macro: Crude Oil WTI ({m.get('crude_oil_wti', {}).get('last')} | 5d: {m.get('crude_oil_wti', {}).get('chg_5d_pct')}% | 1m: {m.get('crude_oil_wti', {}).get('chg_1m_pct')}%), US Dollar Index ({m.get('us_dollar_index', {}).get('last')} | 1m: {m.get('us_dollar_index', {}).get('chg_1m_pct')}%), S&P 500 ({m.get('sp500', {}).get('last')} | 1m: {m.get('sp500', {}).get('chg_1m_pct')}%)
    - તાજા સમાચાર:
    {news_text}
    """

  try:
    response = client.models.generate_content(
        model="gemini-3.5-flash-lite", contents=prompt
    )
    return clean_gujarati_text(response.text)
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
        .card { max-width: 740px; margin: auto; background: #1e293b; padding: 16px; border-radius: 12px; }
        h2 { margin-top: 0; }
        label { display: block; margin-top: 8px; font-size: 14px; color: #cbd5e1; }
        input { width: 100%; padding: 12px; margin: 6px 0 12px; border-radius: 8px; border: 1px solid #475569; background: #0f172a; color: #fff; font-size: 15px; box-sizing: border-box; }
        .btn-row { display: flex; gap: 10px; flex-wrap: wrap; }
        button { flex: 1; min-width: 200px; padding: 12px; border: none; border-radius: 8px; font-weight: bold; font-size: 15px; cursor: pointer; }
        .btn-green { background: #22c55e; color: #052e16; }
        .btn-blue { background: #38bdf8; color: #082f49; }
        .box { margin-top: 14px; white-space: pre-wrap; line-height: 1.55; background: #0f172a; padding: 12px; border-radius: 8px; }
      </style>
    </head>
    <body>
      <div class="card">
        <h2>Stock AI Research</h2>
        <label>Single Stock Symbol (એક શેરનું વિશ્લેષણ)</label>
        <input id="sym" value="BANKBARODA.NS" />

        <label>Watchlist for Best Stock (કોમાથી અલગ કરેલા શેરો)</label>
        <input id="watchlist" value="BANKBARODA.NS, RELIANCE.NS, TCS.NS, HDFCBANK.NS, ICICIBANK.NS, INFY.NS" />

        <div class="btn-row">
          <button id="btnSingle" type="button" class="btn-green" onclick="analyzeSingle()">Analyze Single Stock</button>
          <button id="btnBest" type="button" class="btn-blue" onclick="findBest()">Find Best Stock</button>
        </div>

        <div id="status" class="box" style="display:none;"></div>
        <div id="projBox" class="box" style="display:none;"></div>
        <div id="metrics" class="box" style="display:none;"></div>
        <div id="macroBox" class="box" style="display:none;"></div>
        <div id="newsBox" class="box" style="display:none;"></div>
        <div id="summary" class="box" style="display:none;"></div>
      </div>

      <script>
        function setBusy(busy) {
          document.getElementById("btnSingle").disabled = busy;
          document.getElementById("btnBest").disabled = busy;
        }

        function hideAllBoxes() {
          ["projBox", "metrics", "macroBox", "newsBox", "summary"].forEach(id => {
            document.getElementById(id).style.display = "none";
          });
        }

        async function analyzeSingle() {
          const sym = document.getElementById("sym").value.trim().toUpperCase();
          const statusEl = document.getElementById("status");
          if (!sym) return;

          setBusy(true);
          statusEl.style.display = "block";
          statusEl.textContent = `${sym} માટે સમાચાર, મેક્રો અસર, ચાર્ટ અને Target/SL ગણાઈ રહ્યા છે...`;
          hideAllBoxes();

          try {
            const res = await fetch(`/analyze?symbol=${encodeURIComponent(sym)}`);
            if (!res.ok) {
              throw new Error(`HTTP ${res.status}`);
            }
            const payload = await res.json();
            const d = payload.data || {};
            if (d.error) {
              statusEl.textContent = d.error;
              return;
            }

            const c = d.candle || {};
            const m = d.macro || {};
            const p = d.projections || {};
            const r1m = p.one_month_range || {};
            const h = p.horizons || {};
            const h1 = h["1_month"] || {};
            const h3 = h["3_months"] || {};
            const h6 = h["6_months"] || {};
            const scoreVal = d.preliminary_score_out_of_10 ?? "N/A";

            statusEl.textContent = "સિંગલ શેર વિશ્લેષણ પૂર્ણ થયું";

            const projEl = document.getElementById("projBox");
            projEl.style.display = "block";
            projEl.textContent =
              `1 મહિનાની સંભવિત રેન્જ (હાલનો ભાવ ₹${d.price}):\n` +
              `• ઉપર (Up): +${r1m.up_pct}% (₹${r1m.up_price})\n` +
              `• નીચે (Down): -${r1m.down_pct}% (₹${r1m.down_price})\n\n` +
              `સમયગાળા મુજબ Target અને Stop-Loss:\n` +
              `• 1 મહિનો: Target ₹${h1.target_price} (+${h1.target_pct}%) | SL ₹${h1.stoploss_price} (-${h1.stoploss_pct}%)\n` +
              `• 3 મહિના: Target ₹${h3.target_price} (+${h3.target_pct}%) | SL ₹${h3.stoploss_price} (-${h3.stoploss_pct}%)\n` +
              `• 6 મહિના: Target ₹${h6.target_price} (+${h6.target_pct}%) | SL ₹${h6.stoploss_price} (-${h6.stoploss_pct}%)`;

            const metricsEl = document.getElementById("metrics");
            metricsEl.style.display = "block";
            metricsEl.textContent =
              `શેર: ${d.symbol}\n` +
              `ભાવ: ₹${d.price} | 1M / 3M વળતર: ${d.return_1m_pct}% / ${d.return_3m_pct}%\n` +
              `52W High / Low: ₹${d.high_52w} / ₹${d.low_52w} | 20-DMA / 50-DMA: ₹${d.dma_20} / ₹${d.dma_50}\n` +
              `RSI (14): ${d.rsi} | MACD Bullish: ${d.macd_bullish}\n` +
              `કેન્ડલ: ${c.last_candle} (${c.pattern_hint})\n` +
              `O: ₹${c.day_open} | H: ₹${c.day_high} | L: ₹${c.day_low} | C: ₹${c.day_close} | Vol: ${c.volume_vs_20d_avg}x\n` +
              `Base Score: ${scoreVal} / 10`;

            const macroEl = document.getElementById("macroBox");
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
            const newsEl = document.getElementById("newsBox");
            newsEl.style.display = "block";
            newsEl.textContent = `તાજા સમાચાર:\n${newsList || "તાજા સમાચાર મળ્યા નથી."}`;

            const summaryEl = document.getElementById("summary");
            summaryEl.style.display = "block";
            summaryEl.textContent = `સંપૂર્ણ ગુજરાતી વિશ્લેષણ અને અંતિમ સ્કોર:\n${payload.gujarati_summary || ""}`;
          } catch (e) {
            statusEl.textContent = "ભૂલ આવી: " + e;
          } finally {
            setBusy(false);
          }
        }

        async function findBest() {
          const rawList = document.getElementById("watchlist").value.trim();
          const statusEl = document.getElementById("status");
          setBusy(true);
          statusEl.style.display = "block";
          statusEl.textContent = "બધા શેરો પર સમાચાર, મેક્રો અસર, ચાર્ટ અને સ્કોર ચકાસીને Best Stock શોધાઈ રહ્યો છે...";
          hideAllBoxes();

          try {
            const q = rawList ? `?symbols=${encodeURIComponent(rawList)}` : "";
            const res = await fetch(`/best-stock${q}`);
            if (!res.ok) {
              throw new Error(`HTTP ${res.status}`);
            }
            const payload = await res.json();
            if (payload.error) {
              statusEl.textContent = payload.error;
              return;
            }

            const b = payload.best_stock || {};
            const h = b.projections?.horizons || {};
            const r1m = b.projections?.one_month_range || {};
            const scoreVal = b.preliminary_score_out_of_10 ?? "N/A";

            statusEl.textContent = `Best Stock મળ્યો: ${b.symbol} (${scoreVal}/10)`;

            const projEl = document.getElementById("projBox");
            projEl.style.display = "block";
            projEl.textContent =
              `Best Stock: ${b.symbol} | ભાવ: ₹${b.price} | Score: ${scoreVal}/10\n` +
              `1M રેન્જ: +${r1m.up_pct}% (₹${r1m.up_price}) થી -${r1m.down_pct}% (₹${r1m.down_price})\n` +
              `• 1M Target/SL: ₹${h["1_month"]?.target_price} / ₹${h["1_month"]?.stoploss_price}\n` +
              `• 3M Target/SL: ₹${h["3_months"]?.target_price} / ₹${h["3_months"]?.stoploss_price}\n` +
              `• 6M Target/SL: ₹${h["6_months"]?.target_price} / ₹${h["6_months"]?.stoploss_price}`;

            const rankText = (payload.ranking || [])
              .map(r => `#${r.rank} ${r.symbol} — Score ${r.score_out_of_10}/10 | ₹${r.price} | 1M: ${r.return_1m_pct}%`)
              .join("\n");

            const metricsEl = document.getElementById("metrics");
            metricsEl.style.display = "block";
            metricsEl.textContent = `શેરોનું રેન્કિંગ:\n${rankText}`;

            const summaryEl = document.getElementById("summary");
            summaryEl.style.display = "block";
            summaryEl.textContent = `Best Stock ગુજરાતી વિશ્લેષણ:\n${payload.gujarati_summary || ""}`;
          } catch (e) {
            statusEl.textContent = "ભૂલ આવી: " + e;
          } finally {
            setBusy(false);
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


@app.get("/best-stock")
def best_stock_endpoint(symbols: str = ""):
  sym_list = [s.strip() for s in symbols.split(",") if s.strip()] if symbols else None
  return find_best_stock(sym_list)
