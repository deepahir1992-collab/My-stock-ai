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


def get_stock_score(symbol: str = "BANKBARODA.NS"):
  df = yf.Ticker(symbol).history(period="6mo", interval="1d")

  if df is None or df.empty:
    return {"error": f"{symbol} માટે ડેટા મળ્યો નથી."}

  close = df["Close"].dropna()
  if len(close) < 26:
    return {"error": f"{symbol} માટે પૂરતો ડેટા નથી."}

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

  score = 5.0
  if rsi < 30:
    score += 2.0
  elif rsi > 70:
    score -= 2.0
  elif rsi >= 50:
    score += 1.0
  else:
    score -= 0.5

  score += 1.5 if macd_bullish else -1.5
  score = round(max(0.0, min(10.0, score)), 1)

  return {
      "symbol": symbol,
      "price": round(float(close.iloc[-1]), 2),
      "rsi": rsi,
      "macd_bullish": macd_bullish,
      "score_out_of_10": score,
  }


def get_gujarati_summary(stock_data: dict) -> str:
  if "error" in stock_data:
    return stock_data["error"]

  if not client:
    return "GEMINI_API_KEY સેટ કરેલી નથી."

  prompt = f"""
    નીચે આપેલા શેરના ટેકનિકલ ડેટા પરથી સરળ અને ટૂંકી ગુજરાતી સમરી લખો.
    નાણાકીય સલાહ ન આપો, ફક્ત ડેટાનો અર્થ સરળ ભાષામાં સમજાવો:
    - શેર: {stock_data['symbol']}
    - હાલનો ભાવ: ₹{stock_data['price']}
    - RSI (14): {stock_data['rsi']}
    - MACD Bullish: {stock_data['macd_bullish']}
    - Stock Score: {stock_data['score_out_of_10']} / 10
    """

  try:
    response = client.models.generate_content(
        model="gemini-3.5-flash-lite", contents=prompt
    )
    return response.text
  except Exception as e:
    return f"Gemini સમરી લાવવામાં એરર આવી: {e}"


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
        .card { max-width: 600px; margin: auto; background: #1e293b; padding: 16px; border-radius: 12px; }
        h2 { margin-top: 0; }
        input { width: 100%; padding: 12px; margin: 8px 0 12px; border-radius: 8px; border: 1px solid #475569; background: #0f172a; color: #fff; font-size: 16px; box-sizing: border-box; }
        button { width: 100%; padding: 12px; border: none; border-radius: 8px; background: #22c55e; color: #052e16; font-weight: bold; font-size: 16px; cursor: pointer; }
        .box { margin-top: 16px; white-space: pre-wrap; line-height: 1.5; background: #0f172a; padding: 12px; border-radius: 8px; }
      </style>
    </head>
    <body>
      <div class="card">
        <h2>Stock AI Research</h2>
        <label>Stock Symbol (e.g. BANKBARODA.NS, RELIANCE.NS)</label>
        <input id="sym" value="BANKBARODA.NS" />
        <button onclick="analyze()">Analyze Stock</button>
        <div id="status" class="box" style="display:none;"></div>
        <div id="metrics" class="box" style="display:none;"></div>
        <div id="summary" class="box" style="display:none;"></div>
      </div>

      <script>
        async function analyze() {
          const sym = document.getElementById("sym").value.trim().toUpperCase();
          const statusEl = document.getElementById("status");
          const metricsEl = document.getElementById("metrics");
          const summaryEl = document.getElementById("summary");

          if (!sym) return;

          statusEl.style.display = "block";
          statusEl.textContent = "ડેટા અને ગુજરાતી સમરી આવી રહી છે...";
          metricsEl.style.display = "none";
          summaryEl.style.display = "none";

          try {
            const res = await fetch(`/analyze?symbol=${encodeURIComponent(sym)}`);
            const payload = await res.json();
            const d = payload.data || {};
            if (d.error) {
              statusEl.textContent = d.error;
              return;
            }
            statusEl.textContent = "સફળતાપૂર્વક ડેટા મળ્યો";
            metricsEl.style.display = "block";
            metricsEl.textContent =
              `શેર: ${d.symbol}\n` +
              `ભાવ: ₹${d.price}\n` +
              `RSI (14): ${d.rsi}\n` +
              `MACD Bullish: ${d.macd_bullish}\n` +
              `Stock Score: ${d.score_out_of_10} / 10`;

            summaryEl.style.display = "block";
            summaryEl.textContent = `ગુજરાતી સમરી:\n${payload.gujarati_summary || ""}`;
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
  stock_data = get_stock_score(symbol.strip().upper())
  summary = get_gujarati_summary(stock_data)
  return {
      "data": stock_data,
      "gujarati_summary": summary,
  }
