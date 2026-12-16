import os
from fastapi import FastAPI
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


@app.get("/")
def home():
  return {"status": "Stock AI API is running"}


@app.get("/analyze")
def analyze_stock(symbol: str = "BANKBARODA.NS"):
  stock_data = get_stock_score(symbol.strip().upper())
  summary = get_gujarati_summary(stock_data)
  return {
      "data": stock_data,
      "gujarati_summary": summary,
  }
