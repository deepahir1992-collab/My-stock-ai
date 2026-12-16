import json
import urllib.parse
import urllib.request
import flet as ft

API_BASE_URL = "https://YOUR_RENDER_URL"


def main(page: ft.Page):
  page.title = "Stock AI Research"
  page.scroll = ft.ScrollMode.AUTO
  page.padding = 16

  symbol_input = ft.TextField(
      label="Stock Symbol (e.g. BANKBARODA.NS, RELIANCE.NS)",
      value="BANKBARODA.NS",
      expand=True,
  )

  status_text = ft.Text("", color=ft.Colors.GREY_400)
  metrics_text = ft.Text("", size=15)
  summary_text = ft.Text("", size=15)
  loading = ft.ProgressRing(visible=False)

  def analyze_click(e):
    sym = (symbol_input.value or "").strip().upper()
    if not sym:
      status_text.value = "કૃપા કરીને શેરનો સિમ્બોલ લખો."
      page.update()
      return

    loading.visible = True
    status_text.value = "ડેટા અને ગુજરાતી સમરી આવી રહી છે..."
    metrics_text.value = ""
    summary_text.value = ""
    page.update()

    try:
      query = urllib.parse.urlencode({"symbol": sym})
      url = f"{API_BASE_URL}/analyze?{query}"
      req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
      with urllib.request.urlopen(req, timeout=90) as resp:
        payload = json.loads(resp.read().decode("utf-8"))

      data = payload.get("data", {})
      summary = payload.get("gujarati_summary", "")

      if "error" in data:
        status_text.value = data["error"]
      else:
        status_text.value = "સફળતાપૂર્વક ડેટા મળ્યો"
        metrics_text.value = (
            f"શેર: {data.get('symbol')}\n"
            f"ભાવ: ₹{data.get('price')}\n"
            f"RSI (14): {data.get('rsi')}\n"
            f"MACD Bullish: {data.get('macd_bullish')}\n"
            f"Stock Score: {data.get('score_out_of_10')} / 10"
        )
        summary_text.value = f"ગુજરાતી સમરી:\n{summary}"
    except Exception as ex:
      status_text.value = f"ભૂલ આવી: {ex}"
    finally:
      loading.visible = False
      page.update()

  analyze_btn = ft.ElevatedButton("Analyze Stock", on_click=analyze_click)

  page.add(
      ft.Text("Stock AI Research", size=24, weight=ft.FontWeight.BOLD),
      ft.Row([symbol_input, analyze_btn]),
      ft.Row([loading, status_text]),
      ft.Divider(),
      metrics_text,
      ft.Divider(),
      summary_text,
  )


ft.app(target=main)
