name: Android APK Build v3

on:
  workflow_dispatch:
  push:
    branches: [ main ]

jobs:
  build-apk:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4

      - uses: actions/setup-python@v5
        with:
          python-version: '3.11'

      - name: Install Flet
        run: pip install flet

      - name: Use app_v3.py as entry point
        run: cp flet_app/app_v3.py flet_app/main.py

      - name: Build APK from flet_app directory
        run: flet build apk flet_app --yes --org com.stockai.research --project StockAIResearch

      - name: Check generated APK files
        run: find . -maxdepth 4 -name "*.apk" -ls

      - name: Upload APK
        uses: actions/upload-artifact@v4
        with:
          name: stock-ai-research-apk-v3
          path: |
            build/apk/*.apk
            **/*.apk
