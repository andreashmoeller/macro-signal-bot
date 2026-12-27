import datetime
import os
import pandas as pd
import yfinance as yf

# 1. Expanded Universe
MACRO_TICKERS = {
    "SP500": "^GSPC",
    "Gold": "GC=F",
    "DXY": "DX-Y.NYB",
    "Bitcoin": "BTC-USD",
    "Oil": "CL=F",
    "Copper": "HG=F",
    "US10Y": "^TNX",
    "VIX": "^VIX",
    "HYG": "HYG",
    "LQD": "LQD",
}

STOCK_TICKERS = {
    "Intel": "INTC",
    "Nvidia": "NVDA",
    "Novo Nordisk": "NVO",
    "Palo Alto Networks": "PANW",
    "Semis ETF (SMH)": "SMH",
}

LOG_FILE = "signal_log_v3.csv"
today = datetime.date.today().isoformat()


def get_close(symbol: str, period: str = "1y") -> pd.Series:
    data = yf.download(symbol, period=period, interval="1d", progress=False)
    return data["Close"].squeeze().dropna()


def vol_adj_mom(close: pd.Series, window: int) -> float:
    if len(close) <= window:
        return 0.0
    ret = float(close.iloc[-1] / close.iloc[-(window + 1)] - 1)
    daily_rets = close.pct_change().dropna()
    vol = float(daily_rets.tail(window).std() * (window ** 0.5))
    return ret / vol if vol > 0 else 0.0


def load_previous_statuses(filepath: str) -> dict:
    if not os.path.isfile(filepath):
        return {}
    try:
        prev_df = pd.read_csv(filepath)
        if prev_df.empty:
            return {}
        prev_df["_date_order"] = pd.to_datetime(prev_df["Date"], errors="coerce")
        prev_df = prev_df.sort_values("_date_order").drop(columns="_date_order")
        last_rows = prev_df.groupby("Asset", sort=False)["Status"].last()
        return last_rows.to_dict()
    except (OSError, pd.errors.ParserError) as exc:
        print(f"Warning: could not load previous statuses ({exc}). Starting from NEUTRAL.")
        return {}


def apply_hysteresis(mom_blend: float, last_price: float, sma50: float, prev_status: str) -> str:
    # Wider exit thresholds prevent flipping back and forth on choppy days
    if prev_status == "BULLISH":
        return "BULLISH" if mom_blend >= 0.10 else ("BEARISH" if mom_blend <= -0.50 and last_price < sma50 else "NEUTRAL")
    elif prev_status == "BEARISH":
        return "BEARISH" if mom_blend <= -0.10 else ("BULLISH" if mom_blend >= 0.50 and last_price > sma50 else "NEUTRAL")
    else:
        if mom_blend >= 0.50 and last_price > sma50:
            return "BULLISH"
        elif mom_blend <= -0.50 and last_price < sma50:
            return "BEARISH"
        return "NEUTRAL"


def score_asset(close: pd.Series, prev_status: str) -> dict:
    if len(close) <= 21:
        return {"Close": round(float(close.iloc[-1]), 2), "Ret_20D_%": 0.0, "Mom_Blend": 0.0, "Status": "NEUTRAL"}
    last_price = float(close.iloc[-1])
    sma50_series = close.rolling(50).mean()
    if len(close) < 50 or pd.isna(sma50_series.iloc[-1]):
        return {"Close": round(last_price, 2), "Ret_20D_%": 0.0, "Mom_Blend": 0.0, "Status": "NEUTRAL"}
    sma50 = float(sma50_series.iloc[-1])
    ret_20d = float(close.iloc[-1] / close.iloc[-21] - 1)

    m20 = vol_adj_mom(close, 20)
    m60 = vol_adj_mom(close, 60)
    m120 = vol_adj_mom(close, 120)

    # Multi-timeframe blend (50% fast, 30% medium, 20% slow)
    mom_blend = 0.50 * m20 + 0.30 * m60 + 0.20 * m120
    status = apply_hysteresis(mom_blend, last_price, sma50, prev_status)

    return {
        "Close": round(last_price, 2),
        "Ret_20D_%": round(ret_20d * 100, 2),
        "Mom_Blend": round(mom_blend, 2),
        "Status": status,
    }


def ratio_trend(num: pd.Series, den: pd.Series, window: int = 20) -> str:
    ratio = (num / den).dropna()
    if len(ratio) <= window:
        return "N/A"
    chg = float(ratio.iloc[-1] / ratio.iloc[-(window + 1)] - 1) * 100
    direction = "RISING" if chg > 1.0 else ("FALLING" if chg < -1.0 else "FLAT")
    return f"{direction} ({chg:+.1f}%)"


# --- MAIN EXECUTION ---
prev_statuses = load_previous_statuses(LOG_FILE)
series_map = {}

for name, symbol in {**MACRO_TICKERS, **STOCK_TICKERS}.items():
    series_map[name] = get_close(symbol)

sp500_close = series_map["SP500"]
sp500_ret_20d = float(sp500_close.iloc[-1] / sp500_close.iloc[-21] - 1) if len(sp500_close) > 21 else 0.0
smh_close = series_map["Semis ETF (SMH)"]
smh_ret_20d = float(smh_close.iloc[-1] / smh_close.iloc[-21] - 1) if len(smh_close) > 21 else 0.0

rows = []
for group_name, ticker_dict in [("MACRO", MACRO_TICKERS), ("STOCK", STOCK_TICKERS)]:
    for name, symbol in ticker_dict.items():
        close = series_map[name]
        metrics = score_asset(close, prev_statuses.get(name, "NEUTRAL"))
        ret_20d = float(close.iloc[-1] / close.iloc[-21] - 1) if len(close) > 21 else 0.0

        rs_spx = round((ret_20d - sp500_ret_20d) * 100, 2) if group_name == "STOCK" else 0.0
        rs_smh = round((ret_20d - smh_ret_20d) * 100, 2) if name in ("Intel", "Nvidia") else 0.0

        rows.append({
            "Date": today,
            "Group": group_name,
            "Asset": name,
            "Ticker": symbol,
            **metrics,
            "RS_vs_SPX_%": rs_spx,
            "RS_vs_SMH_%": rs_smh,
        })

df = pd.DataFrame(rows)

# --- CROSS-ASSET RATIOS ---
ratios = {
    "Gold / SP500 (Safety vs Stocks)": ratio_trend(series_map["Gold"], series_map["SP500"]),
    "Copper / Gold (Growth vs Fear)": ratio_trend(series_map["Copper"], series_map["Gold"]),
    "Oil / Gold (Reflation Impulse)": ratio_trend(series_map["Oil"], series_map["Gold"]),
    "HYG / LQD (Credit Health)": ratio_trend(series_map["HYG"], series_map["LQD"]),
}

# --- OVERALL MACRO REGIME SCORE ---
macro_scores = df[df["Group"] == "MACRO"].set_index("Asset")["Mom_Blend"].to_dict()
risk_points = 0
if macro_scores.get("SP500", 0) > 0.2: risk_points += 1
if macro_scores.get("Copper", 0) > 0.2: risk_points += 1
if macro_scores.get("Bitcoin", 0) > 0.2: risk_points += 1
if macro_scores.get("HYG", 0) > macro_scores.get("LQD", 0): risk_points += 1
if macro_scores.get("VIX", 0) < 0: risk_points += 1
if macro_scores.get("DXY", 0) < 0: risk_points += 1

if risk_points >= 4:
    regime = "RISK-ON"
elif risk_points <= 2:
    regime = "RISK-OFF"
else:
    regime = "MIXED / TRANSITION"

# Save to CSV, replacing today's rows instead of duplicating a rerun.
if os.path.isfile(LOG_FILE):
    existing_df = pd.read_csv(LOG_FILE)
    existing_df = existing_df[existing_df["Date"].astype(str) != today]
    log_df = pd.concat([existing_df, df], ignore_index=True)
else:
    log_df = df
log_df.to_csv(LOG_FILE, index=False)

# --- PRINT MORNING BRIEF ---
macro_df = df[df["Group"] == "MACRO"].copy()
stock_df = df[df["Group"] == "STOCK"].copy()

print("=" * 78)
print(f"MACRO MORNING BRIEF  |  {today}")
print("=" * 78)
print(f"\nEXECUTIVE OVERVIEW")
print(f"  Regime: {regime} ({risk_points}/6 risk-confirming checks)")
print(f"  Bullish: {', '.join(macro_df.loc[macro_df['Status'] == 'BULLISH', 'Asset']) or 'None'}")
print(f"  Bearish: {', '.join(macro_df.loc[macro_df['Status'] == 'BEARISH', 'Asset']) or 'None'}")

print("\nMACRO SCORECARD")
print(macro_df[["Asset", "Close", "Ret_20D_%", "Mom_Blend", "Status"]].to_string(index=False, formatters={
    "Close": lambda x: f"{x:,.2f}",
    "Ret_20D_%": lambda x: f"{x:+.2f}%".replace("+", "", 1),
    "Mom_Blend": lambda x: f"{x:+.2f}",
}))

print("\nCROSS-ASSET RATIOS")
for label, val in ratios.items():
    print(f"  • {label}: {val}")

print("\nSTOCK OVERVIEW")
print(stock_df[["Asset", "Close", "Ret_20D_%", "Mom_Blend", "Status", "RS_vs_SPX_%", "RS_vs_SMH_%"]].to_string(index=False, formatters={
    "Close": lambda x: f"{x:,.2f}",
    "Ret_20D_%": lambda x: f"{x:+.2f}%".replace("+", "", 1),
    "Mom_Blend": lambda x: f"{x:+.2f}",
    "RS_vs_SPX_%": lambda x: f"{x:+.2f}%",
    "RS_vs_SMH_%": lambda x: f"{x:+.2f}%",
}))
print(f"\nSaved {len(df)} assets to {LOG_FILE}; today's rows replace prior runs.")

# --- GENERATE READABLE GITHUB ACTIONS SUMMARY ---
def status_badge(status: str) -> str:
    if status == "BULLISH":
        return "🟢 BULLISH"
    elif status == "BEARISH":
        return "🔴 BEARISH"
    return "⚪ NEUTRAL"


bullish_macro = ", ".join(macro_df.loc[macro_df["Status"] == "BULLISH", "Asset"]) or "None"
bearish_macro = ", ".join(macro_df.loc[macro_df["Status"] == "BEARISH", "Asset"]) or "None"
summary_lines = [
    f"# Macro Morning Brief — {today}",
    "",
    "## Executive Overview",
    f"- **Regime:** {regime} ({risk_points}/6 risk-confirming checks)",
    f"- **Bullish macro:** {bullish_macro}",
    f"- **Bearish macro:** {bearish_macro}",
    "",
    "## Macro Scorecard",
    "| Asset | Close | 20D Return | Mom Blend | Status |",
    "| :--- | ---: | ---: | ---: | :--- |",
]

for _, r in macro_df.iterrows():
    summary_lines.append(
        f"| **{r['Asset']}** | {r['Close']:,.2f} | {r['Ret_20D_%']:+.2f}% "
        f"| {r['Mom_Blend']:+.2f} | {status_badge(r['Status'])} |"
    )

summary_lines.extend([
    "",
    "## Cross-Asset Ratios (20-Day)",
])
for label, val in ratios.items():
    summary_lines.append(f"- **{label}:** {val}")

summary_lines.extend([
    "",
    "## Stock Overview",
    "| Asset | Close | 20D Return | Mom Blend | Status | RS vs SPX | RS vs SMH |",
    "| :--- | ---: | ---: | ---: | :--- | ---: | ---: |",
])
for _, r in stock_df.iterrows():
    rs_spx = f"{r['RS_vs_SPX_%']:+.2f}%"
    rs_smh = f"{r['RS_vs_SMH_%']:+.2f}%" if r["Asset"] in ("Intel", "Nvidia") else "—"
    summary_lines.append(
        f"| **{r['Asset']}** | {r['Close']:,.2f} | {r['Ret_20D_%']:+.2f}% "
        f"| {r['Mom_Blend']:+.2f} | {status_badge(r['Status'])} | {rs_spx} | {rs_smh} |"
    )

summary_md = "\n".join(summary_lines) + "\n"

# Write to GitHub Actions Summary page if running on GitHub
summary_file = os.environ.get("GITHUB_STEP_SUMMARY")
if summary_file:
    with open(summary_file, "a", encoding="utf-8") as f:
        f.write(summary_md)
else:
    # When running locally on your computer, save a readable report file instead
    with open("latest_brief.md", "w", encoding="utf-8") as f:
        f.write(summary_md)