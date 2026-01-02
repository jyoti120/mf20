import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

st.set_page_config(page_title="Mutual Fund Volatility Analysis", layout="wide")

st.title("📉 Mutual Fund Performance During Volatile Markets")

# ---------------------------------------------------
# USER INPUT
# ---------------------------------------------------
tickers = st.text_input(
    "Enter Yahoo Finance Mutual Fund Tickers (comma separated)",
    "HDFCTOP100.NS,HDFCMID150.NS,HDFCHYBRID.NS"
)

ticker_list = [t.strip() for t in tickers.split(",")]

period = st.selectbox(
    "Select Volatility Period",
    (
        "COVID Crash (Feb–Mar 2020)",
        "2022 Market Crash",
        "Full Period"
    )
)

# ---------------------------------------------------
# DATE FILTER
# ---------------------------------------------------
if period == "COVID Crash (Feb–Mar 2020)":
    start_date = "2020-02-20"
    end_date = "2020-03-31"
elif period == "2022 Market Crash":
    start_date = "2021-12-01"
    end_date = "2022-12-31"
else:
    start_date = "2018-01-01"
    end_date = None

# ---------------------------------------------------
# DOWNLOAD DATA
# ---------------------------------------------------
@st.cache_data
def load_data(tickers, start, end):
    return yf.download(tickers, start=start, end=end)["Adj Close"]

data = load_data(ticker_list, start_date, end_date)

if data.empty:
    st.error("No data found. Please check ticker symbols.")
    st.stop()

data = data.dropna()

st.subheader("📈 Adjusted Close Prices")
st.line_chart(data)

# ---------------------------------------------------
# RETURNS
# ---------------------------------------------------
returns = data.pct_change().dropna()

# ---------------------------------------------------
# METRICS FUNCTIONS
# ---------------------------------------------------
def CAGR(series):
    years = len(series) / 252
    return (series.iloc[-1] / series.iloc[0]) ** (1 / years) - 1

def sharpe_ratio(ret, rf=0.06):
    return ((ret.mean() * 252) - rf) / (ret.std() * np.sqrt(252))

def max_drawdown(ret):
    cum = (1 + ret).cumprod()
    peak = cum.cummax()
    return ((cum - peak) / peak).min()

# ---------------------------------------------------
# METRICS TABLE
# ---------------------------------------------------
metrics = pd.DataFrame(index=data.columns)
metrics["CAGR"] = [CAGR(data[col]) for col in data.columns]
metrics["Sharpe Ratio"] = [sharpe_ratio(returns[col]) for col in returns.columns]
metrics["Max Drawdown"] = [max_drawdown(returns[col]) for col in returns.columns]

st.subheader("📊 Performance Metrics")
st.dataframe(metrics.style.format("{:.2%}"))

# ---------------------------------------------------
# SIP vs LUMP SUM
# ---------------------------------------------------
st.subheader("💰 SIP vs Lump Sum Analysis")

monthly_prices = data.resample("M").last()

sip_amount = st.number_input("Monthly SIP Amount (₹)", value=5000, step=500)
lumpsum_amount = st.number_input("Lump Sum Amount (₹)", value=100000, step=5000)

sip_units = sip_amount / monthly_prices
sip_value = sip_units.cumsum() * monthly_prices

lumpsum_value = lumpsum_amount * (monthly_prices / monthly_prices.iloc[0])

fig, ax = plt.subplots(figsize=(10, 5))
for col in monthly_prices.columns:
    ax.plot(sip_value[col], label=f"SIP - {col}")
    ax.plot(lumpsum_value[col], linestyle="--", label=f"Lump Sum - {col}")

ax.set_title("SIP vs Lump Sum Portfolio Value")
ax.set_ylabel("Value (₹)")
ax.legend()
ax.grid(True)

st.pyplot(fig)

st.success("✔ Analysis completed successfully")
