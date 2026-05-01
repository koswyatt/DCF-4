import math
from typing import Dict, Tuple, List

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

# =========================================================
# Page setup
# =========================================================
st.set_page_config(page_title="Equity Intrinsic Value Calculator", page_icon="📊", layout="wide")

st.markdown(
    """
    <style>
    .main .block-container {max-width: 1120px; padding-top: 2rem;}
    .big-title {font-size: 2.9rem; font-weight: 850; line-height: 1.05; margin-bottom: .3rem;}
    .section-title {font-size: 2.1rem; font-weight: 800; margin-top: 2.0rem; margin-bottom: .8rem;}
    .info-box {background:#eaf6fb; color:#0d1117; border-left: 6px solid #26c6da; padding: 1rem 1.15rem; border-radius: 7px; margin:.6rem 0 1.4rem 0;}
    .note-box {background:#eef3ff; color:#0d1117; border-left: 6px solid #6ea8fe; padding: 1rem 1.15rem; border-radius: 7px; margin:.6rem 0 1.1rem 0;}
    .good-box {background:#143d28; color:#72ff9d; padding: 1rem 1.15rem; border-radius: 9px; font-weight: 700; margin:.4rem 0 1rem 0;}
    .bad-box {background:#f8d7da; color:#41070d; border-left: 6px solid #ff4b4b; padding: 1rem 1.15rem; border-radius: 9px; font-weight: 700; margin:.8rem 0 1rem 0;}
    .warn-box {background:#fff3cd; color:#332701; border-left: 6px solid #ffc107; padding: 1rem 1.15rem; border-radius: 9px; margin:.8rem 0 1rem 0;}
    .small-muted {color:#a8b0ba; font-size:.95rem;}
    hr {margin-top: 2rem; margin-bottom: 2rem;}
    </style>
    """,
    unsafe_allow_html=True,
)

# =========================================================
# Defaults and helper functions
# =========================================================
DEFAULT_MARKET_RISK_PREMIUM = 0.055
DEFAULT_TERMINAL_GROWTH = 0.025
DEFAULT_TAX_RATE = 0.21
DEFAULT_PRE_TAX_COST_OF_DEBT = 0.04
DEFAULT_EQUITY_WEIGHT = 0.80
DEFAULT_DEBT_WEIGHT = 0.20
DEFAULT_NEAR_GROWTH = 0.10
DEFAULT_MID_GROWTH = 0.05
MIN_DISCOUNT_SPREAD = 0.005


def safe_float(value, default=np.nan):
    try:
        if value is None:
            return default
        value = float(value)
        if np.isnan(value) or np.isinf(value):
            return default
        return value
    except Exception:
        return default


def money(value, decimals=2):
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "N/A"
    return f"${value:,.{decimals}f}"


def compact_money(value):
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "N/A"
    sign = "-" if value < 0 else ""
    value = abs(value)
    if value >= 1e12:
        return f"{sign}${value/1e12:,.2f}T"
    if value >= 1e9:
        return f"{sign}${value/1e9:,.2f}B"
    if value >= 1e6:
        return f"{sign}${value/1e6:,.2f}M"
    return f"{sign}${value:,.2f}"


def pct(value):
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "N/A"
    return f"{value:.2%}"


def multiple(value):
    if value is None or (isinstance(value, float) and np.isnan(value)) or value == 0:
        return "N/A"
    return f"{value:.1f}x"


def safe_div(num, den, default=np.nan):
    try:
        if den in [0, None] or np.isnan(den):
            return default
        return num / den
    except Exception:
        return default


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_ticker_bundle(ticker: str):
    stock = yf.Ticker(ticker)
    info = stock.info or {}
    cashflow = stock.cashflow
    balance_sheet = stock.balance_sheet
    financials = stock.financials
    history = stock.history(period="2y")
    return info, cashflow, balance_sheet, financials, history


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_risk_free_rate() -> Tuple[float, str]:
    try:
        tnx = yf.Ticker("^TNX").history(period="5d")
        if not tnx.empty:
            return float(tnx["Close"].dropna().iloc[-1]) / 100.0, "Yahoo Finance ^TNX latest close, used as 10-year Treasury risk-free rate"
    except Exception:
        pass
    return 0.043, "Fallback assumption: 4.30% because Yahoo Finance ^TNX was unavailable"


def get_statement_value(statement: pd.DataFrame, possible_labels: List[str]) -> float:
    if statement is None or statement.empty:
        return np.nan
    for label in possible_labels:
        if label in statement.index:
            row = statement.loc[label].dropna()
            if len(row) > 0:
                return safe_float(row.iloc[0])
    return np.nan


def get_statement_series(statement: pd.DataFrame, possible_labels: List[str]) -> pd.Series:
    if statement is None or statement.empty:
        return pd.Series(dtype=float)
    for label in possible_labels:
        if label in statement.index:
            series = statement.loc[label].dropna().astype(float)
            try:
                series.index = pd.to_datetime(series.index)
            except Exception:
                pass
            return series.sort_index()
    return pd.Series(dtype=float)


def derive_fcf_history(cashflow: pd.DataFrame) -> Tuple[pd.Series, pd.Series, pd.Series]:
    """Yahoo Finance FCF = Operating Cash Flow + Capital Expenditure.
    CapEx is normally reported as negative, so this adds the negative number.
    """
    ocf = get_statement_series(cashflow, ["Operating Cash Flow", "Total Cash From Operating Activities"])
    capex = get_statement_series(cashflow, ["Capital Expenditure", "Capital Expenditures"])
    if ocf.empty:
        return pd.Series(dtype=float), ocf, capex
    capex = capex.reindex(ocf.index).fillna(0.0)
    fcf = (ocf + capex).dropna()
    return fcf[fcf != 0].sort_index(), ocf.sort_index(), capex.sort_index()


def derive_growth_defaults(fcf_history: pd.Series, revenue_history: pd.Series) -> Tuple[float, float, str]:
    source = "free cash flow"
    growth_series = pd.Series(dtype=float)
    positive_fcf = fcf_history[fcf_history > 0]
    if len(positive_fcf) >= 2:
        growth_series = positive_fcf.pct_change().replace([np.inf, -np.inf], np.nan).dropna()
    else:
        positive_rev = revenue_history[revenue_history > 0]
        if len(positive_rev) >= 2:
            growth_series = positive_rev.pct_change().replace([np.inf, -np.inf], np.nan).dropna()
            source = "revenue"

    if growth_series.empty:
        return DEFAULT_NEAR_GROWTH, DEFAULT_MID_GROWTH, "Fallback defaults because Yahoo Finance did not provide enough history"

    raw_avg = float(growth_series.mean())
    near = min(max(raw_avg, -0.10), 0.40)
    # Mid-term is deliberately lower than near-term unless history is modest.
    mid = min(max(raw_avg * 0.75, -0.05), 0.30)
    return near, mid, f"Historical average {source} growth from Yahoo Finance; defaults capped for reasonableness. Raw average: {raw_avg:.2%}"


def derive_tax_rate(financials: pd.DataFrame) -> Tuple[float, str]:
    tax = abs(get_statement_value(financials, ["Tax Provision", "Income Tax Expense"])); pretax = get_statement_value(financials, ["Pretax Income", "Income Before Tax"])
    if not np.isnan(tax) and not np.isnan(pretax) and pretax > 0:
        rate = min(max(tax / pretax, 0.0), 0.35)
        return rate, "Tax provision / pretax income from Yahoo Finance, capped at 35%"
    return DEFAULT_TAX_RATE, "Fallback assumption: 21% because Yahoo Finance tax data was unavailable"


def derive_cost_of_debt(financials: pd.DataFrame, balance_sheet: pd.DataFrame, info: Dict) -> Tuple[float, str]:
    interest_expense = abs(get_statement_value(financials, ["Interest Expense", "Interest Expense Non Operating"])); total_debt = get_statement_value(balance_sheet, ["Total Debt"])
    if np.isnan(total_debt):
        total_debt = safe_float(info.get("totalDebt"), np.nan)
    if not np.isnan(interest_expense) and not np.isnan(total_debt) and total_debt > 0:
        rate = min(max(interest_expense / total_debt, 0.01), 0.12)
        return rate, "Interest expense / total debt from Yahoo Finance, capped between 1% and 12%"
    return DEFAULT_PRE_TAX_COST_OF_DEBT, "Fallback assumption: 4% because Yahoo Finance debt or interest expense was unavailable"


def derive_capital_weights(market_cap: float, total_debt: float) -> Tuple[float, float, str]:
    if not np.isnan(market_cap) and market_cap > 0 and not np.isnan(total_debt) and total_debt > 0:
        total_capital = market_cap + total_debt
        return market_cap / total_capital, total_debt / total_capital, "Market capitalization and total debt from Yahoo Finance"
    return DEFAULT_EQUITY_WEIGHT, DEFAULT_DEBT_WEIGHT, "Fallback assumption: 80% equity / 20% debt"


def run_two_stage_dcf(base_fcf, forecast_years, near_growth, mid_growth, wacc, terminal_growth, net_debt, shares):
    if wacc <= terminal_growth:
        wacc = terminal_growth + MIN_DISCOUNT_SPREAD
    rows = []
    fcf = base_fcf
    for year in range(1, forecast_years + 1):
        growth = near_growth if year <= min(3, forecast_years) else mid_growth
        fcf *= (1 + growth)
        df = 1 / ((1 + wacc) ** year)
        rows.append({"Year": year, "Growth Rate": growth, "FCF": fcf, "Discount Factor": df, "PV of FCF": fcf * df})
    table = pd.DataFrame(rows)
    terminal_value = table["FCF"].iloc[-1] * (1 + terminal_growth) / (wacc - terminal_growth)
    pv_terminal = terminal_value / ((1 + wacc) ** forecast_years)
    pv_stage_1 = table["PV of FCF"].sum()
    enterprise_value = pv_stage_1 + pv_terminal
    equity_value = enterprise_value - net_debt
    value_per_share = equity_value / shares
    return {
        "table": table,
        "pv_stage_1": pv_stage_1,
        "terminal_value": terminal_value,
        "pv_terminal": pv_terminal,
        "enterprise_value": enterprise_value,
        "equity_value": equity_value,
        "value_per_share": value_per_share,
        "wacc_used": wacc,
    }


def make_bar_chart(x, y, title, ytitle):
    fig = go.Figure()
    fig.add_trace(go.Bar(x=x, y=y, text=[compact_money(v) for v in y], textposition="outside"))
    fig.update_layout(title=title, yaxis_title=ytitle, xaxis_title="Year", height=360, margin=dict(l=20, r=20, t=50, b=30))
    return fig


def make_line_chart(history: pd.DataFrame, ticker: str):
    fig = go.Figure()
    if not history.empty:
        fig.add_trace(go.Scatter(x=history.index, y=history["Close"], mode="lines", name="Close"))
    fig.update_layout(title=f"{ticker} — 2-Year Price History", yaxis_title="USD", xaxis_title="Date", height=380, margin=dict(l=20, r=20, t=50, b=30))
    return fig


def sensitivity_table(base_fcf, forecast_years, near_growth, mid_growth, wacc, terminal_growth, net_debt, shares):
    waccs = np.arange(max(0.01, wacc - 0.03), wacc + 0.0301, 0.005)
    gs = np.arange(max(0.0, terminal_growth - 0.015), terminal_growth + 0.0151, 0.005)
    data = []
    for g in gs:
        row = []
        for w in waccs:
            val = run_two_stage_dcf(base_fcf, forecast_years, near_growth, mid_growth, w, g, net_debt, shares)["value_per_share"]
            row.append(val)
        data.append(row)
    df = pd.DataFrame(data, index=[f"{g:.1%}" for g in gs], columns=[f"{w:.1%}" for w in waccs])
    return df


# =========================================================
# Header and Step 1
# =========================================================
st.markdown('<div class="big-title">📊 Equity Intrinsic Value Calculator</div>', unsafe_allow_html=True)
st.markdown("**Two-Stage DCF Model · Yahoo Finance Data · Project-Style Walkthrough**")
st.markdown('<div class="info-box">Enter a ticker below. The app fetches available financial data from Yahoo Finance, then walks through a two-stage DCF valuation with adjustable assumptions.</div>', unsafe_allow_html=True)
st.divider()

st.markdown('<div class="section-title">Step 1 · Select a Stock</div>', unsafe_allow_html=True)
with st.form("ticker_form"):
    c1, c2 = st.columns([3, 1.2])
    ticker = c1.text_input("Stock ticker", value="NVDA", max_chars=12).strip().upper()
    submitted = c2.form_submit_button("🔄 Load Data", use_container_width=True)

if not ticker:
    st.info("Enter a ticker symbol to begin.")
    st.stop()

# =========================================================
# Data retrieval and baseline derivations
# =========================================================
try:
    with st.spinner(f"Pulling Yahoo Finance data for {ticker}..."):
        info, cashflow, balance_sheet, financials, history = fetch_ticker_bundle(ticker)

    company_name = info.get("longName") or info.get("shortName") or ticker
    sector = info.get("sector", "N/A")
    industry = info.get("industry", "N/A")
    description = info.get("longBusinessSummary", "No business description was available from Yahoo Finance.")
    current_price = safe_float(info.get("currentPrice", info.get("regularMarketPrice")), np.nan)
    market_cap = safe_float(info.get("marketCap"), np.nan)
    shares = safe_float(info.get("sharesOutstanding"), np.nan)
    if np.isnan(shares) or shares <= 0:
        shares = safe_float(info.get("impliedSharesOutstanding"), np.nan)
    if (np.isnan(market_cap) or market_cap <= 0) and not np.isnan(shares) and not np.isnan(current_price):
        market_cap = shares * current_price

    total_debt = get_statement_value(balance_sheet, ["Total Debt"])
    if np.isnan(total_debt):
        total_debt = safe_float(info.get("totalDebt"), 0.0)
    total_cash = get_statement_value(balance_sheet, ["Cash And Cash Equivalents", "Cash Cash Equivalents And Short Term Investments"])
    if np.isnan(total_cash):
        total_cash = safe_float(info.get("totalCash"), 0.0)
    net_debt_auto = total_debt - total_cash

    fcf_history, ocf_history, capex_history = derive_fcf_history(cashflow)
    revenue_history = get_statement_series(financials, ["Total Revenue", "Operating Revenue"])
    net_income_history = get_statement_series(financials, ["Net Income", "Net Income Common Stockholders"])

    if fcf_history.empty:
        st.error("Yahoo Finance did not provide enough cash-flow data to calculate free cash flow for this ticker.")
        st.stop()
    if np.isnan(shares) or shares <= 0:
        st.error("Yahoo Finance did not provide shares outstanding for this ticker.")
        st.stop()

    base_fcf_auto = float(fcf_history.iloc[-1])
    near_default, mid_default, growth_note = derive_growth_defaults(fcf_history, revenue_history)
    rf_auto, rf_note = fetch_risk_free_rate()
    beta_auto = safe_float(info.get("beta"), 1.0)
    if np.isnan(beta_auto) or beta_auto <= 0:
        beta_auto = 1.0
    tax_auto, tax_note = derive_tax_rate(financials)
    cod_auto, cod_note = derive_cost_of_debt(financials, balance_sheet, info)
    eq_weight_auto, debt_weight_auto, weight_note = derive_capital_weights(market_cap, total_debt)

    # =========================================================
    # Step 2 · Company Snapshot
    # =========================================================
    st.markdown('<div class="section-title">Step 2 · Company Snapshot</div>', unsafe_allow_html=True)
    st.subheader(f"🏢 {company_name} ({ticker})")
    st.markdown(f'<span class="small-muted">{sector} · {industry}</span>', unsafe_allow_html=True)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Current Price", money(current_price))
    m2.metric("Market Cap", compact_money(market_cap))
    m3.metric("Beta", f"{beta_auto:.2f}")
    m4.metric("Trailing P/E", multiple(safe_float(info.get("trailingPE"))))
    m5, m6, m7, m8 = st.columns(4)
    m5.metric("Forward P/E", multiple(safe_float(info.get("forwardPE"))))
    m6.metric("EV/EBITDA", multiple(safe_float(info.get("enterpriseToEbitda"))))
    m7.metric("Dividend Yield", pct(safe_float(info.get("dividendYield"), 0.0)))
    m8.metric("Shares Out", compact_money(shares).replace("$", ""))

    with st.expander("📋 Business Description"):
        st.write(description)
    st.plotly_chart(make_line_chart(history, ticker), use_container_width=True)
    st.divider()

    # =========================================================
    # Step 3 · Financial Data
    # =========================================================
    st.markdown('<div class="section-title">Step 3 · Financial Data (Auto-Retrieved)</div>', unsafe_allow_html=True)
    chart_col1, chart_col2 = st.columns(2)
    if not ocf_history.empty:
        cf_df = pd.DataFrame({"Operating CF": ocf_history, "CapEx": capex_history.reindex(ocf_history.index).fillna(0), "FCF": fcf_history.reindex(ocf_history.index)})
        cf_df.index = [str(i.year) for i in cf_df.index]
        fig_cf = go.Figure()
        fig_cf.add_trace(go.Bar(x=cf_df.index, y=cf_df["Operating CF"], name="Operating CF"))
        fig_cf.add_trace(go.Bar(x=cf_df.index, y=cf_df["CapEx"], name="CapEx"))
        fig_cf.add_trace(go.Scatter(x=cf_df.index, y=cf_df["FCF"], mode="lines+markers", name="FCF"))
        fig_cf.update_layout(title="Cash Flow ($)", yaxis_title="USD", height=360, margin=dict(l=20, r=20, t=50, b=30))
        chart_col1.plotly_chart(fig_cf, use_container_width=True)
    if not revenue_history.empty:
        inc_df = pd.DataFrame({"Revenue": revenue_history, "Net Income": net_income_history.reindex(revenue_history.index)})
        inc_df.index = [str(i.year) for i in inc_df.index]
        fig_inc = go.Figure()
        fig_inc.add_trace(go.Bar(x=inc_df.index, y=inc_df["Revenue"], name="Revenue"))
        fig_inc.add_trace(go.Bar(x=inc_df.index, y=inc_df["Net Income"], name="Net Income"))
        fig_inc.update_layout(title="Income ($)", yaxis_title="USD", height=360, margin=dict(l=20, r=20, t=50, b=30))
        chart_col2.plotly_chart(fig_inc, use_container_width=True)

    st.markdown(f'<div class="note-box">📌 <b>Base FCF most recent year:</b> {compact_money(base_fcf_auto)} &nbsp;&nbsp; | &nbsp;&nbsp; <b>Net Debt:</b> {compact_money(net_debt_auto)}</div>', unsafe_allow_html=True)
    st.markdown('<div class="info-box"><b>FCF = Operating Cash Flow + Capital Expenditure.</b> Because Yahoo Finance usually reports CapEx as a negative cash outflow, adding CapEx produces free cash flow after reinvestment in assets.</div>', unsafe_allow_html=True)
    st.divider()

    # =========================================================
    # Step 4 · WACC sliders
    # =========================================================
    st.markdown('<div class="section-title">Step 4 · Cost of Capital (WACC)</div>', unsafe_allow_html=True)
    st.markdown('<div class="info-box">WACC is the blended required return for equity and debt capital providers. It is the discount rate applied to future cash flows; a higher WACC lowers valuation.</div>', unsafe_allow_html=True)
    with st.expander("📐 Formulas"):
        st.markdown("""
        - **Cost of Equity:** `Rf + Beta × Equity Risk Premium`
        - **After-tax Cost of Debt:** `Pre-tax Cost of Debt × (1 − Tax Rate)`
        - **WACC:** `(Equity Weight × Cost of Equity) + (Debt Weight × After-tax Cost of Debt)`
        """)

    capm_col, struct_col = st.columns(2)
    with capm_col:
        st.subheader("CAPM")
        rf = st.slider("Risk-Free Rate Rf (%)", 0.0, 8.0, float(round(rf_auto * 100, 2)), 0.05) / 100
        erp = st.slider("Equity Risk Premium ERP (%)", 3.0, 8.0, DEFAULT_MARKET_RISK_PREMIUM * 100, 0.05) / 100
        beta = st.number_input("Beta β", min_value=0.0, max_value=5.0, value=float(round(beta_auto, 2)), step=0.05)
        cost_of_equity = rf + beta * erp
        st.markdown(f'<div class="good-box">Cost of Equity: {pct(cost_of_equity)}</div>', unsafe_allow_html=True)
        st.caption(f"= {rf:.2%} + {beta:.2f} × {erp:.2%}")
    with struct_col:
        st.subheader("Capital Structure")
        eq_weight = st.slider("Equity Weight E/V (%)", 0, 100, int(round(eq_weight_auto * 100)), 1) / 100
        debt_weight = 1 - eq_weight
        st.caption(f"Debt Weight D/V = {debt_weight:.1%}")
        pre_tax_cod = st.slider("Pre-Tax Cost of Debt Rd (%)", 0.0, 15.0, float(round(cod_auto * 100, 2)), 0.05) / 100
        tax_rate = st.slider("Effective Tax Rate (%)", 0.0, 35.0, float(round(tax_auto * 100, 2)), 0.1) / 100
        wacc = eq_weight * cost_of_equity + debt_weight * pre_tax_cod * (1 - tax_rate)
        st.markdown(f'<div class="good-box">WACC: {pct(wacc)}</div>', unsafe_allow_html=True)

    gauge = go.Figure(go.Indicator(mode="gauge+number", value=wacc * 100, number={"suffix": "%"}, gauge={"axis": {"range": [0, max(20, wacc * 100 + 3)]}}, title={"text": "WACC"}))
    gauge.update_layout(height=320, margin=dict(l=20, r=20, t=40, b=20))
    st.plotly_chart(gauge, use_container_width=True)
    st.divider()

    # =========================================================
    # Step 5 · Growth assumptions
    # =========================================================
    st.markdown('<div class="section-title">Step 5 · FCF Growth Assumptions</div>', unsafe_allow_html=True)
    st.markdown('<div class="info-box"><b>Two-stage model:</b> Stage 1 uses explicit annual FCF growth. Stage 2 uses the Gordon Growth terminal value formula. Sliders are pre-populated from Yahoo Finance history where possible.</div>', unsafe_allow_html=True)
    with st.expander(f"📊 {ticker} Actual Growth Data — expand before setting assumptions", expanded=True):
        g1, g2, g3 = st.columns(3)
        with g1:
            st.subheader("📈 Historical FCF Growth")
            growths = fcf_history[fcf_history > 0].pct_change().dropna()
            for idx, val in growths.items():
                st.write(f"{idx.year}: **{val:.1%}**")
            if not growths.empty:
                st.write(f"**Average FCF Growth:** `{growths.mean():.1%}`")
        with g2:
            st.subheader("🔭 Analyst & Forward Estimates")
            st.write(f"Earnings Growth: `{pct(safe_float(info.get('earningsGrowth')))}`")
            st.write(f"Revenue Growth: `{pct(safe_float(info.get('revenueGrowth')))}`")
            target = safe_float(info.get("targetMeanPrice"), np.nan)
            st.write(f"Analyst Price Target: `{money(target)}`")
            st.write(f"Trailing PEG Ratio: `{safe_float(info.get('trailingPegRatio'), np.nan):.2f}`")
        with g3:
            st.subheader("🗂️ FCF History")
            fcf_plot = fcf_history.copy()
            fcf_plot.index = [str(i.year) for i in fcf_plot.index]
            st.plotly_chart(make_bar_chart(fcf_plot.index, fcf_plot.values, "FCF History", "USD"), use_container_width=True)
        st.markdown(f'<div class="note-box">💡 <b>Suggested defaults:</b> Near-term: {near_default:.1%} &nbsp; | &nbsp; Mid-term: {mid_default:.1%}<br><i>{growth_note}</i></div>', unsafe_allow_html=True)

    left_g, right_g = st.columns([2, 1])
    with left_g:
        st.subheader("Stage 1 — Explicit Period")
        forecast_years = st.slider("Forecast years", 3, 10, 5, 1)
        near_growth = st.slider("Near-term growth Yrs 1–3 (%)", -20.0, 60.0, float(round(near_default * 100, 1)), 0.5) / 100
        mid_growth = st.slider("Mid-term growth Yrs 4+ (%)", -10.0, 40.0, float(round(mid_default * 100, 1)), 0.5) / 100
        st.subheader("Base FCF")
        base_fcf = st.number_input("Base FCF ($)", value=float(base_fcf_auto), step=max(abs(base_fcf_auto) * 0.01, 1_000_000.0), format="%.2f")
        net_debt = st.number_input("Net Debt ($) = Total Debt − Cash", value=float(net_debt_auto), step=max(abs(net_debt_auto) * 0.05, 1_000_000.0), format="%.2f")
    with right_g:
        st.subheader("Stage 2 — Terminal")
        terminal_growth = st.slider("Perpetuity Growth Rate (%)", 0.0, 5.0, DEFAULT_TERMINAL_GROWTH * 100, 0.1) / 100
        st.markdown('<div class="info-box"><b>TV = FCF_n × (1+g) / (WACC − g)</b></div>', unsafe_allow_html=True)
    st.divider()

    # =========================================================
    # Step 6 · DCF Results
    # =========================================================
    valuation = run_two_stage_dcf(base_fcf, forecast_years, near_growth, mid_growth, wacc, terminal_growth, net_debt, shares)
    value_per_share = valuation["value_per_share"]
    upside = value_per_share / current_price - 1 if not np.isnan(current_price) and current_price else np.nan

    st.markdown('<div class="section-title">Step 6 · DCF Results</div>', unsafe_allow_html=True)
    st.subheader("📋 Year-by-Year Projections")
    dcf_display = valuation["table"].copy()
    dcf_display["Growth Rate"] = dcf_display["Growth Rate"].map(lambda x: f"{x:.1%}")
    dcf_display["FCF"] = dcf_display["FCF"].map(compact_money)
    dcf_display["Discount Factor"] = dcf_display["Discount Factor"].map(lambda x: f"{x:.4f}")
    dcf_display["PV of FCF"] = dcf_display["PV of FCF"].map(compact_money)
    st.dataframe(dcf_display, use_container_width=True, hide_index=True)

    r1, r2, r3 = st.columns(3)
    r1.metric("PV Stage 1 FCFs", compact_money(valuation["pv_stage_1"]))
    r2.metric("Terminal Value (gross)", compact_money(valuation["terminal_value"]))
    r3.metric("PV of Terminal Value", compact_money(valuation["pv_terminal"]))
    r4, r5, r6 = st.columns(3)
    r4.metric("Enterprise Value", compact_money(valuation["enterprise_value"]))
    r5.metric("(−) Net Debt", compact_money(net_debt))
    r6.metric("Equity Value", compact_money(valuation["equity_value"]))

    st.subheader("🎯 Intrinsic Value Per Share")
    iv_col, build_col = st.columns([1, 1.3])
    with iv_col:
        st.metric("Intrinsic Value (DCF)", money(value_per_share), pct(upside) + " vs market" if not np.isnan(upside) else None)
        if not np.isnan(upside):
            if upside > 0.15:
                st.markdown(f'<div class="good-box">✅ POTENTIALLY UNDERVALUED<br>Trading at a {upside:.1%} discount to intrinsic value.</div>', unsafe_allow_html=True)
            elif upside < -0.15:
                st.markdown(f'<div class="bad-box">❌ POTENTIALLY OVERVALUED<br>Trading at a {abs(upside):.1%} premium to intrinsic value.</div>', unsafe_allow_html=True)
            else:
                st.markdown('<div class="warn-box">⚠️ NEAR FAIR VALUE<br>Market price is within about 15% of intrinsic value.</div>', unsafe_allow_html=True)
    with build_col:
        build_names = ["PV Stage 1", "PV Terminal", "Enterprise Value", "Less Net Debt", "Equity Value"]
        build_vals = [valuation["pv_stage_1"], valuation["pv_terminal"], valuation["enterprise_value"], -net_debt, valuation["equity_value"]]
        fig_build = go.Figure(go.Waterfall(x=build_names, y=build_vals, measure=["relative", "relative", "total", "relative", "total"], text=[compact_money(v) for v in build_vals], textposition="outside"))
        fig_build.update_layout(title="Valuation Build-Up", height=390, margin=dict(l=20, r=20, t=50, b=30))
        st.plotly_chart(fig_build, use_container_width=True)
    st.divider()

    # =========================================================
    # Step 7 · Sensitivity
    # =========================================================
    st.markdown('<div class="section-title">Step 7 · Sensitivity Analysis</div>', unsafe_allow_html=True)
    st.markdown('<div class="info-box">Intrinsic value per share across a range of WACC and terminal growth inputs. Columns = WACC; rows = terminal growth.</div>', unsafe_allow_html=True)
    sens = sensitivity_table(base_fcf, forecast_years, near_growth, mid_growth, wacc, terminal_growth, net_debt, shares)
    st.dataframe(sens.style.format("${:,.2f}"), use_container_width=True)
    st.divider()

    # =========================================================
    # Step 8 · Scenarios
    # =========================================================
    st.markdown('<div class="section-title">Step 8 · Bear / Base / Bull Scenarios</div>', unsafe_allow_html=True)
    bear_col, base_col, bull_col = st.columns(3)
    with bear_col:
        st.subheader("🐻 Bear")
        bear_growth = st.slider("Bear growth (%)", -20.0, 30.0, max(-10.0, near_growth * 100 - 15), 0.5) / 100
        bear_wacc = st.slider("Bear WACC (%)", 1.0, 25.0, min(25.0, wacc * 100 + 3), 0.25) / 100
        bear_terminal = st.slider("Bear terminal (%)", 0.0, 5.0, max(0.0, terminal_growth * 100 - 1), 0.1) / 100
    with base_col:
        st.subheader("⚖️ Base")
        st.metric("Near-term growth", f"{near_growth:.1%}")
        st.metric("WACC", f"{wacc:.2%}")
        st.metric("Terminal growth", f"{terminal_growth:.1%}")
    with bull_col:
        st.subheader("🐂 Bull")
        bull_growth = st.slider("Bull growth (%)", -10.0, 60.0, min(60.0, near_growth * 100 + 10), 0.5) / 100
        bull_wacc = st.slider("Bull WACC (%)", 1.0, 20.0, max(1.0, wacc * 100 - 2), 0.25) / 100
        bull_terminal = st.slider("Bull terminal (%)", 0.0, 5.0, min(5.0, terminal_growth * 100 + 0.5), 0.1) / 100

    bear_val = run_two_stage_dcf(base_fcf, forecast_years, bear_growth, max(bear_growth * 0.75, -0.05), bear_wacc, bear_terminal, net_debt, shares)["value_per_share"]
    bull_val = run_two_stage_dcf(base_fcf, forecast_years, bull_growth, min(bull_growth * 0.75, 0.40), bull_wacc, bull_terminal, net_debt, shares)["value_per_share"]
    scenario_df = pd.DataFrame({"Scenario": ["🐻 Bear", "⚖️ Base", "🐂 Bull"], "Intrinsic Value": [bear_val, value_per_share, bull_val]})
    fig_scen = go.Figure()
    fig_scen.add_trace(go.Bar(x=scenario_df["Scenario"], y=scenario_df["Intrinsic Value"], text=[money(v) for v in scenario_df["Intrinsic Value"]], textposition="outside"))
    if not np.isnan(current_price):
        fig_scen.add_hline(y=current_price, line_dash="dash", annotation_text=f"Market {money(current_price)}")
    fig_scen.update_layout(title="Intrinsic Value — Scenarios", yaxis_title="$/share", height=420, margin=dict(l=20, r=20, t=50, b=30))
    st.plotly_chart(fig_scen, use_container_width=True)
    scenario_df["vs. Market"] = scenario_df["Intrinsic Value"].map(lambda v: pct(v / current_price - 1) if current_price and not np.isnan(current_price) else "N/A")
    scenario_df["Intrinsic Value"] = scenario_df["Intrinsic Value"].map(money)
    st.dataframe(scenario_df, use_container_width=True, hide_index=True)
    st.divider()

    # =========================================================
    # Step 9 · Relative valuation
    # =========================================================
    st.markdown('<div class="section-title">Step 9 · Relative Valuation Benchmarks</div>', unsafe_allow_html=True)
    rel = pd.DataFrame({
        "Metric": ["Trailing P/E", "Forward P/E", "EV/EBITDA", "Price/Book"],
        ticker: [multiple(safe_float(info.get("trailingPE"))), multiple(safe_float(info.get("forwardPE"))), multiple(safe_float(info.get("enterpriseToEbitda"))), multiple(safe_float(info.get("priceToBook")))],
        "Simple Benchmark": ["~22x S&P 500 avg", "~20x mature-growth avg", "~14x market avg", "~4x broad-market avg"],
        "Interpretation": ["<15x cheap · 15–25x fair · >25x premium", "Lower can be more attractive if growth is similar", "<10x cheap · 10–20x fair · >20x premium", "<1x deep value · >5x growth premium"],
    })
    st.dataframe(rel, use_container_width=True, hide_index=True)
    st.divider()

    # =========================================================
    # Step 10 · Walkthrough and notes
    # =========================================================
    st.markdown('<div class="section-title">Step 10 · Full Calculation Walkthrough</div>', unsafe_allow_html=True)
    with st.expander("📖 Every formula with your actual numbers", expanded=True):
        st.markdown(f"""
        ### 1. Base FCF
        Operating CF + CapEx = **{compact_money(base_fcf)}**

        ### 2. Cost of Equity (CAPM)
        Re = {rf:.2%} + {beta:.2f} × {erp:.2%} = **{cost_of_equity:.2%}**

        ### 3. WACC
        ({eq_weight:.1%} × {cost_of_equity:.2%}) + ({debt_weight:.1%} × {pre_tax_cod:.2%} × (1 − {tax_rate:.1%})) = **{wacc:.2%}**

        ### 4. Stage 1 FCF Projections
        """)
        for _, row in valuation["table"].iterrows():
            st.markdown(f"- **Year {int(row['Year'])}:** {row['Growth Rate']:.1%} growth → FCF {compact_money(row['FCF'])} · DF {row['Discount Factor']:.4f} → PV **{compact_money(row['PV of FCF'])}**")
        st.markdown(f"""
        ### 5. Terminal Value
        FCF_n × (1 + {terminal_growth:.1%}) / ({wacc:.2%} − {terminal_growth:.1%}) = **{compact_money(valuation['terminal_value'])}**  
        PV of Terminal Value = **{compact_money(valuation['pv_terminal'])}**

        ### 6. Enterprise Value
        {compact_money(valuation['pv_stage_1'])} + {compact_money(valuation['pv_terminal'])} = **{compact_money(valuation['enterprise_value'])}**

        ### 7. Equity Value → Per Share
        {compact_money(valuation['enterprise_value'])} − {compact_money(net_debt)} = **{compact_money(valuation['equity_value'])}**  
        {compact_money(valuation['equity_value'])} ÷ {shares:,.0f} shares = **{money(value_per_share)}**

        ### 8. Verdict
        Market Price {money(current_price)} vs. Intrinsic Value **{money(value_per_share)}** → **{pct(upside)}**
        """)

    with st.expander("🧾 Data source and assumption notes"):
        notes = pd.DataFrame({
            "Input": ["Company / market data", "Risk-free rate", "Free cash flow", "Growth defaults", "Tax rate", "Cost of debt", "Capital weights", "Market risk premium", "Terminal growth"],
            "Source / Note": [
                "Yahoo Finance via yfinance: company profile, price, beta, market cap, shares, multiples",
                rf_note,
                "Yahoo Finance cash-flow statement: Operating Cash Flow + Capital Expenditure",
                growth_note,
                tax_note,
                cod_note,
                weight_note,
                "Model assumption: 5.5% because Yahoo Finance does not directly provide the equity risk premium",
                "Model assumption default: 2.5%, adjustable with slider",
            ],
        })
        st.dataframe(notes, use_container_width=True, hide_index=True)
        st.caption("Educational purposes only. Not investment advice.")

except Exception as exc:
    st.error(f"Valuation could not be completed for {ticker}.")
    st.write(str(exc))
    st.info("Try another ticker or confirm that Yahoo Finance provides cash-flow, balance-sheet, income-statement, and share-count data for the company.")
