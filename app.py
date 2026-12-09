import logging
import re
import tempfile
from datetime import date
from pathlib import Path

import streamlit as st

from src.agents.guardrails import _format_disclaimer_paragraphs
from src.agents.main import RAGSession
from src.agents.market_tools import MarketDataError, fetch_market_overview
from src.agents.portfolio_extraction import (
    PortfolioExtractionError,
    extract_draft_holdings,
    save_verified_holdings,
)
from src.ui.charts import render_charts


st.set_page_config(page_title="Personal Finance Assistant", layout="wide")
logger = logging.getLogger(__name__)


def _display_content(content: str) -> str:
    lines = _format_disclaimer_paragraphs(content).split("\n")
    for index, line in enumerate(lines):
        if re.match(r"^\s*(?:\*\*)?Sources:", line, re.IGNORECASE):
            lines[index] = re.sub(
                r"\bChunk:\s*[^;\n]*(?:;\s*|$)", "", line, flags=re.IGNORECASE
            ).rstrip().removesuffix(";")
    return "\n".join(lines)


def _market_cap_display(cap: float, currency: str) -> str:
    if currency != "INR":
        return f"{currency} {cap:,.2f}"
    if cap >= 1_000_000_000_000:
        return f"₹{cap / 1_000_000_000_000:,.2f} Lakh Cr"
    if cap >= 10_000_000:
        return f"₹{cap / 10_000_000:,.2f} Cr"
    return f"₹{cap:,.2f}"


def _render_message(message: dict, index: int, *, debug: bool = False) -> None:
    with st.chat_message(message["role"]):
        content = message["content"]
        st.markdown(
            _display_content(content) if message["role"] == "assistant" else content
        )
        if message["role"] != "assistant":
            return
        charts = message.get("charts", [])
        if message.get("output_type") in ("charts", "mixed") and charts:
            render_charts(charts, key_prefix=f"turn_{index}")
        tool_outputs = message.get("tool_outputs", [])
        if debug and tool_outputs:
            with st.expander("Verified Tool Numbers"):
                st.json(tool_outputs)


if "rag_session" not in st.session_state:
    st.session_state["rag_session"] = RAGSession()
st.session_state.setdefault("messages", [])
goal_prompt = None
tax_prompt = None
news_prompt = None

with st.sidebar:
    st.header("Portfolio")
    debug_mode = st.toggle("Developer / Debug mode", value=False)
    uploaded_file = st.file_uploader(
        "Upload a holdings statement",
        type=["csv", "pdf"],
    )
    if uploaded_file is not None:
        upload_key = (uploaded_file.name, uploaded_file.size)
        if upload_key != st.session_state.get("uploaded_file_key"):
            st.session_state["uploaded_file_key"] = upload_key
            st.session_state.pop("portfolio_id", None)
            st.session_state.pop("draft_holdings", None)
            st.session_state.pop("holdings_editor", None)
            st.session_state["portfolio_upload_error"] = None
            suffix = Path(uploaded_file.name).suffix.lower()
            temporary_path = None
            try:
                with tempfile.NamedTemporaryFile(
                    suffix=suffix, delete=False
                ) as temporary_file:
                    temporary_path = Path(temporary_file.name)
                    temporary_file.write(uploaded_file.getvalue())
                st.session_state["draft_holdings"] = extract_draft_holdings(
                    temporary_path
                )
            except PortfolioExtractionError as error:
                logger.warning("Portfolio upload extraction failed: %s", error)
                st.session_state["portfolio_upload_error"] = str(error)
            finally:
                if temporary_path is not None:
                    temporary_path.unlink(missing_ok=True)

    else:
        st.session_state.pop("uploaded_file_key", None)

    upload_error = st.session_state.get("portfolio_upload_error")
    if uploaded_file is not None and upload_error:
        st.error(upload_error)
    elif st.session_state.get("portfolio_id"):
        st.success("Portfolio loaded.")
    elif st.session_state.get("draft_holdings"):
        st.info("Review extracted holdings below and click Confirm & Save Portfolio.")

    st.subheader("Your Investing Profile")
    horizon = st.selectbox(
        "How long can you stay invested?",
        [None, "<2 yrs", "2-5 yrs", "5+ yrs"],
        key="horizon",
    )
    risk_comfort = st.selectbox(
        "Risk comfort",
        [None, "Conservative", "Moderate", "Aggressive"],
        help="Choose how comfortable you are with changes in your investment value.",
    )
    st.caption("Profile settings apply automatically on your next question.")
    tax_system = st.selectbox(
        "Tax System", ["Not sure", "New Tax System", "Old Tax System"],
    )
    with st.expander("Quick Tax Checks"):
        if st.button("Tax-saving lock-ins"):
            tax_prompt = "Explain ELSS and tax-saver FD lock-ins under the old and new tax systems."
        if st.button("Switching mutual funds"):
            tax_prompt = "What happens for tax when I switch mutual fund schemes?"
        if st.button("Stock vs FD tax"):
            tax_prompt = "Explain how stock gains and fixed-deposit interest are taxed."
    with st.expander("Quick News Checks"):
        if st.button("Today's market news"):
            news_prompt = "Give me a calm summary of the latest Indian market news."
        if st.button("RBI news explained"):
            news_prompt = "Explain the latest RBI news in plain English."
        if st.button("Decode a headline"):
            news_prompt = "How can I assess a scary financial headline without panicking?"
    with st.expander("Quick Goal Templates"):
        st.caption("Emergency first: a cash buffer can help with unexpected expenses.")
        if st.button("Emergency fund"):
            goal_prompt = "Help me plan an emergency fund."
        st.caption("Short 1–4 yrs: a near deadline leaves less time to recover from losses.")
        if st.button("Short-term goal"):
            goal_prompt = "Help me plan a short-term savings goal."
        st.caption("House/College 5–10+ yrs: rising prices can change the amount needed.")
        if st.button("House or college"):
            goal_prompt = "Help me plan a house or college savings goal."
        st.caption("Retirement 15+ yrs: starting early gives savings more time to grow.")
        if st.button("Retirement"):
            goal_prompt = "Help me plan a retirement savings goal."
        st.caption("Custom: choose a goal that matters to you.")
        if st.button("Custom goal"):
            goal_prompt = "Help me plan a savings goal."

    st.subheader("Goal Compass")
    active_goal = st.session_state.get("active_goal")
    if active_goal:
        st.write(active_goal.get("goal_label") or "Your savings goal")
        if active_goal.get("target_amount_today") is not None:
            st.caption(f"Target in today's money: ₹{active_goal['target_amount_today']:,.2f}")
        st.caption(f"Time horizon: {active_goal['years']} years")
        if active_goal.get("monthly_amount") is not None:
            st.caption(f"Monthly amount: ₹{active_goal['monthly_amount']:,.2f}")
    else:
        st.caption("No active goal yet.")
    if st.button("Clear Goal"):
        st.session_state["rag_session"].clear_goal()
        st.session_state.pop("active_goal", None)
        st.rerun()

st.title("Personal Finance Assistant")
st.caption("Educational information only—not investment advice.")

chat_tab, market_tab = st.tabs(
    ["Assistant Chat", "Market Overview"], on_change="rerun", key="main_tabs"
)

with chat_tab:
    for message_index, message in enumerate(st.session_state["messages"]):
        _render_message(message, message_index, debug=debug_mode)

    welcome_prompt = None
    if not st.session_state["messages"]:
        with st.container(border=True):
            st.subheader("Welcome — What I Can & Can't Help With")
            st.markdown(
                "**Q&A:** Learn everyday money concepts.  \n"
                "**Portfolio:** Understand your uploaded holdings.  \n"
                "**Goal:** Explore a savings plan.  \n"
                "**Tax:** Learn general tax rules.  \n"
                "**Market:** Check prices and longer-term trends.  \n"
                "**News:** Understand financial headlines calmly."
            )
            st.caption(
                "For education only: no personalised investment or tax advice, "
                "trade recommendations, tax filing, or guaranteed returns."
            )
            st.markdown("**Try a question**")
            starters = (
                ("Q&A", "What does diversification mean in investing?"),
                ("Portfolio", "Help me understand my portfolio allocation."),
                ("Goal", "Help me plan a savings goal."),
                ("Tax", "Explain ELSS and tax-saver FD lock-ins."),
                ("Market", "What is the current Nifty 50 index level?"),
                ("News", "Give me a calm summary of the latest Indian market news."),
            )
            for column, (label, question) in zip(st.columns(3), starters[:3]):
                with column:
                    if st.button(label, key=f"welcome_{label}"):
                        welcome_prompt = question
            for column, (label, question) in zip(st.columns(3), starters[3:]):
                with column:
                    if st.button(label, key=f"welcome_{label}"):
                        welcome_prompt = question

    if st.session_state.get("draft_holdings"):
        st.subheader("Review & Edit Extracted Holdings")
        st.caption("Purchase date is optional; leave it blank if unknown. You can add or delete rows.")
        edited_rows = st.data_editor(
            st.session_state["draft_holdings"],
            num_rows="dynamic",
            use_container_width=True,
            key="holdings_editor",
            column_config={
                "asset_type": st.column_config.SelectboxColumn(
                    "Asset type", options=["Equity", "Mutual Fund", "FD", "Govt Security"]
                ),
                "identifier": st.column_config.TextColumn("Identifier"),
                "category_or_sector": st.column_config.TextColumn("Category or sector"),
                "units": st.column_config.NumberColumn("Units"),
                "buy_price_or_rate": st.column_config.NumberColumn("Buy price or rate"),
                "buy_date": st.column_config.TextColumn("Purchase date (YYYY-MM-DD)"),
                "current_value": st.column_config.NumberColumn("Current value"),
            },
        )
        if st.button("Confirm & Save Portfolio", type="primary"):
            try:
                portfolio_id = save_verified_holdings([dict(row) for row in edited_rows])
                st.session_state["portfolio_id"] = portfolio_id
                st.session_state.pop("draft_holdings", None)
                st.rerun()
            except PortfolioExtractionError as error:
                st.error(str(error))

    prompt = st.chat_input("Ask about your portfolio or personal finance...") or goal_prompt or tax_prompt or news_prompt or welcome_prompt
    if prompt:
        user_message = {
            "role": "user",
            "content": prompt,
            "output_type": "text",
            "charts": [],
            "tool_outputs": [],
        }
        st.session_state["messages"].append(user_message)
        _render_message(user_message, len(st.session_state["messages"]) - 1)

        user_profile = {
            key: value
            for key, value in (
                ("horizon", horizon),
                ("risk_comfort", risk_comfort),
                ("active_goal", st.session_state.get("active_goal")),
                ("tax_system", tax_system if tax_system != "Not sure" else None),
            )
            if value is not None
        }
        with st.spinner("Analyzing your question..."):
            result = st.session_state["rag_session"].ask_with_charts(
                prompt,
                portfolio_id=st.session_state.get("portfolio_id"),
                user_profile=user_profile or None,
            )
        updated_goal = (
            result.get("active_goal") is not None
            and result["active_goal"] != st.session_state.get("active_goal")
        )
        if result.get("active_goal") is not None:
            st.session_state["active_goal"] = result["active_goal"]
        assistant_message = {
            "role": "assistant",
            "content": result.get("final_answer", ""),
            "output_type": result.get("output_type", "text"),
            "charts": result.get("charts", []),
            "tool_outputs": result.get("tool_outputs", []),
        }
        _render_message(
            assistant_message, len(st.session_state["messages"]), debug=debug_mode
        )
        st.session_state["messages"].append(assistant_message)
        if updated_goal or welcome_prompt:
            st.rerun()

with market_tab:
    if market_tab.open:
        heading, refresh = st.columns([4, 1])
        with heading:
            st.subheader("Market Overview")
        with refresh:
            if st.button("Refresh"):
                st.rerun()
        st.caption(
            "Educational information only—not investment advice. "
            "Zoom out from 1-day moves to the 1-year trend."
        )
        st.caption("Prices may be delayed; refresh uses the shared market cache.")

        def display_market(snapshot, key_prefix, *, stock=False):
            ticker = snapshot["ticker"]
            names = {"^NSEI": "Nifty 50", "^BSESN": "Sensex"}
            st.markdown(f"**{names.get(ticker, ticker)}**")
            if snapshot["status"] != "ok":
                st.warning("Live market data is temporarily unavailable.")
                return

            currency = snapshot.get("currency") or "Currency unavailable"
            price = snapshot["price"]
            day_change = snapshot.get("day_change_pct")
            year_change = snapshot.get("year_change_pct")
            price_column, year_column = st.columns(2)
            with price_column:
                st.metric(
                    "Latest price",
                    f"{currency} {price:,.2f}",
                    delta=f"{day_change:+.2f}% (1 day)" if day_change is not None else None,
                )
                if day_change is None:
                    st.caption("1-day change unavailable.")
            with year_column:
                st.metric(
                    "1-year change",
                    f"{year_change:+.2f}%" if year_change is not None else "Unavailable",
                )

            low, high = snapshot.get("year_low"), snapshot.get("year_high")
            st.markdown("**Where today sits between 1-Year Low and 1-Year High**")
            if low is not None and high is not None and high > low:
                position = max(0.0, min(1.0, (price - low) / (high - low)))
                st.progress(position)
                st.caption(f"Year Low: {currency} {low:,.2f} · Year High: {currency} {high:,.2f}")
                if price < low or price > high:
                    st.caption("The latest price is outside the reported range; the marker is at the nearest end.")
            else:
                st.caption("1-year range unavailable.")
            st.caption("A price near its 1-year low is not automatically a bargain.")

            if stock:
                cap, pe = snapshot.get("market_cap"), snapshot.get("pe_ratio")
                st.markdown(
                    f"**Total company size (market cap):** {_market_cap_display(cap, currency)}"
                    if cap is not None else "**Total company size (market cap):** Unavailable"
                )
                st.caption("Total company size is the market value of all the company's shares together.")
                st.markdown(f"**P/E ratio:** {pe:,.2f}" if pe is not None else "**P/E ratio:** Unavailable")
                st.caption(
                    "P/E is roughly how many rupees investors currently pay per ₹1 of company profit — "
                    "higher or lower alone isn't automatically good or bad."
                )

            history = snapshot.get("history") or []
            if history:
                weekly = {}
                for point in history:
                    week = date.fromisoformat(point["date"]).isocalendar()
                    weekly[(week.year, week.week)] = point
                points = list(weekly.values())
                if points[0]["date"] != history[0]["date"]:
                    points.insert(0, history[0])
                render_charts([{
                    "chart_type": "line", "unit": "inr" if snapshot.get("currency") == "INR" else "number",
                    "title": f"{names.get(ticker, ticker)} 1-Year Trend",
                    "data": [{"label": point["date"], "value": point["value"]} for point in points],
                    "caption": "Weekly closing points show the longer curve behind a single day's move.",
                }], key_prefix=key_prefix)
            else:
                st.caption("1-year trend chart unavailable for this quote.")

            label = "Cached from" if snapshot.get("cache") == "stale" else "Updated at"
            st.caption(f"{label} {snapshot['updated_at']}")

        st.markdown("### Nifty 50 & Sensex")
        overview = fetch_market_overview(include_history=True)
        columns = st.columns(2)
        for index, (column, snapshot) in enumerate(zip(columns, overview["snapshots"])):
            with column:
                display_market(snapshot, f"market_index_{index}")

        st.markdown("### Look up and compare stocks")
        with st.form("market_lookup"):
            first_column, second_column = st.columns(2)
            with first_column:
                ticker_one = st.text_input("Stock 1", placeholder="For example, TCS.NS")
            with second_column:
                ticker_two = st.text_input("Stock 2 (optional)", placeholder="For example, INFY.NS")
            lookup = st.form_submit_button("Look up stocks")

        if lookup:
            try:
                if not ticker_one.strip():
                    raise MarketDataError("Enter a ticker for Stock 1.")
                tickers = [ticker_one.strip()]
                if ticker_two.strip():
                    tickers.append(ticker_two.strip())
                stock_result = fetch_market_overview(tickers, include_history=True)
                st.session_state["market_lookup_tickers"] = tickers
            except MarketDataError as error:
                st.session_state.pop("market_lookup_tickers", None)
                st.error(str(error))
                stock_result = None
        elif st.session_state.get("market_lookup_tickers"):
            stock_result = fetch_market_overview(st.session_state["market_lookup_tickers"], include_history=True)
        else:
            stock_result = None

        if stock_result:
            stocks = stock_result["snapshots"]
            stock_columns = st.columns(len(stocks))
            for index, (column, snapshot) in enumerate(zip(stock_columns, stocks)):
                with column:
                    display_market(snapshot, f"market_stock_{index}", stock=True)

            if (
                len(stocks) == 2
                and all(item.get("status") == "ok" and item.get("market_cap") is not None for item in stocks)
                and all(item.get("currency") == "INR" for item in stocks)
            ):
                st.markdown("### Price vs Total Company Size")
                st.caption("A lower share price alone does not mean a cheaper company.")
                comparison_columns = st.columns(2)
                for column, field, title, caption, key in zip(
                    comparison_columns,
                    ("price", "market_cap"),
                    ("Price per share", "Total company size (market cap)"),
                    ("Price of one share, in full INR.", "Value of all shares together, in full INR."),
                    ("market_compare_price", "market_compare_cap"),
                ):
                    with column:
                        render_charts([{
                            "chart_type": "bar", "unit": "inr", "title": title,
                            "data": [{"label": item["ticker"], "value": item[field]} for item in stocks],
                            "caption": caption,
                        }], key_prefix=key)
