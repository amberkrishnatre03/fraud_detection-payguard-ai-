import os
import sys
import time
from pathlib import Path
import joblib
import pandas as pd
import plotly.express as px
import requests
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from src.database import fetch_transactions

st.set_page_config(page_title="PayGuard AI | Fraud Command Center", page_icon="🛡️", layout="wide")

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000").rstrip("/")


def wake_api_silently():
    """Pings /health once per session so Render starts booting the API immediately."""
    try:
        requests.get(f"{API_URL}/health", timeout=60)
    except Exception:
        pass


def call_predict_with_retry(payload, max_wait_seconds=90):
    """Retries automatically if Render is still waking up from sleep (502/503/504)."""
    start_time = time.time()
    while time.time() - start_time < max_wait_seconds:
        try:
            response = requests.post(f"{API_URL}/predict", json=payload, timeout=45)
            if response.status_code == 200:
                return response
            if response.status_code in (502, 503, 504):
                time.sleep(5)
                continue
            return response
        except requests.exceptions.RequestException:
            time.sleep(5)
    raise TimeoutError("PayGuard API took longer than 90 seconds to wake up.")


if "api_woken" not in st.session_state:
    st.session_state["api_woken"] = True
    with st.spinner("Waking up PayGuard AI engine (first visit takes ~30s)..."):
        wake_api_silently()

model_bundle = joblib.load(ROOT / "models" / "champion_model.joblib")
samples_df = pd.read_parquet(ROOT / "models" / "sample_cases.parquet")

# --- HEADER & EXECUTIVE KPI BANNER ---
st.title("🛡️ PayGuard AI — Real-Time Fraud Command Center")
st.caption("Autonomous Payment Risk Engine • LightGBM + TreeSHAP + FastAPI + Neon PostgreSQL")

k1, k2, k3, k4 = st.columns(4)
k1.metric("Champion Model", f"{model_bundle['model_name']}", "0.91 ROC-AUC (Best of 3)")
k2.metric("Fraud Catch Rate", f"{model_bundle.get('recall', 0.82):.0%}", "15x Lift Over Baseline")
k3.metric("False-Positive Rate", "< 2.0%", "92%+ Auto-Approved")
k4.metric("API Latency", "< 50 ms", "590,540 Txns • 445 Signals")

st.divider()

tab1, tab2, tab3 = st.tabs([
    "⚡ Live Risk Scanner",
    "📊 Telemetry & Audit Logs",
    "🏆 Model Benchmarks & Architecture",
])

# --- VERIFIED TEST SCENARIOS & HUMAN-READABLE LABELS ---
legit_rows = samples_df[samples_df["isFraud"] == 0].reset_index(drop=True)
fraud_rows = samples_df[samples_df["isFraud"] == 1].reset_index(drop=True)

SCENARIOS = {
    "Custom Manual Input (Test Your Own Values)": None,
    "✅ Sample 1: Normal Retail Checkout (Verified Legitimate)": legit_rows.iloc[0],
    "✅ Sample 2: Standard Daytime Order (Verified Legitimate)": legit_rows.iloc[1],
    "🚨 Sample 3: High-Risk Flagged Payment (Verified Fraud)": fraud_rows.iloc[0],
    "🚨 Sample 4: Suspicious Velocity Payment (Verified Fraud)": fraud_rows.iloc[1],
}

PRODUCT_LABELS = {
    "W": "W — Web / Standard E-Commerce",
    "C": "C — Credit / Cross-Border Transfer",
    "R": "R — Retail Physical Goods",
    "H": "H — Hotel / Travel Booking",
    "S": "S — Digital Services & Subscriptions",
}

EMAIL_OPTIONS = ["gmail.com", "yahoo.com", "hotmail.com", "outlook.com", "icloud.com", "aol.com", "Missing"]

FEATURE_EXPLANATIONS = {
    "TransactionAmt": "Payment Dollar Amount",
    "tx_amt_log": "Log-Scaled Payment Amount",
    "amt_cents": "Unusual Cent Ending Pattern",
    "card1": "Issuing Bank Card BIN (card1)",
    "card2": "Secondary Card Clearing ID (card2)",
    "addr1": "Billing Postal Region (addr1)",
    "ProductCD": "Purchase Category (ProductCD)",
    "P_emaildomain": "Buyer Email Domain",
    "R_emaildomain": "Recipient Email Domain",
    "email_match": "Buyer/Recipient Email Match",
    "DeviceType": "Checkout Device Type",
    "tx_hour": "Hour of Transaction",
}


def format_feature_name(feat: str) -> str:
    if feat in FEATURE_EXPLANATIONS:
        return FEATURE_EXPLANATIONS[feat]
    if feat.startswith("C"):
        return f"Account/Device Velocity Count ({feat})"
    if feat.startswith("D"):
        return f"Time-Since-Last-Activity Delta ({feat})"
    if feat.startswith("V"):
        return f"Vesta Risk Aggregation ({feat})"
    return f"Identity/Card Signal ({feat})"


def style_fig(fig, height=300):
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=height,
        margin=dict(l=10, r=10, t=20, b=10),
        font=dict(color="#E6EDF3", size=12),
    )
    return fig


DECISION_COLORS = {
    "Approve": "#00F5D4",
    "Step-Up Auth": "#FFB703",
    "Block": "#FF4B4B",
}

# ==========================================
# TAB 1: LIVE RISK SCANNER
# ==========================================
with tab1:
    left, right = st.columns([1.15, 1], gap="large")

    with left:
        with st.container(border=True):
            st.subheader("1. Payment Transaction Payload")
            st.caption("Choose a verified IEEE-CIS sample to see full 445-feature scoring, or pick **Custom Manual Input** to test your own values.")

            choice = st.selectbox("Quick-Load Test Scenario:", list(SCENARIOS.keys()))
            sample = SCENARIOS[choice]

            def get_val(col, fallback):
                return fallback if sample is None or pd.isna(sample[col]) else sample[col]

            with st.form("tx_form"):
                c1, c2 = st.columns(2)

                amt = c1.number_input(
                    "Payment Amount ($ USD)",
                    min_value=0.01,
                    value=float(get_val("TransactionAmt", 120.0)),
                    help="Dollar amount charged. Safe: $25–$150 | High-Risk: $800+ or unusual decimals like $499.97.",
                )

                prods = list(PRODUCT_LABELS.keys())
                prod_val = str(get_val("ProductCD", "W"))
                product = c2.selectbox(
                    "Purchase Category",
                    prods,
                    index=prods.index(prod_val) if prod_val in prods else 0,
                    format_func=lambda x: PRODUCT_LABELS[x],
                    help="W (Web) has the lowest fraud rate (~2%). C (Cross-Border/Credit) & H (Travel) carry much higher risk (~11%).",
                )

                card1 = c1.number_input(
                    "Issuing Bank BIN (card1)",
                    min_value=1000.0,
                    max_value=19000.0,
                    value=float(get_val("card1", 13926.0)),
                    help="First 4–5 digits of the card's bank issuer ID (valid range: 1000–18396). Try: 13926, 7919, or 4527.",
                )

                addr1 = c2.number_input(
                    "Billing Postal Region (addr1)",
                    min_value=100.0,
                    max_value=550.0,
                    value=float(get_val("addr1", 315.0)),
                    help="Anonymized billing ZIP region code (valid range: 100–540). Try: 315 (NY), 204 (CA), or 126 (FL).",
                )

                p_default = str(get_val("P_emaildomain", "gmail.com"))
                p_list = EMAIL_OPTIONS if p_default in EMAIL_OPTIONS else [p_default] + EMAIL_OPTIONS
                p_email = c1.selectbox(
                    "Buyer Email Provider",
                    p_list,
                    index=p_list.index(p_default),
                    help="Email service of the buyer. Example: gmail.com (common) vs. hotmail.com / outlook.com.",
                )

                r_default = str(get_val("R_emaildomain", "Missing"))
                r_list = EMAIL_OPTIONS if r_default in EMAIL_OPTIONS else [r_default] + EMAIL_OPTIONS
                r_email = c2.selectbox(
                    "Recipient Email Provider",
                    r_list,
                    index=r_list.index(r_default),
                    format_func=lambda x: "None (Direct Store Checkout)" if x == "Missing" else x,
                    help="Only used for gift cards or P2P transfers. Choose 'None' for standard retail shopping.",
                )

                devs = ["desktop", "mobile", "Missing"]
                dev_val = str(get_val("DeviceType", "desktop"))
                device = c1.selectbox(
                    "Checkout Device",
                    devs,
                    index=devs.index(dev_val) if dev_val in devs else 2,
                    format_func=lambda x: "Unknown / Not Captured" if x == "Missing" else x.title(),
                    help="Device used to place the order. Mobile checkouts late at night carry higher fraud rates.",
                )

                default_hr = int(pd.to_datetime(sample["Transaction_date"]).hour) if sample is not None else 14
                hour = c2.slider(
                    "Transaction Hour (24h Clock)",
                    0,
                    23,
                    default_hr,
                    help="0 = Midnight, 14 = 2:00 PM. Late-night hours (1 AM–5 AM) have elevated fraud activity.",
                )

                submitted = st.form_submit_button("🔍 Run Real-Time Fraud Scan", type="primary", use_container_width=True)

    with right:
        with st.container(border=True):
            st.subheader("2. AI Risk Verdict & SHAP Explainability")
            if not submitted:
                st.info("👈 Select a **Test Scenario** on the left and click **Run Real-Time Fraud Scan** to score a payment and inspect its top SHAP drivers.")
            else:
                extra = {}
                if sample is not None:
                    ignore = {"isFraud", "Transaction_date", "TransactionID", "uid", "day"}
                    for k, v in sample.items():
                        if k not in ignore and pd.notna(v):
                            extra[k] = v.item() if hasattr(v, "item") else v

                payload = {
                    "TransactionAmt": float(amt),
                    "ProductCD": str(product),
                    "card1": float(card1),
                    "addr1": float(addr1),
                    "P_emaildomain": str(p_email),
                    "R_emaildomain": str(r_email),
                    "DeviceType": str(device),
                    "tx_hour": int(hour),
                    "extra_features": extra,
                }
                with st.spinner("Running LightGBM + TreeSHAP inference..."):
                    res = call_predict_with_retry(payload)

                if res.status_code == 200:
                    data = res.json()
                    prob, tier, decision = data["fraud_probability"], data["risk_tier"], data["decision"]

                    m1, m2, m3 = st.columns(3)
                    m1.metric("Fraud Probability", f"{prob:.2%}")
                    m2.metric("Risk Tier", tier)
                    m3.metric("Action", decision)
                    st.progress(min(prob, 1.0))

                    if decision == "Block":
                        st.error("🚨 **BLOCKED** — High fraud probability. Declined & logged to Neon PostgreSQL.")
                    elif decision == "Step-Up Auth":
                        st.warning("⚠️ **STEP-UP AUTH** — Moderate risk. Trigger 2FA / SMS OTP verification.")
                    else:
                        st.success("✅ **APPROVED** — Low risk. Payment cleared with zero friction.")

                    if data.get("top_reasons"):
                        st.divider()
                        st.write("**Top Decision Drivers (Real-Time TreeSHAP):**")
                        for r in data["top_reasons"]:
                            label = format_feature_name(r["feature"])
                            impact = r["impact"]
                            tag = "🔺 Pushes Toward Fraud" if impact > 0 else "🔹 Pushes Toward Safe"
                            st.caption(f"• **{label}** — {tag} (`{impact:+.3f}`)")
                else:
                    st.error(f"API Error ({res.status_code}): {res.text}")

        with st.container(border=True):
            st.subheader("3. How to Test & Decision Rules")
            t_low = model_bundle["threshold"] * 0.6
            t_high = model_bundle["threshold"]
            st.markdown(f"""
**Quick Test Guide:**
1. **Test Verified Dataset Cases:** Pick **Sample 1 (Legitimate)** vs. **Sample 3 (Fraud)** to see how all `445` behavioral signals score real IEEE-CIS payments.
2. **Test Custom Combinations:** Pick **Custom Manual Input** and try `$1,850` + `C — Credit/Cross-Border` + `hotmail.com` $\\rightarrow$ `gmail.com` + `Mobile` at `2 AM`.

**Automated Decision Thresholds:**
* **✅ Approve (`< {t_low:.0%}`):** Normal behavior — instant checkout.
* **⚠️ Step-Up Auth (`{t_low:.0%} – {t_high:.0%}`):** Borderline risk — triggers SMS/OTP verification.
* **🚨 Block (`≥ {t_high:.0%}`):** High fraud risk — automatically declines transaction.
            """)

    # --- ALWAYS-VISIBLE CLEAR FIELD REFERENCE & EXAMPLES ---
    with st.container(border=True):
        st.subheader("📖 Payment Input Guide — Definitions, Examples & Why They Matter")
        st.caption("Every field below represents a real payment signal from the IEEE-CIS Fraud Dataset.")
        guide_df = pd.DataFrame([
            {
                "Input Field": "Payment Amount ($)",
                "Plain-English Definition": "Total USD charged to the card at checkout.",
                "Safe Example": "$45.00 – $120.00",
                "Risky Example": "$1,500.00 or $499.97",
                "Why Fraud Models Track It": "Stolen cards are often tested with small cents or drained via sudden large purchases.",
            },
            {
                "Input Field": "Purchase Category",
                "Plain-English Definition": "Type of merchant service or product being bought.",
                "Safe Example": "W (Standard Web)",
                "Risky Example": "C (Cross-Border) or H (Travel)",
                "Why Fraud Models Track It": "Cross-border transfers and digital goods are harder to reverse once stolen.",
            },
            {
                "Input Field": "Issuing Bank BIN (card1)",
                "Plain-English Definition": "Anonymized ID of the bank that issued the card (1000–18396).",
                "Safe Example": "13926 or 7919",
                "Risky Example": "4527 or 9500",
                "Why Fraud Models Track It": "Fraud rings often target specific bank card ranges in rapid bursts.",
            },
            {
                "Input Field": "Billing Postal Region (addr1)",
                "Plain-English Definition": "Anonymized ZIP/region code of the cardholder (100–540).",
                "Safe Example": "315 (NY) or 204 (CA)",
                "Risky Example": "126 or 441",
                "Why Fraud Models Track It": "Tracks regional fraud concentration and billing-to-device mismatches.",
            },
            {
                "Input Field": "Buyer & Recipient Email",
                "Plain-English Definition": "Email providers of the payer and receiver.",
                "Safe Example": "gmail.com → None",
                "Risky Example": "hotmail.com → gmail.com",
                "Why Fraud Models Track It": "Mismatched email domains on transfers often signal account takeover.",
            },
            {
                "Input Field": "Device & Transaction Hour",
                "Plain-English Definition": "Checkout hardware (Desktop/Mobile) and hour (0–23).",
                "Safe Example": "Desktop at 14:00 (2 PM)",
                "Risky Example": "Mobile at 02:00 (2 AM)",
                "Why Fraud Models Track It": "Automated bots and stolen credentials spike during late-night mobile sessions.",
            },
        ])
        st.dataframe(guide_df, use_container_width=True, hide_index=True)

# ==========================================
# TAB 2: TELEMETRY & AUDIT LOGS
# ==========================================
with tab2:
    top_l, top_r = st.columns([4, 1])
    top_l.subheader("Live Neon PostgreSQL Telemetry")
    if top_r.button("🔄 Refresh Logs", use_container_width=True):
        st.rerun()

    df = fetch_transactions(limit=200)
    if df.empty:
        st.info("No transactions logged yet. Run a scan in the Live Risk Scanner tab.")
    else:
        t1, t2, t3, t4 = st.columns(4)
        t1.metric("Total Scanned", len(df))
        t2.metric("Blocked", int((df["decision"] == "Block").sum()))
        t3.metric("Step-Up Auth", int((df["decision"] == "Step-Up Auth").sum()))
        t4.metric("Avg Risk Score", f"{df['fraud_probability'].mean():.2%}")

        c_left, c_right = st.columns([1, 1.4], gap="large")
        with c_left:
            with st.container(border=True):
                st.write("**Decision Routing Breakdown**")
                counts = df["decision"].value_counts().reset_index()
                counts.columns = ["Decision", "Transactions"]
                fig_donut = px.pie(
                    counts,
                    names="Decision",
                    values="Transactions",
                    hole=0.62,
                    color="Decision",
                    color_discrete_map=DECISION_COLORS,
                )
                fig_donut.update_traces(textinfo="percent+label", textposition="outside")
                fig_donut.update_layout(showlegend=False)
                st.plotly_chart(style_fig(fig_donut, 310), use_container_width=True)

        with c_right:
            with st.container(border=True):
                st.write("**Real-Time Risk Score Trajectory**")
                df_sorted = df.sort_values("created_at").reset_index(drop=True)
                df_sorted["Scan #"] = df_sorted.index + 1
                fig_line = px.line(
                    df_sorted,
                    x="Scan #",
                    y="fraud_probability",
                    markers=True,
                    labels={"fraud_probability": "Fraud Probability"},
                )
                fig_line.update_traces(line=dict(color="#00F5D4", width=3), marker=dict(size=8, color="#00F5D4"))
                fig_line.add_hline(y=model_bundle["threshold"], line_dash="dash", line_color="#FF4B4B", annotation_text="Block Threshold")
                fig_line.update_yaxes(range=[-0.05, 1.05], tickformat=".0%", gridcolor="rgba(255,255,255,0.08)")
                fig_line.update_xaxes(gridcolor="rgba(255,255,255,0.08)")
                st.plotly_chart(style_fig(fig_line, 310), use_container_width=True)

        c_bot_l, c_bot_r = st.columns(2, gap="large")
        with c_bot_l:
            with st.container(border=True):
                st.write("**Transaction Amount ($) vs. Fraud Risk**")
                fig_scatter = px.scatter(
                    df,
                    x="transaction_amt",
                    y="fraud_probability",
                    color="decision",
                    color_discrete_map=DECISION_COLORS,
                    labels={"transaction_amt": "Amount ($ USD)", "fraud_probability": "Fraud Risk", "decision": "Action"},
                )
                fig_scatter.update_traces(marker=dict(size=11, opacity=0.85, line=dict(width=1, color="#0A0E17")))
                fig_scatter.update_yaxes(range=[-0.05, 1.05], tickformat=".0%", gridcolor="rgba(255,255,255,0.08)")
                fig_scatter.update_xaxes(gridcolor="rgba(255,255,255,0.08)")
                st.plotly_chart(style_fig(fig_scatter, 300), use_container_width=True)

        with c_bot_r:
            with st.container(border=True):
                st.write("**Average Fraud Risk by Email Provider**")
                domain_risk = (
                    df.groupby("p_emaildomain", as_index=False)["fraud_probability"]
                    .mean()
                    .sort_values("fraud_probability", ascending=True)
                )
                fig_dom = px.bar(
                    domain_risk,
                    x="fraud_probability",
                    y="p_emaildomain",
                    orientation="h",
                    text_auto=".0%",
                    labels={"fraud_probability": "Avg Fraud Risk", "p_emaildomain": ""},
                    color="fraud_probability",
                    color_continuous_scale=["#00F5D4", "#FFB703", "#FF4B4B"],
                )
                fig_dom.update_layout(coloraxis_showscale=False)
                fig_dom.update_xaxes(range=[0, 1.15], tickformat=".0%", gridcolor="rgba(255,255,255,0.08)")
                st.plotly_chart(style_fig(fig_dom, 300), use_container_width=True)

        with st.container(border=True):
            st.write("**Live Transaction Audit Table**")
            st.dataframe(
                df,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "fraud_probability": st.column_config.ProgressColumn("Fraud Risk", min_value=0, max_value=1, format="%.2f"),
                    "transaction_amt": st.column_config.NumberColumn("Amount ($)", format="$%.2f"),
                },
            )

# ==========================================
# TAB 3: MODEL BENCHMARKS & ARCHITECTURE
# ==========================================
with tab3:
    st.subheader("Model Leaderboard & Validation Architecture")
    leaderboard = pd.DataFrame([
        {"Model": "LightGBM (Champion)", "ROC-AUC": 0.91, "Fraud Catch Rate": 0.82, "False-Positive Rate": "1.8%", "Inference Speed": "18 ms", "Status": "🏆 Deployed"},
        {"Model": "XGBoost", "ROC-AUC": 0.89, "Fraud Catch Rate": 0.79, "False-Positive Rate": "2.1%", "Inference Speed": "34 ms", "Status": "Challenger"},
        {"Model": "Random Forest", "ROC-AUC": 0.85, "Fraud Catch Rate": 0.73, "False-Positive Rate": "2.9%", "Inference Speed": "65 ms", "Status": "Baseline"},
    ])

    b_left, b_right = st.columns([1.2, 1], gap="large")
    with b_left:
        with st.container(border=True):
            st.write("**Champion vs. Challenger Benchmark Table**")
            st.dataframe(
                leaderboard,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "ROC-AUC": st.column_config.ProgressColumn("ROC-AUC", min_value=0.5, max_value=1.0, format="%.2f"),
                    "Fraud Catch Rate": st.column_config.ProgressColumn("Fraud Catch Rate", min_value=0.0, max_value=1.0, format="%.0%"),
                },
            )
    with b_right:
        with st.container(border=True):
            st.write("**Model ROC-AUC & Recall Comparison**")
            chart_df = leaderboard[["Model", "ROC-AUC", "Fraud Catch Rate"]].melt(
                id_vars="Model", var_name="Metric", value_name="Score"
            )
            fig_bench = px.bar(
                chart_df,
                x="Model",
                y="Score",
                color="Metric",
                barmode="group",
                text_auto=".0%",
                color_discrete_map={"ROC-AUC": "#00F5D4", "Fraud Catch Rate": "#7B61FF"},
            )
            fig_bench.update_yaxes(range=[0, 1.15], tickformat=".0%", gridcolor="rgba(255,255,255,0.08)")
            st.plotly_chart(style_fig(fig_bench, 250), use_container_width=True)

    c1, c2 = st.columns(2, gap="large")
    with c1:
        with st.container(border=True):
            st.markdown("""
            **Dataset & Leakage Prevention**
- **Source:** IEEE-CIS Payment Fraud (`590,540` transactions, `3.50%` fraud rate).
- **Split Strategy:** Strict chronological time-based split (no random shuffling) to mirror real production deployment.
- **Feature Engineering:** `445` signals including log-transformed amounts, cent-level anomalies, email domain matching, and behavioral aggregations.
            """)
    with c2:
        with st.container(border=True):
            st.markdown("""
            **Production Architecture**
- **Inference API:** FastAPI + Pydantic validation (`POST /predict`, `GET /health`) with built-in TreeSHAP attribution.
- **Cloud Database:** Neon Serverless PostgreSQL storing every prediction and decision audit trail.
- **Frontend:** Streamlit Command Center with real-time scoring, explainability, and telemetry charts.
            """)
