from __future__ import annotations

import json
import math
import uuid
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import streamlit as st


BASE_DIR = Path(__file__).resolve().parent
MODEL_THRESHOLD = 0.76
APPROVE_FLOOR = 0.20

CATEGORY_RISK = {
    "shopping_net": 0.82,
    "misc_net": 0.78,
    "travel": 0.72,
    "grocery_pos": 0.24,
    "gas_transport": 0.38,
    "food_dining": 0.31,
    "shopping_pos": 0.44,
    "entertainment": 0.47,
    "health_fitness": 0.28,
    "misc_pos": 0.36,
    "home": 0.26,
    "kids_pets": 0.29,
    "personal_care": 0.33,
}

KEYWORD_WEIGHTS = {
    "unauthorized": 0.28,
    "unknown": 0.16,
    "stolen": 0.24,
    "chargeback": 0.10,
    "friendly fraud": 0.22,
    "merchant refused": 0.12,
    "card not present": 0.18,
    "duplicate": 0.08,
    "overseas": 0.16,
    "did not receive": 0.11,
    "account takeover": 0.26,
}


def utc_now() -> datetime:
    return datetime.utcnow().replace(microsecond=0)


def load_stats() -> dict[str, str]:
    stats_path = BASE_DIR / "stats_hybrid.txt"
    stats: dict[str, str] = {}
    if stats_path.exists():
        for line in stats_path.read_text().splitlines():
            if "=" in line:
                key, value = line.split("=", 1)
                stats[key.strip()] = value.strip()
    return stats


def haversine_km(lat1: float | None, lon1: float | None, lat2: float | None, lon2: float | None) -> float:
    if None in (lat1, lon1, lat2, lon2):
        return 0.0
    radius = 6371.0
    lat1_rad, lon1_rad = math.radians(lat1), math.radians(lon1)
    lat2_rad, lon2_rad = math.radians(lat2), math.radians(lon2)
    dlat = lat2_rad - lat1_rad
    dlon = lon2_rad - lon1_rad
    a = (
        math.sin(dlat / 2) ** 2
        + math.cos(lat1_rad) * math.cos(lat2_rad) * math.sin(dlon / 2) ** 2
    )
    return radius * 2 * math.asin(math.sqrt(a))


def sigmoid(value: float) -> float:
    return 1 / (1 + math.exp(-value))


def category_risk(category: str) -> float:
    key = (category or "").strip().lower().replace(" ", "_")
    if not key:
        return 0.35
    if key in CATEGORY_RISK:
        return CATEGORY_RISK[key]
    if "net" in key or "travel" in key:
        return 0.68
    if "shopping" in key:
        return 0.56
    return 0.38


def merchant_risk(merchant: str, category: str) -> float:
    name = (merchant or "").lower()
    base = category_risk(category) * 0.72
    for risky_term in ["wire", "gift", "crypto", "market", "electronics", "tickets"]:
        if risky_term in name:
            base += 0.12
    return min(base, 0.92)


def keyword_signal(narrative: str) -> float:
    text = (narrative or "").lower()
    score = 0.0
    for phrase, weight in KEYWORD_WEIGHTS.items():
        if phrase in text:
            score += weight
    return min(score, 0.9)


def add_business_days(start: datetime, business_days: int) -> datetime:
    cursor = start
    added = 0
    while added < business_days:
        cursor += timedelta(days=1)
        if cursor.weekday() < 5:
            added += 1
    return cursor


def generate_case_ref() -> str:
    return f"AFJ-{utc_now():%Y%m%d}-{uuid.uuid4().hex[:6].upper()}"


def process_case(payload: dict[str, Any]) -> dict[str, Any]:
    transaction_dt = datetime.fromisoformat(payload["transaction_at"])
    amount = float(payload["transaction_amount"])
    dist_km = haversine_km(
        payload.get("customer_lat"),
        payload.get("customer_lon"),
        payload.get("merchant_lat"),
        payload.get("merchant_lon"),
    )
    night_flag = int(transaction_dt.hour in {0, 1, 2, 3, 4, 5})
    out_of_state = int(
        bool(payload.get("customer_state"))
        and bool(payload.get("merchant_state"))
        and payload["customer_state"] != payload["merchant_state"]
    )
    cat_risk = category_risk(payload["merchant_category"])
    merch_risk = merchant_risk(payload["merchant_name"], payload["merchant_category"])
    amount_signal = min(math.log1p(max(amount, 0.0)) / 7.5, 1.0)
    distance_signal = min(dist_km / 1800, 1.0)
    dispute_signal = min(int(payload.get("prior_disputes", 0)) / 4, 1.0)
    velocity_signal = min(int(payload.get("transaction_count_30d", 0)) / 20, 1.0)
    text_signal = keyword_signal(payload.get("claim_narrative", ""))

    contributions = {
        "High transaction amount": 1.15 * amount_signal,
        "Distance anomaly": 1.05 * distance_signal,
        "Merchant risk prior": 0.95 * merch_risk,
        "Category risk prior": 0.75 * cat_risk,
        "Repeat dispute history": 0.68 * dispute_signal,
        "Velocity / recent usage": 0.46 * velocity_signal,
        "Narrative anomaly": 0.72 * text_signal,
        "Night transaction": 0.34 * night_flag,
        "Out-of-state merchant": 0.28 * out_of_state,
    }

    raw_score = (
        -2.05
        + contributions["High transaction amount"]
        + contributions["Distance anomaly"]
        + contributions["Merchant risk prior"]
        + contributions["Category risk prior"]
        + contributions["Repeat dispute history"]
        + contributions["Velocity / recent usage"]
        + contributions["Narrative anomaly"]
        + contributions["Night transaction"]
        + contributions["Out-of-state merchant"]
    )
    score = round(min(max(sigmoid(raw_score), 0.01), 0.99), 3)
    confidence = round(min(0.52 + abs(score - 0.5), 0.99), 3)

    if score < APPROVE_FLOOR:
        route = "approve"
        alert_level = "low"
    elif score < MODEL_THRESHOLD:
        route = "request_info"
        alert_level = "medium"
    else:
        route = "escalate"
        alert_level = "high"

    if score >= 0.9 or dist_km >= 1500:
        alert_level = "critical"

    ranked = sorted(contributions.items(), key=lambda item: item[1], reverse=True)
    top_factors = [name for name, value in ranked if value > 0.18][:4]

    summary_bits = [
        f"Case routed to {route.replace('_', ' ')} at risk score {score:.2f}.",
        f"Transaction amount is ${amount:,.2f}.",
    ]
    if dist_km:
        summary_bits.append(f"Customer-to-merchant distance is {dist_km:,.0f} km.")
    if night_flag:
        summary_bits.append("Transaction was posted during the overnight risk window.")
    if int(payload.get("prior_disputes", 0)):
        summary_bits.append(
            f"Cardholder has {payload['prior_disputes']} prior dispute(s) on record."
        )

    evidence_brief = (
        "Summary\n"
        + " ".join(summary_bits)
        + "\n\n"
        + "Top signals\n"
        + "\n".join(f"- {factor}" for factor in top_factors)
        + "\n\n"
        + "Recommended analyst action\n"
        + {
            "approve": "Approve with light-touch verification and standard logging.",
            "request_info": "Request cardholder or merchant clarification before final adjudication.",
            "escalate": "Escalate to senior review and preserve evidence for audit readiness.",
        }[route]
        + "\n\n"
        + "Audit trace\n"
        + f"- Threshold policy: approve < {APPROVE_FLOOR:.2f}, request info < {MODEL_THRESHOLD:.2f}, escalate >= {MODEL_THRESHOLD:.2f}\n"
        + "- Engine version: streamlit-demo-v1\n"
        + f"- Generated at: {utc_now().isoformat(timespec='seconds')} UTC"
    )

    return {
        "risk_score": score,
        "confidence_score": confidence,
        "route": route,
        "alert_level": alert_level,
        "sla_deadline": add_business_days(utc_now(), 10).isoformat(timespec="seconds"),
        "distance_km": round(dist_km, 1),
        "merchant_risk_rate": round(merch_risk, 3),
        "category_risk_rate": round(cat_risk, 3),
        "evidence_brief": evidence_brief,
        "signals": [
            {"label": label, "value": round(value, 3)}
            for label, value in ranked[:6]
            if value > 0.05
        ],
    }


def generate_alerts(case: dict[str, Any]) -> list[dict[str, Any]]:
    alerts: list[dict[str, Any]] = []
    if case["risk_score"] >= MODEL_THRESHOLD:
        alerts.append(
            {
                "id": uuid.uuid4().hex[:8],
                "level": "high" if case["risk_score"] < 0.9 else "critical",
                "title": "Escalation threshold breached",
                "message": "Risk score exceeds the launch threshold and requires senior review.",
                "case_ref": case["case_ref"],
                "is_open": True,
                "created_at": utc_now().isoformat(timespec="seconds"),
            }
        )
    if case["distance_km"] >= 500:
        alerts.append(
            {
                "id": uuid.uuid4().hex[:8],
                "level": "medium",
                "title": "Geolocation anomaly",
                "message": f"Customer-to-merchant distance is {case['distance_km']:.0f} km.",
                "case_ref": case["case_ref"],
                "is_open": True,
                "created_at": utc_now().isoformat(timespec="seconds"),
            }
        )
    if case["transaction_amount"] >= 1500:
        alerts.append(
            {
                "id": uuid.uuid4().hex[:8],
                "level": "medium",
                "title": "High-value dispute",
                "message": "Transaction amount exceeds the enhanced review threshold.",
                "case_ref": case["case_ref"],
                "is_open": True,
                "created_at": utc_now().isoformat(timespec="seconds"),
            }
        )
    if not case.get("claim_narrative"):
        alerts.append(
            {
                "id": uuid.uuid4().hex[:8],
                "level": "low",
                "title": "Missing claimant narrative",
                "message": "Evidence brief is operating without a written claimant narrative.",
                "case_ref": case["case_ref"],
                "is_open": True,
                "created_at": utc_now().isoformat(timespec="seconds"),
            }
        )
    if case["route"] == "request_info":
        alerts.append(
            {
                "id": uuid.uuid4().hex[:8],
                "level": "low",
                "title": "Request-information workflow",
                "message": "Case is waiting for additional evidence before final routing.",
                "case_ref": case["case_ref"],
                "is_open": True,
                "created_at": utc_now().isoformat(timespec="seconds"),
            }
        )
    return alerts


def seed_demo_cases() -> list[dict[str, Any]]:
    raw_cases = [
        {
            "institution_name": "Northline BPO Services",
            "cardholder_name": "Maya Chen",
            "email": "maya.chen@example.com",
            "card_last4": "1842",
            "transaction_amount": 847.22,
            "merchant_name": "SkyBridge Electronics",
            "merchant_category": "shopping_net",
            "transaction_at": "2026-04-09T01:18",
            "customer_state": "NY",
            "merchant_state": "NV",
            "customer_lat": 40.7128,
            "customer_lon": -74.0060,
            "merchant_lat": 36.1699,
            "merchant_lon": -115.1398,
            "transaction_count_30d": 19,
            "prior_disputes": 2,
            "claim_narrative": "Unauthorized overnight charge. Cardholder says the card never left her possession.",
            "supporting_notes": "Inbound from issuer queue. Merchant response pending.",
            "attachments": [],
        },
        {
            "institution_name": "Harborline Issuer Ops",
            "cardholder_name": "Daniel Brooks",
            "email": "daniel.b@example.com",
            "card_last4": "9031",
            "transaction_amount": 74.60,
            "merchant_name": "Metro Grocery POS",
            "merchant_category": "grocery_pos",
            "transaction_at": "2026-04-11T15:44",
            "customer_state": "IL",
            "merchant_state": "IL",
            "customer_lat": 41.8781,
            "customer_lon": -87.6298,
            "merchant_lat": 41.8810,
            "merchant_lon": -87.6278,
            "transaction_count_30d": 7,
            "prior_disputes": 0,
            "claim_narrative": "Customer claims a duplicate grocery charge after a payment terminal restart.",
            "supporting_notes": "Merchant provided same-day receipt image.",
            "attachments": ["receipt_duplicate_charge.pdf"],
        },
        {
            "institution_name": "Vertex Payments",
            "cardholder_name": "Sonia Patel",
            "email": "spatel@example.com",
            "card_last4": "5521",
            "transaction_amount": 1992.10,
            "merchant_name": "Aster Travel Hub",
            "merchant_category": "travel",
            "transaction_at": "2026-04-10T23:56",
            "customer_state": "TX",
            "merchant_state": "FL",
            "customer_lat": 29.7604,
            "customer_lon": -95.3698,
            "merchant_lat": 25.7617,
            "merchant_lon": -80.1918,
            "transaction_count_30d": 24,
            "prior_disputes": 3,
            "claim_narrative": "Customer says they did not authorize a same-day travel booking and suspects account takeover.",
            "supporting_notes": "Device fingerprint mismatch noted by upstream fraud system.",
            "attachments": ["device_risk_summary.txt"],
        },
    ]
    cases: list[dict[str, Any]] = []
    for item in raw_cases:
        case_ref = generate_case_ref()
        processed = process_case(item)
        cases.append(
            {
                "id": uuid.uuid4().hex[:10],
                "case_ref": case_ref,
                "status": "open",
                "created_at": utc_now().isoformat(timespec="seconds"),
                "updated_at": utc_now().isoformat(timespec="seconds"),
                "analyst_notes": "",
                **item,
                **processed,
            }
        )
    return cases


def initialize_state() -> None:
    if "cases" not in st.session_state:
        st.session_state.cases = seed_demo_cases()
    if "alerts" not in st.session_state:
        all_alerts: list[dict[str, Any]] = []
        for case in st.session_state.cases:
            all_alerts.extend(generate_alerts(case))
        st.session_state.alerts = all_alerts
    if "audit_logs" not in st.session_state:
        logs = []
        for case in st.session_state.cases:
            logs.append(
                {
                    "case_ref": case["case_ref"],
                    "action": "case_created",
                    "details": f"Case {case['case_ref']} created and triaged.",
                    "actor": "system",
                    "created_at": case["created_at"],
                }
            )
        st.session_state.audit_logs = logs


def add_audit_log(case_ref: str, action: str, details: str, actor: str = "analyst") -> None:
    st.session_state.audit_logs.insert(
        0,
        {
            "case_ref": case_ref,
            "action": action,
            "details": details,
            "actor": actor,
            "created_at": utc_now().isoformat(timespec="seconds"),
        },
    )


def add_case(payload: dict[str, Any]) -> dict[str, Any]:
    processed = process_case(payload)
    case = {
        "id": uuid.uuid4().hex[:10],
        "case_ref": generate_case_ref(),
        "status": "open",
        "created_at": utc_now().isoformat(timespec="seconds"),
        "updated_at": utc_now().isoformat(timespec="seconds"),
        "analyst_notes": "",
        **payload,
        **processed,
    }
    st.session_state.cases.insert(0, case)
    st.session_state.alerts = generate_alerts(case) + st.session_state.alerts
    add_audit_log(case["case_ref"], "case_created", "Case created through intake form.", "analyst")
    return case


def update_case(case_id: str, **updates: Any) -> dict[str, Any] | None:
    for index, case in enumerate(st.session_state.cases):
        if case["id"] == case_id:
            updated = {**case, **updates, "updated_at": utc_now().isoformat(timespec="seconds")}
            st.session_state.cases[index] = updated
            return updated
    return None


def reprocess_case(case_id: str) -> dict[str, Any] | None:
    for index, case in enumerate(st.session_state.cases):
        if case["id"] == case_id:
            processed = process_case(case)
            updated = {**case, **processed, "updated_at": utc_now().isoformat(timespec="seconds")}
            st.session_state.cases[index] = updated
            st.session_state.alerts = [
                alert for alert in st.session_state.alerts if alert["case_ref"] != case["case_ref"]
            ]
            st.session_state.alerts = generate_alerts(updated) + st.session_state.alerts
            add_audit_log(case["case_ref"], "case_reprocessed", "Risk score and alerts recalculated.")
            return updated
    return None


def get_case(case_id: str) -> dict[str, Any] | None:
    for case in st.session_state.cases:
        if case["id"] == case_id:
            return case
    return None


def pretty_route(value: str) -> str:
    return value.replace("_", " ").title()


def color_for_level(level: str) -> str:
    return {
        "low": "#0b6e4f",
        "medium": "#d78532",
        "high": "#a54c44",
        "critical": "#7e1f1f",
    }.get(level, "#123c35")


def metric_cards() -> None:
    cases = st.session_state.cases
    open_cases = [case for case in cases if case["status"] != "closed"]
    open_alerts = [alert for alert in st.session_state.alerts if alert["is_open"]]
    escalations = [case for case in open_cases if case["route"] == "escalate"]
    avg_risk = round(sum(case["risk_score"] for case in cases) / max(len(cases), 1), 3)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total cases", len(cases))
    c2.metric("Open queue", len(open_cases))
    c3.metric("Escalations", len(escalations))
    c4.metric("Average risk", avg_risk)
    st.caption(f"{len(open_alerts)} open alerts across the current queue.")


def render_dashboard(stats: dict[str, str]) -> None:
    st.subheader("Operations Dashboard")
    st.write(
        "This Streamlit version turns the report into a clickable product demo with case intake, scoring, routing, alerting, and launch-analytics context."
    )
    metric_cards()

    col1, col2, col3 = st.columns(3)
    col1.info(f"Hybrid-model AUC: {stats.get('risk_auc', '0.857')}")
    col2.info(f"Optimal threshold: {stats.get('opt_tau', '0.76')}")
    col3.info(f"Time saved per case: {stats.get('time_delta', '6.04')} min")

    queue_df = pd.DataFrame(
        [
            {
                "Case": case["case_ref"],
                "Cardholder": case["cardholder_name"],
                "Merchant": case["merchant_name"],
                "Amount": f"${case['transaction_amount']:,.2f}",
                "Risk": case["risk_score"],
                "Route": pretty_route(case["route"]),
                "Status": pretty_route(case["status"]),
            }
            for case in st.session_state.cases[:6]
        ]
    )
    alert_df = pd.DataFrame(
        [
            {
                "Level": alert["level"].upper(),
                "Case": alert["case_ref"],
                "Title": alert["title"],
                "Message": alert["message"],
            }
            for alert in st.session_state.alerts
            if alert["is_open"]
        ][:8]
    )

    left, right = st.columns([1.2, 1])
    with left:
        st.markdown("#### Recent cases")
        st.dataframe(queue_df, use_container_width=True, hide_index=True)
    with right:
        st.markdown("#### Open alerts")
        st.dataframe(alert_df, use_container_width=True, hide_index=True)

    route_counts = (
        pd.DataFrame(st.session_state.cases)["route"]
        .value_counts()
        .rename_axis("route")
        .reset_index(name="count")
    )
    fig = px.bar(
        route_counts,
        x="route",
        y="count",
        color="route",
        color_discrete_map={
            "approve": "#0b6e4f",
            "request_info": "#d78532",
            "escalate": "#a54c44",
        },
        title="Current routing mix",
    )
    fig.update_layout(showlegend=False, xaxis_title="", yaxis_title="Cases")
    st.plotly_chart(fig, use_container_width=True)


def render_new_case() -> None:
    st.subheader("New Dispute Intake")
    st.caption("All labels are in English so you can deploy this directly for class.")
    with st.form("new_case_form", clear_on_submit=False):
        c1, c2 = st.columns(2)
        institution_name = c1.text_input("Institution name", "Design Partner Bank")
        cardholder_name = c2.text_input("Cardholder name", "Alex Morgan")
        c3, c4 = st.columns(2)
        email = c3.text_input("Cardholder email", "alex@example.com")
        card_last4 = c4.text_input("Card last 4", "4411")
        c5, c6 = st.columns(2)
        transaction_amount = c5.number_input("Transaction amount (USD)", min_value=0.0, value=1299.99, step=0.01)
        merchant_name = c6.text_input("Merchant name", "Nova Travel Online")
        c7, c8 = st.columns(2)
        merchant_category = c7.text_input("Merchant category", "travel")
        transaction_at = c8.text_input("Transaction timestamp", "2026-04-15T01:45")
        c9, c10 = st.columns(2)
        customer_state = c9.text_input("Customer state", "CA")
        merchant_state = c10.text_input("Merchant state", "FL")
        c11, c12 = st.columns(2)
        customer_lat = c11.number_input("Customer latitude", value=34.0522, format="%.4f")
        customer_lon = c12.number_input("Customer longitude", value=-118.2437, format="%.4f")
        c13, c14 = st.columns(2)
        merchant_lat = c13.number_input("Merchant latitude", value=25.7617, format="%.4f")
        merchant_lon = c14.number_input("Merchant longitude", value=-80.1918, format="%.4f")
        c15, c16 = st.columns(2)
        transaction_count_30d = c15.number_input("Transactions in last 30 days", min_value=0, value=22, step=1)
        prior_disputes = c16.number_input("Prior disputes", min_value=0, value=1, step=1)
        claim_narrative = st.text_area(
            "Claim narrative",
            "Customer reports an unauthorized overnight travel booking and suspects account takeover.",
            height=120,
        )
        supporting_notes = st.text_area(
            "Supporting notes",
            "Escalate if threshold breached. Merchant response still pending.",
            height=90,
        )
        attachments = st.file_uploader(
            "Attach supporting files",
            accept_multiple_files=True,
            type=["pdf", "png", "jpg", "jpeg", "txt", "docx"],
        )
        submitted = st.form_submit_button("Submit and triage case", use_container_width=True)

    st.info(
        f"Routing policy in this demo: Approve if score < {APPROVE_FLOOR:.2f}, "
        f"Request Info if score is below {MODEL_THRESHOLD:.2f}, Escalate if score is at or above {MODEL_THRESHOLD:.2f}."
    )
    if submitted:
        payload = {
            "institution_name": institution_name,
            "cardholder_name": cardholder_name,
            "email": email,
            "card_last4": card_last4,
            "transaction_amount": transaction_amount,
            "merchant_name": merchant_name,
            "merchant_category": merchant_category,
            "transaction_at": transaction_at,
            "customer_state": customer_state.upper(),
            "merchant_state": merchant_state.upper(),
            "customer_lat": customer_lat,
            "customer_lon": customer_lon,
            "merchant_lat": merchant_lat,
            "merchant_lon": merchant_lon,
            "transaction_count_30d": int(transaction_count_30d),
            "prior_disputes": int(prior_disputes),
            "claim_narrative": claim_narrative,
            "supporting_notes": supporting_notes,
            "attachments": [uploaded.name for uploaded in attachments] if attachments else [],
        }
        case = add_case(payload)
        st.session_state.selected_case_id = case["id"]
        st.success(f"Case {case['case_ref']} submitted and routed to {pretty_route(case['route'])}.")


def render_case_queue() -> None:
    st.subheader("Case Queue")
    c1, c2, c3 = st.columns([1.2, 1, 1])
    query = c1.text_input("Search", "")
    status_filter = c2.selectbox("Status", ["All", "Open", "Under Review", "Resolved", "Closed"])
    route_filter = c3.selectbox("Route", ["All", "Approve", "Request Info", "Escalate"])

    rows = []
    for case in st.session_state.cases:
        haystack = " ".join(
            [
                case["case_ref"],
                case["cardholder_name"],
                case["merchant_name"],
                case["institution_name"],
            ]
        ).lower()
        if query and query.lower() not in haystack:
            continue
        if status_filter != "All" and pretty_route(case["status"]) != status_filter:
            continue
        if route_filter != "All" and pretty_route(case["route"]) != route_filter:
            continue
        rows.append(case)

    df = pd.DataFrame(
        [
            {
                "Case": case["case_ref"],
                "Institution": case["institution_name"],
                "Merchant": case["merchant_name"],
                "Amount": f"${case['transaction_amount']:,.2f}",
                "Risk": case["risk_score"],
                "Route": pretty_route(case["route"]),
                "Status": pretty_route(case["status"]),
                "Updated": case["updated_at"].replace("T", " "),
            }
            for case in rows
        ]
    )
    st.dataframe(df, use_container_width=True, hide_index=True)

    case_options = {f"{case['case_ref']} · {case['cardholder_name']}": case["id"] for case in rows}
    if case_options:
        label = st.selectbox("Open case detail", list(case_options.keys()))
        st.session_state.selected_case_id = case_options[label]
        if st.button("View selected case", use_container_width=True):
            st.session_state.nav = "Case Detail"
            st.rerun()


def render_case_detail() -> None:
    st.subheader("Case Detail")
    if not st.session_state.cases:
        st.warning("No cases are loaded.")
        return
    options = {
        f"{case['case_ref']} · {case['cardholder_name']} · {pretty_route(case['route'])}": case["id"]
        for case in st.session_state.cases
    }
    default_index = 0
    selected_id = st.session_state.get("selected_case_id")
    if selected_id:
        for idx, value in enumerate(options.values()):
            if value == selected_id:
                default_index = idx
                break
    selected_label = st.selectbox("Choose a case", list(options.keys()), index=default_index)
    case = get_case(options[selected_label])
    st.session_state.selected_case_id = case["id"]
    if not case:
        st.warning("Case not found.")
        return

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Risk score", case["risk_score"])
    c2.metric("Confidence", case["confidence_score"])
    c3.metric("Route", pretty_route(case["route"]))
    c4.metric("SLA deadline", case["sla_deadline"][:10])

    info1, info2 = st.columns(2)
    with info1:
        st.markdown("#### Summary")
        st.write(f"**Institution:** {case['institution_name']}")
        st.write(f"**Cardholder:** {case['cardholder_name']}")
        st.write(f"**Merchant:** {case['merchant_name']}")
        st.write(f"**Category:** {case['merchant_category']}")
        st.write(f"**Amount:** ${case['transaction_amount']:,.2f}")
        st.write(f"**Distance anomaly:** {case['distance_km']} km")
        st.write(f"**Prior disputes:** {case['prior_disputes']}")
        st.write(f"**Transactions in last 30d:** {case['transaction_count_30d']}")
        st.markdown("#### Claim narrative")
        st.write(case["claim_narrative"] or "No claimant narrative provided.")
        st.markdown("#### Supporting notes")
        st.write(case["supporting_notes"] or "No supporting notes.")
        if case.get("attachments"):
            st.markdown("#### Attachments")
            for attachment in case["attachments"]:
                st.write(f"- {attachment}")

    with info2:
        st.markdown("#### AI evidence brief")
        st.code(case["evidence_brief"], language=None)
        st.markdown("#### Top contributing signals")
        signal_df = pd.DataFrame(case["signals"])
        st.dataframe(signal_df, use_container_width=True, hide_index=True)

    st.markdown("#### Actions")
    a1, a2 = st.columns([1, 1.3])
    with a1:
        new_status = st.selectbox(
            "Update status",
            ["open", "under_review", "resolved", "closed"],
            index=["open", "under_review", "resolved", "closed"].index(case["status"]),
        )
        if st.button("Save status", use_container_width=True):
            update_case(case["id"], status=new_status)
            add_audit_log(case["case_ref"], "status_updated", f"Status changed to {new_status}.")
            st.success("Status updated.")
            st.rerun()
        if st.button("Reprocess case", use_container_width=True):
            reprocess_case(case["id"])
            st.success("Case reprocessed with current demo rules.")
            st.rerun()
    with a2:
        note = st.text_area("Add analyst note", value="", height=120, placeholder="Add override rationale, next steps, or reviewer context.")
        if st.button("Save analyst note", use_container_width=True):
            merged = "\n\n".join([text for text in [case.get("analyst_notes", ""), note] if text]).strip()
            update_case(case["id"], analyst_notes=merged)
            add_audit_log(case["case_ref"], "note_added", note)
            st.success("Analyst note saved.")
            st.rerun()

    if case.get("analyst_notes"):
        st.markdown("#### Analyst notes")
        st.write(case["analyst_notes"])

    st.markdown("#### Alerts")
    alerts = [alert for alert in st.session_state.alerts if alert["case_ref"] == case["case_ref"]]
    if alerts:
        for alert in alerts:
            status = "OPEN" if alert["is_open"] else "CLOSED"
            st.markdown(
                f"<div style='border-left: 6px solid {color_for_level(alert['level'])}; padding: 0.8rem 1rem; margin: 0.5rem 0; background: rgba(255,255,255,0.65);'>"
                f"<strong>{alert['title']}</strong> <span style='color:#666'>({status})</span><br>{alert['message']}<br>"
                f"<small>{alert['created_at'].replace('T', ' ')}</small></div>",
                unsafe_allow_html=True,
            )
    else:
        st.info("No alerts on this case.")

    st.markdown("#### Audit trail")
    logs = [log for log in st.session_state.audit_logs if log["case_ref"] == case["case_ref"]]
    for log in logs[:10]:
        st.write(
            f"**{pretty_route(log['action'])}** · {log['details']}  \n"
            f"`{log['actor']}` · `{log['created_at'].replace('T', ' ')}`"
        )


def render_alerts() -> None:
    st.subheader("Alert Center")
    show_open_only = st.toggle("Show open alerts only", value=True)
    alerts = st.session_state.alerts
    filtered = [alert for alert in alerts if alert["is_open"] or not show_open_only]
    if not filtered:
        st.info("No alerts available for this filter.")
        return
    for alert in filtered:
        col1, col2 = st.columns([4, 1])
        with col1:
            st.markdown(
                f"<div style='border-left: 6px solid {color_for_level(alert['level'])}; padding: 0.8rem 1rem; margin: 0.5rem 0; background: rgba(255,255,255,0.65);'>"
                f"<strong>{alert['title']}</strong><br>"
                f"{alert['message']}<br>"
                f"<small>{alert['case_ref']} · {alert['created_at'].replace('T', ' ')}</small></div>",
                unsafe_allow_html=True,
            )
        with col2:
            if alert["is_open"] and st.button("Resolve", key=f"resolve_{alert['id']}"):
                alert["is_open"] = False
                add_audit_log(alert["case_ref"], "alert_closed", f"Alert {alert['id']} closed.")
                st.rerun()


def render_analytics(stats: dict[str, str]) -> None:
    st.subheader("Launch Analytics")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Risk proxy AUC", stats.get("risk_auc", "0.857"))
    c2.metric("Optimal threshold", stats.get("opt_tau", "0.76"))
    c3.metric("Cost / 100 cases", f"${stats.get('opt_total', '473')}")
    c4.metric("Reduction vs baseline", f"{stats.get('pct_reduction', '7.3')}%")

    st.write(
        "These charts are the same hybrid-data outputs from your report, now shown inside the product demo so the analytics and the product story stay connected."
    )
    image_cols = st.columns(3)
    with image_cols[0]:
        st.image(str(BASE_DIR / "radar_hybrid.png"), caption="Segmentation")
    with image_cols[1]:
        st.image(str(BASE_DIR / "costrisk_hybrid.png"), caption="Cost-risk curve")
    with image_cols[2]:
        st.image(str(BASE_DIR / "sensitivity_hybrid.png"), caption="Sensitivity")


def render_sidebar(stats: dict[str, str]) -> str:
    st.sidebar.title("Anti-Fraud Judge")
    st.sidebar.caption("Human-in-the-loop dispute triage demo")
    st.sidebar.success(f"Launch threshold τ = {stats.get('opt_tau', '0.76')}")
    options = ["Dashboard", "New Case", "Case Queue", "Case Detail", "Alerts", "Launch Analytics"]
    default_page = st.session_state.get("nav", "Dashboard")
    nav = st.sidebar.radio("Navigate", options, index=options.index(default_page))
    st.session_state.nav = nav
    st.sidebar.markdown("---")
    st.sidebar.write("**Demo notes**")
    st.sidebar.write("- Built from the Anti-Fraud Judge launch plan")
    st.sidebar.write("- Human-in-the-loop decision support")
    st.sidebar.write("- Evidence-based routing and audit support")
    return nav


def inject_styles() -> None:
    st.markdown(
        """
        <style>
        .stApp {
            background:
                radial-gradient(circle at top right, rgba(215,133,50,0.16), transparent 22%),
                radial-gradient(circle at bottom left, rgba(18,60,53,0.14), transparent 28%),
                #f5f1e8;
        }
        .block-container {
            padding-top: 1.8rem;
            padding-bottom: 3rem;
        }
        h1, h2, h3 {
            letter-spacing: -0.02em;
        }
        div[data-testid="stMetric"] {
            background: rgba(255,255,255,0.82);
            border: 1px solid rgba(18,60,53,0.12);
            padding: 0.8rem 1rem;
            border-radius: 18px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    st.set_page_config(
        page_title="Anti-Fraud Judge",
        page_icon="⚖️",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_styles()
    initialize_state()
    stats = load_stats()
    nav = render_sidebar(stats)

    st.title("Anti-Fraud Judge")
    st.caption("Fast. Fair. Auditable. Live prototype for the Anti-Fraud Judge launch plan.")
    st.write(
        "This demo illustrates intake, triage, evidence briefing, and alert monitoring workflows for card-dispute operations teams."
    )

    if nav == "Dashboard":
        render_dashboard(stats)
    elif nav == "New Case":
        render_new_case()
    elif nav == "Case Queue":
        render_case_queue()
    elif nav == "Case Detail":
        render_case_detail()
    elif nav == "Alerts":
        render_alerts()
    elif nav == "Launch Analytics":
        render_analytics(stats)

    st.markdown("---")
    st.caption(
        "This Streamlit prototype is designed for demo use. Final adjudication remains with a human analyst."
    )


if __name__ == "__main__":
    main()
