from __future__ import annotations

import json
import math
import os
import sqlite3
import uuid
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from flask import (
    Flask,
    flash,
    jsonify,
    redirect,
    render_template,
    request,
    send_from_directory,
    url_for,
)
from werkzeug.utils import secure_filename


BASE_DIR = Path(__file__).resolve().parent
DB_PATH = Path(os.environ.get("AFJ_DB_PATH", str(BASE_DIR / "afj_demo.db")))
UPLOAD_DIR = Path(os.environ.get("AFJ_UPLOAD_DIR", str(BASE_DIR / "uploads")))
MODEL_THRESHOLD = 0.76
APPROVE_FLOOR = 0.20

ALLOWED_EXTENSIONS = {"pdf", "png", "jpg", "jpeg", "txt", "docx"}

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

app = Flask(__name__)
app.config["SECRET_KEY"] = os.environ.get("AFJ_SECRET_KEY", "anti-fraud-judge-demo")
app.config["UPLOAD_FOLDER"] = str(UPLOAD_DIR)


def utc_now() -> datetime:
    return datetime.utcnow().replace(microsecond=0)


def connect_db() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def execute(query: str, params: tuple[Any, ...] = ()) -> None:
    with connect_db() as conn:
        conn.execute(query, params)
        conn.commit()


def query_all(query: str, params: tuple[Any, ...] = ()) -> list[sqlite3.Row]:
    with connect_db() as conn:
        rows = conn.execute(query, params).fetchall()
    return rows


def query_one(query: str, params: tuple[Any, ...] = ()) -> sqlite3.Row | None:
    with connect_db() as conn:
        row = conn.execute(query, params).fetchone()
    return row


def load_stats() -> dict[str, str]:
    stats_path = BASE_DIR / "stats_hybrid.txt"
    stats: dict[str, str] = {}
    if not stats_path.exists():
        return stats
    for line in stats_path.read_text().splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            stats[key.strip()] = value.strip()
    return stats


def init_db() -> None:
    UPLOAD_DIR.mkdir(exist_ok=True)
    with connect_db() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS cases (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                case_ref TEXT UNIQUE NOT NULL,
                status TEXT NOT NULL DEFAULT 'open',
                institution_name TEXT NOT NULL,
                cardholder_name TEXT NOT NULL,
                email TEXT,
                card_last4 TEXT,
                transaction_amount REAL NOT NULL,
                merchant_name TEXT NOT NULL,
                merchant_category TEXT NOT NULL,
                transaction_at TEXT NOT NULL,
                customer_state TEXT,
                merchant_state TEXT,
                customer_lat REAL,
                customer_lon REAL,
                merchant_lat REAL,
                merchant_lon REAL,
                transaction_count_30d INTEGER DEFAULT 0,
                prior_disputes INTEGER DEFAULT 0,
                claim_narrative TEXT,
                supporting_notes TEXT,
                attachments_json TEXT DEFAULT '[]',
                risk_score REAL,
                confidence_score REAL,
                route TEXT,
                alert_level TEXT,
                sla_deadline TEXT,
                distance_km REAL,
                merchant_risk_rate REAL,
                category_risk_rate REAL,
                evidence_brief TEXT,
                signals_json TEXT DEFAULT '{}',
                analyst_notes TEXT DEFAULT '',
                resolved_at TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS alerts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                case_id INTEGER NOT NULL,
                level TEXT NOT NULL,
                title TEXT NOT NULL,
                message TEXT NOT NULL,
                is_open INTEGER NOT NULL DEFAULT 1,
                created_at TEXT NOT NULL,
                closed_at TEXT,
                FOREIGN KEY(case_id) REFERENCES cases(id)
            );

            CREATE TABLE IF NOT EXISTS audit_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                case_id INTEGER NOT NULL,
                actor TEXT NOT NULL,
                action TEXT NOT NULL,
                details TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY(case_id) REFERENCES cases(id)
            );
            """
        )
        conn.commit()

    existing = query_one("SELECT COUNT(*) AS count FROM cases")
    if existing and existing["count"] == 0:
        seed_demo_cases()


def safe_float(value: str | None) -> float | None:
    if value in (None, ""):
        return None
    try:
        return float(value)
    except ValueError:
        return None


def safe_int(value: str | None) -> int:
    if value in (None, ""):
        return 0
    try:
        return int(value)
    except ValueError:
        return 0


def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def haversine_km(
    lat1: float | None,
    lon1: float | None,
    lat2: float | None,
    lon2: float | None,
) -> float:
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


def build_case_payload(form: Any, attachments: list[str]) -> dict[str, Any]:
    return {
        "institution_name": (form.get("institution_name") or "").strip() or "Design Partner Bank",
        "cardholder_name": (form.get("cardholder_name") or "").strip() or "Unknown Customer",
        "email": (form.get("email") or "").strip(),
        "card_last4": (form.get("card_last4") or "").strip(),
        "transaction_amount": safe_float(form.get("transaction_amount")) or 0.0,
        "merchant_name": (form.get("merchant_name") or "").strip() or "Unknown Merchant",
        "merchant_category": (form.get("merchant_category") or "").strip() or "misc_net",
        "transaction_at": (form.get("transaction_at") or "").strip()
        or utc_now().isoformat(timespec="minutes"),
        "customer_state": (form.get("customer_state") or "").strip().upper(),
        "merchant_state": (form.get("merchant_state") or "").strip().upper(),
        "customer_lat": safe_float(form.get("customer_lat")),
        "customer_lon": safe_float(form.get("customer_lon")),
        "merchant_lat": safe_float(form.get("merchant_lat")),
        "merchant_lon": safe_float(form.get("merchant_lon")),
        "transaction_count_30d": safe_int(form.get("transaction_count_30d")),
        "prior_disputes": safe_int(form.get("prior_disputes")),
        "claim_narrative": (form.get("claim_narrative") or "").strip(),
        "supporting_notes": (form.get("supporting_notes") or "").strip(),
        "attachments_json": json.dumps(attachments),
    }


def process_case(payload: dict[str, Any]) -> dict[str, Any]:
    transaction_dt = datetime.fromisoformat(payload["transaction_at"])
    amount = payload["transaction_amount"]
    dist_km = haversine_km(
        payload["customer_lat"],
        payload["customer_lon"],
        payload["merchant_lat"],
        payload["merchant_lon"],
    )
    night_flag = int(transaction_dt.hour in {0, 1, 2, 3, 4, 5})
    out_of_state = int(
        bool(payload["customer_state"])
        and bool(payload["merchant_state"])
        and payload["customer_state"] != payload["merchant_state"]
    )
    cat_risk = category_risk(payload["merchant_category"])
    merch_risk = merchant_risk(payload["merchant_name"], payload["merchant_category"])
    amount_signal = min(math.log1p(max(amount, 0.0)) / 7.5, 1.0)
    distance_signal = min(dist_km / 1800, 1.0)
    dispute_signal = min(payload["prior_disputes"] / 4, 1.0)
    velocity_signal = min(payload["transaction_count_30d"] / 20, 1.0)
    text_signal = keyword_signal(payload["claim_narrative"])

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
    if payload["prior_disputes"]:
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
        + f"- Engine version: demo-risk-v1\n"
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
        "signals_json": json.dumps(
            [
                {"label": label, "value": round(value, 3)}
                for label, value in ranked[:6]
                if value > 0.05
            ]
        ),
    }


def generate_alerts(case_id: int, case_row: dict[str, Any]) -> list[dict[str, str]]:
    alerts: list[dict[str, str]] = []
    if case_row["risk_score"] >= MODEL_THRESHOLD:
        alerts.append(
            {
                "level": "high" if case_row["risk_score"] < 0.9 else "critical",
                "title": "Escalation threshold breached",
                "message": "Risk score exceeds the launch threshold and requires senior review.",
            }
        )
    if case_row["distance_km"] >= 500:
        alerts.append(
            {
                "level": "medium",
                "title": "Geolocation anomaly",
                "message": f"Customer-to-merchant distance is {case_row['distance_km']:.0f} km.",
            }
        )
    if case_row["transaction_amount"] >= 1500:
        alerts.append(
            {
                "level": "medium",
                "title": "High-value dispute",
                "message": "Transaction amount exceeds the enhanced review threshold.",
            }
        )
    if not case_row["claim_narrative"]:
        alerts.append(
            {
                "level": "low",
                "title": "Missing claimant narrative",
                "message": "Evidence brief is operating without a written claimant narrative.",
            }
        )
    if case_row["route"] == "request_info":
        alerts.append(
            {
                "level": "low",
                "title": "Request-information workflow",
                "message": "Case is waiting for additional evidence before final routing.",
            }
        )
    return alerts


def log_action(case_id: int, action: str, details: str, actor: str = "system") -> None:
    execute(
        """
        INSERT INTO audit_logs (case_id, actor, action, details, created_at)
        VALUES (?, ?, ?, ?, ?)
        """,
        (case_id, actor, action, details, utc_now().isoformat(timespec="seconds")),
    )


def normalize_case(row: sqlite3.Row | None) -> dict[str, Any] | None:
    if row is None:
        return None
    case = dict(row)
    case["attachments"] = json.loads(case.get("attachments_json") or "[]")
    case["signals"] = json.loads(case.get("signals_json") or "[]")
    return case


def save_case(
    payload: dict[str, Any], actor: str = "analyst", case_ref: str | None = None
) -> int:
    processed = process_case(payload)
    case_ref = case_ref or generate_case_ref()
    now = utc_now().isoformat(timespec="seconds")
    with connect_db() as conn:
        cursor = conn.execute(
            """
            INSERT INTO cases (
                case_ref, status, institution_name, cardholder_name, email, card_last4,
                transaction_amount, merchant_name, merchant_category, transaction_at,
                customer_state, merchant_state, customer_lat, customer_lon, merchant_lat,
                merchant_lon, transaction_count_30d, prior_disputes, claim_narrative,
                supporting_notes, attachments_json, risk_score, confidence_score, route,
                alert_level, sla_deadline, distance_km, merchant_risk_rate,
                category_risk_rate, evidence_brief, signals_json, created_at, updated_at
            ) VALUES (?, 'open', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                case_ref,
                payload["institution_name"],
                payload["cardholder_name"],
                payload["email"],
                payload["card_last4"],
                payload["transaction_amount"],
                payload["merchant_name"],
                payload["merchant_category"],
                payload["transaction_at"],
                payload["customer_state"],
                payload["merchant_state"],
                payload["customer_lat"],
                payload["customer_lon"],
                payload["merchant_lat"],
                payload["merchant_lon"],
                payload["transaction_count_30d"],
                payload["prior_disputes"],
                payload["claim_narrative"],
                payload["supporting_notes"],
                payload["attachments_json"],
                processed["risk_score"],
                processed["confidence_score"],
                processed["route"],
                processed["alert_level"],
                processed["sla_deadline"],
                processed["distance_km"],
                processed["merchant_risk_rate"],
                processed["category_risk_rate"],
                processed["evidence_brief"],
                processed["signals_json"],
                now,
                now,
            ),
        )
        case_id = int(cursor.lastrowid)
        conn.commit()

    current = normalize_case(query_one("SELECT * FROM cases WHERE id = ?", (case_id,)))
    for alert in generate_alerts(case_id, current or {}):
        execute(
            """
            INSERT INTO alerts (case_id, level, title, message, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (case_id, alert["level"], alert["title"], alert["message"], now),
        )
    log_action(case_id, "case_created", f"Case {case_ref} created and triaged.", actor)
    return case_id


def refresh_case(case_id: int, actor: str = "analyst") -> None:
    existing = normalize_case(query_one("SELECT * FROM cases WHERE id = ?", (case_id,)))
    if not existing:
        return
    payload = {
        "institution_name": existing["institution_name"],
        "cardholder_name": existing["cardholder_name"],
        "email": existing["email"],
        "card_last4": existing["card_last4"],
        "transaction_amount": existing["transaction_amount"],
        "merchant_name": existing["merchant_name"],
        "merchant_category": existing["merchant_category"],
        "transaction_at": existing["transaction_at"],
        "customer_state": existing["customer_state"],
        "merchant_state": existing["merchant_state"],
        "customer_lat": existing["customer_lat"],
        "customer_lon": existing["customer_lon"],
        "merchant_lat": existing["merchant_lat"],
        "merchant_lon": existing["merchant_lon"],
        "transaction_count_30d": existing["transaction_count_30d"],
        "prior_disputes": existing["prior_disputes"],
        "claim_narrative": existing["claim_narrative"],
        "supporting_notes": existing["supporting_notes"],
        "attachments_json": existing["attachments_json"],
    }
    processed = process_case(payload)
    now = utc_now().isoformat(timespec="seconds")
    execute(
        """
        UPDATE cases
        SET risk_score = ?, confidence_score = ?, route = ?, alert_level = ?,
            sla_deadline = ?, distance_km = ?, merchant_risk_rate = ?,
            category_risk_rate = ?, evidence_brief = ?, signals_json = ?,
            updated_at = ?
        WHERE id = ?
        """,
        (
            processed["risk_score"],
            processed["confidence_score"],
            processed["route"],
            processed["alert_level"],
            processed["sla_deadline"],
            processed["distance_km"],
            processed["merchant_risk_rate"],
            processed["category_risk_rate"],
            processed["evidence_brief"],
            processed["signals_json"],
            now,
            case_id,
        ),
    )
    execute(
        "UPDATE alerts SET is_open = 0, closed_at = ? WHERE case_id = ? AND is_open = 1",
        (now, case_id),
    )
    current = normalize_case(query_one("SELECT * FROM cases WHERE id = ?", (case_id,)))
    for alert in generate_alerts(case_id, current or {}):
        execute(
            """
            INSERT INTO alerts (case_id, level, title, message, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (case_id, alert["level"], alert["title"], alert["message"], now),
        )
    log_action(case_id, "case_reprocessed", "Risk score and alerts were recalculated.", actor)


def save_attachments(files: list[Any], case_ref: str) -> list[str]:
    saved: list[str] = []
    case_dir = UPLOAD_DIR / case_ref
    case_dir.mkdir(parents=True, exist_ok=True)
    for file in files:
        if not file or not getattr(file, "filename", ""):
            continue
        filename = secure_filename(file.filename)
        if not filename or not allowed_file(filename):
            continue
        final_name = f"{uuid.uuid4().hex[:8]}_{filename}"
        destination = case_dir / final_name
        file.save(destination)
        saved.append(f"{case_ref}/{final_name}")
    return saved


def seed_demo_cases() -> None:
    demo_cases = [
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
            "attachments_json": "[]",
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
            "attachments_json": "[]",
        },
        {
            "institution_name": "Vertex Payments",
            "cardholder_name": "Sonia Patel",
            "email": "spatel@example.com",
            "card_last4": "5521",
            "transaction_amount": 1_992.10,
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
            "attachments_json": "[]",
        },
    ]
    for demo in demo_cases:
        save_case(demo, actor="seed")


def dashboard_metrics() -> dict[str, Any]:
    stats = load_stats()
    summary = query_one(
        """
        SELECT
            COUNT(*) AS total_cases,
            SUM(CASE WHEN status != 'closed' THEN 1 ELSE 0 END) AS open_cases,
            SUM(CASE WHEN route = 'escalate' AND status != 'closed' THEN 1 ELSE 0 END) AS escalations,
            ROUND(AVG(risk_score), 3) AS avg_risk
        FROM cases
        """
    )
    open_alerts = query_one("SELECT COUNT(*) AS count FROM alerts WHERE is_open = 1")
    at_risk = query_one(
        "SELECT COUNT(*) AS count FROM cases WHERE status != 'closed' AND route = 'escalate'"
    )
    summary_dict = dict(summary) if summary else {}
    summary_dict["open_alerts"] = open_alerts["count"] if open_alerts else 0
    return {
        "summary": summary_dict,
        "at_risk_count": at_risk["count"] if at_risk else 0,
        "stats": stats,
    }


@app.route("/")
def dashboard() -> str:
    metrics = dashboard_metrics()
    recent_cases = [normalize_case(row) for row in query_all(
        "SELECT * FROM cases ORDER BY updated_at DESC LIMIT 6"
    )]
    alerts = query_all(
        """
        SELECT alerts.*, cases.case_ref, cases.cardholder_name, cases.route
        FROM alerts
        JOIN cases ON cases.id = alerts.case_id
        WHERE alerts.is_open = 1
        ORDER BY alerts.created_at DESC
        LIMIT 8
        """
    )
    return render_template(
        "dashboard.html",
        metrics=metrics,
        recent_cases=recent_cases,
        alerts=alerts,
        model_threshold=MODEL_THRESHOLD,
    )


@app.route("/cases")
def cases() -> str:
    search = (request.args.get("q") or "").strip()
    status = (request.args.get("status") or "").strip()
    route = (request.args.get("route") or "").strip()

    clauses: list[str] = []
    params: list[Any] = []
    if search:
        clauses.append(
            "(case_ref LIKE ? OR cardholder_name LIKE ? OR merchant_name LIKE ? OR institution_name LIKE ?)"
        )
        wildcard = f"%{search}%"
        params.extend([wildcard] * 4)
    if status:
        clauses.append("status = ?")
        params.append(status)
    if route:
        clauses.append("route = ?")
        params.append(route)
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""

    rows = query_all(
        f"SELECT * FROM cases {where} ORDER BY updated_at DESC",
        tuple(params),
    )
    return render_template(
        "cases.html",
        cases=[normalize_case(row) for row in rows],
        filters={"q": search, "status": status, "route": route},
    )


@app.route("/cases/new", methods=["GET", "POST"])
def new_case() -> str:
    if request.method == "POST":
        case_ref = generate_case_ref()
        attachments = save_attachments(request.files.getlist("attachments"), case_ref)
        payload = build_case_payload(request.form, attachments)
        case_id = save_case(payload, case_ref=case_ref)
        flash("Case submitted and routed successfully.", "success")
        return redirect(url_for("case_detail", case_id=case_id))
    return render_template("new_case.html", model_threshold=MODEL_THRESHOLD)


@app.route("/cases/<int:case_id>")
def case_detail(case_id: int) -> str:
    case = normalize_case(query_one("SELECT * FROM cases WHERE id = ?", (case_id,)))
    if not case:
        flash("Case not found.", "error")
        return redirect(url_for("cases"))
    alerts = query_all(
        "SELECT * FROM alerts WHERE case_id = ? ORDER BY created_at DESC", (case_id,)
    )
    audit_logs = query_all(
        "SELECT * FROM audit_logs WHERE case_id = ? ORDER BY created_at DESC", (case_id,)
    )
    return render_template(
        "case_detail.html",
        case=case,
        alerts=alerts,
        audit_logs=audit_logs,
        model_threshold=MODEL_THRESHOLD,
    )


@app.post("/cases/<int:case_id>/reprocess")
def reprocess_case(case_id: int) -> Any:
    refresh_case(case_id, actor="analyst")
    flash("Case reprocessed with the latest demo rules.", "success")
    return redirect(url_for("case_detail", case_id=case_id))


@app.post("/cases/<int:case_id>/status")
def update_case_status(case_id: int) -> Any:
    new_status = (request.form.get("status") or "open").strip()
    allowed = {"open", "under_review", "resolved", "closed"}
    if new_status not in allowed:
        flash("Invalid status value.", "error")
        return redirect(url_for("case_detail", case_id=case_id))
    now = utc_now().isoformat(timespec="seconds")
    execute(
        "UPDATE cases SET status = ?, updated_at = ?, resolved_at = CASE WHEN ? IN ('resolved','closed') THEN ? ELSE resolved_at END WHERE id = ?",
        (new_status, now, new_status, now, case_id),
    )
    log_action(case_id, "status_updated", f"Status changed to {new_status}.", "analyst")
    flash("Case status updated.", "success")
    return redirect(url_for("case_detail", case_id=case_id))


@app.post("/cases/<int:case_id>/note")
def add_note(case_id: int) -> Any:
    note = (request.form.get("note") or "").strip()
    if not note:
        flash("Please enter a note before saving.", "error")
        return redirect(url_for("case_detail", case_id=case_id))
    existing = query_one("SELECT analyst_notes FROM cases WHERE id = ?", (case_id,))
    prior = existing["analyst_notes"] if existing else ""
    combined = "\n\n".join([text for text in [prior, note] if text]).strip()
    execute(
        "UPDATE cases SET analyst_notes = ?, updated_at = ? WHERE id = ?",
        (combined, utc_now().isoformat(timespec="seconds"), case_id),
    )
    log_action(case_id, "note_added", note, "analyst")
    flash("Analyst note saved.", "success")
    return redirect(url_for("case_detail", case_id=case_id))


@app.route("/alerts")
def alerts() -> str:
    filter_value = (request.args.get("open") or "1").strip()
    open_only = filter_value != "0"
    rows = query_all(
        """
        SELECT alerts.*, cases.case_ref, cases.cardholder_name, cases.route
        FROM alerts
        JOIN cases ON cases.id = alerts.case_id
        WHERE alerts.is_open = ?
        ORDER BY alerts.created_at DESC
        """,
        (1 if open_only else 0,),
    )
    return render_template("alerts.html", alerts=rows, open_only=open_only)


@app.post("/alerts/<int:alert_id>/resolve")
def resolve_alert(alert_id: int) -> Any:
    alert = query_one("SELECT * FROM alerts WHERE id = ?", (alert_id,))
    if alert:
        now = utc_now().isoformat(timespec="seconds")
        execute(
            "UPDATE alerts SET is_open = 0, closed_at = ? WHERE id = ?",
            (now, alert_id),
        )
        log_action(alert["case_id"], "alert_closed", f"Alert {alert_id} closed.", "analyst")
        flash("Alert marked as closed.", "success")
        return redirect(request.referrer or url_for("alerts"))
    flash("Alert not found.", "error")
    return redirect(url_for("alerts"))


@app.route("/analytics")
def analytics() -> str:
    return render_template("analytics.html", stats=load_stats())


@app.route("/assets/<path:filename>")
def serve_asset(filename: str) -> Any:
    return send_from_directory(BASE_DIR, filename)


@app.route("/uploads/<path:filename>")
def uploaded_file(filename: str) -> Any:
    return send_from_directory(UPLOAD_DIR, filename)


@app.route("/api/cases", methods=["GET", "POST"])
def api_cases() -> Any:
    if request.method == "GET":
        rows = query_all("SELECT * FROM cases ORDER BY updated_at DESC LIMIT 100")
        return jsonify([normalize_case(row) for row in rows])

    payload = request.get_json(silent=True) or {}
    built = build_case_payload(payload, [])
    case_id = save_case(built, actor="api")
    case = normalize_case(query_one("SELECT * FROM cases WHERE id = ?", (case_id,)))
    return jsonify(case), 201


@app.route("/api/alerts")
def api_alerts() -> Any:
    rows = query_all(
        """
        SELECT alerts.*, cases.case_ref, cases.route
        FROM alerts
        JOIN cases ON cases.id = alerts.case_id
        WHERE alerts.is_open = 1
        ORDER BY alerts.created_at DESC
        """
    )
    return jsonify([dict(row) for row in rows])


@app.template_filter("pretty_route")
def pretty_route(route: str) -> str:
    return (route or "").replace("_", " ").title()


@app.template_filter("currency")
def currency(amount: float | None) -> str:
    value = amount or 0
    return f"${value:,.2f}"


@app.template_filter("pct")
def pct(value: float | None) -> str:
    if value is None:
        return "0%"
    return f"{value * 100:.1f}%"


init_db()


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5001"))
    debug = os.environ.get("AFJ_DEBUG", "").lower() in {"1", "true", "yes"}
    app.run(host="0.0.0.0", port=port, debug=debug)
