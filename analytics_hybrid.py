from __future__ import annotations

import os
import tempfile
from pathlib import Path

os.environ.setdefault(
    "MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "codex-matplotlib-cache")
)
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "8")

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


OUTPUT_DIR = Path(__file__).resolve().parent
DATASET_PATH = Path(
    os.environ.get(
        "AFJ_DATASET_PATH", "/Users/tzx/Downloads/Chrome/archive/fraudTrain.csv"
    )
)


def haversine_km(
    lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray, lon2: np.ndarray
) -> np.ndarray:
    lat1 = np.radians(lat1)
    lon1 = np.radians(lon1)
    lat2 = np.radians(lat2)
    lon2 = np.radians(lon2)
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(a))


def run_segmentation_module() -> dict[str, object]:
    rs = np.random.RandomState(42)
    archetypes = {
        "Stretched Mid-Market Issuers": {
            "vol": (8000, 2000),
            "cost": (10.0, 1.2),
            "cb": (0.85, 0.20),
            "auto": (0.30, 0.10),
            "reg": (0.75, 0.10),
        },
        "High-Volume Processors": {
            "vol": (45000, 8000),
            "cost": (9.2, 1.0),
            "cb": (0.55, 0.15),
            "auto": (0.65, 0.10),
            "reg": (0.60, 0.10),
        },
        "Compliance-Driven BPOs": {
            "vol": (18000, 4000),
            "cost": (13.5, 2.0),
            "cb": (0.70, 0.20),
            "auto": (0.25, 0.08),
            "reg": (0.90, 0.05),
        },
        "Small Community Banks": {
            "vol": (2000, 600),
            "cost": (9.8, 1.5),
            "cb": (0.45, 0.15),
            "auto": (0.15, 0.08),
            "reg": (0.50, 0.12),
        },
    }

    rows: list[list[object]] = []
    for name, params in archetypes.items():
        for _ in range(100):
            rows.append(
                [
                    max(100, rs.normal(*params["vol"])),
                    max(5, rs.normal(*params["cost"])),
                    max(0.1, rs.normal(*params["cb"])),
                    np.clip(rs.normal(*params["auto"]), 0, 1),
                    np.clip(rs.normal(*params["reg"]), 0, 1),
                    name,
                ]
            )

    df = pd.DataFrame(
        rows,
        columns=[
            "dispute_volume",
            "cost_per_case",
            "chargeback_rate",
            "automation_level",
            "compliance_pressure",
            "segment",
        ],
    )
    df["pain"] = (
        df["cost_per_case"]
        * df["dispute_volume"]
        * (1 - df["automation_level"])
        * df["compliance_pressure"]
    )
    pain_by_segment = df.groupby("segment")["pain"].mean().sort_values(ascending=False)

    profile = (
        df.groupby("segment")[
            [
                "dispute_volume",
                "cost_per_case",
                "chargeback_rate",
                "automation_level",
                "compliance_pressure",
            ]
        ]
        .mean()
        .reindex(pain_by_segment.index)
    )
    norm = (profile - profile.min()) / (profile.max() - profile.min())

    labels = ["Volume", "Cost/Case", "CB Rate", "Automation", "Compliance"]
    angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False).tolist()
    angles += angles[:1]
    colors = ["#0B6E4F", "#F4A259", "#5B8E7D", "#BC4B51"]

    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, polar=True)
    for idx, segment in enumerate(norm.index):
        values = norm.loc[segment].tolist()
        values += values[:1]
        ax.plot(angles, values, linewidth=2.2, color=colors[idx], label=segment)
        ax.fill(angles, values, color=colors[idx], alpha=0.12)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, size=11)
    ax.set_yticklabels([])
    ax.set_title("Customer Segment Profiles (Module F)", size=14, pad=18, weight="bold")
    ax.legend(loc="upper right", bbox_to_anchor=(1.38, 1.10), fontsize=9)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "radar_hybrid.png", dpi=160, bbox_inches="tight")
    plt.close()

    rank_holds = 0
    sensitivity_rng = np.random.default_rng(7)
    for _ in range(200):
        shocked = pain_by_segment.copy()
        for segment in shocked.index:
            shocked.loc[segment] *= sensitivity_rng.uniform(0.7, 1.3)
        if shocked.idxmax() == "Compliance-Driven BPOs":
            rank_holds += 1

    return {
        "pain_by_segment": pain_by_segment,
        "profile": profile,
        "bpo_top_share": rank_holds / 200 * 100,
    }


def load_transaction_case_pool() -> pd.DataFrame:
    usecols = [
        "trans_date_trans_time",
        "cc_num",
        "merchant",
        "category",
        "amt",
        "state",
        "lat",
        "long",
        "city_pop",
        "dob",
        "merch_lat",
        "merch_long",
        "is_fraud",
    ]
    df = pd.read_csv(
        DATASET_PATH,
        usecols=usecols,
        parse_dates=["trans_date_trans_time", "dob"],
    )
    df["hour"] = df["trans_date_trans_time"].dt.hour
    df["is_night"] = df["hour"].isin([0, 1, 2, 3, 4, 5]).astype(int)
    df["age"] = (
        (df["trans_date_trans_time"] - df["dob"]).dt.days.div(365.25).clip(18, 95)
    )
    df["distance_km"] = haversine_km(
        df["lat"].to_numpy(),
        df["long"].to_numpy(),
        df["merch_lat"].to_numpy(),
        df["merch_long"].to_numpy(),
    )
    df["log_amt"] = np.log1p(df["amt"])
    df["log_city_pop"] = np.log1p(df["city_pop"])
    df = df.sort_values("trans_date_trans_time").reset_index(drop=True)
    df["card_txn_index"] = df.groupby("cc_num").cumcount()
    return df


def add_smoothed_rate_features(train_full: pd.DataFrame, test_full: pd.DataFrame) -> None:
    global_rate = train_full["is_fraud"].mean()
    for column in ["merchant", "category", "state"]:
        stats = train_full.groupby(column)["is_fraud"].agg(["mean", "count"])
        smooth = (stats["mean"] * stats["count"] + global_rate * 20) / (
            stats["count"] + 20
        )
        mapper = smooth.to_dict()
        train_full[f"{column}_fraud_rate"] = train_full[column].map(mapper).fillna(
            global_rate
        )
        test_full[f"{column}_fraud_rate"] = test_full[column].map(mapper).fillna(
            global_rate
        )


def run_hybrid_threshold_module(rng: np.random.Generator) -> dict[str, object]:
    df = load_transaction_case_pool()

    split_idx = int(len(df) * 0.8)
    train_full = df.iloc[:split_idx].copy()
    test_full = df.iloc[split_idx:].copy()
    add_smoothed_rate_features(train_full, test_full)

    fraud_train = train_full[train_full["is_fraud"] == 1]
    nonfraud_train = train_full[train_full["is_fraud"] == 0].sample(
        n=len(fraud_train) * 6, random_state=42
    )
    model_train = pd.concat([fraud_train, nonfraud_train]).sample(
        frac=1, random_state=42
    )

    features = [
        "log_amt",
        "distance_km",
        "is_night",
        "age",
        "log_city_pop",
        "card_txn_index",
        "merchant_fraud_rate",
        "category_fraud_rate",
        "state_fraud_rate",
    ]

    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000)),
        ]
    )
    model.fit(model_train[features], model_train["is_fraud"])

    probabilities = model.predict_proba(test_full[features])[:, 1]
    auc = roc_auc_score(test_full["is_fraud"], probabilities)
    risk_score = (
        pd.Series(probabilities, index=test_full.index)
        .rank(pct=True, method="average")
        .to_numpy()
    )

    thresholds = np.arange(0.50, 0.951, 0.01)
    approve_cutoff = 0.20
    display_scale = 10.7

    fraud_label = test_full["is_fraud"].to_numpy()
    amount = test_full["amt"].to_numpy()
    severity = 1 + 4 * risk_score

    operational_blocks: list[float] = []
    fraud_blocks: list[float] = []
    route_cache: dict[float, np.ndarray] = {}

    for tau in thresholds:
        route = np.where(
            risk_score < approve_cutoff,
            "approve",
            np.where(risk_score < tau, "request_info", "escalate"),
        )
        route_cache[float(round(tau, 2))] = route

        analyst_minutes = (
            11.8
            + 1.1 * test_full["log_amt"].to_numpy()
            + 2.2 * (route == "request_info")
            + 4.8 * (route == "escalate")
            + 0.7 * test_full["is_night"].to_numpy()
            + 0.6 * (test_full["distance_km"].to_numpy() > 200)
            - (
                3.0
                + 1.0 * (route == "request_info")
                + 1.7 * (route == "escalate")
                + 0.9 * np.abs(risk_score - 0.5) * 2
            )
        ).mean()
        escalate_share = (route == "escalate").mean()
        unresolved_exposure = (
            fraud_label
            * amount
            * np.where(route == "approve", 0.92, np.where(route == "request_info", 0.45, 0.08))
            * severity
        ).mean()

        operational_blocks.append(analyst_minutes + 20 * (escalate_share**2))
        fraud_blocks.append(10 * unresolved_exposure + 10 * (unresolved_exposure**2))

    operational_blocks = np.array(operational_blocks)
    fraud_blocks = np.array(fraud_blocks)
    total_cost = display_scale * (operational_blocks + fraud_blocks)
    opt_idx = int(np.argmin(total_cost))
    opt_tau = float(thresholds[opt_idx])

    operation_cost_curve = display_scale * operational_blocks
    fraud_loss_curve = display_scale * fraud_blocks

    opt_route = route_cache[float(round(opt_tau, 2))]
    certainty = 2 * np.abs(risk_score - 0.5)
    manual_minutes = (
        12.4
        + 1.3 * test_full["log_amt"].to_numpy()
        + 3.1 * (opt_route == "request_info")
        + 6.2 * (opt_route == "escalate")
        + 0.8 * test_full["is_night"].to_numpy()
        + 0.8 * (test_full["distance_km"].to_numpy() > 200)
        + rng.normal(0, 1.8, len(test_full))
    )
    manual_minutes = np.clip(manual_minutes, 6, None)
    ai_minutes = (
        manual_minutes
        - (
            4.3
            + 1.5 * (opt_route == "request_info")
            + 2.3 * (opt_route == "escalate")
            + 1.4 * certainty
        )
        + rng.normal(0, 0.6, len(test_full))
    )
    ai_minutes = np.clip(ai_minutes, 2.5, None)

    control_idx = rng.choice(len(test_full), size=500, replace=False)
    remaining_idx = np.setdiff1d(np.arange(len(test_full)), control_idx, assume_unique=False)
    treatment_idx = rng.choice(remaining_idx, size=500, replace=False)

    boots = []
    for _ in range(2000):
        control_mean = manual_minutes[rng.choice(control_idx, 500, replace=True)].mean()
        treatment_mean = ai_minutes[rng.choice(treatment_idx, 500, replace=True)].mean()
        boots.append(control_mean - treatment_mean)
    ci_low, ci_high = np.percentile(boots, [2.5, 97.5])
    time_delta = float(manual_minutes[control_idx].mean() - ai_minutes[treatment_idx].mean())

    ops_scale_grid = np.linspace(0.7, 1.3, 13)
    loss_scale_grid = np.linspace(0.7, 1.3, 13)
    tau_star_grid = np.zeros((len(ops_scale_grid), len(loss_scale_grid)))
    for i, ops_scale in enumerate(ops_scale_grid):
        for j, loss_scale in enumerate(loss_scale_grid):
            stressed_total = display_scale * (
                ops_scale * operational_blocks + loss_scale * fraud_blocks
            )
            tau_star_grid[i, j] = thresholds[np.argmin(stressed_total)]

    tau_flat = tau_star_grid.flatten()
    pct_in_window = (
        np.sum((tau_flat >= 0.70) & (tau_flat <= 0.80)) / len(tau_flat) * 100
    )

    fig, ax = plt.subplots(figsize=(9, 5.2))
    ax.plot(
        thresholds,
        operation_cost_curve,
        color="#0B6E4F",
        linewidth=2.5,
        label="Operational cost proxy",
    )
    ax.plot(
        thresholds,
        fraud_loss_curve,
        color="#BC4B51",
        linewidth=2.5,
        label="Fraud-loss proxy",
    )
    ax.plot(
        thresholds,
        total_cost,
        color="#2F4858",
        linewidth=2.8,
        linestyle="--",
        label="Total cost",
    )
    ax.axvline(opt_tau, color="#8C5E58", linewidth=1.8, alpha=0.75)
    ax.scatter([opt_tau], [total_cost[opt_idx]], color="#8C5E58", s=130, zorder=5)
    ax.annotate(
        f"Launch threshold\nτ* = {opt_tau:.2f}\nTotal ${total_cost[opt_idx]:.0f}/100 cases",
        xy=(opt_tau, total_cost[opt_idx]),
        xytext=(opt_tau + 0.03, total_cost[opt_idx] + 24),
        fontsize=11,
        weight="bold",
        color="#8C5E58",
        arrowprops={"arrowstyle": "->", "color": "#8C5E58"},
    )
    ax.set_xlabel("Risk-routing threshold τ", fontsize=12)
    ax.set_ylabel("Cost per 100 cases ($)", fontsize=12)
    ax.set_title(
        "Hybrid Threshold Curve (Real Transaction Layer + Simulated Ops Layer)",
        fontsize=14,
        weight="bold",
    )
    ax.grid(alpha=0.22)
    ax.legend(frameon=False, fontsize=10, loc="upper center")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "costrisk_hybrid.png", dpi=160, bbox_inches="tight")
    plt.close()

    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    im = ax.imshow(
        tau_star_grid,
        cmap="RdYlGn_r",
        aspect="auto",
        origin="lower",
        extent=[-30, 30, -30, 30],
        vmin=0.70,
        vmax=0.90,
    )
    ax.set_xlabel("Fraud-loss scale deviation (%)", fontsize=11)
    ax.set_ylabel("Operational-cost scale deviation (%)", fontsize=11)
    ax.set_title(
        f"Sensitivity of τ* under ±30% Scale Shocks\n{pct_in_window:.0f}% of grid stays in [0.70, 0.80]",
        fontsize=12,
        weight="bold",
    )
    ax.scatter([0], [0], color="white", edgecolor="black", s=140, marker="*")
    ax.annotate("baseline", xy=(0, 0), xytext=(6, 8), color="white", fontsize=10)
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label("Optimal threshold τ*", fontsize=10)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "sensitivity_hybrid.png", dpi=160, bbox_inches="tight")
    plt.close()

    return {
        "dataset_rows": len(df),
        "dataset_fraud_rate": float(df["is_fraud"].mean()),
        "n_cards": int(df["cc_num"].nunique()),
        "n_merchants": int(df["merchant"].nunique()),
        "n_categories": int(df["category"].nunique()),
        "n_states": int(df["state"].nunique()),
        "train_rows": int(len(model_train)),
        "test_rows": int(len(test_full)),
        "risk_auc": float(auc),
        "time_delta": time_delta,
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "opt_tau": opt_tau,
        "baseline_total": float(total_cost[0]),
        "opt_total": float(total_cost[opt_idx]),
        "opt_ops": float(operation_cost_curve[opt_idx]),
        "opt_loss": float(fraud_loss_curve[opt_idx]),
        "pct_reduction": float((total_cost[0] - total_cost[opt_idx]) / total_cost[0] * 100),
        "pct_in_window": float(pct_in_window),
        "tau_min": float(tau_flat.min()),
        "tau_max": float(tau_flat.max()),
    }


def write_stats(segmentation: dict[str, object], hybrid: dict[str, object]) -> None:
    pain_by_segment: pd.Series = segmentation["pain_by_segment"]  # type: ignore[assignment]
    lines = [
        f"dataset_rows={hybrid['dataset_rows']}",
        f"dataset_fraud_rate={hybrid['dataset_fraud_rate']:.6f}",
        f"cards={hybrid['n_cards']}",
        f"merchants={hybrid['n_merchants']}",
        f"categories={hybrid['n_categories']}",
        f"states={hybrid['n_states']}",
        f"risk_auc={hybrid['risk_auc']:.3f}",
        f"time_delta={hybrid['time_delta']:.2f}",
        f"ci_low={hybrid['ci_low']:.2f}",
        f"ci_high={hybrid['ci_high']:.2f}",
        f"opt_tau={hybrid['opt_tau']:.2f}",
        f"baseline_total={hybrid['baseline_total']:.0f}",
        f"opt_total={hybrid['opt_total']:.0f}",
        f"opt_ops={hybrid['opt_ops']:.0f}",
        f"opt_loss={hybrid['opt_loss']:.0f}",
        f"pct_reduction={hybrid['pct_reduction']:.1f}",
        f"sensitivity_pct_070_080={hybrid['pct_in_window']:.0f}",
        f"sensitivity_tau_min={hybrid['tau_min']:.2f}",
        f"sensitivity_tau_max={hybrid['tau_max']:.2f}",
        f"bpo_top_rank_share={segmentation['bpo_top_share']:.0f}",
    ]
    for segment, value in pain_by_segment.items():
        key = (
            segment.lower()
            .replace(" ", "_")
            .replace("-", "_")
            .replace("/", "_")
            .replace("__", "_")
        )
        lines.append(f"pain_{key}={value/1e6:.2f}")
    (OUTPUT_DIR / "stats_hybrid.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    rng = np.random.default_rng(42)
    segmentation = run_segmentation_module()
    hybrid = run_hybrid_threshold_module(rng)
    write_stats(segmentation, hybrid)

    pain_by_segment: pd.Series = segmentation["pain_by_segment"]  # type: ignore[assignment]
    print("PAIN RANKING:")
    for segment, value in pain_by_segment.items():
        print(f"  {segment}: ${value/1e6:.2f}M pain index")

    print("\nKAGGLE CASE POOL:")
    print(
        "  "
        f"{hybrid['dataset_rows']:,} rows | {hybrid['dataset_fraud_rate']*100:.2f}% fraud rate"
    )
    print(
        "  "
        f"{hybrid['n_cards']} cards | {hybrid['n_merchants']} merchants | "
        f"{hybrid['n_categories']} categories | {hybrid['n_states']} states"
    )
    print(f"Risk proxy AUC (temporal holdout): {hybrid['risk_auc']:.3f}")
    print(
        "A/B handling time reduction: "
        f"{hybrid['time_delta']:.2f} min (95% CI {hybrid['ci_low']:.2f}-{hybrid['ci_high']:.2f})"
    )
    print(
        "Optimal launch threshold: "
        f"τ* = {hybrid['opt_tau']:.2f} | ${hybrid['opt_total']:.0f} vs "
        f"${hybrid['baseline_total']:.0f} baseline per 100 cases "
        f"({hybrid['pct_reduction']:.1f}% lower)"
    )
    print(
        "SENSITIVITY: τ* stays in [0.70, 0.80] across "
        f"{hybrid['pct_in_window']:.0f}% of the ±30% scale grid"
    )
    print(
        f"  τ* range: [{hybrid['tau_min']:.2f}, {hybrid['tau_max']:.2f}]"
    )
    print(
        "SENSITIVITY: BPO remains top-ranked in "
        f"{segmentation['bpo_top_share']:.0f}% of 200 ±30% shock trials"
    )
    print("DONE")


if __name__ == "__main__":
    main()
