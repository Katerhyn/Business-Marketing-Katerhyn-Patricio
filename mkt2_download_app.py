from __future__ import annotations

import copy
import json
import math
from decimal import Decimal, ROUND_HALF_UP
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# ---------------------------------------------------------------------------
# Money & Formatting Helpers (Decimal / Integer Cents Precision)
# ---------------------------------------------------------------------------
TWO_PLACES = Decimal("0.01")


def to_dec(val: Any) -> Decimal:
    return Decimal(str(val)).quantize(TWO_PLACES, rounding=ROUND_HALF_UP)


def fmt_usd(val: Any) -> str:
    d = to_dec(val)
    return f"-${abs(d):,.2f}" if d < 0 else f"${d:,.2f}"


# ---------------------------------------------------------------------------
# Default MKT-2 Snapshot & Deterministic Engine
# ---------------------------------------------------------------------------
DEFAULT_VARIABLE_LINES = {
    "designer_labor": "40.00",
    "licensed_assets": "10.00",
    "printing_delivery": "20.00",
    "quality_revision_allowance": "10.00",
}

DEFAULT_FIXED_LINES = {
    "software": "250.00",
    "workspace": "300.00",
    "admin": "200.00",
    "hosting": "150.00",
}


def build_default_state(team_id: str = "TEAM-MKT2") -> dict[str, Any]:
    return {
        "team_id": team_id,
        "course": "Precalculus",
        "pathway_id": "MKT-2",
        "business_name": "Local-business marketing agency",
        "snapshot_id": "SNAP-0001",
        "state_version": 1,
        "simulation_date": "2027-01-01",
        "base_period": "monthly",
        "working_days": 20,
        "currency": "USD",
        "random_seed": 2027,
        "selected_level": "Advanced",
        "level_by_skill": {
            "rational_average_cost": "Foundation",
            "function_composition": "Applied",
            "seasonal_trigonometric_model": "Advanced",
        },
        "assumptions": [
            "All figures are fictional teaching defaults for Career Venture Lab.",
            "Primary offering: Flyer design package (p0=$250, D0=12/month).",
            "Baseline client pass-through media budgets = $0 (liability until spent, never agency revenue).",
            "Taxes, depreciation, and credit receivables are disabled at baseline.",
        ],
        "sources": [
            "Career Venture Lab Student Handbook (Revised Edition, Nov 2026) - MKT-2 & Precalculus Adapter"
        ],
        "offerings": [
            {
                "offering_id": "OFF-01",
                "name": "Flyer design package",
                "unit": "package",
                "price": "250.00",
                "demand_rule": "q(p) = max(0, 2*D0 - (D0/p0)*p)",
                "capacity_rule": "floor(staff_hours / (hours_per_unit + revision_hours_per_package))",
                "active": True,
            },
            {
                "offering_id": "OFF-02",
                "name": "Social campaign package",
                "unit": "package",
                "price": "350.00",
                "demand_rule": "Separate allocation required if enabled",
                "capacity_rule": "Separate allocation required if enabled",
                "active": False,
            },
            {
                "offering_id": "OFF-03",
                "name": "Event promotion package",
                "unit": "package",
                "price": "450.00",
                "demand_rule": "Separate allocation required if enabled",
                "capacity_rule": "Separate allocation required if enabled",
                "active": False,
            },
        ],
        "funding": {
            "owner_contribution": "6500.00",
            "equipment_assets": "1500.00",
            "pre_opening_expense": "1000.00",
            "opening_inventory": "0.00",
            "opening_cash": "4000.00",
            "retained_earnings": "-1000.00",
            "debt_balance": "0.00",
        },
        "cash": "4000.00",
        "debt": "0.00",
        "params": {
            "base_price": "250.00",
            "D0": 12,
            "staff_hours": 80.0,
            "hours_per_unit": 8.0,
            "revision_hours_per_package": 0.0,
            "extra_revision_hourly_cost": "5.00",
            "client_media_budget": "0.00",
        },
        "cost_lines": {
            "variable": copy.deepcopy(DEFAULT_VARIABLE_LINES),
            "fixed": copy.deepcopy(DEFAULT_FIXED_LINES),
        },
        "capacity": {
            "baseline_capacity": 10,
            "unit": "packages/month",
        },
        "processed_run_ids": [],
        "ledger": [],
        "campaigns": [],
        "decisions": [],
    }


def compute_unit_variable_cost(state: dict[str, Any]) -> Decimal:
    base_v = sum(to_dec(v) for v in state["cost_lines"]["variable"].values())
    rev_hrs = Decimal(str(state["params"]["revision_hours_per_package"]))
    rev_rate = to_dec(state["params"]["extra_revision_hourly_cost"])
    return (base_v + rev_hrs * rev_rate).quantize(TWO_PLACES, rounding=ROUND_HALF_UP)


def compute_monthly_fixed_cost(state: dict[str, Any]) -> Decimal:
    return sum((to_dec(v) for v in state["cost_lines"]["fixed"].values()), Decimal("0.00")).quantize(
        TWO_PLACES, rounding=ROUND_HALF_UP
    )


def compute_capacity(state: dict[str, Any]) -> int:
    staff_hours = float(state["params"]["staff_hours"])
    hours_per_unit = float(state["params"]["hours_per_unit"])
    rev_hours = float(state["params"]["revision_hours_per_package"])
    denom = hours_per_unit + rev_hours
    if denom <= 0:
        return 0
    return math.floor(staff_hours / denom)


def execute_period_step(
    state: dict[str, Any],
    *,
    run_id: str,
    period_date: str,
    requested_units: int,
    ad_cost: Decimal = Decimal("0.00"),
    loan_cash: Decimal = Decimal("0.00"),
    principal_repaid: Decimal = Decimal("0.00"),
    interest_paid: Decimal = Decimal("0.00"),
    additional_capex: Decimal = Decimal("0.00"),
    new_owner_cash: Decimal = Decimal("0.00"),
    refund_amount: Decimal = Decimal("0.00"),
    capacity_override: int | None = None,
    mode_label: str = "NORMAL",
) -> tuple[dict[str, Any], dict[str, Any]]:
    """
    Deterministic monthly ledger execution for MKT-2.
    Enforces duplicate run_id rejection and accounting separation.
    """
    if requested_units < 0:
        raise ValueError("Requested units cannot be negative.")
    if any(
        x < Decimal("0.00")
        for x in [ad_cost, loan_cash, principal_repaid, interest_paid, additional_capex, new_owner_cash, refund_amount]
    ):
        raise ValueError("Monetary inputs cannot be negative.")
    if run_id in state["processed_run_ids"]:
        raise ValueError(f"Duplicate run_id '{run_id}' rejected: transaction already committed.")

    new_state = copy.deepcopy(state)
    derived_cap = compute_capacity(new_state)
    effective_cap = int(capacity_override) if capacity_override is not None else derived_cap

    sold = min(int(requested_units), effective_cap)
    unserved = max(0, int(requested_units) - sold)

    price = to_dec(new_state["params"]["base_price"])
    var_per_unit = compute_unit_variable_cost(new_state)
    fixed_exp = compute_monthly_fixed_cost(new_state)

    gross_revenue = (price * Decimal(sold)).quantize(TWO_PLACES, rounding=ROUND_HALF_UP)
    net_revenue = (gross_revenue - refund_amount).quantize(TWO_PLACES, rounding=ROUND_HALF_UP)
    var_exp = (var_per_unit * Decimal(sold)).quantize(TWO_PLACES, rounding=ROUND_HALF_UP)
    total_operating_exp = (var_exp + fixed_exp + ad_cost).quantize(TWO_PLACES, rounding=ROUND_HALF_UP)
    operating_profit = (net_revenue - total_operating_exp).quantize(TWO_PLACES, rounding=ROUND_HALF_UP)
    net_profit = (operating_profit - interest_paid).quantize(TWO_PLACES, rounding=ROUND_HALF_UP)

    opening_cash = to_dec(new_state["cash"])
    closing_cash = (
        opening_cash
        + net_revenue
        - var_exp
        - fixed_exp
        - ad_cost
        - interest_paid
        - principal_repaid
        - additional_capex
        + new_owner_cash
        + loan_cash
    ).quantize(TWO_PLACES, rounding=ROUND_HALF_UP)

    opening_debt = to_dec(new_state["debt"])
    closing_debt = (opening_debt + loan_cash - principal_repaid).quantize(TWO_PLACES, rounding=ROUND_HALF_UP)

    next_version = int(new_state["state_version"]) + 1
    new_state["state_version"] = next_version
    new_state["snapshot_id"] = f"SNAP-{next_version:04d}"
    new_state["simulation_date"] = period_date
    new_state["cash"] = str(closing_cash)
    new_state["debt"] = str(closing_debt)
    new_state["capacity"]["baseline_capacity"] = effective_cap
    new_state["processed_run_ids"].append(run_id)

    record = {
        "run_id": run_id,
        "mode": mode_label,
        "date": period_date,
        "state_version": next_version,
        "requested": int(requested_units),
        "capacity": effective_cap,
        "sold": sold,
        "unserved_demand": unserved,
        "unit_price": str(price),
        "unit_variable_cost": str(var_per_unit),
        "revenue": str(net_revenue),
        "variable_expense": str(var_exp),
        "fixed_expense": str(fixed_exp),
        "marketing_expense": str(ad_cost),
        "total_expense": str(total_operating_exp),
        "operating_profit": str(operating_profit),
        "interest_expense": str(interest_paid),
        "net_profit": str(net_profit),
        "loan_received": str(loan_cash),
        "principal_repaid": str(principal_repaid),
        "capex": str(additional_capex),
        "opening_cash": str(opening_cash),
        "closing_cash": str(closing_cash),
        "closing_debt": str(closing_debt),
    }
    new_state["ledger"].append(record)
    return new_state, record


def validate_and_load_snapshot(raw_json: str, expected_team_id: str, current_version: int) -> dict[str, Any]:
    try:
        data = json.loads(raw_json)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON syntax: {exc}") from exc

    required_keys = [
        "team_id",
        "course",
        "pathway_id",
        "snapshot_id",
        "state_version",
        "simulation_date",
        "cash",
        "debt",
        "params",
        "cost_lines",
        "ledger",
    ]
    missing = [k for k in required_keys if k not in data]
    if missing:
        raise ValueError(f"Missing required snapshot fields: {', '.join(missing)}")

    if data["team_id"] != expected_team_id:
        raise ValueError(f"Team ID mismatch: expected '{expected_team_id}', got '{data['team_id']}'.")

    if data["pathway_id"] != "MKT-2":
        raise ValueError(f"Pathway mismatch: expected 'MKT-2', got '{data['pathway_id']}'.")

    if int(data["state_version"]) < current_version:
        raise ValueError(
            f"Stale state_version rejected: imported v{data['state_version']} is older than active v{current_version}."
        )

    if to_dec(data["cash"]) < Decimal("0.00") or to_dec(data["debt"]) < Decimal("0.00"):
        raise ValueError("Cash and debt balances must be nonnegative.")

    return data


# ---------------------------------------------------------------------------
# Precalculus Mathematical Models (Continuous Analysis vs. Integer Sales)
# ---------------------------------------------------------------------------
def precalc_average_cost(s: np.ndarray, fixed_cost: float, var_cost: float) -> np.ndarray:
    return (fixed_cost / s) + var_cost


def precalc_composed_demand(p: np.ndarray, p0: float, d0: float) -> np.ndarray:
    slope = d0 / p0
    return np.maximum(0.0, 2.0 * d0 - slope * p)


def precalc_seasonal_demand(t: np.ndarray, d0: float) -> np.ndarray:
    return d0 * (1.0 + 0.20 * np.sin(2.0 * np.pi * (t - 1.0) / 12.0))


# ---------------------------------------------------------------------------
# Streamlit UI
# ---------------------------------------------------------------------------
def init_session() -> None:
    if "cvl_state" not in st.session_state:
        st.session_state["cvl_state"] = build_default_state()


def render_overview(state: dict[str, Any]) -> None:
    st.header("Overview & Persistent Math Summary")
    st.caption(
        f"Team: {state['team_id']} | Course: {state['course']} | Pathway: {state['pathway_id']} "
        f"({state['business_name']}) | Snapshot: {state['snapshot_id']} (v{state['state_version']})"
    )

    cap = compute_capacity(state)
    unit_v = compute_unit_variable_cost(state)
    fixed_f = compute_monthly_fixed_cost(state)
    price = to_dec(state["params"]["base_price"])

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Spendable Cash", fmt_usd(state["cash"]))
    c2.metric("Debt Balance", fmt_usd(state["debt"]))
    c3.metric("Monthly Capacity", f"{cap} packages")
    c4.metric("Unit Margin (p - v)", fmt_usd(price - unit_v))

    with st.expander("Persistent Math Skills & Challenge Level Summary (Visible from Overview)", expanded=True):
        st.markdown(
            f"""
- **Selected Course & Level:** `{state['course']}` — **`{state['selected_level']}`**
- **Core Business Question:** How do pricing, staffing/revision constraints, and seasonal demand fluctuations govern feasible profit for our Local-business marketing agency?
- **Baseline Parameters:** $p_0 = {fmt_usd(price)}$, $D_0 = {state['params']['D0']}$ packages/mo, $v = {fmt_usd(unit_v)}$/package, $F = {fmt_usd(fixed_f)}$/mo, $\text{{Capacity}} = {cap}$ packages/mo.
- **Active Equations ({state['selected_level']}):**
  - *Foundation:* $A(s) = \frac{{{float(fixed_f):.0f}}}{{s}} + {float(unit_v):.0f}$ on $0 < s \le {cap}$ (vertical asymptote $s=0$, horizontal asymptote $y={float(unit_v):.0f}$).
  - *Applied:* $q(p) = \max(0, {2*state['params']['D0']} - {state['params']['D0']/float(price):.3f}p)$, $s(p) = \min({cap}, q(p))$, $P(p) = p \cdot s(p) - ({float(fixed_f):.0f} + {float(unit_v):.0f}s(p))$.
  - *Advanced:* $D(t) = {state['params']['D0']}\left(1 + 0.20\sin\left(\frac{{2\pi(t-1)}}{{12}}\right)\right)$ for month $t$, clipped at $\text{{Capacity}} = {cap}$.
            """
        )

    st.subheader("Stage Build Status")
    st.info(
        "**Stage 1 Active:** Inputs & Funding, Precalculus Math Panel, Deterministic Ledger, Fixture Replay, and Durable JSON Save/Load.\n\n"
        "**Upcoming Placeholders:** Stage 2 (Departmental AI Tabs, 8-Report Center, Costed Marketing Studio) | "
        "Stage 3 (Frozen-Snapshot Assessments & Cross-Course Connections) | Stage 4 (Optional Fictional Storefront)."
    )


def render_inputs_and_ledger(state: dict[str, Any]) -> None:
    st.header("Inputs, Startup Funding & Deterministic Ledger")

    col_left, col_right = st.columns(2)
    with col_left:
        st.subheader("Team & Parameters")
        new_team_id = st.text_input("Team ID", value=state["team_id"])
        if new_team_id != state["team_id"]:
            state["team_id"] = new_team_id

        price_val = st.number_input("Base Price p0 ($/package)", min_value=1.0, value=float(state["params"]["base_price"]), step=10.0)
        d0_val = st.number_input("Baseline Monthly Demand D0 (packages)", min_value=0, value=int(state["params"]["D0"]), step=1)
        staff_hrs = st.number_input("Staff Hours / Month", min_value=0.0, value=float(state["params"]["staff_hours"]), step=4.0)
        hrs_unit = st.number_input("Base Hours / Package", min_value=0.5, value=float(state["params"]["hours_per_unit"]), step=0.5)
        rev_hrs = st.number_input(
            "Extra Revision Hours / Package", min_value=0.0, value=float(state["params"]["revision_hours_per_package"]), step=0.5
        )
        rev_cost = st.number_input(
            "Extra Revision Hourly Cost ($/hr)", min_value=0.0, value=float(state["params"]["extra_revision_hourly_cost"]), step=1.0
        )

        state["params"]["base_price"] = str(to_dec(price_val))
        state["params"]["D0"] = int(d0_val)
        state["params"]["staff_hours"] = float(staff_hrs)
        state["params"]["hours_per_unit"] = float(hrs_unit)
        state["params"]["revision_hours_per_package"] = float(rev_hrs)
        state["params"]["extra_revision_hourly_cost"] = str(to_dec(rev_cost))

    with col_right:
        st.subheader("Editable Unit & Monthly Fixed Cost Lines")
        for k, v in state["cost_lines"]["variable"].items():
            updated = st.number_input(f"Variable: {k} ($/unit)", min_value=0.0, value=float(v), step=1.0, key=f"var_{k}")
            state["cost_lines"]["variable"][k] = str(to_dec(updated))

        for k, v in state["cost_lines"]["fixed"].items():
            updated = st.number_input(f"Fixed: {k} ($/month)", min_value=0.0, value=float(v), step=10.0, key=f"fix_{k}")
            state["cost_lines"]["fixed"][k] = str(to_dec(updated))

        st.markdown(
            f"**Derived Capacity:** `{compute_capacity(state)} packages/mo` | "
            f"**Unit Variable Cost:** `{fmt_usd(compute_unit_variable_cost(state))}` | "
            f"**Monthly Fixed Cost:** `{fmt_usd(compute_monthly_fixed_cost(state))}`"
        )

    st.divider()
    st.subheader("Commit One Simulation Period (Normal Mode)")
    with st.form("commit_period_form"):
        f1, f2, f3, f4 = st.columns(4)
        run_id = f1.text_input("Unique Run ID", value=f"RUN-{state['state_version']:04d}")
        sim_date = f2.text_input("Period End Date (YYYY-MM-DD)", value="2027-01-31")
        req_units = f3.number_input("Requested Packages", min_value=0, value=int(state["params"]["D0"]), step=1)
        ad_spend = f4.number_input("Approved Own-Agency Ad Cost ($)", min_value=0.0, value=0.0, step=25.0)

        f5, f6, f7 = st.columns(3)
        loan_in = f5.number_input("Loan Proceeds Received ($)", min_value=0.0, value=0.0, step=100.0)
        prin_out = f6.number_input("Loan Principal Repaid ($)", min_value=0.0, value=0.0, step=100.0)
        int_out = f7.number_input("Interest Expense Paid ($)", min_value=0.0, value=0.0, step=10.0)

        submitted = st.form_submit_button("Approve & Advance Simulation Once")
        if submitted:
            try:
                updated_state, rec = execute_period_step(
                    state,
                    run_id=run_id.strip(),
                    period_date=sim_date.strip(),
                    requested_units=int(req_units),
                    ad_cost=to_dec(ad_spend),
                    loan_cash=to_dec(loan_in),
                    principal_repaid=to_dec(prin_out),
                    interest_paid=to_dec(int_out),
                    mode_label="NORMAL",
                )
                st.session_state["cvl_state"] = updated_state
                st.success(
                    f"Committed {rec['run_id']} (v{rec['state_version']}): Sold {rec['sold']}, "
                    f"Profit {fmt_usd(rec['net_profit'])}, Closing Cash {fmt_usd(rec['closing_cash'])}."
                )
                st.rerun()
            except ValueError as err:
                st.error(str(err))

    st.divider()
    st.subheader("Fixture-Test Mode (Replay `sample_data/monthly_fixture.csv`)")
    st.warning(
        "Fixture-Test Mode uses explicit `capacity_override` from `monthly_fixture.csv` ONLY to verify ledger rules. "
        "Do not mix fixture runs with normal business runs."
    )
    if st.button("Reset to Post-Startup Baseline & Run 3-Month MKT-2 Fixture"):
        fresh = build_default_state(team_id=state["team_id"])
        fixture_df = pd.read_csv("sample_data/monthly_fixture.csv")
        for idx, row in fixture_df.iterrows():
            fresh, _ = execute_period_step(
                fresh,
                run_id=f"FIXTURE-{row['month']}",
                period_date=f"{row['month']}-28",
                requested_units=int(row["requested"]),
                ad_cost=to_dec(row["ad_cost"]),
                capacity_override=int(row["capacity_override"]),
                mode_label="FIXTURE_OVERRIDE",
            )
        st.session_state["cvl_state"] = fresh
        st.success("Replayed 3-month MKT-2 fixture cleanly. Check the ledger table below.")
        st.rerun()

    st.subheader("Dated Event Ledger (Actual Simulated Transactions)")
    if state["ledger"]:
        st.dataframe(pd.DataFrame(state["ledger"]), use_container_width=True)
    else:
        st.info("No ledger transactions committed yet.")

    st.divider()
    st.subheader("Durable Persistence: Save / Load JSON Snapshot")
    c_save, c_load = st.columns(2)
    with c_save:
        snapshot_json = json.dumps(state, indent=2)
        st.download_button(
            label="Download Snapshot JSON",
            data=snapshot_json,
            file_name=f"{state['team_id']}_{state['snapshot_id']}_v{state['state_version']}.json",
            mime="application/json",
        )
    with c_load:
        uploaded = st.file_uploader("Restore / Import Snapshot JSON", type=["json"])
        if uploaded is not None:
            if st.button("Validate & Restore Uploaded Snapshot"):
                try:
                    loaded = validate_and_load_snapshot(
                        uploaded.getvalue().decode("utf-8"),
                        expected_team_id=state["team_id"],
                        current_version=int(state["state_version"]),
                    )
                    st.session_state["cvl_state"] = loaded
                    st.success(f"Restored {loaded['snapshot_id']} (v{loaded['state_version']}).")
                    st.rerun()
                except ValueError as err:
                    st.error(f"Import Rejected: {err}")


def render_math_panel(state: dict[str, Any]) -> None:
    st.header("Math Skills & Challenge Level Panel — Precalculus")
    level = st.selectbox(
        "Challenge Level (Requires Teacher Approval to Change)",
        options=["Foundation", "Applied", "Advanced"],
        index=["Foundation", "Applied", "Advanced"].index(state["selected_level"]),
    )
    if level != state["selected_level"]:
        state["selected_level"] = level
        st.rerun()

    p0 = float(state["params"]["base_price"])
    d0 = float(state["params"]["D0"])
    v = float(compute_unit_variable_cost(state))
    f_cost = float(compute_monthly_fixed_cost(state))
    cap = compute_capacity(state)

    st.info(
        f"**Metadata Stamp:** Team `{state['team_id']}` | Snapshot `{state['snapshot_id']}` (v{state['state_version']}) | "
        f"Course: `Precalculus` | Level: `{level}` | Projection Label: `CONTINUOUS MATHEMATICAL MODEL (NOT LEDGER)`"
    )

    if level == "Foundation":
        st.subheader("Foundation: Rational Average Cost Function $A(s) = \frac{F}{s} + v$")
        st.markdown(
            f"- **Domain:** $0 < s \le {cap}$ packages/month ($s = 0$ is excluded; $A(0)$ is undefined).\n"
            f"- **Asymptotes:** Vertical asymptote at $s = 0$; horizontal asymptote at $y = {fmt_usd(v)}$.\n"
            f"- **At Full Capacity ($s = {cap}$):** $A({cap}) = {fmt_usd(f_cost / cap + v)}$ per package."
        )
        s_vals = np.linspace(0.5, max(1, cap), 100)
        a_vals = precalc_average_cost(s_vals, f_cost, v)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=s_vals, y=a_vals, mode="lines", name="Average Cost A(s) ($/pkg)"))
        fig.add_hline(y=v, line_dash="dash", annotation_text=f"Horizontal Asymptote y = ${v:.2f}")
        fig.add_vline(x=cap, line_dash="dot", annotation_text=f"Capacity Limit s = {cap}")
        fig.update_layout(title="Average Cost per Package A(s) = F/s + v", xaxis_title="Completed Packages (s)", yaxis_title="USD per Package")
        st.plotly_chart(fig, use_container_width=True)

        int_s = np.arange(1, max(2, cap + 1))
        df_table = pd.DataFrame(
            {
                "Packages (s)": int_s,
                "Total Cost C(s) ($)": np.round(f_cost + v * int_s, 2),
                "Average Cost A(s) ($/pkg)": np.round(precalc_average_cost(int_s.astype(float), f_cost, v), 2),
            }
        )
        st.dataframe(df_table, use_container_width=True)
        st.download_button("Export Foundation Table (CSV)", df_table.to_csv(index=False), "mkt2_foundation_avg_cost.csv", "text/csv")

    elif level == "Applied":
        st.subheader("Applied: Function Composition & Capacity Breakpoint")
        breakpoint_p = p0 * (2.0 - cap / d0) if d0 > 0 else 0.0
        st.markdown(
            f"- **Demand Function:** $q(p) = \max\left(0, {2*d0:.0f} - {d0/p0:.4f}p\right)$ on $0 \le p \le {2*p0:.0f}$.\n"
            f"- **Constrained Sales:** $s(p) = \min({cap}, q(p))$. Capacity breakpoint occurs at **$p = {fmt_usd(breakpoint_p)}$**.\n"
            f"- **Composed Profit:** $P(p) = R(p) - C(s(p)) = p \cdot s(p) - ({f_cost:.0f} + {v:.0f} \cdot s(p))$."
        )
        test_p = st.slider("Explore Price p ($)", min_value=0.0, max_value=float(2 * p0), value=float(p0), step=5.0)
        q_at_p = max(0.0, 2.0 * d0 - (d0 / p0) * test_p)
        s_cont = min(float(cap), q_at_p)
        s_int = min(cap, math.floor(q_at_p))
        st.write(
            f"At **p = {fmt_usd(test_p)}**: Unconstrained demand $q(p) = {q_at_p:.2f}$ | "
            f"Continuous sales $s(p) = {s_cont:.2f}$ (Continuous Profit: **{fmt_usd(test_p * s_cont - (f_cost + v * s_cont))}**) | "
            f"Floored integer transactions = **{s_int}** (Integer Profit: **{fmt_usd(test_p * s_int - (f_cost + v * s_int))}**)."
        )

        p_grid = np.linspace(0.0, 2.0 * p0, 200)
        q_grid = precalc_composed_demand(p_grid, p0, d0)
        s_grid = np.minimum(float(cap), q_grid)
        rev_grid = p_grid * s_grid
        cost_grid = f_cost + v * s_grid
        prof_grid = rev_grid - cost_grid

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=p_grid, y=rev_grid, mode="lines", name="Composed Revenue R(p)"))
        fig.add_trace(go.Scatter(x=p_grid, y=cost_grid, mode="lines", name="Composed Cost C(s(p))"))
        fig.add_trace(go.Scatter(x=p_grid, y=prof_grid, mode="lines", name="Composed Profit P(p)"))
        fig.add_hline(y=0, line_dash="dash", annotation_text="Break-Even Zero Line")
        if 0 <= breakpoint_p <= 2 * p0:
            fig.add_vline(x=breakpoint_p, line_dash="dot", annotation_text=f"Capacity Breakpoint ${breakpoint_p:.2f}")
        fig.update_layout(title="Composed Revenue, Cost & Profit vs. Price", xaxis_title="Price p ($)", yaxis_title="USD / Month")
        st.plotly_chart(fig, use_container_width=True)

        sample_prices = np.linspace(0, 2 * p0, 11)
        q_s = precalc_composed_demand(sample_prices, p0, d0)
        s_s = np.minimum(float(cap), q_s)
        df_comp = pd.DataFrame(
            {
                "Price p ($)": sample_prices,
                "Unconstrained q(p)": np.round(q_s, 2),
                "Continuous s(p)": np.round(s_s, 2),
                "Continuous Profit ($)": np.round(sample_prices * s_s - (f_cost + v * s_s), 2),
                "Floored Integer Profit ($)": np.round(sample_prices * np.floor(s_s) - (f_cost + v * np.floor(s_s)), 2),
            }
        )
        st.dataframe(df_comp, use_container_width=True)
        st.download_button("Export Applied Composition Table (CSV)", df_comp.to_csv(index=False), "mkt2_applied_composition.csv", "text/csv")

    else:  # Advanced
        st.subheader("Advanced: Seasonal Trigonometric Demand Extension $D(t)$")
        st.markdown(
            f"- **Seasonal Model:** $D(t) = {d0:.0f}\left(1 + 0.20\sin\left(\frac{{2\pi(t - 1)}}{{12}}\right)\right)$ for month index $t = 1..12$ (period 12 months).\n"
            f"- **Key Features:** Peak at $t = 4$ ($1.20 \times D_0 = {1.2*d0:.2f}$ packages before capacity); minimum at $t = 10$ ($0.80 \times D_0 = {0.8*d0:.2f}$ packages before capacity).\n"
            f"- **Limitation & Assumption:** Assumed 20% seasonal amplitude is a fictional planning hypothesis, not empirical market proof; realized sales are clipped at $\text{{Capacity}} = {cap}$."
        )
        months = np.arange(1, 13)
        raw_d = precalc_seasonal_demand(months.astype(float), d0)
        clipped_cont = np.minimum(float(cap), raw_d)
        clipped_int = np.minimum(cap, np.floor(raw_d))

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=months, y=raw_d, mode="lines+markers", name="Unclipped Seasonal Demand D(t)"))
        fig.add_trace(go.Scatter(x=months, y=clipped_cont, mode="lines+markers", name="Capacity-Clipped Continuous Sales"))
        fig.add_trace(go.Bar(x=months, y=clipped_int, name="Floored Integer Sales (min(cap, floor(D(t))))", opacity=0.45))
        fig.add_hline(y=cap, line_dash="dash", annotation_text=f"Capacity Cap = {cap}")
        fig.update_layout(title="12-Month Seasonal Demand vs. Capacity-Clipped Realized Sales", xaxis_title="Month Index (t)", yaxis_title="Packages")
        st.plotly_chart(fig, use_container_width=True)

        df_season = pd.DataFrame(
            {
                "Month Index (t)": months,
                "Assumed Seasonal Demand D(t)": np.round(raw_d, 2),
                "Clipped Continuous Sales": np.round(clipped_cont, 2),
                "Floored Integer Sales": clipped_int.astype(int),
                "Unserved Demand (Continuous)": np.round(np.maximum(0.0, raw_d - clipped_cont), 2),
                "Projected Integer Profit ($)": np.round(p0 * clipped_int - (f_cost + v * clipped_int), 2),
            }
        )
        st.dataframe(df_season, use_container_width=True)
        st.download_button("Export Advanced Seasonal Table (CSV)", df_season.to_csv(index=False), "mkt2_advanced_seasonal.csv", "text/csv")


def render_placeholders() -> None:
    st.header("Stages 2–4 Roadmap (Scheduled Modules)")
    st.markdown(
        """
- **Stage 2 (Next Build):** Departmental AI Handoff Tabs (Finance, Operations, Market/Marketing, Independent Reviewer with stale-version rejection), 8-Report Center (CSV & print-ready PDF), and Costed Marketing Studio (duplicate `campaign_id` protection).
- **Stage 3:** Frozen-Snapshot Practice Assessment Panel (deterministic numeric keys, private teacher key separation) & Cross-Course Connections (truthful ad message critique & correlation vs. causation).
- **Stage 4 (Optional Extension):** Fictional Storefront (`DEMONSTRATION BUSINESS - NO REAL PURCHASES`) after Stages 1–3 pass all acceptance checks.
        """
    )


def main() -> None:
    st.set_page_config(page_title="Career Venture Lab — MKT-2 (Precalculus)", layout="wide")
    init_session()
    state = st.session_state["cvl_state"]

    page = st.sidebar.radio(
        "Navigation",
        [
            "Overview",
            "Inputs, Funding & Ledger (Stage 1)",
            "Math Skills & Levels: Precalculus",
            "Stages 2–4 Placeholders",
        ],
    )

    if page == "Overview":
        render_overview(state)
    elif page == "Inputs, Funding & Ledger (Stage 1)":
        render_inputs_and_ledger(state)
    elif page == "Math Skills & Levels: Precalculus":
        render_math_panel(state)
    else:
        render_placeholders()


if __name__ == "__main__":
    main()
