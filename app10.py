"""
DISCLAIMER: This tool is for educational purposes only.
"""

from attr import attributes
import streamlit as st
import pandas as pd
import plotly.graph_objects as go

# ============================================================
# 1. PAGE CONFIGURATION & STYLING
# ============================================================

st.set_page_config(
    page_title="Bayesian Search & Info Efficiency",
    page_icon="🧪",
    layout="wide"
)

attribution =   """
    <div style="text-align: center; font-size: 0.9em; color: #6b7280;">
    Built by <b>Mohammed Habboub</b><br>
        <a href="https://mhdhabboub.com" target="_blank">My Blog</a> - <a href="https://www.linkedin.com/in/mhdhabboub" target="_blank">Linkedin</a>
    </div>
    """
st.markdown(
    """
    <style>
        .main { background-color: #f8f9fa; }
        .stMetric {
            background-color: #ffffff;
            padding: 15px;

        }
        .scenario-box {
            padding: 15px;
            border-radius: 10px;
            margin-bottom: 10px;
            border-left: 5px solid;
            font-weight: bold;
        }
        .strategy-a { background-color: #eff6ff; border-left-color: #3b82f6; color: #1e40af; }
        .strategy-b { background-color: #f0fdf4; border-left-color: #22c55e; color: #166534; }
        .math-box { background-color: #fff7ed; padding: 15px; border-radius: 10px; border: 1px solid #ffedd5; }
        .stop-box { background-color: #fef2f2; padding: 15px; border-radius: 10px; border: 2px solid #ef4444; }
        .continue-box { background-color: #f0fdf4; padding: 15px; border-radius: 10px; border: 2px solid #22c55e; }
    </style>
    """,
    unsafe_allow_html=True
)

# ============================================================
# 2. SIDEBAR INPUTS
# ============================================================

st.sidebar.header("Experiment Variables")

with st.sidebar.expander("Solution A", expanded=True):
    reward_a = st.number_input("Reward A ($K)", value=2000, step=100)
    prob_a = st.slider("Success Probability A (%)", 0, 100, 40) / 100
    cost_a = st.number_input("Validation Cost A ($K)", value=500, step=10)

with st.sidebar.expander("Solution B", expanded=True):
    reward_b = st.number_input("Reward B ($K)", value=2000, step=100)
    prob_b = st.slider("Success Probability B (%)", 0, 100, 25) / 100
    cost_b = st.number_input("Validation Cost B ($K)", value=10, step=1)

# ============================================================
# DYNAMIC LABELS BASED ON ACTUAL VALUES
# ============================================================

# Determine relative cost labels
if cost_a > cost_b:
    cost_label_a = "More Expensive"
    cost_label_b = "Less Expensive"
elif cost_a < cost_b:
    cost_label_a = "Less Expensive"
    cost_label_b = "More Expensive"
else:
    cost_label_a = "Same Price"
    cost_label_b = "Same Price"

# Determine relative probability labels
if prob_a > prob_b:
    prob_label_a = "High Probability"
    prob_label_b = "Low Probability"
elif prob_a < prob_b :
    prob_label_a = "Low Probability"
    prob_label_b = "High Probability"
else:
    prob_label_a = "Same Probability"
    prob_label_b =  "Same Probability"

# Display dynamic characteristics in sidebar
st.sidebar.markdown("**Solution Characteristics:**")
st.sidebar.caption(
    f"• Solution A: {cost_label_a} / {prob_label_a}<br>"
    f"• Solution B: {cost_label_b} / {prob_label_b}",
    unsafe_allow_html=True
)

st.sidebar.markdown("---")

# ============================================================
# INFORMATION GAIN
# ============================================================

ig_a = prob_a / cost_a if cost_a > 0 else 0
ig_b = prob_b / cost_b if cost_b > 0 else 0

# ============================================================
# BAYESIAN DEPENDENCE (OPTIONAL)
# ============================================================

st.sidebar.header("Bayesian Correlation")

use_bayes = st.sidebar.toggle(
    "Enable Solution Correlation",
    value=False,
    help="Model how one solution's failure updates beliefs about the other"
)

if use_bayes:
    correlation = st.sidebar.slider(
        "Effect of one solution failing on the other",
        -1.0, 1.0, 0.0, 0.05,
        help="Positive: failures are correlated (if A fails, B more likely to fail). Negative: failures are anti-correlated."
    )

    def adjust_probability(p, corr):
        if corr >= 0:
            return max(0.0, p * (1 - corr))
        else:
            return min(1.0, p * (1 - corr))

    p_b_given_a_fail = adjust_probability(prob_b, correlation)
    p_a_given_b_fail = adjust_probability(prob_a, correlation)

    st.sidebar.caption(
        f"""
        <b>Baseline (independent):</b><br>
        • P(A succeeds) = {prob_a:.2%}<br>
        • P(B succeeds) = {prob_b:.2%}<br>

        <b>After observing failure:</b><br>
        When one solution fails, you update your belief about the other.<br>

        If B fails (correlation = {correlation}):<br>
        • P(A | B fails) = {p_a_given_b_fail:.2%}<br>

        If A fails (correlation = {correlation}):<br>
        • P(B | A fails) = {p_b_given_a_fail:.2%}
        """,
        unsafe_allow_html=True
    )
else:
    # Independent case - no correlation
    p_b_given_a_fail = prob_b
    p_a_given_b_fail = prob_a
    correlation = 0.0

st.sidebar.markdown("---")
st.sidebar.markdown(
    attribution,
    unsafe_allow_html=True
)

# ============================================================
# 3. BAYESIAN-RATIONAL Expected Value WITH OPTIONAL STOPPING
# ============================================================

def continuation_ev(p, cost, reward):
    """Expected Value of running a single test."""
    return p * (reward - cost) + (1 - p) * (-cost)

def get_bayesian_rational_ev(
    p_first, cost_first, reward_first,
    p_second_given_fail, cost_second, reward_second
):
    """
    Computes Expected Value assuming optimal stopping after first failure.
    Returns: (total_ev, path1, path2, pathf, ev_continue, should_stop)
    """

    # First-stage success
    p_success_1 = p_first
    v_success_1 = reward_first - cost_first

    # First-stage failure
    p_fail_1 = 1 - p_first

    # Decide whether to continue optimally
    ev_continue = continuation_ev(
        p_second_given_fail, cost_second, reward_second
    )

    should_stop = ev_continue < 0

    if not should_stop:
        # Rational to continue
        p_success_2 = p_fail_1 * p_second_given_fail
        v_success_2 = reward_second - cost_first - cost_second

        p_fail_both = p_fail_1 * (1 - p_second_given_fail)
        v_fail_both = -(cost_first + cost_second)
    else:
        # Rational to stop
        p_success_2 = 0.0
        v_success_2 = 0.0

        p_fail_both = p_fail_1
        v_fail_both = -cost_first

    total_ev = (
        p_success_1 * v_success_1 +
        p_success_2 * v_success_2 +
        p_fail_both * v_fail_both
    )

    return (
        total_ev,
        (p_success_1, v_success_1),
        (p_success_2, v_success_2),
        (p_fail_both, v_fail_both),
        ev_continue,
        should_stop
    )

ev_ab, path1_ab, path2_ab, pathf_ab, cont_ev_b, stop_b = get_bayesian_rational_ev(
    prob_a, cost_a, reward_a,
    p_b_given_a_fail, cost_b, reward_b
)

ev_ba, path1_ba, path2_ba, pathf_ba, cont_ev_a, stop_a = get_bayesian_rational_ev(
    prob_b, cost_b, reward_b,
    p_a_given_b_fail, cost_a, reward_a
)

# ============================================================
# 4. UI TABS
# ============================================================

st.title("The Mathematics of Smart Exploration")
st.caption("Your tool to explore options - Created by: Mohammed Habboub")
st.caption("DISCLAIMER: This tool is for educational purposes only.")

tab1, tab2 = st.tabs(
    ["Strategy Comparison", "Information Efficiency"]
)

# ============================================================
# TAB 1 — STRATEGY COMPARISON
# ============================================================

with tab1:
    col1, col2 = st.columns(2,border=True)

    # Strategy A → B EV
    col1.metric(
        label="Strategy A → B Expected Value (EV)",
        value=f"${ev_ab:,.1f}K",
        help=f"Expected value if you test A first ({cost_label_a} / {prob_label_a} option), then B only if needed. Values in $K.",
    )

    # Strategy B → A EV
    diff = round(ev_ba - ev_ab, 2)  # numeric
    col2.metric(
        label="Strategy B → A Expected Value (EV)",
        value=f"${ev_ba:,.1f}K",
        delta=diff,
        delta_color="normal",
        help=f"Expected value if you test B first ({cost_label_b} / {prob_label_b} option), then A only if needed. Values in $K.",
    )

    if ev_ba > ev_ab:
        st.success("✅ **Recommendation: Test Solution B First**.")
    elif ev_ba < ev_ab:
        st.success("✅ **Recommendation: Test Solution A First**.")

    else:
        st.success("✅ **Recommendation: Test Either Solutions First**.")

    st.subheader("Bayesian-Rational Path Breakdown")

    c1, c2 = st.columns(2)

    with c1:
        st.markdown('<div class="scenario-box strategy-a">A → B Strategy</div>', unsafe_allow_html=True)

        # Path 1: A succeeds
        path1_result = path1_ab[0] * path1_ab[1]
        st.markdown(
            f"<b>Path 1 (A succeeds):</b> `{path1_ab[0]:.1%} × ${path1_ab[1]:,.0f}K = ${path1_result:,.1f}K` <br>"
            f"<small>P(A) × (Reward - Cost_A)</small>",
            unsafe_allow_html=True
        )

        # Stopping decision
        st.markdown("---")
        st.markdown(f"<b>If A fails:</b> EV of testing B = `${cont_ev_b:,.1f}K`", unsafe_allow_html=True)
        
        if stop_b:
            st.markdown(
                '<div class="stop-box"><b>🛑 STOP</b><br>'
                'Testing B would destroy value. Optimal action: abandon search.</div>',
                unsafe_allow_html=True
            )
            st.markdown(
                f"<b>Path 2 (Stop after A fails):</b> `{pathf_ab[0]:.1%} × ${pathf_ab[1]:,.0f}K = ${pathf_ab[0] * pathf_ab[1]:,.1f}K` <br>"
                f"<small>(1 - P(A)) × (-Cost_A)</small>",
                unsafe_allow_html=True
            )
        else:
            st.markdown(
                '<div class="continue-box"><b>✓ CONTINUE</b><br>'
                'Testing B still has positive expected value.</div>',
                unsafe_allow_html=True
            )
            
            # Path 2: A fails, B succeeds
            path2_result = path2_ab[0] * path2_ab[1]
            if use_bayes:
                st.markdown(
                    f"<b>Path 2 (A fails, B succeeds):</b> `{path2_ab[0]:.1%} × ${path2_ab[1]:,.0f}K = ${path2_result:,.1f}K` <br>"
                    f"<small>(1 - P(A)) × P(B | A fails) × (Reward - Cost_A - Cost_B)</small>",
                    unsafe_allow_html=True
                )
            else:
                st.markdown(
                    f"<b>Path 2 (A fails, B succeeds):</b> `{path2_ab[0]:.1%} × ${path2_ab[1]:,.0f}K = ${path2_result:,.1f}K` <br>"
                    f"<small>(1 - P(A)) × P(B) × (Reward - Cost_A - Cost_B)</small>",
                    unsafe_allow_html=True
                )

            # Path 3: Both fail
            pathf_result = pathf_ab[0] * pathf_ab[1]
            if use_bayes:
                st.markdown(
                    f"<b>Path 3 (Both fail):</b> `{pathf_ab[0]:.1%} × ${pathf_ab[1]:,.0f}K = ${pathf_result:,.1f}K` <br>"
                    f"<small>(1 - P(A)) × (1 - P(B | A fails)) × (-Cost_A - Cost_B)</small>",
                    unsafe_allow_html=True
                )
            else:
                st.markdown(
                    f"<b>Path 3 (Both fail):</b> `{pathf_ab[0]:.1%} × ${pathf_ab[1]:,.0f}K = ${pathf_result:,.1f}K` <br>"
                    f"<small>(1 - P(A)) × (1 - P(B)) × (-Cost_A - Cost_B)</small>",
                    unsafe_allow_html=True
                )

    with c2:
        st.markdown('<div class="scenario-box strategy-b">B → A Strategy</div>', unsafe_allow_html=True)

        # Path 1: B succeeds
        path1_result_ba = path1_ba[0] * path1_ba[1]
        st.markdown(
            f"<b>Path 1 (B succeeds):</b> `{path1_ba[0]:.1%} × ${path1_ba[1]:,.0f}K = ${path1_result_ba:,.1f}K` <br>"
            f"<small>P(B) × (Reward - Cost_B)</small>",
            unsafe_allow_html=True
        )

        # Stopping decision
        st.markdown("---")
        st.markdown(f"<b>If B fails:</b> EV of testing A = ${cont_ev_a:,.1f}K", unsafe_allow_html=True)
        
        if stop_a:
            st.markdown(
                '<div class="stop-box"><b>🛑 STOP</b><br>'
                'Testing A would destroy value. Optimal action: abandon search.</div>',
                unsafe_allow_html=True
            )
            st.markdown(
                f"<b>Path 2 (Stop after B fails):</b> `{pathf_ba[0]:.1%} × ${pathf_ba[1]:,.0f}K = ${pathf_ba[0] * pathf_ba[1]:,.1f}K` <br>"
                f"<small>(1 - P(B)) × (-Cost_B)</small>",
                unsafe_allow_html=True
            )
        else:
            st.markdown(
                '<div class="continue-box"><b>✓ CONTINUE</b><br>'
                'Testing A still has positive expected value.</div>',
                unsafe_allow_html=True
            )
            
            # Path 2: B fails, A succeeds
            path2_result_ba = path2_ba[0] * path2_ba[1]
            if use_bayes:
                st.markdown(
                    f"<b>Path 2 (B fails, A succeeds):</b> `{path2_ba[0]:.1%} × ${path2_ba[1]:,.0f}K = ${path2_result_ba:,.1f}K` <br>"
                    f"<small>(1 - P(B)) × P(A | B fails) × (Reward - Cost_B - Cost_A)</small>",
                    unsafe_allow_html=True
                )
            else:
                st.markdown(
                    f"<b>Path 2 (B fails, A succeeds):</b> `{path2_ba[0]:.1%} × ${path2_ba[1]:,.0f}K = ${path2_result_ba:,.1f}K` <br>"
                    f"<small>(1 - P(B)) × P(A) × (Reward - Cost_B - Cost_A)</small>",
                    unsafe_allow_html=True
                )

            # Path 3: Both fail
            pathf_result_ba = pathf_ba[0] * pathf_ba[1]
            if use_bayes:
                st.markdown(
                    f"<b>Path 3 (Both fail):</b> `{pathf_ba[0]:.1%} × ${pathf_ba[1]:,.0f}K = ${pathf_result_ba:,.1f}K` <br>"
                    f"<small>(1 - P(B)) × (1 - P(A | B fails)) × (-Cost_B - Cost_A)</small>",
                    unsafe_allow_html=True
                )
            else:
                st.markdown(
                    f"<b>Path 3 (Both fail):</b> `{pathf_ba[0]:.1%} × ${pathf_ba[1]:,.0f}K = ${pathf_result_ba:,.1f}K` <br>"
                    f"<small>(1 - P(B)) × (1 - P(A)) × (-Cost_B - Cost_A)</small>",
                    unsafe_allow_html=True
                )

# ============================================================
# TAB 2 — INFORMATION EFFICIENCY
# ============================================================

with tab2:
    st.subheader("Information Gain per Dollar")
    st.latex(r"IG/\$ = \frac{P}{Cost}")

    c1, c2 = st.columns(2, border=True)
    c1.metric("Solution A IG/$", f"{ig_a:.5f}")
    c2.metric("Solution B IG/$", f"{ig_b:.5f}")

    if ig_b > ig_a:
        st.info(f"💡 Solution B yields **{ig_b / ig_a:.1f}×** more information per dollar.")
    else:
        st.info(f"💡 Solution A yields **{ig_a / ig_b:.1f}×** more information per dollar.")



st.divider()

st.caption(
    "Sequential expected-value analysis with optimal stopping and conditional dependence modeling."
)

st.markdown(
  attribution,
    unsafe_allow_html=True
)
