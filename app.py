"""
Confidence Router — Streamlit Dashboard

Real-time visualization of confidence scoring and routing decisions.
"""

import streamlit as st
import json
import os
import sys
import random

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.core.router import ConfidenceRouter, RoutingDecision


# Sample outputs with varying confidence levels
SAMPLE_OUTPUTS = [
    {
        "label": "High Confidence — Medical Fact",
        "text": "The human heart specifically beats approximately 100,000 times per day. This is a well-established medical fact confirmed by extensive cardiovascular research. The average resting heart rate for adults is precisely 60-100 beats per minute.",
        "context": "Medical knowledge query",
    },
    {
        "label": "Medium Confidence — Analysis",
        "text": "It seems that the market might experience some volatility in the coming months. Perhaps the interest rate changes could affect growth, though it appears that different sectors may or may not respond uniformly. I think technology stocks could potentially outperform.",
        "context": "Financial analysis query",
    },
    {
        "label": "Low Confidence — Speculation",
        "text": "Maybe possibly the patient could have something related to that condition, but I'm not sure. It might be this or maybe that. Hard to say without more tests, potentially it could be several things, possibly uncertain.",
        "context": "Clinical decision query",
    },
    {
        "label": "Very High Confidence — Calculation",
        "text": "The compound interest on a principal of ₹10,00,000 at 10.5% per annum for 3 years is exactly ₹3,44,086.25. This is calculated using the formula A = P(1 + r/n)^(nt), specifically yielding the verified amount.",
        "context": "Financial calculation",
    },
]


def main():
    st.set_page_config(page_title="Confidence Router", page_icon="🔀", layout="wide")

    st.markdown("""
    <style>
        .main-header {
            font-size: 2.5rem; font-weight: 700;
            background: linear-gradient(135deg, #8b5cf6 0%, #6366f1 100%);
            -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        }
        .route-pass { background: #f0fdf4; border-left: 4px solid #22c55e; padding: 1rem; border-radius: 0 8px 8px 0; margin: 0.5rem 0; }
        .route-review { background: #fffbeb; border-left: 4px solid #f59e0b; padding: 1rem; border-radius: 0 8px 8px 0; margin: 0.5rem 0; }
        .route-fallback { background: #fef2f2; border-left: 4px solid #ef4444; padding: 1rem; border-radius: 0 8px 8px 0; margin: 0.5rem 0; }
        .route-reject { background: #1e293b; color: #f1f5f9; border-left: 4px solid #dc2626; padding: 1rem; border-radius: 0 8px 8px 0; margin: 0.5rem 0; }
    </style>
    """, unsafe_allow_html=True)

    st.markdown('<h1 class="main-header">🔀 Confidence Router</h1>', unsafe_allow_html=True)
    st.markdown("**LLM Output Confidence Scoring & Routing Middleware** — Not all outputs deserve the same trust.")

    # Sidebar config
    with st.sidebar:
        st.markdown("### ⚙️ Router Configuration")
        high_thresh = st.slider("High Confidence Threshold", 0.5, 1.0, 0.8, 0.05)
        low_thresh = st.slider("Low Confidence Threshold", 0.1, 0.8, 0.5, 0.05)
        entropy_weight = st.slider("Entropy Weight", 0.0, 1.0, 0.4, 0.1)
        consistency_weight = 1.0 - entropy_weight
        st.caption(f"Consistency Weight: {consistency_weight:.1f}")

        st.divider()
        st.markdown("### 🧠 About")
        st.markdown("""
        **Built by [Gowtham Bhaskar Teki](https://github.com/tekigowtham2204)**

        _Extracted from the guardrail architecture in FinSense AI and CareNote AI._
        """)

    router = ConfidenceRouter(
        high_threshold=high_thresh,
        low_threshold=low_thresh,
        entropy_weight=entropy_weight,
        consistency_weight=consistency_weight,
        enable_consistency=False,  # Single-sample mode for demo
    )

    tab1, tab2, tab3 = st.tabs(["🔍 Route a Sample", "✏️ Custom Input", "📊 Architecture"])

    with tab1:
        st.markdown("### Test with Pre-built Samples")
        st.markdown("Each sample has a different confidence profile. See how the router scores and routes them.")

        if st.button("🔄 Route All Samples", type="primary"):
            router.clear_log()
            for sample in SAMPLE_OUTPUTS:
                result = router.route(sample["text"])

                decision_emoji = {
                    RoutingDecision.PASS_THROUGH: "✅",
                    RoutingDecision.HUMAN_REVIEW: "🟡",
                    RoutingDecision.FALLBACK: "🔴",
                    RoutingDecision.REJECT: "⛔",
                }

                css_class = {
                    RoutingDecision.PASS_THROUGH: "route-pass",
                    RoutingDecision.HUMAN_REVIEW: "route-review",
                    RoutingDecision.FALLBACK: "route-fallback",
                    RoutingDecision.REJECT: "route-reject",
                }.get(result.decision, "route-review")

                st.markdown(f"#### {decision_emoji[result.decision]} {sample['label']}")
                st.markdown(f'<div class="{css_class}">', unsafe_allow_html=True)

                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Composite Score", f"{result.confidence.composite_score:.2f}")
                with col2:
                    st.metric("Entropy Score", f"{result.confidence.entropy_score:.2f}")
                with col3:
                    st.metric("Decision", result.decision.value.replace("_", " ").title())

                st.markdown(f"**Reason:** {result.reason}")
                with st.expander("View output text"):
                    st.text(sample["text"][:300])
                st.markdown("</div>", unsafe_allow_html=True)

            # Stats
            stats = router.get_routing_stats()
            st.markdown("### 📊 Routing Summary")
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("✅ Pass-through", stats.get("pass_through", 0))
            with col2:
                st.metric("🟡 Human Review", stats.get("human_review", 0))
            with col3:
                st.metric("🔴 Fallback", stats.get("fallback", 0))
            with col4:
                st.metric("Avg Confidence", f"{stats.get('avg_confidence', 0):.2f}")

    with tab2:
        st.markdown("### Route Custom LLM Output")
        custom_text = st.text_area(
            "Paste any LLM output to score and route:",
            placeholder="Paste an LLM response here to see how the confidence router would handle it...",
            height=200,
        )

        if st.button("🔀 Route This Output") and custom_text:
            result = router.route(custom_text)
            decision_emoji = {
                RoutingDecision.PASS_THROUGH: "✅ PASS THROUGH",
                RoutingDecision.HUMAN_REVIEW: "🟡 HUMAN REVIEW",
                RoutingDecision.FALLBACK: "🔴 FALLBACK",
                RoutingDecision.REJECT: "⛔ REJECT",
            }

            st.markdown(f"### Decision: {decision_emoji[result.decision]}")
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Composite Score", f"{result.confidence.composite_score:.2f}")
            with col2:
                st.metric("Entropy Score", f"{result.confidence.entropy_score:.2f}")
            with col3:
                st.metric("Confidence Level", result.confidence.confidence_level)
            st.info(f"**Reason:** {result.reason}")

    with tab3:
        st.markdown("### 🏗️ How Confidence Routing Works")
        st.markdown("""
        ```
                      ┌─────────────┐
                      │  LLM Output  │
                      └──────┬──────┘
                             │
                      ┌──────▼──────┐
                      │  Confidence  │
                      │  Scorer      │
                      │  (Entropy +  │
                      │  Consistency) │
                      └──────┬──────┘
                             │
                 ┌───────────┼───────────┐
                 │           │           │
            ┌────▼────┐ ┌────▼────┐ ┌────▼────┐
            │  HIGH   │ │ MEDIUM  │ │  LOW    │
            │  ≥0.8   │ │ 0.5-0.8 │ │  <0.5   │
            │ Pass ✅ │ │ Review 🟡│ │ Fallback│
            └─────────┘ └─────────┘ └─────────┘
        ```

        **Entropy Scoring:** Analyzes linguistic uncertainty markers in the output.
        Words like "maybe," "perhaps," "uncertain" lower confidence. Words like
        "specifically," "confirmed," "exactly" increase it.

        **Self-Consistency:** Generate the same query N times with high temperature.
        If answers are consistent, confidence goes up. If they diverge, it goes down.

        **Composite Score:** Weighted combination of entropy and consistency.
        Configurable via the sidebar sliders.
        """)


if __name__ == "__main__":
    main()
