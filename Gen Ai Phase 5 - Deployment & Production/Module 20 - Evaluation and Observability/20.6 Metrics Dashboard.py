# 20.6 Metrics Dashboard
# Run with: streamlit run "20.6 Metrics Dashboard.py"
import random
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field

import pandas as pd
import streamlit as st

st.set_page_config(page_title="GenAI Metrics", page_icon="📊", layout="wide")
st.title("📊 GenAI System Metrics")


@dataclass
class MetricsStore:
    latencies: deque = field(default_factory=lambda: deque(maxlen=500))
    token_costs: deque = field(default_factory=lambda: deque(maxlen=500))
    eval_scores: dict = field(default_factory=lambda: defaultdict(list))
    request_count: int = 0
    error_count: int = 0


@st.cache_resource
def get_metrics() -> MetricsStore:
    store = MetricsStore()
    rng = random.Random(42)
    for _ in range(200):
        store.latencies.append(max(50.0, rng.gauss(450, 80)))
        store.token_costs.append(max(0.0001, rng.gauss(0.004, 0.001)))
        store.eval_scores["faithfulness"].append(min(1.0, max(0.0, rng.gauss(0.85, 0.08))))
        store.eval_scores["answer_relevance"].append(
            min(1.0, max(0.0, rng.gauss(0.88, 0.06)))
        )
        store.eval_scores["hallucination"].append(min(1.0, max(0.0, rng.gauss(0.92, 0.05))))
    store.request_count = 1420
    store.error_count = 12
    return store


metrics = get_metrics()

# ── KPI row ───────────────────────────────────────────────────────────────────
k1, k2, k3, k4 = st.columns(4)
latencies = list(metrics.latencies)
costs = list(metrics.token_costs)

k1.metric("Total Requests", f"{metrics.request_count:,}")
k2.metric("Error Rate", f"{metrics.error_count / max(metrics.request_count, 1):.1%}")
k3.metric("Avg Latency", f"{sum(latencies) / len(latencies):.0f}ms")
k4.metric("Avg Cost/Request", f"${sum(costs) / len(costs):.5f}")

st.divider()

# ── Latency distribution & Eval scores ────────────────────────────────────────
col_lat, col_eval = st.columns(2)

with col_lat:
    st.subheader("Latency Distribution (ms)")
    sorted_lat = sorted(latencies)
    n = len(sorted_lat)
    st.write(
        f"P50: **{sorted_lat[n // 2]:.0f}ms** | "
        f"P95: **{sorted_lat[int(n * 0.95)]:.0f}ms** | "
        f"P99: **{sorted_lat[int(n * 0.99)]:.0f}ms**"
    )
    lat_df = (
        pd.DataFrame({"latency_ms": sorted_lat})
        .assign(bucket=lambda df: (df["latency_ms"] // 50) * 50)
        .groupby("bucket")
        .size()
    )
    st.bar_chart(lat_df)

with col_eval:
    st.subheader("Evaluation Scores (LLM-as-judge)")
    for metric, values in metrics.eval_scores.items():
        avg = sum(values) / len(values)
        colour = "🟢" if avg >= 0.8 else "🟡" if avg >= 0.6 else "🔴"
        st.progress(avg, text=f"{colour} {metric}: {avg:.3f}")

st.divider()

# ── Cost over time ────────────────────────────────────────────────────────────
st.subheader("Cost per Request (rolling)")
cost_df = pd.DataFrame({"cost_usd": costs}).rolling(20).mean().dropna()
st.line_chart(cost_df)

if st.button("Refresh metrics"):
    st.rerun()
st.caption(f"Last updated: {time.strftime('%H:%M:%S')}")
