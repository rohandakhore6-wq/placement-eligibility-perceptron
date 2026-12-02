import numpy as np
import streamlit as st
from model_app import build_perceptron_model, predict_candidate

st.set_page_config(
    page_title="CGPA & Resume Perceptron",
    page_icon="⚡",
    layout="centered",
)

st.markdown(
    """
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;700&family=IBM+Plex+Mono:wght@400;600&display=swap');

        .stApp {
            background: radial-gradient(circle at top left, #fff7ed 0%, #f8fafc 55%, #eef2ff 100%);
            font-family: 'Space Grotesk', sans-serif;
        }
        .hero-card {
            background: #0f172a;
            color: #f8fafc;
            padding: 1.6rem 1.8rem;
            border-radius: 18px;
            border-left: 6px solid #f59e0b;
            margin-bottom: 1.25rem;
            box-shadow: 0 12px 28px rgba(15, 23, 42, 0.12);
        }
        .hero-tag {
            font-family: 'IBM Plex Mono', monospace;
            font-size: 0.75rem;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: #fbbf24;
            margin-bottom: 0.35rem;
        }
        .hero-title {
            font-size: 1.65rem;
            font-weight: 700;
            margin: 0;
            line-height: 1.2;
        }
        .hero-sub {
            color: #cbd5e1;
            font-size: 0.92rem;
            margin-top: 0.45rem;
            margin-bottom: 0;
        }
        .result-box {
            background: #ffffff;
            border: 1.5px solid #e2e8f0;
            border-radius: 16px;
            padding: 1.3rem 1.5rem;
            margin-top: 1rem;
            box-shadow: 0 6px 18px rgba(15, 23, 42, 0.05);
        }
        .metric-mono {
            font-family: 'IBM Plex Mono', monospace;
            font-size: 0.9rem;
            color: #334155;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hero-card">
        <div class="hero-tag">Perceptron Classifier · sklearn 1.6.1</div>
        <h1 class="hero-title">CGPA & Resume Score Evaluator</h1>
        <p class="hero-sub">Linear decision boundary inference using <code>cgpa</code> and <code>resume_score</code>.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

model = build_perceptron_model()

col1, col2 = st.columns(2)
with col1:
    cgpa = st.number_input(
        "CGPA (0.0 – 10.0)",
        min_value=0.0,
        max_value=10.0,
        value=8.2,
        step=0.1,
    )
with col2:
    resume_score = st.number_input(
        "Resume Score (0 – 100)",
        min_value=0.0,
        max_value=100.0,
        value=75.0,
        step=1.0,
    )

if st.button("Run Perceptron Inference", type="primary", use_container_width=True):
    out = predict_candidate(model, cgpa=cgpa, resume_score=resume_score)
    label_text = "Class 1 (Positive / Selected)" if out["prediction"] == 1 else "Class 0 (Negative / Not Selected)"
    badge_color = "#15803d" if out["prediction"] == 1 else "#b91c1c"

    st.markdown(
        f"""
        <div class="result-box">
            <div style="font-size: 1.15rem; font-weight: 700; color: {badge_color};">
                {label_text}
            </div>
            <div class="metric-mono" style="margin-top: 0.5rem;">
                Predicted Class: {out["prediction"]} &nbsp;|&nbsp; Raw Margin (w·x + b): {out["decision_score"]}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
