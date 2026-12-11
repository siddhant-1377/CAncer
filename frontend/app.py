"""Streamlit UI. It holds NO model code: every prediction is an HTTP call to the FastAPI backend.
Run:  streamlit run frontend/app.py
"""
import base64
import os

import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")
TIMEOUT = 60

st.set_page_config(page_title="Breast Cancer Detection", page_icon="🔬", layout="wide")
st.title("🔬 Breast Cancer Detection")
st.warning("Educational project only. Not a medical device and not a substitute for professional diagnosis.")


@st.cache_data(ttl=60)
def fetch_features():
    r = requests.get(f"{API_URL}/features", timeout=TIMEOUT)
    r.raise_for_status()
    return r.json()


def radar_chart(values: dict, stats: dict):
    """Radar of the 10 'mean' features, each scaled 0-1 against the dataset min/max."""
    names = [n for n in values if n.startswith("mean ")]
    scaled = [(values[n] - stats[n]["min"]) / (stats[n]["max"] - stats[n]["min"] + 1e-9) for n in names]
    fig = go.Figure(go.Scatterpolar(r=scaled + scaled[:1], theta=names + names[:1], fill="toself"))
    fig.update_layout(polar=dict(radialaxis=dict(range=[0, 1])), showlegend=False, height=420)
    return fig


try:
    health = requests.get(f"{API_URL}/health", timeout=10).json()
except requests.RequestException:
    st.error(f"Cannot reach the API at {API_URL}. Start it with: uvicorn backend.main:app --reload")
    st.stop()

tab_clinical, tab_image, tab_history = st.tabs(["🧪 Clinical features", "🖼️ Image analysis", "🕘 History"])

# ------------------------------------------------------------------ clinical
with tab_clinical:
    info = fetch_features()
    stats = info["stats"]
    values = {}
    # Wisconsin feature names look like "mean radius", "radius error", "worst radius".
    groups = [
        ("Mean values", lambda n: n.startswith("mean ")),
        ("Standard error", lambda n: n.endswith(" error")),
        ("Worst values", lambda n: n.startswith("worst ")),
    ]
    for title, belongs in groups:
        with st.expander(title, expanded=title == "Mean values"):
            cols = st.columns(2)
            for i, name in enumerate(n for n in info["names"] if belongs(n)):
                s_ = stats[name]
                values[name] = cols[i % 2].slider(
                    name, min_value=s_["min"], max_value=s_["max"], value=s_["mean"], format="%.4f", key=f"f_{name}"
                )

    if st.button("Predict", type="primary", key="predict_tabular"):
        r = requests.post(f"{API_URL}/predict/tabular", json={"features": values}, timeout=TIMEOUT)
        if r.ok:
            res = r.json()
            left, right = st.columns(2)
            with left:
                (st.error if res["prediction"] == "Malignant" else st.success)(f"Prediction: **{res['prediction']}**")
                st.progress(res["probability_malignant"], text=f"P(malignant) = {res['probability_malignant']:.1%}")
                st.caption("Top features driving this prediction (positive = toward malignant)")
                st.dataframe(pd.DataFrame(res["top_contributors"]), hide_index=True)
            with right:
                st.plotly_chart(radar_chart(values, stats), use_container_width=True)
        else:
            st.error(r.json().get("detail", r.text))

# --------------------------------------------------------------------- image
with tab_image:
    if not health["image_loaded"]:
        st.info(f"Image model not available yet: {health['image_message']}")
    upload = st.file_uploader("Upload a PNG or JPEG", type=["png", "jpg", "jpeg"])
    if upload and st.button("Analyze image", type="primary", key="predict_image"):
        files = {"file": (upload.name, upload.getvalue(), upload.type)}
        r = requests.post(f"{API_URL}/predict/image", files=files, timeout=TIMEOUT)
        if r.ok:
            res = r.json()
            c1, c2 = st.columns(2)
            c1.image(upload, caption="Uploaded image", use_container_width=True)
            if res["heatmap_png_base64"]:
                c2.image(base64.b64decode(res["heatmap_png_base64"]), caption="Grad-CAM: regions that drove the result", use_container_width=True)
            st.subheader(f"{res['prediction']}  ({res['confidence']:.1%})")
            if res["uncertain"]:
                st.warning("Low confidence. The image may be outside what the model was trained on.")
            st.bar_chart(pd.Series(res["probabilities"]))
        else:
            st.error(r.json().get("detail", r.text))

# ------------------------------------------------------------------- history
with tab_history:
    if st.button("Refresh", key="refresh_history"):
        st.cache_data.clear()
    rows = requests.get(f"{API_URL}/history", timeout=TIMEOUT).json()
    if rows:
        st.dataframe(pd.DataFrame(rows).drop(columns=["details"], errors="ignore"), hide_index=True)
    else:
        st.caption("No predictions yet.")
