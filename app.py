import streamlit as st
import time
from src.pipeline import create_pipeline

# -----------------------------
# Page Config
# -----------------------------

st.set_page_config(page_title="BIS Recommendation Engine", layout="centered")

# -----------------------------
# Load & Pre-warm ALL 3 pipelines at startup (runs once, cached forever)
# -----------------------------

@st.cache_resource
def load_all_pipelines():
    pipelines = {}
    pipelines["faiss"]  = create_pipeline()
    pipelines["hybrid"] = create_pipeline(use_hybrid=True)
    pipelines["expand"] = create_pipeline(use_expansion=True)

    # Pre-warm all 3 modes with a dummy query so first real query is instant
    dummy = "cement standard"
    pipelines["faiss"].run(dummy)
    pipelines["hybrid"].run(dummy)
    pipelines["expand"].run(dummy)

    return pipelines

with st.spinner("⏳ Loading BIS engine... please wait (one time only)"):
    pipelines = load_all_pipelines()

# -----------------------------
# Title
# -----------------------------

st.title("🏗️ BIS Standards Recommendation Engine")
st.write("Enter a product description to get relevant BIS standards with real explanations.")

# -----------------------------
# Input
# -----------------------------

query = st.text_area("Product Description")

mode = st.selectbox("Select Mode", ["faiss", "hybrid", "expand"])

# -----------------------------
# Reason Extraction
# -----------------------------

def extract_reason(text):
    text = text or ""
    sentences = text.replace("\n", " ").split(".")
    keywords = ["cement", "concrete", "slag", "aggregate", "steel", "block", "pipe"]

    for s in sentences:
        if any(word in s.lower() for word in keywords):
            return s.strip()

    if sentences:
        return sentences[0].strip()

    return "Relevant BIS standard"

# -----------------------------
# Button Action
# -----------------------------

if st.button("Get BIS Standards"):
    if not query.strip():
        st.warning("Please enter a product description.")
    else:
        with st.spinner("Processing..."):
            start = time.time()

            try:
                pipeline = pipelines[mode]  # already loaded and warmed — instant
                out = pipeline.run(query)
                results = out["details"]

            except Exception as e:
                st.error(f"Retrieval error: {e}")
                results = []

            latency = round(time.time() - start, 4)

        st.success("Results")

        # -----------------------------
        # Display Results
        # -----------------------------
        if not results:
            st.error("No results found. Please try a different query.")
        else:
            for i, item in enumerate(results[:5], 1):
                is_code = item.get("is_code", "Unknown Standard")
                content = item.get("content", "")

                st.subheader(f"{i}. {is_code}")

                reason = extract_reason(content)
                st.caption(reason)

        # -----------------------------
        # Footer Info
        # -----------------------------
        st.markdown("---")
        st.write(f"⏱️ Latency: {latency} seconds")
        st.write(f"⚙️ Mode: {mode}")