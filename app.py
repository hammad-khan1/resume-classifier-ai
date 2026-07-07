"""
Resume Classifier - Streamlit App

Run with:  streamlit run app.py
"""

import io
import json
import datetime
import streamlit as st
import pandas as pd

from src.parsers import parse_resume_file
from src.extractors import extract_all, highlight_keywords
from src.scorer import score_resume
from src.predict import get_classifier

# ---------------------------------------------------------------------------
# Page config + session state setup
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Resume Classifier AI",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

if "history" not in st.session_state:
    st.session_state.history = []

if "dark_mode" not in st.session_state:
    st.session_state.dark_mode = False


def inject_theme_css(dark: bool):
    if dark:
        st.markdown(
            """
            <style>
            .stApp { background-color: #0e1117; color: #f0f0f0; }
            .stMarkdown, .stText, p, span, label { color: #f0f0f0 !important; }
            div[data-testid="stMetricValue"] { color: #f0f0f0 !important; }
            </style>
            """,
            unsafe_allow_html=True,
        )
    # Light mode is Streamlit's default, so nothing extra needed there.


inject_theme_css(st.session_state.dark_mode)

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("📄 Resume Classifier")
    st.caption("AI-powered resume categorization")

    page = st.radio("Navigate", ["Classify Resume", "Prediction History", "About / Model Info"])

    st.divider()
    st.session_state.dark_mode = st.toggle("🌙 Dark Mode", value=st.session_state.dark_mode)

    st.divider()
    st.caption(f"Predictions this session: {len(st.session_state.history)}")


# ---------------------------------------------------------------------------
# Helper: run the full analysis pipeline on a piece of resume text
# ---------------------------------------------------------------------------
def analyze_resume(text: str, source_name: str):
    classifier = get_classifier()
    top_predictions = classifier.predict_top_k(text, k=3)
    details = extract_all(text)
    quality = score_resume(text)

    result = {
        "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "source": source_name,
        "predictions": top_predictions,
        "details": details,
        "quality": quality,
        "raw_text": text,
    }
    st.session_state.history.insert(0, result)
    return result


def render_result(result: dict):
    st.subheader("🎯 Prediction Results")

    top_cols = st.columns(3)
    for i, (category, confidence) in enumerate(result["predictions"]):
        with top_cols[i]:
            label = "🥇 Best Match" if i == 0 else f"#{i + 1}"
            st.metric(label=f"{label}: {category}", value=f"{confidence:.1f}%")

    st.divider()

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("📋 Extracted Information")
        d = result["details"]
        st.write(f"**Email:** {d['email']}")
        st.write(f"**Phone:** {d['phone']}")
        st.write(f"**Experience:** {d['experience']}")

        st.write("**Skills detected:**")
        if d["skills"]:
            st.write(", ".join(f"`{s}`" for s in d["skills"]))
        else:
            st.write("_No recognized skills found_")

        st.write("**Education mentions:**")
        for line in d["education"][:5]:
            st.write(f"- {line}")

    with col2:
        st.subheader("⭐ Resume Quality Score")
        q = result["quality"]
        st.metric("Overall Score", f"{q['score']} / 100", delta=q["verdict"])
        for category_name, points in q["breakdown"].items():
            st.progress(min(points, 25) / 25 if points <= 25 else 1.0, text=f"{category_name}: {points} pts")

    st.divider()

    with st.expander("🔍 Resume Preview (keywords highlighted)"):
        highlighted = highlight_keywords(result["raw_text"], result["details"]["skills"])
        st.markdown(highlighted)

    # Download results as JSON
    download_payload = {
        "timestamp": result["timestamp"],
        "source": result["source"],
        "predictions": result["predictions"],
        "extracted_details": result["details"],
        "quality_score": result["quality"],
    }
    st.download_button(
        "⬇️ Download Results (JSON)",
        data=json.dumps(download_payload, indent=2, default=str),
        file_name=f"resume_analysis_{result['timestamp'].replace(':', '-').replace(' ', '_')}.json",
        mime="application/json",
    )


# ---------------------------------------------------------------------------
# Page: Classify Resume
# ---------------------------------------------------------------------------
if page == "Classify Resume":
    st.title("📄 Resume Classifier")
    st.write("Upload a resume or paste text below to predict its job category, extract key details, and get a quality score.")

    input_mode = st.radio("Input method", ["Upload File", "Paste Text"], horizontal=True)

    resume_text = None
    source_name = None

    if input_mode == "Upload File":
        uploaded_file = st.file_uploader(
            "Drag and drop or browse a resume file",
            type=["pdf", "docx", "txt", "csv"],
            help="Supported formats: PDF, DOCX, TXT, CSV",
        )
        if uploaded_file is not None:
            try:
                resume_text = parse_resume_file(uploaded_file)
                source_name = uploaded_file.name
                if not resume_text.strip():
                    st.warning("Couldn't extract any text from this file. It might be a scanned/image-based PDF.")
                    resume_text = None
            except Exception as e:
                st.error(f"Error reading file: {e}")

    else:
        pasted = st.text_area("Paste resume text here", height=300)
        if pasted.strip():
            resume_text = pasted
            source_name = "Pasted Text"

    if resume_text:
        if st.button("🔮 Classify Resume", type="primary"):
            with st.spinner("Analyzing resume..."):
                result = analyze_resume(resume_text, source_name)
            render_result(result)

# ---------------------------------------------------------------------------
# Page: Prediction History
# ---------------------------------------------------------------------------
elif page == "Prediction History":
    st.title("🕑 Prediction History")

    if not st.session_state.history:
        st.info("No predictions yet this session. Go classify a resume!")
    else:
        if st.button("🗑️ Clear History"):
            st.session_state.history = []
            st.rerun()

        for i, result in enumerate(st.session_state.history):
            top_cat, top_conf = result["predictions"][0]
            with st.expander(
                f"{result['timestamp']}  тАФ  {result['source']}  тАФ  **{top_cat}** ({top_conf:.1f}%)"
            ):
                render_result(result)

# ---------------------------------------------------------------------------
# Page: About / Model Info
# ---------------------------------------------------------------------------
else:
    st.title("ℹ️ About This Project")
    st.write(
        """
        This is a resume classification system that predicts the most likely
        job category for a resume using a machine learning model trained on
        the Kaggle Resume Dataset (~2,400 resumes across 24 categories).
        """
    )

    try:
        classifier = get_classifier()
        meta = classifier.get_metadata()

        st.subheader("🏆 Selected Model")
        col1, col2, col3 = st.columns(3)
        col1.metric("Feature Type", meta["feature_type"])
        col2.metric("Model", meta["model_name"])
        col3.metric("F1 Score", f"{meta['f1_score']:.3f}")

        st.subheader("📊 Full Model Comparison")
        comp_df = pd.DataFrame(meta["comparison_table"])
        comp_df = comp_df.sort_values("f1_score", ascending=False).reset_index(drop=True)
        st.dataframe(comp_df, use_container_width=True)

        st.subheader("📂 Categories the Model Recognizes")
        st.write(", ".join(meta["categories"]))

    except FileNotFoundError:
        st.warning(
            "No trained model found yet. Run `python -m src.train` first to train and save a model."
        )

    st.subheader("🛠️ How it Works")
    st.write(
        """
        1. **Preprocessing** тАФ resume text is cleaned (lowercased, URLs/emails stripped).
        2. **Feature Extraction** тАФ text is converted into numeric features using
           either TF-IDF or sentence embeddings (whichever performed best during training).
        3. **Classification** тАФ several models (Logistic Regression, Naive Bayes,
           Random Forest, SVM, KNN, XGBoost, Decision Tree) were trained and compared;
           the best performing combination is used for predictions here.
        4. **Extraction & Scoring** тАФ regex/keyword-based extraction pulls out skills,
           contact info, education, and experience mentions, plus a heuristic quality score.
        """
    )
