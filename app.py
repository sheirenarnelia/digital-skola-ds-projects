import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(
    page_title="Sheiren Arnelia | Data Science Portfolio",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

ROOT_DIR = Path(__file__).parent

PROJECTS = {
    "Conqueror Project I — Customer Churn Analysis": {
        "folder": "conqueror-project-1",
        "notebook": "Conqueror_Project_I.ipynb",
        "category": "Classification & EDA",
        "tools": ["Python", "Pandas", "Scikit-Learn", "Matplotlib", "Seaborn"],
        "summary": (
            "End-to-end customer churn analysis covering missing-value & duplicate checks, "
            "target distribution analysis, binary/categorical encoding, and churn-rate insights "
            "across key customer segments."
        ),
        "highlights": [
            "Cleaned and validated customer dataset (missing values, duplicates, data types).",
            "Analyzed churn rate across contract type, tenure, and service features.",
            "Prepared encoded feature matrix ready for supervised classification.",
        ],
    },
    "Maestro Project — House Price Prediction": {
        "folder": "maestro-house-price",
        "notebook": "Maestro_House_Price_Prediction.ipynb",
        "category": "Regression & Feature Engineering",
        "tools": ["Python", "Pandas", "NumPy", "Scikit-Learn", "Seaborn"],
        "summary": (
            "Comprehensive housing price prediction workflow featuring numerical & categorical EDA, "
            "correlation heatmaps, train/test missing-data imputation, one-hot encoding, and "
            "regression modeling."
        ),
        "highlights": [
            "Performed correlation analysis to identify top numerical price drivers.",
            "Handled missing values consistently across both training and test splits.",
            "Engineered one-hot encoded categorical features for regression models.",
        ],
    },
    "Wrangler Project — Used Car Price Analysis": {
        "folder": "wrangler-used-car",
        "notebook": "Wrangler_Used_Car_Analysis.ipynb",
        "category": "Data Wrangling & EDA",
        "tools": ["Python", "Pandas", "NumPy", "Matplotlib"],
        "summary": (
            "Structured data wrangling and exploratory analysis on used car listings, including "
            "null/duplicate removal, data dictionary mapping, summary statistics, and pricing trends."
        ),
        "highlights": [
            "Built a clear data dictionary and audited schema/data types.",
            "Removed duplicate listings safely using `.copy()` best practices.",
            "Extracted pricing insights across vehicle attributes and unique categories.",
        ],
    },
    "Data Preprocessing Sandbox — NLP Text Pipeline": {
        "folder": "data-preprocessing-sandbox",
        "notebook": "Data_Preprocessing_Sandbox.ipynb",
        "category": "NLP & Feature Extraction",
        "tools": ["Python", "NLTK", "Scikit-Learn", "TF-IDF", "Word Embeddings"],
        "summary": (
            "Complete Natural Language Processing (NLP) preprocessing pipeline: case folding, "
            "punctuation/number removal, stopword removal, normalization, tokenization, lemmatization, "
            "BoW, TF-IDF, Word Embeddings, and model training."
        ),
        "highlights": [
            "Implemented a modular 7-step text cleaning & lemmatization pipeline.",
            "Compared Bag-of-Words (BoW), TF-IDF, and Word Embedding representations.",
            "Trained and evaluated a text classification model using TF-IDF features.",
        ],
    },
}


@st.cache_data
def load_notebook_preview(nb_path: Path, max_cells: int = 20):
    """Load markdown and code cells from a Jupyter notebook for preview."""
    if not nb_path.exists():
        return []
    with open(nb_path, "r", encoding="utf-8") as f:
        nb = json.load(f)
    cells = []
    for cell in nb.get("cells", [])[:max_cells]:
        ctype = cell.get("cell_type")
        source = "".join(cell.get("source", [])).strip()
        if source and ctype in ("markdown", "code"):
            cells.append({"type": ctype, "source": source})
    return cells


def render_overview():
    st.title("📊 Digital Skola — Data Science Portfolio")
    st.markdown(
        "**Author:** Sheiren Arnelia | **Program:** Digital Skola Data Science Bootcamp"
    )
    st.markdown(
        "Welcome to my interactive Data Science portfolio. This application showcases four "
        "end-to-end sandbox projects completed during the Digital Skola Data Science Bootcamp, "
        "covering **Data Wrangling**, **Exploratory Data Analysis (EDA)**, **NLP Text Preprocessing**, "
        "**Regression**, and **Classification**."
    )

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Projects", "4")
    col2.metric("Domains", "EDA, NLP, ML")
    col3.metric("Primary Stack", "Python / Sklearn")
    col4.metric("Deployment", "Streamlit Cloud")

    st.divider()
    st.subheader("🗂️ Project Portfolio")

    cols = st.columns(2)
    for idx, (title, info) in enumerate(PROJECTS.items()):
        with cols[idx % 2]:
            with st.container(border=True):
                st.markdown(f"### {title}")
                st.caption(f"Category: **{info['category']}**")
                st.write(info["summary"])
                st.markdown("**Tech Stack:** " + ", ".join(f"`{t}`" for t in info["tools"]))

    st.divider()
    st.subheader("🔗 Related Links & Live Dashboards")
    st.markdown(
        "- **Looker Studio BI Dashboard:** [Open Interactive Dashboard](https://datastudio.google.com/u/0/reporting/564ef88b-b2f5-4a44-a765-9e9e9c5c9abc/page/p_zwuslt4d9d)\n"
        "- **GitHub Repository:** [digital-skola-ds-projects](https://github.com/sheirenarnelia/digital-skola-ds-projects)\n"
        "- **HR Promotion Prediction API:** [hr-promotion-api](https://github.com/sheirenarnelia/hr-promotion-api)\n"
        "- **Portfolio Website:** [sheiren-portfolio](https://github.com/sheirenarnelia/sheiren-portfolio)"
    )


def render_project_explorer():
    st.title("🔍 Project Explorer")
    selected = st.selectbox("Select a project to inspect:", list(PROJECTS.keys()))
    info = PROJECTS[selected]
    nb_path = ROOT_DIR / info["folder"] / info["notebook"]

    st.markdown(f"**Category:** {info['category']}")
    st.write(info["summary"])

    st.markdown("**Key Highlights:**")
    for h in info["highlights"]:
        st.markdown(f"- {h}")

    st.markdown("**Tools & Libraries:** " + " · ".join(f"`{t}`" for t in info["tools"]))
    st.divider()

    st.subheader("📓 Notebook Preview")
    max_cells = st.slider("Number of cells to preview", 5, 40, 15, step=5)
    cells = load_notebook_preview(nb_path, max_cells=max_cells)

    if not cells:
        st.warning(f"Notebook not found at `{nb_path}`.")
        return

    for i, cell in enumerate(cells, start=1):
        if cell["type"] == "markdown":
            st.markdown(cell["source"])
        else:
            st.code(cell["source"], language="python")


def render_interactive_demos():
    st.title("🧪 Interactive Demos")
    st.markdown(
        "Try out interactive simulations inspired by the models and pipelines built in these projects."
    )

    tab1, tab2, tab3 = st.tabs(
        ["🏠 House Price Estimator", "💬 NLP Text Pipeline", "📉 Churn Risk Simulator"]
    )

    with tab1:
        st.subheader("House Price Estimator (Maestro Project)")
        c1, c2 = st.columns(2)
        with c1:
            sqft = st.slider("Living Area (sq ft)", 600, 4500, 1800, step=50)
            bedrooms = st.selectbox("Bedrooms", [1, 2, 3, 4, 5], index=2)
            bathrooms = st.selectbox("Bathrooms", [1, 2, 3, 4], index=1)
        with c2:
            quality = st.slider("Overall Quality (1–10)", 1, 10, 7)
            neighborhood = st.selectbox(
                "Neighborhood Tier", ["Standard", "Suburban", "Prime Urban"]
            )
            garage = st.checkbox("Includes 2-Car Garage", value=True)

        tier_bonus = {"Standard": 0, "Suburban": 35000, "Prime Urban": 85000}[neighborhood]
        estimated_price = (
            sqft * 135
            + bedrooms * 12000
            + bathrooms * 15000
            + quality * 18000
            + (20000 if garage else 0)
            + tier_bonus
        )

        st.success(f"### Estimated House Price: **${estimated_price:,.0f}**")

        breakdown = pd.DataFrame(
            {
                "Component": ["Living Area", "Bedrooms & Baths", "Quality Score", "Location & Garage"],
                "Contribution ($)": [
                    sqft * 135,
                    bedrooms * 12000 + bathrooms * 15000,
                    quality * 18000,
                    tier_bonus + (20000 if garage else 0),
                ],
            }
        )
        fig = px.bar(
            breakdown,
            x="Component",
            y="Contribution ($)",
            title="Price Contribution Breakdown",
            color="Component",
        )
        st.plotly_chart(fig, use_container_width=True)

    with tab2:
        st.subheader("NLP Text Preprocessing Sandbox")
        sample_text = st.text_area(
            "Enter text to preprocess:",
            "Data Science at Digital Skola is AMAZING! In 2026, we built 4+ ML projects & deployed them.",
            height=100,
        )
        stopwords = {
            "is", "at", "in", "we", "and", "the", "a", "an", "of", "to", "for", "them"
        }

        case_folded = sample_text.lower()
        cleaned = re.sub(r"[^a-z\s]", "", case_folded)
        tokens = [t for t in cleaned.split() if t]
        no_stop = [t for t in tokens if t not in stopwords]

        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown("**1. Case Folding:**")
            st.code(case_folded)
            st.markdown("**2. Punctuation & Number Removal:**")
            st.code(cleaned)
        with col_b:
            st.markdown("**3. Tokenization:**")
            st.write(tokens)
            st.markdown("**4. Stopword Removal:**")
            st.write(no_stop)

    with tab3:
        st.subheader("Customer Churn Risk Simulator (Conqueror Project I)")
        c1, c2 = st.columns(2)
        with c1:
            tenure = st.slider("Tenure (Months)", 1, 72, 12)
            monthly_charge = st.slider("Monthly Charges ($)", 20, 120, 75)
        with c2:
            contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
            tech_support = st.selectbox("Tech Support", ["No", "Yes"])

        risk = 0.25
        if contract == "Month-to-month":
            risk += 0.30
        elif contract == "One year":
            risk += 0.10
        if tenure < 12:
            risk += 0.20
        elif tenure > 36:
            risk -= 0.15
        if monthly_charge > 80:
            risk += 0.15
        if tech_support == "No":
            risk += 0.10

        risk = float(np.clip(risk, 0.05, 0.95))
        st.metric("Estimated Churn Probability", f"{risk * 100:.1f}%")
        if risk >= 0.55:
            st.error("High Churn Risk — Recommend offering a 1-year contract discount or free tech support.")
        elif risk >= 0.35:
            st.warning("Moderate Churn Risk — Monitor engagement and send loyalty perks.")
        else:
            st.success("Low Churn Risk — Customer profile is stable.")


with st.sidebar:
    st.title("📌 Navigation")
    page = st.radio(
        "Go to",
        ["🏠 Portfolio Overview", "🔍 Project Explorer", "🧪 Interactive Demos"],
    )
    st.divider()
    st.caption("Built with Streamlit for Digital Skola Data Science Portfolio.")

if page == "🏠 Portfolio Overview":
    render_overview()
elif page == "🔍 Project Explorer":
    render_project_explorer()
else:
    render_interactive_demos()
