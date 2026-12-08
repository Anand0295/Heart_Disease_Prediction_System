"""Streamlit UI combining Version 1 end-to-end clinical trial & Postgres flow with the 3-model pipeline."""

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

from pathlib import Path
import pickle

import joblib
import pandas as pd
import sklearn
import streamlit as st
# import xgboost

from database import check_db_status, get_recent_predictions, init_db, log_prediction
from train_model import BUNDLE_PATH, PICKLE_BUNDLE_PATH, train_and_save_models

st.set_page_config(
    page_title="Heart Disease Prediction System",
    layout="wide",
)


@st.cache_resource
def load_model_bundle(
    pickle_path: str = str(PICKLE_BUNDLE_PATH),
    joblib_path: str = str(BUNDLE_PATH),
) -> dict:
    """Load the 3-model bundle, retraining cleanly if missing or sklearn version differs."""
    pkl = Path(pickle_path)
    jbl = Path(joblib_path)
    try:
        if pkl.exists():
            with open(pkl, "rb") as file:
                b = pickle.load(file)
            if b.get("sklearn_version") == sklearn.__version__:
                return b
        if jbl.exists():
            b = joblib.load(jbl)
            if b.get("sklearn_version") == sklearn.__version__:
                return b
    except Exception:
        pass
    return train_and_save_models(bundle_path=jbl, pickle_path=pkl)


@st.cache_resource
def get_embedder():
    """Cache the Sentence-Transformers embedding model across reruns."""
    from trial_matcher import load_embedding_model

    return load_embedding_model()


@st.cache_resource
def get_trials_collection():
    """Cache the persistent ChromaDB collection handle."""
    from trial_matcher import get_chroma_collection

    return get_chroma_collection()


@st.cache_resource
def ensure_database_initialized() -> tuple[bool, str]:
    """Initialize SQLAlchemy tables once on app startup."""
    return init_db()


# Initialize lightweight cached resources (defer heavy SentenceTransformer load until needed)
db_init_ok, db_init_msg = ensure_database_initialized()
bundle = load_model_bundle()
pipelines = bundle["pipelines"]
metrics_df = pd.DataFrame(bundle["metrics"])
confusion_matrices = bundle["confusion_matrices"]
feature_columns = bundle["features"]
risk_labels = bundle["labels"]
best_model_name = bundle["best_model_name"]


# Sidebar: Overview, Model Selector, ClinicalTrials.gov sync controls, and System Status
with st.sidebar:
    st.title("Heart Disease Prediction System")
    st.markdown(
        "Heart disease risk prediction comparing **Logistic Regression**, **Random Forest**, "
        "and **XGBoost** pipelines, paired with **PostgreSQL** prediction logging and "
        "**Sentence-Transformers + ChromaDB + TrialGPT-style** matching over live "
        "**ClinicalTrials.gov** studies."
    )

    st.divider()
    st.subheader("Model Pipeline")
    model_names = list(pipelines.keys())
    default_idx = (
        model_names.index(best_model_name) if best_model_name in model_names else 0
    )
    selected_model = st.selectbox(
        "Active Prediction Model",
        options=model_names,
        index=default_idx,
        help="Logistic Regression is the baseline; Random Forest and XGBoost are ensemble tree models.",
    )
    sel_row = metrics_df[metrics_df["Model"] == selected_model].iloc[0]
    st.caption(
        f"Test Accuracy: {sel_row['Test Accuracy']:.1%} | "
        f"Precision: {sel_row['Precision']:.1%} | Recall: {sel_row['Recall']:.1%}"
    )

    st.divider()
    st.subheader("ClinicalTrials.gov Sync")
    trial_condition = st.text_input(
        "Condition Query",
        value=os.getenv("CLINICAL_TRIALS_CONDITION", "heart disease"),
        help="Passed as query.cond to ClinicalTrials.gov API v2 (RECRUITING studies).",
    )
    trial_fetch_limit = st.slider(
        "Studies to Fetch",
        min_value=5,
        max_value=50,
        value=int(os.getenv("CLINICAL_TRIALS_PAGE_SIZE", "20")),
        step=5,
    )
    top_k_trials = st.slider(
        "Top Matched Trials to Display",
        min_value=1,
        max_value=10,
        value=5,
    )

    if st.button("Sync Recruiting Trials", use_container_width=True):
        with st.spinner(
            "Fetching recruiting studies from ClinicalTrials.gov & indexing..."
        ):
            try:
                from trial_matcher import sync_clinical_trials

                embedder = get_embedder()
                collection = get_trials_collection()
                sync_result = sync_clinical_trials(
                    embedder=embedder,
                    collection=collection,
                    condition=trial_condition.strip() or "heart disease",
                    page_size=trial_fetch_limit,
                )
            except Exception as exc:
                sync_result = {
                    "ok": False,
                    "message": f"Trial sync unavailable: {exc}",
                }
        if sync_result["ok"]:
            st.success(sync_result["message"])
        else:
            st.warning(sync_result["message"])

    st.divider()
    st.subheader("System Status")
    db_ok, db_status_text = check_db_status()
    if db_ok:
        st.success(f"PostgreSQL: {db_status_text}")
    else:
        st.warning(f"PostgreSQL: {db_status_text}")
        st.caption(
            "Predictions still run; start PostgreSQL with database `heart_db` to enable logging."
        )

    st.info(f"Model Bundle: 3 Pipelines Loaded ({len(feature_columns)} features)")
    try:
        chroma_count = get_trials_collection().count()
        st.info(f"ChromaDB Index: {chroma_count} recruiting trials")
    except Exception:
        st.info("ChromaDB Index: Ready on demand")


# Main Page Header
st.title("Heart Disease Prediction & Clinical Trial Matching")
st.write(
    "Enter the measurements you know below. Plain-language notes are included for patients, "
    "alongside standard UCI clinical values for doctors."
)

# Clinical Input Form (UCI Heart Disease Dataset features)
with st.container(border=True):
    st.subheader("Patient Clinical Profile (UCI Heart Disease Features)")
    col1, col2, col3 = st.columns(3)

    with col1:
        age = st.slider("Age (years)", min_value=20, max_value=90, value=52)
        sex = st.selectbox("Sex", options=["Male", "Female"])
        cp = st.selectbox(
            "Chest Pain Type (cp)",
            options=[
                "asymptomatic",
                "typical angina",
                "atypical angina",
                "non-anginal",
            ],
            format_func=lambda v: {
                "asymptomatic": "Asymptomatic (No chest pain)",
                "typical angina": "Typical Angina (Exertional chest pain)",
                "atypical angina": "Atypical Angina (Unusual chest discomfort)",
                "non-anginal": "Non-Anginal Pain (Unlikely cardiac)",
            }[v],
        )
        trestbps = st.number_input(
            "Resting Blood Pressure (trestbps, mm Hg)",
            min_value=80,
            max_value=240,
            value=120,
            help="Normal resting systolic BP is around 120 mm Hg.",
        )
        chol = st.number_input(
            "Total Cholesterol (chol, mg/dL)",
            min_value=80,
            max_value=600,
            value=200,
            help="Desirable total cholesterol is typically under 200 mg/dL.",
        )

    with col2:
        fbs = st.selectbox(
            "Fasting Blood Sugar > 120 mg/dL (fbs)",
            options=["False", "True"],
            format_func=lambda v: "No (<= 120 mg/dL)"
            if v == "False"
            else "Yes (> 120 mg/dL)",
        )
        restecg = st.selectbox(
            "Resting ECG Result (restecg)",
            options=["normal", "st-t abnormality", "lv hypertrophy"],
            format_func=lambda v: {
                "normal": "Normal",
                "st-t abnormality": "ST-T Wave Abnormality",
                "lv hypertrophy": "Left Ventricular Hypertrophy",
            }[v],
        )
        thalch = st.slider(
            "Max Heart Rate Achieved (thalch, bpm)",
            min_value=60,
            max_value=220,
            value=150,
            help="Peak heart rate reached during exercise or a stress test.",
        )
        exang = st.selectbox(
            "Exercise-Induced Angina (exang)",
            options=["False", "True"],
            format_func=lambda v: "No"
            if v == "False"
            else "Yes (Chest pain during exercise)",
        )

    with col3:
        oldpeak = st.slider(
            "ST Depression Induced by Exercise (oldpeak)",
            min_value=0.0,
            max_value=6.5,
            value=0.0,
            step=0.1,
            help="Measured during an exercise ECG stress test. Leave 0.0 if untested.",
        )
        slope = st.selectbox(
            "Slope of Peak Exercise ST Segment (slope)",
            options=["upsloping", "flat", "downsloping"],
            format_func=lambda v: {
                "upsloping": "Upsloping (Typical normal pattern)",
                "flat": "Flat",
                "downsloping": "Downsloping",
            }[v],
        )
        ca = st.selectbox(
            "Major Vessels Colored by Fluoroscopy (ca)",
            options=[0, 1, 2, 3],
            help="Leave 0 if no fluoroscopy scan was performed.",
        )
        thal = st.selectbox(
            "Thallium Stress Test Result (thal)",
            options=["normal", "fixed defect", "reversable defect"],
            format_func=lambda v: {
                "normal": "Normal",
                "fixed defect": "Fixed Defect",
                "reversable defect": "Reversible Defect",
            }[v],
        )
        dataset_origin = st.selectbox(
            "Study Cohort (dataset)",
            options=["Cleveland", "Hungary", "Switzerland", "VA Long Beach"],
        )

patient_data = {
    "age": age,
    "sex": sex,
    "dataset": dataset_origin,
    "cp": cp,
    "trestbps": trestbps,
    "chol": chol,
    "fbs": fbs,
    "restecg": restecg,
    "thalch": thalch,
    "exang": exang,
    "oldpeak": oldpeak,
    "slope": slope,
    "ca": ca,
    "thal": thal,
}

input_df = pd.DataFrame([patient_data], columns=feature_columns)


# Prediction, Logging & Clinical Trial Matching Trigger
if st.button("Predict Heart Disease Risk", type="primary"):
    active_pipe = pipelines[selected_model]
    prediction = int(active_pipe.predict(input_df)[0])
    probability = float(active_pipe.predict_proba(input_df)[0][1])
    risk_text = risk_labels.get(prediction, f"Class {prediction}")

    all_model_preds = [
        {
            "Model": name,
            "Prediction": risk_labels[int(pipe.predict(input_df)[0])],
            "Risk Probability": f"{float(pipe.predict_proba(input_df)[0][1]):.1%}",
        }
        for name, pipe in pipelines.items()
    ]

    st.session_state["last_prediction"] = {
        "patient_data": patient_data,
        "model": selected_model,
        "prediction": prediction,
        "probability": probability,
        "risk_text": risk_text,
        "all_model_preds": all_model_preds,
    }

    logged_ok, log_msg = log_prediction(
        patient_data=patient_data,
        model_name=selected_model,
        prediction=prediction,
        probability=probability,
    )
    st.session_state["last_log_status"] = (logged_ok, log_msg)

    try:
        from trial_matcher import match_patient_to_trials, sync_clinical_trials

        embedder = get_embedder()
        collection = get_trials_collection()
        if collection.count() == 0:
            with st.spinner(
                "ChromaDB index is empty -- syncing recruiting heart trials..."
            ):
                auto_sync = sync_clinical_trials(
                    embedder=embedder,
                    collection=collection,
                    condition=trial_condition.strip() or "heart disease",
                    page_size=trial_fetch_limit,
                )
                st.session_state["auto_sync_msg"] = auto_sync

        with st.spinner(
            "Running semantic retrieval and TrialGPT-style criterion screening..."
        ):
            matched_trials, patient_summary, match_warning = match_patient_to_trials(
                patient_data=patient_data,
                prediction=prediction,
                probability=probability,
                embedder=embedder,
                collection=collection,
                top_k=top_k_trials,
            )
            st.session_state["last_matches"] = (
                matched_trials,
                patient_summary,
                match_warning,
            )
    except Exception as exc:
        st.session_state["last_matches"] = (
            [],
            "",
            f"Clinical trial matching unavailable: {exc}",
        )


# Display Latest Prediction & Trial Matching Results
if "last_prediction" in st.session_state:
    res = st.session_state["last_prediction"]
    pred_col, prob_col = st.columns([2, 1])

    with pred_col:
        if res["prediction"] == 1:
            st.error(f"### Prediction ({res['model']}): {res['risk_text']}")
            st.write(
                f"The model estimates a **{res['probability']:.1%}** chance of heart disease based on "
                "these clinical values. Sharing these measurements with a physician can help guide next steps."
            )
        else:
            st.success(f"### Prediction ({res['model']}): {res['risk_text']}")
            st.write(
                f"The model estimates a **{res['probability']:.1%}** chance of heart disease. "
                "Most entered measurements align with a lower-risk profile."
            )

    with prob_col:
        st.metric("Predicted Heart Disease Probability", f"{res['probability']:.1%}")
        st.progress(min(max(res["probability"], 0.0), 1.0))

    if "last_log_status" in st.session_state:
        logged_ok, log_msg = st.session_state["last_log_status"]
        if logged_ok:
            st.caption(f"Database log: {log_msg}")
        else:
            st.warning(log_msg)

    if "auto_sync_msg" in st.session_state:
        auto_sync = st.session_state["auto_sync_msg"]
        if not auto_sync["ok"]:
            st.warning(auto_sync["message"])

    with st.container(border=True):
        st.markdown("**All Three Models on This Patient**")
        st.dataframe(
            pd.DataFrame(res["all_model_preds"]),
            use_container_width=True,
            hide_index=True,
        )

    st.divider()
    st.subheader("Matched Recruiting Clinical Trials (TrialGPT-Inspired Screening)")
    matched_trials, patient_summary, match_warning = st.session_state.get(
        "last_matches", ([], "", None)
    )

    if patient_summary:
        with st.expander("Generated Patient Clinical Summary Used for Embedding"):
            st.write(patient_summary)

    if match_warning:
        st.warning(match_warning)
    elif not matched_trials:
        st.info("No matching trials found in the current index.")
    else:
        for idx, trial in enumerate(matched_trials, start=1):
            counts = trial["summary_counts"]
            badge_line = (
                f"**{idx}. [{trial['nct_id']}] {trial['title']}**  \n"
                f"Alignment: `{trial['fit']}` | "
                f"Match Score: `{trial['match_score']}%` | "
                f"Semantic Similarity: `{trial['semantic_similarity']}%` | "
                f"Phase: `{trial['phases']}`"
            )
            with st.container(border=True):
                st.markdown(badge_line)
                st.caption(
                    f"Conditions: {trial['conditions']} | Locations: {trial['locations']} | "
                    f"[View on ClinicalTrials.gov]({trial['url']})"
                )
                if trial["brief_summary"]:
                    st.write(
                        trial["brief_summary"][:400]
                        + ("..." if len(trial["brief_summary"]) > 400 else "")
                    )

                st.markdown(
                    f"**Criterion-Level Screening Notes** "
                    f"(Included: {counts['included']} | Not Excluded: {counts['not_excluded']} | "
                    f"Excluded/Not Included: {counts['excluded_or_not_included']} | "
                    f"Unclear: {counts['unclear']})"
                )
                notes_df = pd.DataFrame(trial["notes"])
                if not notes_df.empty:
                    st.dataframe(notes_df, use_container_width=True, hide_index=True)


# 3-Model Evaluation Comparison (Precision, Recall, Confusion Matrices)
st.divider()
st.subheader("Model Pipeline Evaluation Comparison")
st.dataframe(metrics_df, use_container_width=True, hide_index=True)

st.markdown("**Confusion Matrices**")
cm_cols = st.columns(3)
for idx, (name, cm) in enumerate(confusion_matrices.items()):
    with cm_cols[idx]:
        st.markdown(f"**{name}**")
        cm_df = pd.DataFrame(
            cm,
            index=["Actual: Low Risk (0)", "Actual: Heart Disease (1)"],
            columns=["Predicted: Low Risk (0)", "Predicted: Heart Disease (1)"],
        )
        st.dataframe(cm_df, use_container_width=True)


# Recent Predictions Table from PostgreSQL
st.divider()
st.subheader("Recent Predictions Log (`patient_predictions`)")
history_df, history_err = get_recent_predictions(limit=15)
if history_err:
    st.info(f"PostgreSQL history unavailable: {history_err}")
elif history_df.empty:
    st.caption("No predictions logged in `patient_predictions` yet.")
else:
    st.dataframe(history_df, use_container_width=True, hide_index=True)
