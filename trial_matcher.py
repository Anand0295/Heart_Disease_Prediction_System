"""Optional ClinicalTrials.gov v2 API + Sentence-Transformers + ChromaDB + TrialGPT matcher."""

from __future__ import annotations

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import re
from typing import Any

import chromadb
from chromadb.config import Settings
from dotenv import load_dotenv
import numpy as np
import requests
from sentence_transformers import SentenceTransformer

load_dotenv()

CLINICAL_TRIALS_API_URL = os.getenv(
    "CLINICAL_TRIALS_API_URL", "https://clinicaltrials.gov/api/v2/studies"
)
DEFAULT_CONDITION = os.getenv("CLINICAL_TRIALS_CONDITION", "heart disease")
DEFAULT_PAGE_SIZE = int(os.getenv("CLINICAL_TRIALS_PAGE_SIZE", "20"))
CHROMA_PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", "./chroma_trials_db")
CHROMA_COLLECTION_NAME = os.getenv("CHROMA_COLLECTION_NAME", "cardio_clinical_trials")
EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")


def load_embedding_model(model_name: str = EMBEDDING_MODEL_NAME) -> SentenceTransformer:
    """Load the Sentence-Transformers encoder."""
    return SentenceTransformer(model_name)


def get_chroma_collection(
    persist_dir: str = CHROMA_PERSIST_DIR,
    collection_name: str = CHROMA_COLLECTION_NAME,
):
    """Return persistent ChromaDB collection configured for cosine similarity."""
    client = chromadb.PersistentClient(
        path=persist_dir,
        settings=Settings(anonymized_telemetry=False),
    )
    return client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )


def _parse_age_years(age_str: str | None) -> float | None:
    if not age_str:
        return None
    match = re.match(r"^\s*(\d+(?:\.\d+)?)\s*(year|month|week|day)s?\s*$", age_str, re.I)
    if not match:
        return None
    val = float(match.group(1))
    unit = match.group(2).lower()
    if unit == "year":
        return val
    if unit == "month":
        return val / 12.0
    if unit == "week":
        return val / 52.0
    if unit == "day":
        return val / 365.0
    return None


def fetch_recruiting_trials(
    condition: str = DEFAULT_CONDITION,
    page_size: int = DEFAULT_PAGE_SIZE,
    timeout: int = 20,
) -> tuple[list[dict[str, Any]], str | None]:
    """Fetch recruiting heart/cardiovascular studies from ClinicalTrials.gov v2 API."""
    params = {
        "query.cond": condition,
        "filter.overallStatus": "RECRUITING",
        "pageSize": min(max(int(page_size), 1), 100),
        "format": "json",
    }
    try:
        response = requests.get(CLINICAL_TRIALS_API_URL, params=params, timeout=timeout)
        response.raise_for_status()
        payload = response.json()
    except requests.RequestException as exc:
        return [], f"Unable to reach ClinicalTrials.gov API: {exc}"
    except ValueError as exc:
        return [], f"Unexpected response from ClinicalTrials.gov API: {exc}"

    parsed: list[dict[str, Any]] = []
    for study in payload.get("studies", []):
        proto = study.get("protocolSection", {})
        ident = proto.get("identificationModule", {})
        status_mod = proto.get("statusModule", {})
        desc_mod = proto.get("descriptionModule", {})
        cond_mod = proto.get("conditionsModule", {})
        design_mod = proto.get("designModule", {})
        elig_mod = proto.get("eligibilityModule", {})
        contacts_mod = proto.get("contactsLocationsModule", {})

        nct_id = ident.get("nctId", "").strip()
        if not nct_id:
            continue

        title = ident.get("briefTitle") or ident.get("officialTitle") or "Untitled Study"
        conditions = ", ".join(cond_mod.get("conditions", [])[:6]) or condition
        phases = ", ".join(design_mod.get("phases", [])) or "Not Specified"
        brief_summary = (desc_mod.get("briefSummary") or "").strip()
        eligibility_criteria = (elig_mod.get("eligibilityCriteria") or "").strip()
        sex_req = (elig_mod.get("sex") or "ALL").upper()
        min_age = elig_mod.get("minimumAge") or ""
        max_age = elig_mod.get("maximumAge") or ""

        countries = sorted(
            {
                loc.get("country", "").strip()
                for loc in contacts_mod.get("locations", [])
                if loc.get("country")
            }
        )
        locations = ", ".join(countries[:5]) if countries else "See ClinicalTrials.gov"

        doc = (
            f"Trial {nct_id}: {title}. Conditions: {conditions}. Phase: {phases}. "
            f"Summary: {brief_summary[:1400]} "
            f"Eligibility: Sex={sex_req}, MinAge={min_age or 'N/A'}, MaxAge={max_age or 'N/A'}. "
            f"Criteria: {eligibility_criteria[:2400]}"
        ).strip()

        parsed.append(
            {
                "nct_id": nct_id,
                "title": str(title)[:500],
                "overall_status": str(status_mod.get("overallStatus", "RECRUITING")),
                "conditions": str(conditions)[:400],
                "phases": str(phases)[:120],
                "brief_summary": brief_summary[:2000],
                "eligibility_criteria": eligibility_criteria[:6000],
                "sex": sex_req,
                "min_age": str(min_age),
                "max_age": str(max_age),
                "locations": locations[:300],
                "url": f"https://clinicaltrials.gov/study/{nct_id}",
                "document": doc,
            }
        )
    return parsed, None


def sync_clinical_trials(
    embedder: SentenceTransformer,
    collection,
    condition: str = DEFAULT_CONDITION,
    page_size: int = DEFAULT_PAGE_SIZE,
) -> dict[str, Any]:
    """Fetch, embed, and upsert recruiting studies into ChromaDB."""
    trials, err = fetch_recruiting_trials(condition=condition, page_size=page_size)
    if err:
        return {"ok": False, "synced_count": 0, "total_indexed": collection.count(), "message": err}
    if not trials:
        return {
            "ok": False,
            "synced_count": 0,
            "total_indexed": collection.count(),
            "message": f"No recruiting studies found for '{condition}'.",
        }

    ids = [t["nct_id"] for t in trials]
    docs = [t["document"] for t in trials]
    embeddings = embedder.encode(docs, normalize_embeddings=True, show_progress_bar=False).tolist()
    metadatas = [
        {
            "nct_id": t["nct_id"],
            "title": t["title"],
            "overall_status": t["overall_status"],
            "conditions": t["conditions"],
            "phases": t["phases"],
            "brief_summary": t["brief_summary"],
            "eligibility_criteria": t["eligibility_criteria"],
            "sex": t["sex"],
            "min_age": t["min_age"],
            "max_age": t["max_age"],
            "locations": t["locations"],
            "url": t["url"],
        }
        for t in trials
    ]
    collection.upsert(ids=ids, embeddings=embeddings, documents=docs, metadatas=metadatas)
    total = collection.count()
    return {
        "ok": True,
        "synced_count": len(trials),
        "total_indexed": total,
        "message": f"Synced {len(trials)} recruiting trials ({total} indexed).",
    }


def build_patient_clinical_summary(
    patient_data: dict[str, Any],
    prediction: int,
    probability: float,
) -> tuple[str, list[str]]:
    """Convert patient inputs from the Kaggle schema into plain clinical sentences."""
    sex_label = str(patient_data["sex"]).lower()
    bp = float(patient_data["trestbps"])
    chol = float(patient_data["chol"])
    fbs_flag = str(patient_data["fbs"]).lower() == "true"
    exang_flag = str(patient_data["exang"]).lower() == "true"
    risk_text = (
        f"elevated heart disease risk ({probability:.1%})"
        if int(prediction) == 1
        else f"low heart disease risk ({probability:.1%})"
    )

    sentences = [
        f"Adult {sex_label} patient, age {int(patient_data['age'])} years, evaluated for coronary heart disease.",
        f"Model assessment indicates {risk_text}.",
        f"Reported chest pain category: {patient_data['cp']}; exercise-induced angina: {'yes' if exang_flag else 'no'}.",
        f"Resting blood pressure is {int(bp)} mm Hg; total cholesterol is {int(chol)} mg/dL.",
        f"Fasting blood sugar > 120 mg/dL: {'yes' if fbs_flag else 'no'}.",
        f"Resting ECG: {patient_data['restecg']}; peak heart rate {int(patient_data['thalch'])} bpm; ST depression {float(patient_data['oldpeak']):.1f} with {patient_data['slope']} slope.",
        f"Fluoroscopy vessels colored: {int(patient_data['ca'])}; thallium stress test: {patient_data['thal']}.",
    ]
    return " ".join(sentences), sentences


def _parse_criteria_sections(criteria_text: str) -> tuple[list[str], list[str]]:
    if not criteria_text:
        return [], []
    inc, exc = [], []
    section = "inclusion"
    for raw_line in criteria_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        low = line.lower()
        if "exclusion criteria" in low:
            section = "exclusion"
            continue
        if "inclusion criteria" in low:
            section = "inclusion"
            continue
        cleaned = re.sub(r"^[\*\-\•\d\.\)\s]+", "", line).strip()
        if len(cleaned) < 12 or len(cleaned.split()) < 3 or cleaned.endswith(":"):
            continue
        if section == "inclusion":
            inc.append(cleaned)
        else:
            exc.append(cleaned)
    return inc[:6], exc[:6]


def _evaluate_criterion(
    criterion: str,
    section: str,
    patient_data: dict[str, Any],
    prediction: int,
    semantic_sim: float,
) -> dict[str, str]:
    text = criterion.lower()
    age = float(patient_data["age"])
    bp = float(patient_data["trestbps"])
    chol = float(patient_data["chol"])
    fbs_pos = str(patient_data["fbs"]).lower() == "true"
    exang_pos = str(patient_data["exang"]).lower() == "true"
    cp_val = str(patient_data["cp"]).lower()

    age_range = re.search(
        r"(?:(\d{1,3})\s*(?:to|\-|–)\s*(\d{1,3})\s*years?|ages?\s*(?:of\s*)?(\d{1,3})\s*(?:to|\-|–)\s*(\d{1,3}))",
        text,
    )
    age_min = re.search(r"(?:>=|≥|at least|older than|aged?\s*>?=?)\s*(\d{1,3})\s*years?", text)
    if age_range:
        lo = float(age_range.group(1) or age_range.group(3))
        hi = float(age_range.group(2) or age_range.group(4))
        ok = lo <= age <= hi
        status = ("Included" if ok else "Not Included") if section == "inclusion" else ("Excluded" if ok else "Not Excluded")
        return {
            "Section": section.title(),
            "Criterion": criterion,
            "Alignment": status,
            "Reason": f"Age {int(age)} vs range {int(lo)}-{int(hi)} years.",
        }
    if age_min:
        lo = float(age_min.group(1))
        ok = age >= lo
        status = ("Included" if ok else "Not Included") if section == "inclusion" else ("Excluded" if ok else "Not Excluded")
        return {
            "Section": section.title(),
            "Criterion": criterion,
            "Alignment": status,
            "Reason": f"Age {int(age)} vs minimum {int(lo)} years.",
        }

    reason = None
    positive = False
    if any(k in text for k in ["hypertension", "blood pressure", "systolic"]):
        positive = bp >= 130
        reason = f"Resting BP is {int(bp)} mm Hg."
    elif any(k in text for k in ["cholesterol", "hyperlipidemia", "dyslipidemia", "lipid"]):
        positive = chol >= 240
        reason = f"Total cholesterol is {int(chol)} mg/dL."
    elif any(k in text for k in ["diabetes", "glucose", "fasting blood sugar", "hba1c"]):
        positive = fbs_pos
        reason = f"Fasting blood sugar >120 mg/dL is {patient_data['fbs']}."
    elif any(k in text for k in ["angina", "ischemia", "chest pain"]):
        positive = exang_pos or "angina" in cp_val
        reason = f"Chest pain: {patient_data['cp']}, exercise angina: {patient_data['exang']}."
    elif any(k in text for k in ["coronary", "cardiovascular", "heart disease", "cardiac"]):
        positive = prediction == 1 or exang_pos or float(patient_data["ca"]) > 0
        reason = f"Model risk={'Elevated' if prediction == 1 else 'Low'}, vessels={int(patient_data['ca'])}."

    if reason is not None:
        status = ("Included" if positive else "Unclear") if section == "inclusion" else ("Excluded" if positive else "Not Excluded")
        return {
            "Section": section.title(),
            "Criterion": criterion,
            "Alignment": status,
            "Reason": reason,
        }

    if semantic_sim >= 0.50 and section == "inclusion":
        return {
            "Section": "Inclusion",
            "Criterion": criterion,
            "Alignment": "Included",
            "Reason": f"High profile similarity ({semantic_sim:.2f}); verify with study team.",
        }
    return {
        "Section": section.title(),
        "Criterion": criterion,
        "Alignment": "Unclear",
        "Reason": "Requires full medical history review beyond these 14 inputs.",
    }


def match_patient_to_trials(
    patient_data: dict[str, Any],
    prediction: int,
    probability: float,
    embedder: SentenceTransformer,
    collection,
    top_k: int = 5,
) -> tuple[list[dict[str, Any]], str, str | None]:
    """Retrieve matching trials from ChromaDB and run TrialGPT-style criterion screening."""
    summary, sentences = build_patient_clinical_summary(patient_data, prediction, probability)
    count = collection.count()
    if count == 0:
        return [], summary, "No trials indexed yet. Click Sync Recruiting Trials first."

    q_emb = embedder.encode([summary], normalize_embeddings=True, show_progress_bar=False).tolist()
    res = collection.query(
        query_embeddings=q_emb,
        n_results=min(max(int(top_k), 1), count),
        include=["metadatas", "distances"],
    )

    metadatas = (res.get("metadatas") or [[]])[0]
    distances = (res.get("distances") or [[]])[0]
    sent_embs = embedder.encode(sentences, normalize_embeddings=True, show_progress_bar=False)

    age = float(patient_data["age"])
    patient_sex = str(patient_data["sex"]).upper()

    matches: list[dict[str, Any]] = []
    for meta, dist in zip(metadatas, distances):
        sim = max(0.0, min(1.0, 1.0 - float(dist)))
        notes: list[dict[str, str]] = []
        hard_mismatch = False

        trial_sex = (meta.get("sex") or "ALL").upper()
        sex_ok = trial_sex == "ALL" or trial_sex == patient_sex
        if not sex_ok:
            hard_mismatch = True
        notes.append(
            {
                "Section": "Eligibility Gate",
                "Criterion": f"Required Sex: {trial_sex}",
                "Alignment": "Included" if sex_ok else "Not Included",
                "Reason": f"Patient sex is {patient_sex}.",
            }
        )

        min_age = _parse_age_years(meta.get("min_age"))
        max_age = _parse_age_years(meta.get("max_age"))
        if min_age is not None or max_age is not None:
            age_ok = (min_age is None or age >= min_age) and (max_age is None or age <= max_age)
            if not age_ok:
                hard_mismatch = True
            window = f"{meta.get('min_age') or 'Any'} to {meta.get('max_age') or 'Any'}"
            notes.append(
                {
                    "Section": "Eligibility Gate",
                    "Criterion": f"Age Window: {window}",
                    "Alignment": "Included" if age_ok else "Not Included",
                    "Reason": f"Patient age is {int(age)} years.",
                }
            )

        inc, exc = _parse_criteria_sections(meta.get("eligibility_criteria", ""))
        parsed_crits = [("inclusion", c) for c in inc[:4]] + [("exclusion", c) for c in exc[:4]]
        if parsed_crits:
            crit_embs = embedder.encode(
                [c for _, c in parsed_crits],
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            sim_mat = np.matmul(crit_embs, sent_embs.T)
            for idx, (sec, crit) in enumerate(parsed_crits):
                notes.append(
                    _evaluate_criterion(
                        criterion=crit,
                        section=sec,
                        patient_data=patient_data,
                        prediction=prediction,
                        semantic_sim=float(np.max(sim_mat[idx])),
                    )
                )

        inc_cnt = sum(1 for n in notes if n["Alignment"] == "Included")
        not_exc_cnt = sum(1 for n in notes if n["Alignment"] == "Not Excluded")
        exc_cnt = sum(1 for n in notes if n["Alignment"] == "Excluded")
        not_inc_cnt = sum(1 for n in notes if n["Alignment"] == "Not Included")
        unclear_cnt = sum(1 for n in notes if n["Alignment"] == "Unclear")
        bad_cnt = exc_cnt + not_inc_cnt
        score = max(0.0, min(100.0, sim * 100.0 + min(15.0, (inc_cnt + not_exc_cnt) * 3.0) - bad_cnt * 20.0))

        if hard_mismatch or bad_cnt > 0:
            fit = "Potential Exclusion"
        elif inc_cnt >= 2:
            fit = "Likely Eligible (Confirm with Study Team)"
        else:
            fit = "Needs Screening"

        matches.append(
            {
                "nct_id": meta.get("nct_id", ""),
                "title": meta.get("title", "Untitled Trial"),
                "conditions": meta.get("conditions", ""),
                "phases": meta.get("phases", "Not Specified"),
                "locations": meta.get("locations", ""),
                "url": meta.get("url", ""),
                "brief_summary": meta.get("brief_summary", ""),
                "semantic_similarity": round(sim * 100.0, 1),
                "match_score": round(score, 1),
                "fit": fit,
                "summary_counts": {
                    "included": inc_cnt,
                    "not_excluded": not_exc_cnt,
                    "excluded_or_not_included": bad_cnt,
                    "unclear": unclear_cnt,
                },
                "notes": notes,
            }
        )

    matches.sort(key=lambda m: m["match_score"], reverse=True)
    return matches, summary, None
