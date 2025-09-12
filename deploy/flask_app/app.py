# deploy/flask_app/app.py
from __future__ import annotations
import os
from pathlib import Path
from typing import List, Dict, Any
from flask import Flask, request, jsonify
import joblib
import pandas as pd
from scipy import sparse
from sklearn.metrics.pairwise import cosine_similarity
import re

APP_ROOT = Path(__file__).resolve().parents[2]  # project root
MODELS_DIR = APP_ROOT / "models"
PROCESSED_DIR = APP_ROOT / "data" / "processed"
EXTERNAL_DIR = APP_ROOT / "data" / "external"

app = Flask(__name__)

# ---------- Load artifacts once ----------
VEC = joblib.load(MODELS_DIR / "tfidf_vectorizer.joblib")
LE  = joblib.load(MODELS_DIR / "label_encoder.joblib")
CLF = joblib.load(MODELS_DIR / "resume_classifier" / "resume_role_model.joblib")

RESUME_IDX = pd.read_csv(PROCESSED_DIR / "resume_index.csv")  # resume_id, primary_role, file_path
X_RESUMES = sparse.load_npz(PROCESSED_DIR / "X_resumes_tfidf.npz")

# Optional (JDs)
X_JDS = None
JD_IDX = None
if (PROCESSED_DIR / "X_jds_tfidf.npz").exists():
    X_JDS = sparse.load_npz(PROCESSED_DIR / "X_jds_tfidf.npz")
    JD_IDX = pd.read_csv(PROCESSED_DIR / "jd_index.csv")

# Skills dictionary (for explanations)
def load_skills(external_csv: Path) -> set:
    if not external_csv.exists():
        return set()
    df = pd.read_csv(external_csv)
    skills = set(df["skill"].astype(str).str.lower().str.strip())
    # include aliases too
    for _, row in df.iterrows():
        aliases = str(row.get("aliases", "") or "")
        for a in re.split(r"[|,]", aliases):
            a = a.strip().lower()
            if a:
                skills.add(a)
    return skills

SKILL_TERMS = load_skills(EXTERNAL_DIR / "skills_seed.csv")

# Utility: extract skills present in a text (simple contains with word boundary for 1-token terms)
def extract_skills_from_text(text: str) -> List[str]:
    clean = re.sub(r"[^a-z0-9\s]", " ", text.lower())
    found = set()
    for term in SKILL_TERMS:
        if not term:
            continue
        if " " in term:
            pat = re.escape(term)
        else:
            pat = rf"\b{re.escape(term)}\b"
        if re.search(pat, clean):
            found.add(term)
    return sorted(found)

@app.get("/health")
def health():
    return jsonify({
        "status": "ok",
        "vectorizer_vocab": len(VEC.vocabulary_),
        "n_resumes": int(X_RESUMES.shape[0]),
        "has_jds": bool(X_JDS is not None),
        "model_type": CLF.__class__.__name__,
    })

@app.post("/predict_role")
def predict_role():
    data = request.get_json(force=True, silent=True) or {}
    text = data.get("text", "")
    if not text.strip():
        return jsonify({"error": "Provide 'text'"}), 400

    X = VEC.transform([text])
    y_pred = CLF.predict(X)
    label = LE.inverse_transform(y_pred)[0]

    # optional top-5 scores via decision_function
    top_scores = []
    try:
        scores = CLF.decision_function(X).ravel()
        order = scores.argsort()[::-1][:5]
        for i in order:
            top_scores.append({"label": LE.classes_[i], "score": float(scores[i])})
    except Exception:
        pass

    return jsonify({"predicted_role": label, "top_scores": top_scores})

@app.post("/match_jd")
def match_jd():
    """
    body:
    {
      "jd_text": "...",            // or send "jd_file_id": "jd_data_scientist_00"
      "topn": 20
    }
    Returns top resumes with cosine scores + matched skills between JD and resume text (from processed CSV if available).
    """
    data = request.get_json(force=True, silent=True) or {}
    jd_text = data.get("jd_text")
    topn = int(data.get("topn", 20))

    if not jd_text:
        # allow referencing a pre-vectorized JD by id
        jd_id = data.get("jd_file_id")
        if jd_id and JD_IDX is not None and X_JDS is not None:
            try:
                pos = JD_IDX.index[JD_IDX["jd_id"] == jd_id][0]
                jd_vec = X_JDS[pos]
            except Exception:
                return jsonify({"error": f"jd_file_id '{jd_id}' not found"}), 404
        else:
            return jsonify({"error": "Provide 'jd_text' (or a valid 'jd_file_id')"}), 400
    else:
        jd_vec = VEC.transform([jd_text])

    sims = cosine_similarity(jd_vec, X_RESUMES).ravel()
    order = sims.argsort()[::-1][:topn]

    # Explanations: intersect JD skills and resume skills
    jd_skills = extract_skills_from_text(jd_text or "")
    # We'll read skills from processed CSV if available; else re-extract from snippet
    processed_path = PROCESSED_DIR / "resume_data.csv"
    skills_map = {}
    if processed_path.exists():
        tmp = pd.read_csv(processed_path, usecols=["resume_id","skills"])
        skills_map = {r.resume_id: (str(r.skills).split(",") if pd.notna(r.skills) else []) for _, r in tmp.iterrows()}

    results = []
    for idx in order:
        row = RESUME_IDX.iloc[idx]
        rid = row["resume_id"]
        rskills = skills_map.get(rid, [])
        if not rskills:
            # fallback: re-extract from file content quickly
            try:
                text = Path(row["file_path"]).read_text(encoding="utf-8", errors="ignore")
                rskills = extract_skills_from_text(text)
            except Exception:
                rskills = []
        match = sorted(set(s.lower() for s in rskills) & set(jd_skills))
        results.append({
            "resume_id": rid,
            "primary_role": row["primary_role"],
            "score": float(sims[idx]),
            "file_path": row["file_path"],
            "matched_skills": match[:10]  # cap to 10 for brevity
        })

    return jsonify({
        "topn": topn,
        "jd_skills_detected": jd_skills[:20],
        "results": results
    })

@app.get("/")
def index():
    return (
        """
        <html>
          <head><title>Resume Screener API</title></head>
          <body style="font-family: sans-serif; max-width: 720px; margin: 2rem auto;">
            <h2>Resume Screener API</h2>
            <p>Endpoints:</p>
            <ul>
              <li><a href="/health">GET /health</a></li>
            </ul>
            <hr/>
            <h3>Try: Predict Role</h3>
            <form method="post" action="/predict_role" onsubmit="event.preventDefault(); fetch('/predict_role',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({text:document.getElementById('roletext').value})}).then(r=>r.json()).then(j=>document.getElementById('out').textContent=JSON.stringify(j,null,2));">
              <textarea id="roletext" rows="6" style="width:100%;">React, TypeScript, Redux, Jest. 3 years frontend development.</textarea><br/>
              <button type="submit">Predict</button>
            </form>
            <pre id="out" style="background:#f6f8fa; padding:1rem; border-radius:8px; margin-top:1rem;"></pre>
            <hr/>
            <h3>Try: Match JD</h3>
            <form method="post" action="/match_jd" onsubmit="event.preventDefault(); fetch('/match_jd',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({jd_text:document.getElementById('jdtext').value, topn: 5})}).then(r=>r.json()).then(j=>document.getElementById('out2').textContent=JSON.stringify(j,null,2));">
              <textarea id="jdtext" rows="6" style="width:100%;">Looking for a Data Scientist with Python, TensorFlow, SQL, Airflow experience.</textarea><br/>
              <button type="submit">Rank</button>
            </form>
            <pre id="out2" style="background:#f6f8fa; padding:1rem; border-radius:8px; margin-top:1rem;"></pre>
          </body>
        </html>
        """,
        200,
        {"Content-Type": "text/html"},
    )



if __name__ == "__main__":
    # Dev server
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 8080)), debug=True)
