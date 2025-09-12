# src/features/build_features.py
from __future__ import annotations
import argparse
import os
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
from scipy import sparse
import joblib

def load_resumes(resume_csv: Path) -> pd.DataFrame:
    if not resume_csv.exists():
        raise FileNotFoundError(f"Resume dataset not found at {resume_csv}")
    df = pd.read_csv(resume_csv)
    if "clean_text" not in df.columns or "primary_role" not in df.columns:
        raise ValueError("resume_data.csv must contain 'clean_text' and 'primary_role' columns.")
    return df

def load_jds(jd_dir: Path) -> pd.DataFrame:
    if not jd_dir.exists():
        return pd.DataFrame(columns=["jd_id", "text"])
    rows = []
    for fp in sorted(jd_dir.glob("*.txt")):
        try:
            rows.append({"jd_id": fp.stem, "text": fp.read_text(encoding="utf-8", errors="ignore")})
        except Exception:
            continue
    return pd.DataFrame(rows)

def fit_vectorizer(corpus: List[str], max_features: int, ngram_range: Tuple[int,int], min_df: int, max_df: float) -> TfidfVectorizer:
    vec = TfidfVectorizer(
        max_features=max_features if max_features and max_features > 0 else None,
        ngram_range=ngram_range,
        min_df=min_df,
        max_df=max_df,
        lowercase=False,  # text is already normalized
        dtype=np.float32,
    )
    vec.fit(corpus)
    return vec

def build_and_save_features(
    resume_csv: Path,
    jd_dir: Path,
    out_dir: Path,
    models_dir: Path,
    max_features: int = 50000,
    ngram_low: int = 1,
    ngram_high: int = 2,
    min_df: int = 2,
    max_df: float = 0.9
):
    out_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    # 1) Load data
    resumes = load_resumes(resume_csv)
    jds = load_jds(jd_dir)

    # 2) Prepare corpora
    resume_texts = resumes["clean_text"].astype(str).tolist()
    jd_texts = jds["text"].astype(str).tolist() if len(jds) else []

    combined_corpus = resume_texts + jd_texts if jd_texts else resume_texts

    # 3) Fit TF-IDF on combined corpus (prevents vocab mismatch)
    vec = fit_vectorizer(
        combined_corpus,
        max_features=max_features,
        ngram_range=(ngram_low, ngram_high),
        min_df=min_df,
        max_df=max_df,
    )

    # 4) Transform resumes and JDs
    X_resumes = vec.transform(resume_texts).tocsr()
    if len(jds):
        X_jds = vec.transform(jd_texts).tocsr()
    else:
        X_jds = sparse.csr_matrix((0, X_resumes.shape[1]), dtype=np.float32)

    # 5) Encode labels for classification
    le = LabelEncoder()
    y = le.fit_transform(resumes["primary_role"].astype(str).values)

    # 6) Save matrices & indices
    sparse.save_npz(out_dir / "X_resumes_tfidf.npz", X_resumes)
    np.save(out_dir / "y_labels.npy", y)

    resumes[["resume_id", "primary_role", "file_path"]].to_csv(out_dir / "resume_index.csv", index=False)

    if len(jds):
        sparse.save_npz(out_dir / "X_jds_tfidf.npz", X_jds)
        jds[["jd_id"]].to_csv(out_dir / "jd_index.csv", index=False)

    # 7) Save artifacts
    joblib.dump(vec, models_dir / "tfidf_vectorizer.joblib")
    joblib.dump(le, models_dir / "label_encoder.joblib")

    print(f"[OK] TF-IDF built. Shapes → resumes: {X_resumes.shape}, JDs: {X_jds.shape}")
    print(f"[Saved] {out_dir/'X_resumes_tfidf.npz'}, {out_dir/'y_labels.npy'}, {out_dir/'resume_index.csv'}")
    if len(jds):
        print(f"[Saved] {out_dir/'X_jds_tfidf.npz'}, {out_dir/'jd_index.csv'}")
    print(f"[Saved] {models_dir/'tfidf_vectorizer.joblib'}, {models_dir/'label_encoder.joblib'}")

def parse_args():
    ap = argparse.ArgumentParser(description="Build TF-IDF features for resumes and JDs.")
    ap.add_argument("--resume_csv", type=str, default="data/processed/resume_data.csv")
    ap.add_argument("--jd_dir", type=str, default="data/raw/jds")
    ap.add_argument("--out_dir", type=str, default="data/processed")
    ap.add_argument("--models_dir", type=str, default="models")
    ap.add_argument("--max_features", type=int, default=50000)
    ap.add_argument("--ngram_low", type=int, default=1)
    ap.add_argument("--ngram_high", type=int, default=2)
    ap.add_argument("--min_df", type=int, default=2)
    ap.add_argument("--max_df", type=float, default=0.9)
    return ap.parse_args()

if __name__ == "__main__":
    args = parse_args()
    build_and_save_features(
        resume_csv=Path(args.resume_csv),
        jd_dir=Path(args.jd_dir),
        out_dir=Path(args.out_dir),
        models_dir=Path(args.models_dir),
        max_features=args.max_features,
        ngram_low=args.ngram_low,
        ngram_high=args.ngram_high,
        min_df=args.min_df,
        max_df=args.max_df,
    )
