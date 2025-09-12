# src/data/make_dataset.py
from __future__ import annotations
import argparse
import logging
import os
import re
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd

# Optional imports (handled gracefully)
try:
    import pdfplumber
except Exception:
    pdfplumber = None

try:
    import docx  # from python-docx
except Exception:
    docx = None


# ---------------------------
# Logging
# ---------------------------
def setup_logger():
    os.makedirs("logs", exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.FileHandler("logs/training.log"),
            logging.StreamHandler()
        ],
    )


# ---------------------------
# File readers
# ---------------------------
def read_txt(fp: Path) -> str:
    return fp.read_text(errors="ignore")

def read_pdf(fp: Path) -> str:
    if pdfplumber is None:
        raise ImportError("pdfplumber not installed. Add 'pdfplumber' to requirements.txt and pip install.")
    text = []
    with pdfplumber.open(str(fp)) as pdf:
        for page in pdf.pages:
            try:
                t = page.extract_text() or ""
                text.append(t)
            except Exception:
                continue
    return "\n".join(text)

def read_docx(fp: Path) -> str:
    if docx is None:
        raise ImportError("python-docx not installed. Add 'python-docx' to requirements.txt and pip install.")
    document = docx.Document(str(fp))
    return "\n".join(p.text for p in document.paragraphs)


def read_any(fp: Path) -> str:
    ext = fp.suffix.lower()
    if ext == ".txt":
        return read_txt(fp)
    elif ext == ".pdf":
        return read_pdf(fp)
    elif ext == ".docx":
        return read_docx(fp)
    else:
        raise ValueError(f"Unsupported file type: {ext} ({fp.name})")


# ---------------------------
# Text utils
# ---------------------------
NON_ALNUM_SPACE = re.compile(r"[^a-z0-9\s]+")

def normalize_text(text: str) -> str:
    text = text.lower()
    text = NON_ALNUM_SPACE.sub(" ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def tokenize(text: str) -> List[str]:
    return text.split()


# ---------------------------
# Skills dictionary
# ---------------------------
def load_skills_dict(skills_csv: Path) -> Dict[str, Dict[str, str]]:
    """
    Expect columns:
      - skill (canonical)
      - aliases (comma-separated; optional)
      - role_hint (optional)
    Returns dict: { "python": {"canonical":"python","role_hint":"data_scientist|ml_engineer"}, ... }
    """
    df = pd.read_csv(skills_csv)
    out: Dict[str, Dict[str, str]] = {}

    def add_entry(term: str, canonical: str, role_hint: str):
        t = (term or "").strip().lower()
        if not t:
            return
        out[t] = {"canonical": canonical.strip().lower(), "role_hint": (role_hint or "").strip()}

    for _, row in df.iterrows():
        canonical = str(row.get("skill", "")).strip()
        role_hint = str(row.get("role_hint", "")).strip()
        add_entry(canonical, canonical, role_hint)

        aliases = str(row.get("aliases", "") or "")
        if aliases:
            for a in aliases.split(","):
                add_entry(a, canonical, role_hint)

    return out


def extract_skills(clean_text: str, skills_idx: Dict[str, Dict[str, str]]) -> Tuple[List[str], List[str]]:
    """
    Return (canonical_skills, role_hints)
    Simple contains-based match with word boundaries for 1+ tokens.
    """
    found_canonicals = set()
    role_hints = set()
    for term, meta in skills_idx.items():
        if not term:
            continue
        # Build a regex that matches whole words for single tokens; substring for multi-word
        if " " in term:
            pattern = re.escape(term)
        else:
            pattern = rf"\b{re.escape(term)}\b"
        if re.search(pattern, clean_text):
            found_canonicals.add(meta["canonical"])
            if meta["role_hint"]:
                for r in str(meta["role_hint"]).split("|"):
                    r = r.strip()
                    if r:
                        role_hints.add(r)

    return sorted(found_canonicals), sorted(role_hints)


# ---------------------------
# Main processor
# ---------------------------
def process_resumes(
    raw_resumes_dir: Path,
    skills_csv: Path,
    labels_csv: Path | None,
    out_csv: Path
) -> pd.DataFrame:
    logging.info(f"Loading skills dictionary from: {skills_csv}")
    skills_idx = load_skills_dict(skills_csv)

    files = []
    for ext in ("*.txt", "*.pdf", "*.docx"):
        files.extend(list(raw_resumes_dir.glob(ext)))
    files = sorted(files)

    if not files:
        logging.warning(f"No resumes found in {raw_resumes_dir}. Did you generate data?")
        return pd.DataFrame()

    labels_df = None
    if labels_csv and labels_csv.exists():
        labels_df = pd.read_csv(labels_csv)
        # Ensure resume_id is string for safe merge
        labels_df["resume_id"] = labels_df["resume_id"].astype(str)

    rows = []
    for fp in files:
        try:
            raw_text = read_any(fp)
        except Exception as e:
            logging.error(f"Failed to read {fp.name}: {e}")
            continue

        clean = normalize_text(raw_text)
        skills, role_hints = extract_skills(clean, skills_idx)
        tokens = tokenize(clean)

        resume_id = fp.stem  # e.g., data_scientist_0001
        primary_role = None
        seniority = None
        yoe = None

        if labels_df is not None:
            match = labels_df[labels_df["resume_id"] == resume_id]
            if len(match):
                primary_role = match.iloc[0].get("primary_role")
                seniority = match.iloc[0].get("seniority")
                yoe = match.iloc[0].get("yoe")

        # Fallback: infer role from filename prefix if labels missing
        if primary_role is None and "_" in resume_id:
            primary_role = resume_id.split("_")[0]

        rows.append({
            "resume_id": resume_id,
            "file_path": str(fp),
            "primary_role": primary_role,
            "seniority": seniority,
            "yoe": yoe,
            "raw_text_snippet": raw_text[:1200],  # keep snippet for quick QA
            "clean_text": clean,
            "n_chars": len(clean),
            "n_tokens": len(tokens),
            "skills": ",".join(skills),
            "n_skills": len(skills),
            "role_hints": ",".join(role_hints),
        })

    df = pd.DataFrame(rows)
    os.makedirs(out_csv.parent, exist_ok=True)
    df.to_csv(out_csv, index=False)
    logging.info(f"Processed {len(df)} resumes → {out_csv}")
    return df


# ---------------------------
# CLI
# ---------------------------
def parse_args():
    p = argparse.ArgumentParser(description="Make processed dataset from raw resumes.")
    p.add_argument("--raw_resumes_dir", type=str, default="data/raw/resumes",
                   help="Directory with raw resume files (.txt/.pdf/.docx)")
    p.add_argument("--skills_csv", type=str, default="data/external/skills_seed.csv",
                   help="CSV with columns: skill,aliases,role_hint")
    p.add_argument("--labels_csv", type=str, default="data/processed/labels.csv",
                   help="Optional labels file produced by generator")
    p.add_argument("--out_csv", type=str, default="data/processed/resume_data.csv",
                   help="Output processed CSV path")
    return p.parse_args()


def main():
    setup_logger()
    args = parse_args()
    process_resumes(
        raw_resumes_dir=Path(args.raw_resumes_dir),
        skills_csv=Path(args.skills_csv),
        labels_csv=Path(args.labels_csv) if args.labels_csv else None,
        out_csv=Path(args.out_csv),
    )


if __name__ == "__main__":
    main()
