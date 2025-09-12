# src/visualization/visualize.py
from __future__ import annotations
import argparse
import os
from pathlib import Path
from collections import Counter, defaultdict
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

def ensure_outdir(outdir: Path):
    outdir.mkdir(parents=True, exist_ok=True)

def load_data(processed_csv: Path) -> pd.DataFrame:
    if not processed_csv.exists():
        raise FileNotFoundError(f"Processed dataset not found at {processed_csv}")
    df = pd.read_csv(processed_csv)
    return df

# ----------------- PLOTS -----------------
def plot_role_distribution(df: pd.DataFrame, outdir: Path):
    counts = df["primary_role"].value_counts()
    plt.figure(figsize=(10, 5))
    counts.plot(kind="bar", title="Resume Count per Role")
    plt.xlabel("Role")
    plt.ylabel("Count")
    plt.tight_layout()
    out = outdir / "role_distribution.png"
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"[Saved] {out}")

def plot_resume_length(df: pd.DataFrame, outdir: Path):
    plt.figure(figsize=(10, 5))
    df["n_tokens"].plot(kind="hist", bins=50, title="Resume Length Distribution (tokens)")
    plt.xlabel("Tokens")
    plt.ylabel("Frequency")
    plt.tight_layout()
    out = outdir / "resume_length_hist.png"
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"[Saved] {out}")

def parse_skills(df: pd.DataFrame):
    all_skills = []
    role_skill_counts = defaultdict(Counter)
    for _, row in df.iterrows():
        skills_str = str(row.get("skills", "")).strip()
        role = str(row.get("primary_role", "")).strip()
        if skills_str:
            skills = [s.strip() for s in skills_str.split(",") if s.strip()]
            all_skills.extend(skills)
            role_skill_counts[role].update(skills)
    return all_skills, role_skill_counts

def plot_top_skills_overall(df: pd.DataFrame, outdir: Path, topn: int = 20):
    all_skills, _ = parse_skills(df)
    cnt = Counter(all_skills)
    top = cnt.most_common(topn)
    if not top:
        print("No skills found to plot.")
        return
    labels, values = zip(*top)
    plt.figure(figsize=(12, 6))
    plt.bar(range(len(values)), values)
    plt.xticks(range(len(labels)), labels, rotation=45, ha="right")
    plt.title(f"Top {topn} Skills (Overall)")
    plt.xlabel("Skill")
    plt.ylabel("Frequency")
    plt.tight_layout()
    out = outdir / f"top_{topn}_skills_overall.png"
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"[Saved] {out}")

def plot_top_skills_per_role(df: pd.DataFrame, outdir: Path, topn: int = 10, max_roles: int | None = None):
    _, role_skill_counts = parse_skills(df)
    roles = list(role_skill_counts.keys())
    if max_roles:
        roles = roles[:max_roles]
    for role in roles:
        top = role_skill_counts[role].most_common(topn)
        if not top:
            continue
        labels, values = zip(*top)
        plt.figure(figsize=(12, 6))
        plt.bar(range(len(values)), values)
        plt.xticks(range(len(labels)), labels, rotation=45, ha="right")
        plt.title(f"Top {topn} Skills — {role}")
        plt.xlabel("Skill")
        plt.ylabel("Frequency")
        plt.tight_layout()
        safe_role = role.replace("/", "_").replace(" ", "_")
        out = outdir / f"top_{topn}_skills_{safe_role}.png"
        plt.savefig(out, dpi=150)
        plt.close()
        print(f"[Saved] {out}")

# ----------------- QUALITY SUMMARY -----------------
def summarize_quality(df: pd.DataFrame, outdir: Path, min_tokens_short: int = 50, min_skills_good: int = 5):
    logs_dir = outdir.parent if outdir.name == "figures" else outdir
    (logs_dir).mkdir(parents=True, exist_ok=True)
    report_path = logs_dir / "data_quality_report.txt"

    # Basic
    shape = df.shape
    missing = df.isna().sum()

    # Duplicates & lengths
    dup_count = df.duplicated(subset=["clean_text"]).sum()
    zero_tokens = int((df["n_tokens"] == 0).sum())
    short_tokens = int((df["n_tokens"] < min_tokens_short).sum())

    # Skills coverage
    zero_skills = int((df["n_skills"] == 0).sum())
    good_skills = int((df["n_skills"] >= min_skills_good).sum())
    pct_good_skills = 100.0 * good_skills / max(1, len(df))

    # Role balance metrics
    role_counts = df["primary_role"].value_counts()
    max_role = role_counts.max()
    min_role = role_counts.min()
    imbalance_ratio = round(max_role / max(1, min_role), 3)

    # Token stats
    token_stats = df["n_tokens"].describe()[["min","25%","50%","75%","max","mean"]].to_dict()
    token_stats = {k: float(v) for k, v in token_stats.items()}

    # Write & print
    lines = []
    lines.append("=== DATASET QUALITY SUMMARY ===")
    lines.append(f"Shape: {shape}")
    lines.append("\nMissing values per column:\n" + str(missing))
    lines.append(f"\nDuplicate resumes (by clean_text): {dup_count}")
    lines.append(f"Resumes with zero tokens: {zero_tokens}")
    lines.append(f"Resumes with <{min_tokens_short} tokens: {short_tokens}")
    lines.append(f"Resumes with zero skills: {zero_skills}")
    lines.append(f"Resumes with ≥{min_skills_good} skills: {good_skills} ({pct_good_skills:.1f}%)")
    lines.append("\nRole distribution:\n" + str(role_counts))
    lines.append(f"\nRole imbalance (max/min): {imbalance_ratio}")
    lines.append("\nToken stats:\n" + str(token_stats))

    text = "\n".join(lines) + "\n"
    report_path.write_text(text, encoding="utf-8")
    print(text)
    print(f"[Saved] {report_path}")

def main():
    parser = argparse.ArgumentParser(description="Visualize processed resume dataset and write quality summary.")
    parser.add_argument("--processed_csv", type=str, default="data/processed/resume_data.csv")
    parser.add_argument("--outdir", type=str, default="logs/figures")
    parser.add_argument("--topn_overall", type=int, default=20)
    parser.add_argument("--topn_per_role", type=int, default=10)
    parser.add_argument("--limit_roles", type=int, default=None)
    parser.add_argument("--min_tokens_short", type=int, default=50)
    parser.add_argument("--min_skills_good", type=int, default=5)
    args = parser.parse_args()

    outdir = Path(args.outdir)
    ensure_outdir(outdir)

    df = load_data(Path(args.processed_csv))

    # Visuals
    plot_role_distribution(df, outdir)
    plot_resume_length(df, outdir)
    plot_top_skills_overall(df, outdir, topn=args.topn_overall)
    plot_top_skills_per_role(df, outdir, topn=args.topn_per_role, max_roles=args.limit_roles)

    # Quality summary
    summarize_quality(df, outdir, min_tokens_short=args.min_tokens_short, min_skills_good=args.min_skills_good)

if __name__ == "__main__":
    main()
