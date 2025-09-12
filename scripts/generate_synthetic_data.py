import os
import random
import argparse
from pathlib import Path
from datetime import datetime, timedelta
from faker import Faker
import csv

fake = Faker("en_US")

# ---------- Role & skills taxonomy ----------
ROLES = {
    "data_scientist": ["python","pandas","numpy","scikit-learn","tensorflow","pytorch","sql","statistics","mlops","airflow"],
    "ml_engineer": ["python","pytorch","tensorflow","mlops","docker","kubernetes","airflow","aws","fastapi","onnx"],
    "data_engineer": ["python","spark","hadoop","etl","airflow","aws","azure","gcp","sql","databricks"],
    "backend_engineer": ["python","java","node","django","spring","fastapi","rest","graphql","postgres","docker"],
    "frontend_engineer": ["javascript","react","redux","html","css","typescript","vite","webpack","jest","cypress"],
    "devops_engineer": ["docker","kubernetes","terraform","aws","gitlab ci","github actions","linux","prometheus","grafana","helm"],
    "qa_engineer": ["selenium","pytest","cypress","testng","postman","rest","bdd","jira","playwright","k6"],
    "product_manager": ["roadmap","stakeholders","metrics","a/b testing","jira","analytics","user research","sql","okrs","kpis"],
    "business_analyst": ["requirements","sql","dashboards","tableau","power bi","stakeholders","user stories","process mapping","confluence","excel"],
    "ui_ux_designer": ["figma","sketch","wireframes","prototyping","user research","usability","design systems","a/b testing","framer","heuristics"],
    "mobile_engineer": ["kotlin","swift","flutter","react native","android","ios","compose","xcode","gradle","sqlite"],
    "support_engineer": ["troubleshooting","ticketing","jira","sql","linux","scripting","slo","sla","customer support","monitoring"]
}

# Optional certifications per role
CERTS = {
    "data_scientist": ["AWS ML Specialty","TensorFlow Developer","Databricks Lakehouse"],
    "ml_engineer": ["AWS ML Specialty","Google Professional ML Engineer"],
    "data_engineer": ["AWS Data Engineer","Databricks Data Engineer","AZ-900"],
    "devops_engineer": ["CKA","AWS SysOps","HashiCorp Terraform Associate"],
}

# Seniority templates
SENIORITY = [
    ("Junior", (0, 2)),
    ("Mid-level", (2, 5)),
    ("Senior", (5, 10))
]

# JD sentence templates per role
JD_TEMPLATES = [
    "We are seeking a {role} with strong experience in {skills}.",
    "Responsibilities include building and maintaining {focus}, collaborating with cross-functional teams.",
    "Required: {req}. Nice to have: {nice}.",
    "You will work on scalable systems with a focus on {focus2}."
]

# ---------- Helpers ----------
def random_dates(years):
    end = datetime.today()
    start = end - timedelta(days=365*years)
    d1 = fake.date_between(start_date=start, end_date=end - timedelta(days=365//2))
    d2 = fake.date_between(start_date=d1, end_date=end)
    return d1, d2

def maybe_typo(word, p=0.05):
    if random.random() > p or len(word) < 4: 
        return word
    i = random.randint(1, len(word)-2)
    return word[:i] + word[i+1] + word[i] + word[i+2:]

def bullet():
    return random.choice(["•","-","*"])

def make_resume(role, seniority_name, years_total):
    # Choose 6–9 core skills from role, then add 1–3 random cross-role skills
    core = random.sample(ROLES[role], k=min(random.randint(6,9), len(ROLES[role])))
    cross = random.sample(sum([v for k,v in ROLES.items() if k!=role], []), k=random.randint(1,3))
    skills = list(dict.fromkeys(core + cross))

    # Small typos/noise
    noisy_skills = [maybe_typo(s) for s in skills]

    # 1–3 experiences
    exps = []
    n_exp = random.randint(1,3)
    years_left = years_total
    for _ in range(n_exp):
        chunk = max(1, min(years_left, random.randint(1, 4)))
        years_left = max(0, years_left - chunk)
        d1, d2 = random_dates(chunk)
        exps.append({
            "company": fake.company(),
            "title": f"{seniority_name} " + role.replace("_"," ").title(),
            "start": d1.strftime("%b %Y"),
            "end": d2.strftime("%b %Y"),
            "bullets": [
                f"{bullet()} Built {fake.bs()} using {random.choice(skills)}, {random.choice(skills)}",
                f"{bullet()} Improved {random.choice(['latency','throughput','accuracy','test coverage'])} by {random.randint(5,45)}%",
                f"{bullet()} Collaborated with {random.choice(['PMs','Design','Data','SRE','Security'])} to deliver {fake.catch_phrase()}"
            ]
        })

    # Certifications (optional)
    certs = random.sample(CERTS.get(role, []), k=random.randint(0, min(2, len(CERTS.get(role, [])))))

    text = []
    text.append(fake.name())
    text.append(f"Email: {fake.email()} | Phone: {fake.phone_number()} | Location: {fake.city()}")
    text.append(f"Summary: {seniority_name} {role.replace('_',' ')} with {years_total}+ years building {fake.bs()} and {fake.catch_phrase().lower()}.")
    text.append("")
    text.append("Skills: " + ", ".join(noisy_skills))
    text.append("")
    text.append("Experience:")
    for e in exps:
        text.append(f"- {e['company']} — {e['title']} ({e['start']} – {e['end']})")
        for b in e["bullets"]:
            text.append(f"  {b}")
    text.append("")
    text.append("Education:")
    text.append(f"- {random.choice(['B.Tech','B.Sc','M.Sc','M.Tech'])} in {random.choice(['Computer Science','Data Science','Information Systems','Software Engineering'])} — {fake.company()} University")
    if certs:
        text.append("")
        text.append("Certifications: " + ", ".join(certs))
    text.append("")
    text.append("Projects:")
    text.append(f"- {fake.catch_phrase()}: Implemented using {random.choice(skills)}, {random.choice(skills)}; {random.choice(['deployed on AWS','containerized with Docker','CI/CD with GitHub Actions'])}.")
    return "\n".join(text)

def make_jd(role):
    # Compose JD with role-specific focus
    skills = ", ".join(random.sample(ROLES[role], k=min(5, len(ROLES[role]))))
    req = ", ".join(random.sample(ROLES[role], k=min(4, len(ROLES[role]))))
    nice = ", ".join(random.sample(sum(ROLES.values(), []), k=4))
    focus = random.choice(["ML models","ETL pipelines","REST services","frontend architectures","reliability & observability","test automation"])
    focus2 = random.choice(["scalability","performance","quality","security","developer experience"])
    parts = [t.format(role=role.replace("_"," ").title(), skills=skills, req=req, nice=nice, focus=focus, focus2=focus2) for t in JD_TEMPLATES]
    return " ".join(parts)

def ensure_dirs(base=".", subpaths=()):
    for sp in subpaths:
        Path(base, sp).mkdir(parents=True, exist_ok=True)

# ---------- Main generation ----------
def generate(n_per_role=100, jds_per_role=5,
             out_res="data/raw/resumes", out_jd="data/raw/jds",
             labels_out="data/processed/labels.csv", jd_catalog_out="data/processed/jd_catalog.csv"):
    ensure_dirs(".", [out_res, out_jd, "data/processed"])

    # Generate resumes
    label_rows = []
    for role in ROLES:
        for i in range(n_per_role):
            seniority_name, (lo, hi) = random.choice(SENIORITY)
            years = random.randint(max(1,lo), max(lo+1,hi))
            txt = make_resume(role, seniority_name, years)
            rid = f"{role}_{i:04d}"
            Path(out_res, f"{rid}.txt").write_text(txt)
            label_rows.append({"resume_id": rid, "primary_role": role, "seniority": seniority_name, "yoe": years})

    with open(labels_out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["resume_id","primary_role","seniority","yoe"])
        writer.writeheader()
        writer.writerows(label_rows)

    # Generate JDs
    jd_rows = []
    for role in ROLES:
        for j in range(jds_per_role):
            jd_id = f"jd_{role}_{j:02d}"
            Path(out_jd, f"{jd_id}.txt").write_text(make_jd(role))
            jd_rows.append({"jd_id": jd_id, "role": role})

    with open(jd_catalog_out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["jd_id","role"])
        writer.writeheader()
        writer.writerows(jd_rows)

    print(f"Generated ~{len(label_rows)} resumes in {out_res} and {len(jd_rows)} JDs in {out_jd}.")
    print(f"Labels: {labels_out} | JD catalog: {jd_catalog_out}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_per_role", type=int, default=100, help="Resumes per role (12 roles → total ≈ 12 * n)")
    parser.add_argument("--jds_per_role", type=int, default=5, help="How many JDs to create per role")
    parser.add_argument("--out_res", type=str, default="data/raw/resumes")
    parser.add_argument("--out_jd", type=str, default="data/raw/jds")
    args = parser.parse_args()
    generate(n_per_role=args.n_per_role, jds_per_role=args.jds_per_role,
             out_res=args.out_res, out_jd=args.out_jd)
