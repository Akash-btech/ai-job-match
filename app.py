"""
AI Job Match — Resume Screener & Job Match Dashboard (v2)
Akash Ramesh | 2026 B.Tech AI & Data Science

Upload a resume PDF (or paste text) + a job description. The app:
  1. Extracts resume text from PDF (pypdf)
  2. Scores text similarity with TF-IDF + cosine similarity (scikit-learn)
  3. Extracts matched / missing skills from a curated skill list
  4. Gives a concrete next step for every missing skill
  5. Charts the score, skill coverage and score history (inline SVG)
  6. Saves every check to SQLite (SQL) and shows history on the dashboard

No fake metrics: the score is a plain text-similarity percentage,
not a hiring prediction.
"""
import io
import re
import sqlite3
from datetime import datetime
from pathlib import Path

from flask import Flask, g, redirect, render_template, request, url_for
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

BASE = Path(__file__).parent
DB_PATH = BASE / "data" / "job_match.db"

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024  # 5 MB resume cap

# Skills Akash genuinely knows / is learning — used for gap detection.
SKILLS = [
    "python", "java", "sql", "pl/sql", "oracle", "oracle apex",
    "oracle forms", "flask", "html", "css", "javascript", "php",
    "machine learning", "data analysis", "pandas", "numpy",
    "scikit-learn", "mysql", "postgresql", "git", "github",
    "rest api", "excel", "power bi", "tableau", "react", "node",
    "aws", "azure", "docker", "linux", "testing", "agile",
]

# One honest, doable next step per missing skill — learn it or prove it,
# never just add the keyword.
RECOMMENDATIONS = {
    "power bi": "Build one dashboard from a free dataset (e.g. sales data), publish screenshots, then add Power BI with that project link.",
    "tableau": "Recreate one Excel report in Tableau Public (free) and link the public viz on the resume.",
    "rest api": "Add a small Flask REST endpoint to an existing project, test it in Postman, and describe it in one bullet.",
    "react": "Build one small React page (job list UI) and deploy it free; link the repo before claiming React.",
    "node": "Write a tiny Express API with 2-3 routes and push it to GitHub with a README.",
    "aws": "Finish a free AWS Cloud Practitioner essentials module and do one S3/EC2 hands-on lab.",
    "azure": "Complete a free Microsoft Learn Azure fundamentals path and note the badge, not just 'Azure'.",
    "docker": "Dockerise this Flask app (Dockerfile + run steps in README) — a real, showable proof.",
    "linux": "Practise daily-driver commands (ls, grep, chmod, ssh) and note Linux basics honestly.",
    "testing": "Add pytest unit tests for one project (e.g. this app's score function) and show the test file.",
    "agile": "Describe real teamwork honestly: stand-ups, task boards or sprint-style training work, if true.",
    "postgresql": "Move one MySQL project table to PostgreSQL locally and note the differences you handled.",
    "excel": "Practise pivot tables + VLOOKUP/XLOOKUP on a sample dataset; claim 'Excel (pivot tables, lookups)'.",
    "javascript": "Add form validation / fetch calls to a project page and keep the code on GitHub.",
    "java": "Show the Oracle Java Foundations certificate + one Java mini-project on GitHub.",
    "php": "Link the Course Dependency Cascade (PHP/MySQL) project and explain one feature in the interview.",
    "pandas": "Do one data-cleaning notebook (missing values, groupby, merge) and publish it.",
    "numpy": "Use NumPy arrays in the audio/ML project and be ready to explain vectorisation.",
    "scikit-learn": "Explain TF-IDF + cosine similarity from this project — that is genuine scikit-learn proof.",
    "machine learning": "Walk through the Fake Audio Detection pipeline (features → model → Flask) without inventing accuracy.",
    "data analysis": "Publish one end-to-end analysis: question → SQL/pandas → chart → insight.",
    "oracle apex": "Describe the Loss of Sale Reasons pages you built (grid, LOV, validations) — training work, stated honestly.",
    "oracle forms": "Explain the INVS2987 form-to-APEX migration you studied: blocks, triggers, validations.",
    "pl/sql": "Show procedures/functions/triggers from training and explain one validation you wrote.",
    "sql": "Practise joins, GROUP BY and subqueries; be ready to write one live in the interview.",
    "python": "Keep this repo + Fake Audio Detection on GitHub with clear READMEs.",
    "flask": "This app is the proof — routes, forms, file upload and SQLite, explained end-to-end.",
    "git": "Commit regularly with clear messages; recruiters do open the GitHub graph.",
    "github": "Pin the best 3 repos and write a profile README with skills + contact.",
    "html": "Semantic HTML in this template — be ready to explain structure vs styling.",
    "css": "This dashboard's responsive CSS (grid, cards, chips) is your showable sample.",
    "mysql": "Show the ticketing/chatbot schema and one JOIN query you actually wrote.",
    "oracle": "State Oracle Database training scope precisely: SQL, PL/SQL, Forms, APEX.",
}

SAMPLE_RESUME = """Akash Ramesh — 2026 B.Tech Artificial Intelligence and Data Science.
Skills: Python, SQL, PL/SQL, Oracle Database, Oracle APEX, Oracle Forms,
Flask, HTML, CSS, JavaScript, Machine Learning, scikit-learn, pandas, NumPy,
MySQL, Git, GitHub, Data Analysis, Excel basics.
Project: Fake Audio Detection System using Python, Flask, scikit-learn,
Librosa and Wav2Vec2. Developer training in Oracle APEX and ERP applications."""

SAMPLE_JD = """Junior Data Analyst / Python Developer — Chennai.
We need Python, SQL, Excel, Power BI, Data Analysis and Machine Learning.
Experience with Flask, REST API, Git and dashboard reporting is a plus.
Fresher / 0-1 year candidates can apply."""


def get_db():
    if "db" not in g:
        DB_PATH.parent.mkdir(exist_ok=True)
        g.db = sqlite3.connect(DB_PATH)
        g.db.row_factory = sqlite3.Row
        g.db.execute(
            """CREATE TABLE IF NOT EXISTS checks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT, job_title TEXT, score REAL,
                matched TEXT, missing TEXT)"""
        )
    return g.db


@app.teardown_appcontext
def close_db(_exc):
    db = g.pop("db", None)
    if db is not None:
        db.close()


def clean(text: str) -> str:
    return re.sub(r"[^a-z0-9+#/ ]", " ", text.lower())


def find_skills(text: str) -> set:
    t = " " + clean(text) + " "
    return {s for s in SKILLS if s in t}


def match_score(resume: str, jd: str) -> float:
    """TF-IDF cosine similarity, returned as a 0-100 percentage."""
    vectors = TfidfVectorizer(stop_words="english").fit_transform([resume, jd])
    return round(float(cosine_similarity(vectors[0], vectors[1])[0][0]) * 100, 1)


def extract_pdf_text(file_storage) -> str:
    """Read text from an uploaded resume PDF (in memory, never saved)."""
    reader = PdfReader(io.BytesIO(file_storage.read()))
    return "\n".join((page.extract_text() or "") for page in reader.pages).strip()


def donut_svg(score: float) -> str:
    """Score donut as inline SVG — no chart library, no CDN."""
    r, c = 70, 2 * 3.14159 * 70
    filled = c * min(score, 100) / 100
    return (
        f'<svg viewBox="0 0 180 180" class="donut" role="img" '
        f'aria-label="Match score {score}%">'
        f'<circle cx="90" cy="90" r="{r}" class="donut-bg"/>'
        f'<circle cx="90" cy="90" r="{r}" class="donut-fg" '
        f'stroke-dasharray="{filled:.1f} {c:.1f}"/>'
        f'<text x="90" y="88" class="donut-num">{score}%</text>'
        f'<text x="90" y="112" class="donut-lab">text similarity</text></svg>'
    )


def history_chart_svg(rows) -> str:
    """Bar chart of recent check scores as inline SVG."""
    if not rows:
        return ""
    rows = list(reversed(rows))  # oldest → newest, left → right
    w, h, pad, gap = 560, 180, 28, 14
    bw = (w - 2 * pad - gap * (len(rows) - 1)) / len(rows)
    bars = []
    for i, row in enumerate(rows):
        bh = max(4, (h - 2 * pad) * min(row["score"], 100) / 100)
        x, y = pad + i * (bw + gap), h - pad - bh
        bars.append(
            f'<rect x="{x:.0f}" y="{y:.0f}" width="{bw:.0f}" height="{bh:.0f}" rx="6" class="bar"/>'
            f'<text x="{x + bw / 2:.0f}" y="{y - 6:.0f}" class="bar-lab">{row["score"]}%</text>'
        )
    return (f'<svg viewBox="0 0 {w} {h}" class="chart" role="img" '
            f'aria-label="Score history chart">{"".join(bars)}</svg>')


@app.route("/", methods=["GET", "POST"])
def index():
    result, error, source = None, None, None
    resume, jd, title = SAMPLE_RESUME, SAMPLE_JD, "Junior Data Analyst / Python Developer"
    if request.method == "POST":
        resume = request.form.get("resume", "").strip()
        jd = request.form.get("jd", "").strip()
        title = request.form.get("title", "Untitled role").strip() or "Untitled role"
        upload = request.files.get("resume_pdf")
        if upload and upload.filename:
            if not upload.filename.lower().endswith(".pdf"):
                error = "Please upload the resume as a PDF file."
            else:
                try:
                    resume = extract_pdf_text(upload)
                    source = f"Resume text extracted from {upload.filename}"
                    if not resume:
                        error = "No readable text found in that PDF — paste the resume text instead."
                except Exception:
                    error = "That PDF could not be read — paste the resume text instead."
        if resume and jd and not error:
            score = match_score(resume, jd)
            jd_skills, resume_skills = find_skills(jd), find_skills(resume)
            matched = sorted(jd_skills & resume_skills)
            missing = sorted(jd_skills - resume_skills)
            coverage = round(100 * len(matched) / len(jd_skills)) if jd_skills else 0
            result = {
                "score": score, "matched": matched, "missing": missing,
                "coverage": coverage, "donut": donut_svg(score),
                "recommendations": [
                    {"skill": s, "action": RECOMMENDATIONS.get(
                        s, "Learn the basics, build one small proof, then add it honestly.")}
                    for s in missing
                ],
                "verdict": ("Strong match" if score >= 35 else
                            "Good match — close the gaps below" if score >= 18 else
                            "Low match — tailor the resume to this JD"),
            }
            db = get_db()
            db.execute(
                "INSERT INTO checks (created_at, job_title, score, matched, missing)"
                " VALUES (?, ?, ?, ?, ?)",
                (datetime.now().strftime("%d %b %Y, %I:%M %p"), title, score,
                 ", ".join(matched), ", ".join(missing)),
            )
            db.commit()
    history = get_db().execute(
        "SELECT * FROM checks ORDER BY id DESC LIMIT 8").fetchall()
    return render_template("index.html", result=result, history=history,
                           chart=history_chart_svg(history), error=error,
                           source=source, resume=resume, jd=jd, title=title)


@app.route("/clear", methods=["POST"])
def clear():
    db = get_db()
    db.execute("DELETE FROM checks")
    db.commit()
    return redirect(url_for("index"))


if __name__ == "__main__":
    app.run(debug=True, port=5000)
