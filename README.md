# AI Job Match — Resume Screener & Job Match Dashboard

A small project by **Akash Ramesh** (2026 B.Tech, Artificial Intelligence
and Data Science, Kamaraj College of Engineering and Technology).

I kept sending the same resume to every company. This tool helps me check
one resume against one job description before I apply, so I can tailor it
honestly instead of guessing.

## What it does
- **Resume PDF upload** — text is extracted from the PDF with pypdf
  (in memory, the file is never saved). Pasting text also works.
- **Match score** — TF-IDF + cosine similarity (scikit-learn) between the
  resume text and the job-description text, shown as a percentage with a
  donut chart.
- **Skill coverage** — matched vs missing skills from a curated skill
  list, with a coverage meter.
- **Skill-gap plan** — one concrete next step for every missing skill:
  learn it and build a small proof, never just add the keyword.
- **History dashboard** — every check is saved in SQLite, with a bar
  chart of recent scores so I can see if tailoring actually helps.

> Honest note: the score is plain text similarity. It is a guide for
> tailoring a resume, not a hiring prediction, and there are no invented
> accuracy numbers in this project.

## Tech stack
Python · Flask · scikit-learn (TF-IDF, cosine similarity) · pypdf ·
SQLite (SQL) · HTML · CSS · inline SVG charts (no chart library)

## Run it
```bash
pip install -r requirements.txt
python app.py
# open http://127.0.0.1:5000
```
Sample resume + job description are pre-filled — click **Analyse match**,
or upload your own resume PDF.

## How it works
1. `pypdf` extracts text from the uploaded resume PDF.
2. `TfidfVectorizer` converts resume and JD into TF-IDF vectors.
3. `cosine_similarity` measures how close the two texts are (0–100%).
4. Skill keywords are searched in both texts; JD skills missing from the
   resume become gaps, each with a suggested next step.
5. The result is inserted into SQLite (`data/job_match.db`) and shown in
   the history chart and table.

## What I learned
- How TF-IDF and cosine similarity actually work, not just calling a library.
- Handling file uploads safely in Flask (size cap, type check, in-memory).
- Drawing charts with plain SVG instead of pulling in a heavy library.
- Why keyword stuffing is wrong: the goal is honestly showing real skills
  in the words the JD uses.

## Next improvements
- Skill synonyms (e.g. "ML" = "machine learning")
- Compare one resume against several JDs at once
- Export the skill-gap plan as a checklist

## Author
Akash Ramesh — Madurai, Tamil Nadu · Open to fresher AI / Data / Software
roles in Chennai, Madurai and Dubai (UAE visa sponsorship required).
LinkedIn: linkedin.com/in/akashrameshsp · GitHub: github.com/Akash-btech
