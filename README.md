---
title: AI Complaint System
emoji: 🛰️
colorFrom: blue
colorTo: purple
sdk: docker
app_port: 7860
pinned: false
---

# AI Complaint Prioritization System

A Flask web app that uses machine learning to classify, prioritise and assign workplace complaints.

* **Users** submit complaints (optionally anonymously, with evidence files), get a tracking ID, track their status and rate the resolution. They can register to see all their complaints in one place.
* **Workers (employees)** log in to see and complete the tickets assigned to them.
* **Administrators** get a dashboard, complaint management, analytics, CSV reports, employee management, an AI Lab (training data, retraining, accuracy history) and a Systemic Issue Radar that detects recurring problems.

**AI:** Naive Bayes classifiers for category, priority and estimated time, with sentence-embedding (all-MiniLM-L6-v2) semantic matching as a fallback. Complaints are assigned to the least-busy employee of the matching department. On small free hosting, an **AI lite** mode uses TF-IDF similarity instead of sentence embeddings (see DEPLOYMENT.md).

* Run locally: `pip install -r requirements.txt` then `python app.py`
* Tests: `python -m unittest tests.test_app -v`
* Deployment: see [DEPLOYMENT.md](DEPLOYMENT.md)
