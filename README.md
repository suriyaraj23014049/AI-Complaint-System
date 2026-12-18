# Self-Learning Grievance Redressal & Workforce Balancing System
### (AI Complaint System)

A web application that uses machine learning to **classify, prioritise and assign complaints automatically**, balance the workload across employees, and **detect recurring problems** reported by many people.

| | |
|---|---|
| **Student** | Suriya Raj K, B.E. CSE |
| **Team No.** | 309 |
| **Mentor** | Ms. P. PonmathiJeba Kiruba |
| **Course** | 19CS702: Project Work |

---

## 1. Problem Statement

In colleges, offices and apartment complexes, complaints are usually raised by phone, email or a paper register. Someone has to read each one, decide which department it belongs to and how urgent it is, and forward it by hand. As a result:

* complaints wait in a queue until someone reads them;
* urgent problems are handled first-come-first-served instead of by priority;
* some staff are overloaded while others are idle;
* the same problem (for example "Wi-Fi not working in Block A") is reported by many people and handled as many separate tickets;
* the person who complained cannot see what is happening to their complaint.

## 2. Proposed Solution

* The user types the complaint in plain language.
* The AI predicts the **department** (IT / HR / Finance / Maintenance), the **priority** (High / Medium / Low) and the **estimated time to resolve**.
* The system assigns the complaint to the **least-busy employee** of that department.
* The user receives a **tracking ID**, can follow the status and can rate the resolution.
* When an administrator corrects a wrong prediction, the correction is added to the training data and the model **retrains itself** (self-learning).
* The **Systemic Issue Radar** groups similar complaints from 3 or more different people in the last 7 days and escalates them to High priority.

## 3. Features

| Role | What they can do |
|---|---|
| **User (complainant)** | Submit a complaint (optionally anonymous, with an evidence file up to 5 MB), get a tracking ID, track status, give a 1–5 star rating, and register to see all their complaints in one place |
| **Worker (employee)** | Log in, see only the tickets assigned to them, and mark them completed |
| **Administrator / Manager** | Dashboard, view, filter, archive and delete complaints, Employee Management (add or remove employees and reset passwords), AI Lab (training data, retrain, accuracy history), AI Analysis, CSV reports, Social Impact page and Systemic Issue Radar |

**Security:** hashed passwords (scrypt), CSRF protection on every form, role-based access, a lockout after 10 failed logins from one IP address for 15 minutes, private evidence files and an upload size limit.

## 4. Screenshots

| Home page | Complaint form |
|---|---|
| ![Home](docs/screenshots/welcome.png) | ![Complaint form](docs/screenshots/complaint.png) |
| **Admin dashboard** | **Systemic Issue Radar** |
| ![Dashboard](docs/screenshots/dashboard.png) | ![Radar](docs/screenshots/hotspots.png) |

*(The screenshots use sample complaints.)*

## 5. System Architecture

```mermaid
flowchart LR
    U[User] -->|complaint text| W[Flask web app]
    W --> P[AI prediction<br/>Naive Bayes]
    P -->|low confidence| S[Semantic match<br/>embeddings / TF-IDF]
    P --> A[Workload-balanced<br/>assignment]
    S --> A
    A --> DB[(SQLite database)]
    DB --> H[Systemic Issue Radar<br/>similarity clustering]
    H -->|escalate to High| DB
    DB --> E[Worker dashboard]
    DB --> D[Admin dashboard<br/>reports and AI Lab]
    D -->|corrections| T[Retrain model]
    T --> P
```

## 6. Algorithms

**1. Classification (category, priority, time).** Three scikit-learn pipelines: `CountVectorizer` followed by `MultinomialNB` (Multinomial Naive Bayes).
The overall confidence is the average of the category and priority probabilities. If it is **below 0.35**, the system instead uses the label of the most similar complaint in the training data (semantic nearest neighbour).

**2. Semantic similarity**
* Full mode: sentence embeddings (`all-MiniLM-L6-v2`) and cosine similarity.
* Lite mode (for small free servers): TF-IDF vectors and cosine similarity.

**3. Workload balancing.** The complaint goes to the employee of the predicted department who has the **fewest pending tickets**. If the department has no employee yet, the complaint waits as "Not Available". It is assigned automatically as soon as an employee is added.

**4. Systemic Issue Radar.** The system computes pairwise similarity for the complaints of the last 7 days. Pairs above the threshold (0.60 full / 0.40 lite) are linked, and linked complaints are grouped with union-find. A group reported by **3 or more different people** is a hotspot: all its complaints are escalated to High priority and a notification is sent.

**5. Self-learning.** An administrator correction is appended to `ai/dataset.csv`. The models are then retrained and evaluated with stratified k-fold cross-validation, and the new accuracy is stored in the history.

## 7. Results

| Metric | Value |
|---|---|
| Training examples | 72 labelled complaints (IT 18, HR 24, Finance 12, Maintenance 18) |
| Category accuracy (3-fold cross-validation) | **73.6 %** |
| Priority accuracy (3-fold cross-validation) | **54.2 %** |
| Automated tests | **24 / 24 passing** |

Accuracy rises as more data is added (learning curve, category: 45.0 % with 18 examples → 65.5 % with 61 examples), so the self-learning loop improves the system over time.

## 8. Test Cases

The automated tests are in [`tests/test_app.py`](tests/test_app.py). They run on a temporary copy of the data, never on the real database.

| # | Test case | Expected result |
|---|---|---|
| 1 | Submit a valid complaint | Saved with AI category, priority and confidence; status "Pending" |
| 2 | Track with "C-007", "C007", "7" or "c7" | The same complaint is found |
| 3 | Track a non-existent ID | "No complaint found" |
| 4 | Submit without a name | Error message, no crash |
| 5 | Give feedback before the complaint is completed | Refused (403); a rating outside 1–5 is rejected; only one rating allowed |
| 6 | Register, log in and submit a complaint | The complaint appears in "My Complaints" |
| 7 | Admin login with a wrong password 10 times | IP address locked for 15 minutes |
| 8 | Worker opens or completes another worker's ticket | Refused |
| 9 | Add an employee with a username that already exists | Friendly error (400) |
| 10 | Add an employee to a department with waiting complaints | Waiting complaints are assigned to that employee |
| 11 | Admin corrects a wrong prediction | Complaint updated and the model retrains |
| 12 | Form posted without CSRF token | Rejected (400) |
| 13 | Delete through a GET link | Not allowed (405) |
| 14 | Employee account opens Employee Management or AI Lab | Forbidden (403) |
| 15 | Evidence file uploaded | Only visible to logged-in admins |

Run them with:

```bash
python -m unittest tests.test_app -v
```

## 9. Tech Stack

| Layer | Technology |
|---|---|
| Backend | Python 3, Flask 3, Werkzeug |
| Machine learning | scikit-learn (Naive Bayes, TF-IDF), sentence-transformers, pandas, joblib |
| Database | SQLite |
| Frontend | HTML, Jinja2 templates, CSS (responsive) |
| Deployment | Gunicorn, Render (free plan), Docker |

## 10. Project Structure

```
app.py               Flask routes (users, workers, admin)
config.py            paths and database helpers
wsgi.py              entry point for gunicorn
ai/
  predict.py         prediction + semantic similarity
  train_model.py     training, cross-validation, learning curve
  assign_staff.py    workload-balanced assignment
  hotspot.py         Systemic Issue Radar
  dataset.csv        labelled training data
templates/           HTML pages
static/              CSS
database/            setup, migration and password tools
tests/test_app.py    automated tests
utils/notify.py      notifications
```

## 11. How to Run

```bash
git clone https://github.com/suriyaraj23014049/AI-Complaint-System.git
cd AI-Complaint-System
pip install -r requirements.txt        # or requirements-lite.txt (smaller, no PyTorch)
python app.py                          # open http://127.0.0.1:5000
```

Online deployment (Render free plan, Docker and others) is explained in [DEPLOYMENT.md](DEPLOYMENT.md).

## 12. Future Scope

* Email or SMS notifications to users and employees
* Support for Tamil and other regional languages
* A mobile app
* More training data, to improve priority accuracy
* An SLA dashboard showing overdue complaints per department

## 13. References

1. Scikit-learn: Machine Learning in Python, Pedregosa et al., JMLR 12, 2011. https://scikit-learn.org
2. N. Reimers and I. Gurevych, "Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks", EMNLP 2019.
3. Flask documentation. https://flask.palletsprojects.com
4. C. D. Manning, P. Raghavan and H. Schütze, *Introduction to Information Retrieval*, Cambridge University Press, 2008 (Naive Bayes, TF-IDF).
5. OWASP Cheat Sheet Series: CSRF Prevention, Password Storage. https://cheatsheetseries.owasp.org

## 14. License

This project is released under the [MIT License](LICENSE).
