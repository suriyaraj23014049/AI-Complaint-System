# Deploying the AI Complaint System

## 1. Run it on your own computer

```bash
cd AI_Complaint_System
pip install -r requirements.txt
python app.py                       # http://127.0.0.1:5000
```

To run the automated tests (about 1 minute; they use a temporary copy of the data, never your real database):

```bash
python -m unittest tests.test_app -v
```

## 2. Before the site goes public (checklist)

- [x] Administrator account: `administrator` (password set)
- [x] Manager password changed
- [x] Old demo password `employee123` disabled
- [x] Worker account `employee` (IT department)
- [ ] **Add at least one employee for Maintenance, Finance and HR** in *Employee Management*. Until then, complaints in those departments wait as "Not Available". They are handed out automatically as soon as an employee for that department is added.
- [x] Repository is public. `company.db` holds only sample complaints and salted (scrypt) password hashes, never plain passwords. Don't commit real user data, `.secret_key` or `notifications.log`.

Account passwords can also be set from the command line: `python -m database.set_password <username>`

Security built in: CSRF protection on every form, hashed passwords, a lockout after 10 failed logins from one IP address (for 15 minutes), a 5 MB upload limit, private evidence files and role-based access.

## 3. Settings (environment variables)

| Variable | What it does | Recommended on a server |
|---|---|---|
| `DATA_DIR` | Folder for the database, training data, models, uploads and log. On first start the bundled data is copied there. | `/data` (already set in the Dockerfile) |
| `SECRET_KEY` | Signs login sessions. If it isn't set, a random key is created and saved in `DATA_DIR/.secret_key`. | A long random string |
| `SESSION_COOKIE_SECURE` | Sends cookies only over HTTPS. | `1` |
| `PORT` | Port to listen on. | Set by the host (the Dockerfile defaults to 7860) |

**Persistent storage is required.** SQLite and the AI Lab write files. Without a persistent disk mounted at `DATA_DIR`, every restart or redeploy goes back to the original data and new complaints are lost.

**Memory and AI modes:**
* **Full AI** (`requirements.txt` / `Dockerfile`): sentence embeddings, about **1–1.5 GB RAM**.
* **AI lite** (`requirements-lite.txt`, or `AI_LITE=1`): TF-IDF similarity instead of embeddings, small enough for **512 MB free plans**. The classifiers, all pages and all features are the same. The lite mode switches on automatically when `sentence-transformers` isn't installed.

## FREE: Render free plan with AI lite (recommended for students)

The repository contains `render.yaml`, so Render sets everything up by itself.

1. Go to **render.com** → **Get Started** → **Sign up with GitHub**.
2. When asked which repositories Render may access, allow **AI-Complaint-System**.
3. In the Render dashboard: **New +** → **Blueprint** → pick **AI-Complaint-System** → **Apply**.
4. Wait for **Live** (about 3–5 minutes). Your link is `https://ai-complaint-system.onrender.com`, or similar; it's shown at the top of the service page.

Free plan limits: the site sleeps after 15 minutes with no visitors (the next visit takes about 1 minute to wake it), and complaints entered online are lost when it restarts or redeploys. Accounts and employees come from `company.db` in the repository, so they always come back. Every `git push` redeploys automatically.

## 4. Option A: Hugging Face Spaces (Docker Spaces now need a PRO subscription)

1. Create an account at huggingface.co, then go to **New Space**, choose **Docker**, then **Blank**, and set visibility to *Private* (you can make it public later).
2. The Space reads its settings from a block at the very top of `README.md`. Add this block before pushing to the Space:
   ```yaml
   ---
   title: AI Complaint System
   sdk: docker
   app_port: 7860
   ---
   ```
3. Push the project to the Space with git (see section 8).
4. In **Settings → Variables and secrets**, add the secret `SECRET_KEY` and the variable `SESSION_COOKIE_SECURE` = `1`.
5. Optional but recommended: **Settings → Persistent storage** (paid, about $5/month). It mounts at `/data`, which is already the app's `DATA_DIR`. Without it, data resets whenever the Space restarts.
6. The build takes about 5–10 minutes. Your URL is `https://<username>-<space-name>.hf.space`.

## 5. Option B: Render (about $7/month, data persists)

1. Push the project to a **private** GitHub repo.
2. On render.com, go to **New → Web Service**, pick the repo and choose **Docker** as the runtime.
3. Instance type: **Standard (2 GB)**. The 512 MB plans will crash.
4. **Disks:** add a disk with mount path `/data` and 1 GB of space.
5. **Environment:** add `SECRET_KEY` (click "Generate") and `SESSION_COOKIE_SECURE` = `1`.
6. **Health check path:** `/healthz`.
7. Deploy. Your URL is `https://<service-name>.onrender.com`.

## 6. Option C: any VPS or other Docker host

```bash
docker build -t complaint-system .
docker run -d -p 80:7860 -v complaint-data:/data \
  -e SECRET_KEY=change-me -e SESSION_COOKIE_SECURE=1 complaint-system
```

Put a reverse proxy such as Caddy or nginx with HTTPS in front of it.

## 7. Notes

* The Docker image uses **Python 3.14 and the exact library versions** the app was tested with. The `.pkl` models depend on the scikit-learn version. If they ever fail to load, the app falls back to semantic matching, and clicking **Retrain Model** in AI Lab rebuilds them.
* Run gunicorn with **one worker** (the Dockerfile already does). The models are kept in memory, and SQLite works best with a single writer process.
* Notifications are still written to `notifications.log` (see `utils/notify.py`). To send real emails, replace the body of `send_notification` with SMTP or an email API.

## 8. Pushing the code (git)

The project folder is already a git repository with everything committed. Backups, logs, `.secret_key` and uploads are excluded. To send it to a host:

```bash
cd AI_Complaint_System
# Hugging Face Space:
git remote add space https://huggingface.co/spaces/<username>/<space-name>
git push space main
# or GitHub (for Render):
git remote add origin https://github.com/<username>/<repo>.git
git push -u origin main
```

When git asks for a password, Hugging Face needs an **access token** (Settings → Access Tokens, with "write" permission), not your account password.

After changing data on your PC, for example adding employees, commit the database again with `git add company.db && git commit -m "Update data"` before pushing. On the server, data entered online lives in `/data` and is not overwritten by a push.

**If Hugging Face rejects the push because of binary files** (`company.db`, `.pkl`), track them with Git LFS once, then push again:

```bash
git lfs install
git lfs track "*.db" "*.pkl"
git add .gitattributes && git add --renormalize . && git commit -m "Track binaries with LFS"
```
