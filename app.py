import os
import re
import io
import csv
import time
import secrets
import sqlite3
import threading
from collections import defaultdict
from datetime import datetime, timedelta
from functools import wraps

import pandas as pd
from flask import (Flask, render_template, request, redirect, session, Response,
                   abort, send_from_directory)
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename
from werkzeug.middleware.proxy_fix import ProxyFix

import config

# Data folder + schema must be ready BEFORE the AI modules load (they read the dataset at import)
config.seed_data_dir()
config.init_db()

from ai.predict import predict_complaint
from ai.assign_staff import assign_staff
from utils.notify import send_notification
from ai.train_model import train_and_save, load_history, summarize_history, build_chart_data
from ai import predict as predict_module
from ai.hotspot import detect_hotspots, scan_and_escalate

app = Flask(__name__)
# Hosting platforms put one proxy in front of the app; this gives us the real client IP
app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1, x_proto=1)
app.secret_key = config.get_secret_key()
app.config.update(
    MAX_CONTENT_LENGTH=5 * 1024 * 1024,          # 5 MB upload limit
    SESSION_COOKIE_HTTPONLY=True,
    # COOKIE_IFRAME=1 when the site is shown inside another site's frame (e.g. a Hugging Face Space page).
    # Forms stay protected by the CSRF token either way.
    SESSION_COOKIE_SAMESITE="None" if os.environ.get("COOKIE_IFRAME") == "1" else "Lax",
    SESSION_COOKIE_PARTITIONED=os.environ.get("COOKIE_IFRAME") == "1",
    SESSION_COOKIE_SECURE=os.environ.get("SESSION_COOKIE_SECURE") == "1" or os.environ.get("COOKIE_IFRAME") == "1",
)

UPLOAD_FOLDER = config.UPLOAD_FOLDER
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "pdf"}
DEPARTMENTS = ["IT", "Finance", "HR", "Maintenance"]
CATEGORIES = ["IT", "Maintenance", "Finance", "HR"]
PRIORITIES = ["High", "Medium", "Low"]

# Shipped demo passwords - users still on these get a warning on the dashboard
DEFAULT_PASSWORDS = {"admin": "admin123", "manager": "manager123", "employee": "employee123"}

EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def parse_hours(estimated_time_str):
    match = re.search(r"(\d+)", estimated_time_str or "")
    return int(match.group(1)) if match else 24


def parse_tracking_id(raw):
    """Accepts C007, C-007, c7, 007, 7 ..."""
    match = re.search(r"\d+", raw or "")
    return int(match.group(0)) if match else None


def now_str():
    return datetime.now().strftime("%Y-%m-%d %H:%M")


def fetch_complaint(id):
    with config.db() as connection:
        return connection.execute("SELECT * FROM complaints WHERE id=?", (id,)).fetchone()


def count(cursor, sql, params=()):
    cursor.execute(sql, params)
    return cursor.fetchone()[0]


# ---------------- LOGIN ATTEMPT LIMIT (brute-force protection) ----------------

MAX_FAILED_LOGINS = 10          # per IP address ...
LOCKOUT_SECONDS = 15 * 60       # ... within 15 minutes
_failed_logins = defaultdict(list)
_failed_lock = threading.Lock()


def _recent_failures(ip):
    cutoff = time.time() - LOCKOUT_SECONDS
    _failed_logins[ip] = [t for t in _failed_logins[ip] if t > cutoff]
    return _failed_logins[ip]


def login_locked():
    with _failed_lock:
        return len(_recent_failures(request.remote_addr)) >= MAX_FAILED_LOGINS


def record_failed_login():
    with _failed_lock:
        _recent_failures(request.remote_addr).append(time.time())


def clear_failed_logins():
    with _failed_lock:
        _failed_logins.pop(request.remote_addr, None)


LOCKED_MESSAGE = "Too many failed login attempts. Please wait 15 minutes and try again."


# ---------------- CSRF PROTECTION ----------------

def csrf_token():
    if "_csrf" not in session:
        session["_csrf"] = secrets.token_hex(16)
    return session["_csrf"]


app.jinja_env.globals["csrf_token"] = csrf_token


@app.before_request
def csrf_protect():
    if request.method == "POST":
        token = request.form.get("csrf_token", "")
        if not token or not secrets.compare_digest(token, session.get("_csrf", "")):
            abort(400, "Your form expired. Please go back, refresh the page and try again.")


@app.context_processor
def inject_public_user():
    return {"public_user_name": session.get("public_user_name")}


# ---------------- ERROR PAGES ----------------

@app.errorhandler(400)
@app.errorhandler(403)
@app.errorhandler(404)
@app.errorhandler(405)
@app.errorhandler(413)
@app.errorhandler(500)
def handle_error(e):
    code = getattr(e, "code", 500)
    messages = {
        400: "Bad request.",
        403: "You don't have permission to view this page.",
        404: "We couldn't find that page or complaint.",
        405: "That action isn't allowed this way.",
        413: "The attached file is too large (maximum 5 MB).",
        500: "Something went wrong on our side. Please try again.",
    }
    description = getattr(e, "description", None)
    message = description if code in (400, 403) and description else messages.get(code, "Error")
    return render_template("error.html", code=code, message=message), code


# ---------------- ACCESS CONTROL ----------------

def login_required(f):
    @wraps(f)
    def wrapper(*args, **kwargs):
        if not session.get("admin_user"):
            return redirect("/login")
        return f(*args, **kwargs)
    return wrapper


def admin_only(f):
    @wraps(f)
    def wrapper(*args, **kwargs):
        if not session.get("admin_user"):
            return redirect("/login")
        if session.get("role") != "Admin":
            abort(403, "Access denied: Admins only.")
        return f(*args, **kwargs)
    return wrapper


def worker_login_required(f):
    @wraps(f)
    def wrapper(*args, **kwargs):
        if not session.get("worker_name"):
            return redirect("/worker_login")
        return f(*args, **kwargs)
    return wrapper


def public_login_required(f):
    @wraps(f)
    def wrapper(*args, **kwargs):
        if not session.get("public_user_id"):
            return redirect("/user_login")
        return f(*args, **kwargs)
    return wrapper


# ---------------- HEALTH CHECK (for hosting platforms) ----------------

@app.route("/favicon.ico")
def favicon():
    return "", 204


@app.route("/healthz")
def healthz():
    return {"status": "ok"}


# ---------------- LOGIN ----------------

@app.route("/")
def welcome():
    return render_template("welcome.html")


@app.route("/login")
def admin_login():
    return render_template("login.html", error="")


@app.route("/admin_login", methods=["POST"])
def check_login():

    if login_locked():
        return render_template("login.html", error=LOCKED_MESSAGE), 429

    username = request.form.get("username", "").strip()
    password = request.form.get("password", "")

    with config.db() as connection:
        user = connection.execute(
            "SELECT password, role FROM users WHERE username=?", (username,)
        ).fetchone()

    if user and check_password_hash(user[0], password):
        clear_failed_logins()
        session.pop("admin_user", None)
        session["admin_user"] = username
        session["role"] = user[1]
        session["default_pw"] = DEFAULT_PASSWORDS.get(username) == password
        return redirect("/dashboard")

    record_failed_login()
    return render_template("login.html", error="Invalid Username or Password")


@app.route("/logout")
def logout():
    session.clear()
    return redirect("/")


@app.route("/change_password", methods=["GET", "POST"])
@login_required
def change_password():

    error = None
    success = None

    if request.method == "POST":
        current = request.form.get("current_password", "")
        new = request.form.get("new_password", "")
        confirm = request.form.get("confirm_password", "")

        with config.db() as connection:
            row = connection.execute(
                "SELECT password FROM users WHERE username=?", (session["admin_user"],)
            ).fetchone()

            if not row or not check_password_hash(row[0], current):
                error = "Current password is incorrect."
            elif len(new) < 8:
                error = "New password must be at least 8 characters."
            elif new != confirm:
                error = "New passwords do not match."
            elif new == current:
                error = "New password must be different from the current one."
            else:
                connection.execute(
                    "UPDATE users SET password=? WHERE username=?",
                    (generate_password_hash(new), session["admin_user"])
                )
                session["default_pw"] = False
                success = "Password changed successfully."

    return render_template("change_password.html", error=error, success=success)


# ---------------- WORKER LOGIN ----------------

@app.route("/worker_login")
def worker_login():
    return render_template("worker_login.html", error="")


@app.route("/worker_login", methods=["POST"])
def worker_login_check():

    if login_locked():
        return render_template("worker_login.html", error=LOCKED_MESSAGE), 429

    username = request.form.get("username", "").strip()
    password = request.form.get("password", "")

    with config.db() as connection:
        worker = connection.execute(
            "SELECT name, password FROM staff WHERE username=?", (username,)
        ).fetchone()

    if worker and check_password_hash(worker[1], password):
        clear_failed_logins()
        session["worker_name"] = worker[0]
        return redirect("/worker_dashboard/" + worker[0])

    record_failed_login()
    return render_template("worker_login.html", error="Invalid Username or Password")


@app.route("/worker_logout")
def worker_logout():
    session.pop("worker_name", None)
    return redirect("/")


@app.route("/worker_dashboard/<worker>")
@worker_login_required
def worker_dashboard(worker):

    # A worker may only see their own tickets
    if worker != session["worker_name"]:
        return redirect("/worker_dashboard/" + session["worker_name"])

    with config.db() as connection:
        complaints = connection.execute(
            "SELECT * FROM complaints WHERE assigned_to=? AND status!='Archived'", (worker,)
        ).fetchall()

    return render_template("worker_dashboard.html", complaints=complaints, worker=worker, now=now_str())


@app.route("/worker_complete/<int:id>/<worker>", methods=["POST"])
@worker_login_required
def worker_complete(id, worker):

    me = session["worker_name"]

    with config.db() as connection:
        # only tickets actually assigned to the logged-in worker can be completed
        connection.execute(
            "UPDATE complaints SET status='Completed' WHERE id=? AND assigned_to=? AND status='Pending'",
            (id, me)
        )

    return redirect("/worker_dashboard/" + me)


# ---------------- PUBLIC USER ACCOUNTS (registration) ----------------

@app.route("/register", methods=["GET", "POST"])
def register():

    error = None
    form = {"full_name": "", "email": ""}

    if request.method == "POST":
        full_name = request.form.get("full_name", "").strip()
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        confirm = request.form.get("confirm_password", "")
        form = {"full_name": full_name, "email": email}

        if not full_name:
            error = "Please enter your full name."
        elif not EMAIL_RE.match(email):
            error = "Please enter a valid email address."
        elif len(password) < 6:
            error = "Password must be at least 6 characters."
        elif password != confirm:
            error = "Passwords do not match."
        else:
            try:
                with config.db() as connection:
                    cur = connection.execute(
                        "INSERT INTO public_users(full_name, email, password, created_at) VALUES (?,?,?,?)",
                        (full_name, email, generate_password_hash(password), now_str())
                    )
                    user_id = cur.lastrowid
            except sqlite3.IntegrityError:
                error = "An account with this email already exists. Please log in."
            else:
                session["public_user_id"] = user_id
                session["public_user_name"] = full_name
                return redirect("/my_complaints")

    return render_template("register.html", error=error, form=form)


@app.route("/user_login", methods=["GET", "POST"])
def user_login():

    error = None
    email = ""

    if request.method == "POST" and login_locked():
        return render_template("user_login.html", error=LOCKED_MESSAGE, email=""), 429

    if request.method == "POST":
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")

        with config.db() as connection:
            row = connection.execute(
                "SELECT id, full_name, password FROM public_users WHERE email=?", (email,)
            ).fetchone()

        if row and check_password_hash(row[2], password):
            clear_failed_logins()
            session["public_user_id"] = row[0]
            session["public_user_name"] = row[1]
            next_url = request.args.get("next", "")
            return redirect(next_url if next_url in ("/complaint",) else "/my_complaints")

        record_failed_login()
        error = "Invalid email or password."

    return render_template("user_login.html", error=error, email=email)


@app.route("/user_logout")
def user_logout():
    session.pop("public_user_id", None)
    session.pop("public_user_name", None)
    return redirect("/user")


@app.route("/my_complaints")
@public_login_required
def my_complaints():

    with config.db() as connection:
        complaints = connection.execute(
            "SELECT * FROM complaints WHERE user_id=? ORDER BY id DESC", (session["public_user_id"],)
        ).fetchall()

    return render_template("user_view.html", complaints=complaints,
                           username=session["public_user_name"], now=now_str())


@app.route("/my_complaints/delete/<int:id>", methods=["POST"])
@public_login_required
def my_complaint_delete(id):

    with config.db() as connection:
        connection.execute(
            "DELETE FROM complaints WHERE id=? AND user_id=?", (id, session["public_user_id"])
        )

    return redirect("/my_complaints")


# ---------------- COMPLAINT PAGE ----------------

@app.route("/complaint")
def complaint():
    return render_template("complaint.html", error=None, form={})


# ---------------- SAVE COMPLAINT ----------------

@app.route("/submit_complaint", methods=["POST"])
def submit_complaint():

    is_anonymous = 1 if request.form.get("anonymous") == "on" else 0
    name = "Anonymous" if is_anonymous else request.form.get("name", "").strip()
    department = request.form.get("department", "")
    complaint_text = request.form.get("complaint", "").strip()

    error = None
    if not complaint_text:
        error = "Please describe your complaint."
    elif not is_anonymous and not name:
        error = "Please enter your name, or tick 'Submit anonymously'."
    elif department not in DEPARTMENTS:
        error = "Please choose a valid department."

    file = request.files.get("attachment")
    if not error and file and file.filename and not allowed_file(file.filename):
        error = "Evidence must be a PNG, JPG or PDF file."

    if error:
        return render_template("complaint.html", error=error, form=request.form), 400

    category, priority, estimated_time, assigned_staff, confidence = predict_complaint(complaint_text)

    # handle optional evidence file
    attachment_path = None
    if file and file.filename:
        safe_name = f"{datetime.now().strftime('%Y%m%d%H%M%S')}_{secure_filename(file.filename)}"
        file.save(os.path.join(UPLOAD_FOLDER, safe_name))
        attachment_path = f"uploads/{safe_name}"

    created_at = now_str()
    due_date = (datetime.now() + timedelta(hours=parse_hours(estimated_time))).strftime("%Y-%m-%d %H:%M")

    # Anonymous complaints are never linked to an account, to protect the reporter
    user_id = None if is_anonymous else session.get("public_user_id")

    with config.db() as connection:
        cursor = connection.cursor()
        cursor.execute("""
        INSERT INTO complaints
        (name, department, complaint, category, priority, estimated_time, status, assigned_to,
         created_at, due_date, is_anonymous, attachment, feedback_rating, feedback_comment, confidence, user_id)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL, ?, ?)
        """, (
            name, department, complaint_text, category, priority, estimated_time,
            "Pending", assigned_staff, created_at, due_date, is_anonymous, attachment_path,
            confidence, user_id
        ))
        new_id = cursor.lastrowid

    if assigned_staff and assigned_staff != "Not Available":
        send_notification(
            assigned_staff,
            "New Complaint Assigned",
            f"Complaint C{new_id:03d} ({priority} priority, {category}) has been assigned to you. Due by {due_date}."
        )
    try:
        scan_and_escalate()
    except Exception as e:
        print("Hotspot scan failed:", e)

    return redirect(f"/complaint_submitted/{new_id}")


@app.route("/complaint_submitted/<int:id>")
def complaint_submitted(id):

    complaint_row = fetch_complaint(id)
    if not complaint_row:
        abort(404)

    return render_template("complaint_submitted.html", complaint=complaint_row)


@app.route("/track_complaint", methods=["GET", "POST"])
def track_complaint():

    complaint_row = None
    error = None

    if request.method == "POST":
        track_id = parse_tracking_id(request.form.get("tracking_id", ""))

        if track_id:
            complaint_row = fetch_complaint(track_id)

        if not complaint_row:
            error = "No complaint found with that tracking ID."

    return render_template("track_complaint.html", complaint=complaint_row, error=error, now=now_str())


# ---------------- FEEDBACK ----------------

@app.route("/feedback/<int:id>", methods=["GET", "POST"])
def feedback(id):

    complaint_row = fetch_complaint(id)
    if not complaint_row:
        abort(404)

    owner_id = complaint_row[16] if len(complaint_row) > 16 else None
    if owner_id and owner_id != session.get("public_user_id"):
        return redirect("/user_login")

    if complaint_row[7] != "Completed":
        abort(403, "Feedback can only be given once the complaint is completed.")
    if complaint_row[13]:
        abort(403, "Feedback has already been submitted for this complaint.")

    if request.method == "POST":
        try:
            rating = int(request.form.get("rating", ""))
        except ValueError:
            rating = 0
        if rating not in range(1, 6):
            abort(400, "Please choose a rating between 1 and 5.")

        comment = request.form.get("comment", "").strip()[:1000]
        with config.db() as connection:
            connection.execute(
                "UPDATE complaints SET feedback_rating=?, feedback_comment=? WHERE id=?",
                (rating, comment, id)
            )
        return redirect("/track_complaint")

    return render_template("feedback.html", complaint=complaint_row)


# ---------------- EVIDENCE FILES (staff only) ----------------

@app.route("/uploads/<path:filename>")
def uploaded_file(filename):
    if not (session.get("admin_user") or session.get("worker_name")):
        return redirect("/login")
    return send_from_directory(UPLOAD_FOLDER, filename)


# ---------------- VIEW COMPLAINTS ----------------

@app.route("/view_complaints")
@login_required
def view_complaints():

    status = request.args.get("status", "")
    priority = request.args.get("priority", "")
    department = request.args.get("department", "")

    query = "SELECT * FROM complaints WHERE status!='Archived'"
    params = []

    if status:
        query += " AND status=?"
        params.append(status)
    if priority:
        query += " AND priority=?"
        params.append(priority)
    if department:
        query += " AND department=?"
        params.append(department)

    with config.db() as connection:
        complaints = connection.execute(query, params).fetchall()

    return render_template(
        "view_complaints.html",
        complaints=complaints,
        filters={"status": status, "priority": priority, "department": department},
        now=now_str()
    )


@app.route("/delete/<int:id>", methods=["POST"])
@login_required
def delete_complaint(id):
    with config.db() as connection:
        connection.execute("DELETE FROM complaints WHERE id=?", (id,))
    return redirect("/view_complaints")


@app.route("/complete/<int:id>", methods=["POST"])
@login_required
def complete_complaint(id):
    with config.db() as connection:
        connection.execute("UPDATE complaints SET status='Completed' WHERE id=?", (id,))
    return redirect("/view_complaints")


@app.route("/archive/<int:id>", methods=["POST"])
@login_required
def archive_complaint(id):
    with config.db() as connection:
        connection.execute("UPDATE complaints SET status='Archived' WHERE id=?", (id,))
    return redirect("/view_complaints")


# ---------------- DASHBOARD ----------------

@app.route("/dashboard")
@login_required
def dashboard():

    with config.db() as connection:
        cursor = connection.cursor()
        total = count(cursor, "SELECT COUNT(*) FROM complaints")
        pending = count(cursor, "SELECT COUNT(*) FROM complaints WHERE status='Pending'")
        high = count(cursor, "SELECT COUNT(*) FROM complaints WHERE priority='High'")
        completed = count(cursor, "SELECT COUNT(*) FROM complaints WHERE status='Completed'")

    try:
        active_hotspots = len(detect_hotspots())
    except Exception:
        active_hotspots = 0

    return render_template(
        "dashboard.html",
        total=total, pending=pending, high=high, completed=completed,
        active_hotspots=active_hotspots,
        role=session.get("role"), admin_user=session.get("admin_user"),
        default_pw=session.get("default_pw")
    )


# ---------------- AI ANALYSIS ----------------

@app.route("/analysis")
@login_required
def analysis():

    with config.db() as connection:
        cursor = connection.cursor()
        high = count(cursor, "SELECT COUNT(*) FROM complaints WHERE priority='High'")
        medium = count(cursor, "SELECT COUNT(*) FROM complaints WHERE priority='Medium'")
        low = count(cursor, "SELECT COUNT(*) FROM complaints WHERE priority='Low'")

        it = count(cursor, "SELECT COUNT(*) FROM complaints WHERE category='IT'")
        maintenance = count(cursor, "SELECT COUNT(*) FROM complaints WHERE category='Maintenance'")
        finance = count(cursor, "SELECT COUNT(*) FROM complaints WHERE category='Finance'")
        hr = count(cursor, "SELECT COUNT(*) FROM complaints WHERE category='HR'")

        avg_rating = count(cursor, "SELECT AVG(feedback_rating) FROM complaints WHERE feedback_rating IS NOT NULL")
        avg_rating = round(avg_rating, 2) if avg_rating else 0

    return render_template(
        "analysis.html",
        high=high, medium=medium, low=low,
        it=it, maintenance=maintenance, finance=finance, hr=hr,
        avg_rating=avg_rating
    )


@app.route("/reports")
@login_required
def reports():

    with config.db() as connection:
        cursor = connection.cursor()
        total = count(cursor, "SELECT COUNT(*) FROM complaints")
        pending = count(cursor, "SELECT COUNT(*) FROM complaints WHERE status='Pending'")
        completed = count(cursor, "SELECT COUNT(*) FROM complaints WHERE status='Completed'")
        high = count(cursor, "SELECT COUNT(*) FROM complaints WHERE priority='High'")
        medium = count(cursor, "SELECT COUNT(*) FROM complaints WHERE priority='Medium'")
        low = count(cursor, "SELECT COUNT(*) FROM complaints WHERE priority='Low'")

    return render_template(
        "reports.html",
        total=total, pending=pending, completed=completed,
        high=high, medium=medium, low=low
    )


@app.route("/export_report")
@login_required
def export_report():

    with config.db() as connection:
        rows = connection.execute(
            "SELECT id, name, department, category, priority, status, assigned_to, created_at, due_date FROM complaints"
        ).fetchall()

    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["ID", "Name", "Department", "Category", "Priority", "Status", "Assigned To", "Created At", "Due Date"])
    writer.writerows(rows)

    return Response(
        output.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment;filename=complaints_report.csv"}
    )


# ---------------- USER ----------------

@app.route("/user")
def user():
    return render_template("user.html")


# The old "view by name" lookup let anyone read anyone's complaints (including all
# anonymous ones). It is replaced by registered accounts -> /my_complaints.

@app.route("/user_complaints", methods=["GET", "POST"])
def user_complaints():
    return redirect("/my_complaints")


@app.route("/user_complaints/<name>")
def user_complaints_by_name(name):
    return redirect("/my_complaints")


# ---------------- STAFF ----------------

def assign_waiting_complaints(department):
    """Give pending complaints in this department that have nobody assigned
    to the least-busy employee of that department. Returns how many were assigned."""
    with config.db() as connection:
        waiting = connection.execute("""
            SELECT id, priority, due_date FROM complaints
            WHERE status='Pending' AND category=?
              AND (assigned_to IS NULL OR assigned_to='' OR assigned_to='Not Available')
            ORDER BY id
        """, (department,)).fetchall()

    assigned = 0
    for complaint_id, priority, due_date in waiting:
        staff_name = assign_staff(department)
        if not staff_name or staff_name == "Not Available":
            break
        with config.db() as connection:
            connection.execute("UPDATE complaints SET assigned_to=? WHERE id=?", (staff_name, complaint_id))
        send_notification(
            staff_name, "New Complaint Assigned",
            f"Complaint C{complaint_id:03d} ({priority} priority, {department}) has been assigned to you. Due by {due_date}."
        )
        assigned += 1
    return assigned


def render_staff(error=None, success=None):
    with config.db() as connection:
        staffs = connection.execute("SELECT * FROM staff").fetchall()
    return render_template("staff.html", staffs=staffs, error=error, success=success)


@app.route("/staff")
@admin_only
def staff():
    return render_staff()


@app.route("/add_staff", methods=["POST"])
@admin_only
def add_staff():

    name = request.form.get("name", "").strip()
    department = request.form.get("department", "")
    username = request.form.get("username", "").strip()
    raw_password = request.form.get("password", "")

    if not name or not username or not raw_password or department not in CATEGORIES:
        return render_staff("Please fill in every field."), 400
    if len(raw_password) < 6:
        return render_staff("Password must be at least 6 characters."), 400

    try:
        with config.db() as connection:
            connection.execute(
                "INSERT INTO staff(name, department, username, password) VALUES(?,?,?,?)",
                (name, department, username, generate_password_hash(raw_password))
            )
    except sqlite3.IntegrityError:
        return render_staff(f"The username '{username}' is already taken."), 400

    assigned = assign_waiting_complaints(department)
    message = f"{name} added. They can now log in on the Worker page."
    if assigned:
        message += f" {assigned} waiting {department} complaint(s) were assigned to them."
    return render_staff(success=message)


@app.route("/staff/reset_password/<int:id>", methods=["POST"])
@admin_only
def reset_staff_password(id):

    new_password = request.form.get("password", "")
    if len(new_password) < 6:
        return render_staff("Password must be at least 6 characters."), 400

    with config.db() as connection:
        cur = connection.execute(
            "UPDATE staff SET password=? WHERE id=?", (generate_password_hash(new_password), id)
        )
        row = connection.execute("SELECT name FROM staff WHERE id=?", (id,)).fetchone()

    if cur.rowcount == 0:
        abort(404)
    return render_staff(success=f"Password updated for {row[0]}.")


@app.route("/delete_staff/<int:id>", methods=["POST"])
@admin_only
def delete_staff(id):
    with config.db() as connection:
        member = connection.execute("SELECT name, department FROM staff WHERE id=?", (id,)).fetchone()
        connection.execute("DELETE FROM staff WHERE id=?", (id,))
        if member:
            still_exists = connection.execute("SELECT 1 FROM staff WHERE name=?", (member[0],)).fetchone()
            if not still_exists:
                # their open tickets go back to the waiting pool ...
                connection.execute(
                    "UPDATE complaints SET assigned_to='Not Available' WHERE assigned_to=? AND status='Pending'",
                    (member[0],)
                )
    if member:
        # ... and are handed to another employee of the same department, if there is one
        assign_waiting_complaints(member[1])
    return redirect("/staff")


# ---------------- SDG IMPACT PAGE ----------------

@app.route("/impact")
def impact():
    return render_template("impact.html")


# ---------------- AI LAB ----------------

def append_training_row(complaint_text, category, priority, estimated_time):
    data = pd.read_csv(config.DATASET_PATH)
    new_row = pd.DataFrame([{
        "Complaint": complaint_text,
        "Category": category,
        "Priority": priority,
        "Estimated_Time": estimated_time
    }])
    data = pd.concat([data, new_row], ignore_index=True)
    data.to_csv(config.DATASET_PATH, index=False)


@app.route("/ai_lab")
@admin_only
def ai_lab():

    data = pd.read_csv(config.DATASET_PATH)
    rows = list(data.itertuples(index=True))

    stats = predict_module.get_model_stats()
    history = load_history()
    summary = summarize_history(history)
    chart = build_chart_data(history, stats)

    return render_template(
        "ai_lab.html",
        rows=rows, stats=stats, history=history, summary=summary, chart=chart
    )


@app.route("/ai_lab/add", methods=["POST"])
@admin_only
def ai_lab_add():

    complaint_text = request.form.get("complaint", "").strip()
    category = request.form.get("category", "")
    priority = request.form.get("priority", "")
    estimated_time = request.form.get("estimated_time", "").strip()

    if complaint_text and estimated_time and category in CATEGORIES and priority in PRIORITIES:
        append_training_row(complaint_text, category, priority, estimated_time)

    return redirect("/ai_lab")


@app.route("/ai_lab/delete/<int:index>", methods=["POST"])
@admin_only
def ai_lab_delete(index):

    data = pd.read_csv(config.DATASET_PATH)
    if 0 <= index < len(data):
        data = data.drop(index).reset_index(drop=True)
        data.to_csv(config.DATASET_PATH, index=False)

    return redirect("/ai_lab")


@app.route("/ai_lab/retrain", methods=["POST"])
@admin_only
def ai_lab_retrain():

    train_and_save(trigger="Manual retrain")
    predict_module.reload_models()

    return redirect("/ai_lab")


# ---------------- CORRECT A PREDICTION (active learning) ----------------

@app.route("/correct_complaint/<int:id>", methods=["GET", "POST"])
@login_required
def correct_complaint(id):

    complaint_row = fetch_complaint(id)
    if not complaint_row:
        abort(404)

    if request.method == "POST":

        new_category = request.form.get("category", "")
        new_priority = request.form.get("priority", "")
        new_time = request.form.get("estimated_time", "").strip()

        if new_category not in CATEGORIES or new_priority not in PRIORITIES or not new_time:
            abort(400, "Please choose a valid category, priority and estimated time.")

        with config.db() as connection:
            connection.execute("""
                UPDATE complaints
                SET category=?, priority=?, estimated_time=?
                WHERE id=?
            """, (new_category, new_priority, new_time, id))

        # Feed the correction back into the training set (active learning)
        append_training_row(complaint_row[3], new_category, new_priority, new_time)

        # Immediately retrain so the correction takes effect
        train_and_save(trigger=f"Correction on C-{id:03d}")
        predict_module.reload_models()

        return redirect("/view_complaints")

    return render_template("correct_complaint.html", complaint=complaint_row)


# ---------------- SYSTEMIC ISSUE RADAR ----------------

@app.route("/hotspots")
@login_required
def hotspots_page():
    found = detect_hotspots()
    escalated = request.args.get("escalated", type=int)
    return render_template("hotspots.html", found=found, escalated=escalated)


@app.route("/hotspots/scan", methods=["POST"])
@login_required
def hotspots_scan():
    found, escalated = scan_and_escalate()
    return redirect(f"/hotspots?escalated={escalated}")


if __name__ == "__main__":
    app.run(
        host=os.environ.get("HOST", "127.0.0.1"),
        port=int(os.environ.get("PORT", 5000)),
        debug=os.environ.get("FLASK_DEBUG") == "1",
    )
