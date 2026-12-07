"""
End-to-end tests for every role and major feature.

Runs against a TEMPORARY copy of the data (DATA_DIR = temp folder),
so the real company.db, dataset and models are never modified.

    python -m unittest tests.test_app -v        (from the AI_Complaint_System folder)

The first run takes ~1 minute because the AI models load.
"""
import os
import re
import sys
import shutil
import sqlite3
import tempfile
import unittest

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TMP = tempfile.mkdtemp(prefix="complaint_test_")
os.environ["DATA_DIR"] = TMP
sys.path.insert(0, PROJECT)

import app as A          # noqa: E402  (seeds TMP with a copy of the data)
import config            # noqa: E402
from werkzeug.security import generate_password_hash  # noqa: E402

ADMIN_PW = "test-admin-pw"


def setUpModule():
    assert config.DB_PATH.startswith(TMP), "refusing to test against the real database"
    with config.db() as c:
        c.execute("UPDATE users SET password=? WHERE username='admin'", (generate_password_hash(ADMIN_PW),))
        c.execute("INSERT OR IGNORE INTO users(username,password,role) VALUES('admin',?, 'Admin')",
                  (generate_password_hash(ADMIN_PW),))


def tearDownModule():
    shutil.rmtree(TMP, ignore_errors=True)


def token(client):
    with client.session_transaction() as s:
        s.setdefault("_csrf", "test-token")
        return s["_csrf"]


def post(client, url, data=None, **kw):
    data = dict(data or {})
    data["csrf_token"] = token(client)
    return client.post(url, data=data, **kw)


def admin_client():
    c = A.app.test_client()
    r = post(c, "/admin_login", {"username": "admin", "password": ADMIN_PW})
    assert r.status_code == 302 and r.headers["Location"].endswith("/dashboard"), r.status_code
    return c


def submit(client, **fields):
    data = {"name": "Test User", "department": "IT", "complaint": "My laptop screen is broken"}
    data.update(fields)
    r = post(client, "/submit_complaint", data)
    assert r.status_code == 302, r.data[:500]
    return int(r.headers["Location"].rsplit("/", 1)[1])


def row(id):
    with config.db() as c:
        return c.execute("SELECT * FROM complaints WHERE id=?", (id,)).fetchone()


class PublicPages(unittest.TestCase):

    def test_public_pages_load(self):
        c = A.app.test_client()
        for url in ["/", "/login", "/worker_login", "/complaint", "/track_complaint",
                    "/user", "/impact", "/register", "/user_login", "/healthz"]:
            self.assertEqual(c.get(url).status_code, 200, url)

    def test_protected_pages_redirect(self):
        c = A.app.test_client()
        for url in ["/dashboard", "/view_complaints", "/analysis", "/reports", "/staff",
                    "/ai_lab", "/hotspots", "/my_complaints", "/export_report"]:
            self.assertEqual(c.get(url).status_code, 302, url)

    def test_missing_records_are_404_not_500(self):
        c = A.app.test_client()
        self.assertEqual(c.get("/complaint_submitted/99999").status_code, 404)
        self.assertEqual(c.get("/feedback/99999").status_code, 404)
        self.assertEqual(admin_client().get("/correct_complaint/99999").status_code, 404)

    def test_post_without_csrf_is_rejected(self):
        c = A.app.test_client()
        r = c.post("/submit_complaint", data={"name": "x", "department": "IT", "complaint": "y"})
        self.assertEqual(r.status_code, 400)

    def test_destructive_get_is_not_allowed(self):
        c = admin_client()
        self.assertEqual(c.get("/delete/1").status_code, 405)


class ComplaintFlow(unittest.TestCase):

    def test_submit_predict_and_track(self):
        c = A.app.test_client()
        cid = submit(c)
        r = row(cid)
        self.assertIn(r[4], ["IT", "Maintenance", "Finance", "HR"])     # ML category
        self.assertIn(r[5], ["High", "Medium", "Low"])                  # ML priority
        self.assertIsNotNone(r[15])                                      # confidence
        self.assertEqual(r[7], "Pending")
        self.assertEqual(c.get(f"/complaint_submitted/{cid}").status_code, 200)

        for fmt in [f"C-{cid:03d}", f"C{cid:03d}", str(cid), f"c{cid}"]:
            page = post(c, "/track_complaint", {"tracking_id": fmt}).get_data(as_text=True)
            self.assertIn(f"C-{cid:03d}", page, fmt)
            self.assertNotIn("No complaint found", page, fmt)

        page = post(c, "/track_complaint", {"tracking_id": "C-99999"}).get_data(as_text=True)
        self.assertIn("No complaint found", page)

    def test_anonymous_submission(self):
        cid = submit(A.app.test_client(), name="", anonymous="on", complaint="Salary not credited")
        r = row(cid)
        self.assertEqual(r[1], "Anonymous")
        self.assertEqual(r[11], 1)

    def test_missing_name_shows_error_not_crash(self):
        r = post(A.app.test_client(), "/submit_complaint",
                 {"name": "", "department": "IT", "complaint": "printer broken"})
        self.assertEqual(r.status_code, 400)
        self.assertIn("Please enter your name", r.get_data(as_text=True))

    def test_feedback_only_after_completion(self):
        c = A.app.test_client()
        cid = submit(c)
        self.assertEqual(c.get(f"/feedback/{cid}").status_code, 403)
        post(admin_client(), f"/complete/{cid}")
        self.assertEqual(c.get(f"/feedback/{cid}").status_code, 200)
        self.assertEqual(post(c, f"/feedback/{cid}", {"rating": "9"}).status_code, 400)
        self.assertEqual(post(c, f"/feedback/{cid}", {"rating": "5", "comment": "great"}).status_code, 302)
        self.assertEqual(row(cid)[13], 5)
        self.assertEqual(c.get(f"/feedback/{cid}").status_code, 403)   # only once


class Registration(unittest.TestCase):

    def test_register_login_and_my_complaints(self):
        c = A.app.test_client()
        r = post(c, "/register", {"full_name": "Asha", "email": "asha@example.com",
                                  "password": "secret1", "confirm_password": "secret1"})
        self.assertEqual(r.status_code, 302)
        mine = submit(c, name="Asha", complaint="Air conditioner leaking water")
        anon = submit(c, anonymous="on", name="", complaint="Manager harassment issue")
        self.assertIsNotNone(row(mine)[16])
        self.assertIsNone(row(anon)[16])          # anonymous never linked to the account

        page = c.get("/my_complaints").get_data(as_text=True)
        self.assertIn(f"C-{mine:03d}", page)
        self.assertNotIn(f"C-{anon:03d}", page)

        # duplicate email
        r = post(A.app.test_client(), "/register", {"full_name": "X", "email": "asha@example.com",
                                                     "password": "secret1", "confirm_password": "secret1"})
        self.assertIn("already exists", r.get_data(as_text=True))

        # login again in a fresh client
        c2 = A.app.test_client()
        self.assertIn("Invalid", post(c2, "/user_login", {"email": "asha@example.com", "password": "nope"}).get_data(as_text=True))
        self.assertEqual(post(c2, "/user_login", {"email": "asha@example.com", "password": "secret1"}).status_code, 302)
        self.assertIn(f"C-{mine:03d}", c2.get("/my_complaints").get_data(as_text=True))

        # another user cannot delete Asha's complaint
        c3 = A.app.test_client()
        post(c3, "/register", {"full_name": "Bob", "email": "bob@example.com",
                               "password": "secret2", "confirm_password": "secret2"})
        post(c3, f"/my_complaints/delete/{mine}")
        self.assertIsNotNone(row(mine))
        post(c2, f"/my_complaints/delete/{mine}")
        self.assertIsNone(row(mine))

    def test_old_name_lookup_no_longer_leaks(self):
        c = A.app.test_client()
        self.assertEqual(c.get("/user_complaints/Anonymous").status_code, 302)
        self.assertEqual(post(c, "/user_complaints", {"name": "Anonymous"}).status_code, 302)


class AdminAndWorker(unittest.TestCase):

    def test_admin_pages(self):
        c = admin_client()
        for url in ["/dashboard", "/view_complaints", "/view_complaints?status=Pending&priority=High&department=IT",
                    "/analysis", "/reports", "/staff", "/ai_lab", "/hotspots", "/change_password"]:
            self.assertEqual(c.get(url).status_code, 200, url)
        r = c.get("/export_report")
        self.assertEqual(r.status_code, 200)
        self.assertIn("text/csv", r.content_type)

    def test_wrong_admin_password(self):
        r = post(A.app.test_client(), "/admin_login", {"username": "admin", "password": "wrong"})
        self.assertIn("Invalid Username or Password", r.get_data(as_text=True))

    def test_staff_assignment_worker_flow(self):
        admin = admin_client()
        r = post(admin, "/add_staff", {"name": "Ravi", "department": "IT", "username": "ravi_t", "password": "pw12345"})
        self.assertIn("Ravi added", r.get_data(as_text=True))
        # duplicate username: friendly error, and the DB is NOT left locked
        r = post(admin, "/add_staff", {"name": "Ravi2", "department": "IT", "username": "ravi_t", "password": "pw12345"})
        self.assertEqual(r.status_code, 400)
        self.assertIn("already taken", r.get_data(as_text=True))

        cid = submit(A.app.test_client(), complaint="Wifi keeps disconnecting in the office")
        assigned = row(cid)[8]
        self.assertNotEqual(assigned, None)

        with config.db() as conn:
            conn.execute("UPDATE complaints SET category='IT', assigned_to='Ravi' WHERE id=?", (cid,))
        other = submit(A.app.test_client(), complaint="Printer jammed again")
        with config.db() as conn:
            conn.execute("UPDATE complaints SET assigned_to='SomeoneElse' WHERE id=?", (other,))

        w = A.app.test_client()
        r = post(w, "/worker_login", {"username": "ravi_t", "password": "pw12345"})
        self.assertEqual(r.headers["Location"], "/worker_dashboard/Ravi")
        self.assertIn(f"C-{cid:03d}", w.get("/worker_dashboard/Ravi").get_data(as_text=True))
        # cannot look at another worker's queue
        self.assertEqual(w.get("/worker_dashboard/SomeoneElse").headers["Location"], "/worker_dashboard/Ravi")
        # cannot complete another worker's ticket
        post(w, f"/worker_complete/{other}/Ravi")
        self.assertEqual(row(other)[7], "Pending")
        post(w, f"/worker_complete/{cid}/Ravi")
        self.assertEqual(row(cid)[7], "Completed")
        # logout really logs out
        w.get("/worker_logout")
        self.assertEqual(w.get("/worker_dashboard/Ravi").status_code, 302)

    def test_admin_resets_employee_password(self):
        admin = admin_client()
        post(admin, "/add_staff", {"name": "Meena", "department": "HR", "username": "meena_t", "password": "first123"})
        with config.db() as conn:
            sid = conn.execute("SELECT id FROM staff WHERE username='meena_t'").fetchone()[0]
        self.assertEqual(post(admin, f"/staff/reset_password/{sid}", {"password": "abc"}).status_code, 400)
        r = post(admin, f"/staff/reset_password/{sid}", {"password": "second456"})
        self.assertIn("Password updated", r.get_data(as_text=True))
        w = A.app.test_client()
        self.assertIn("Invalid", post(w, "/worker_login", {"username": "meena_t", "password": "first123"}).get_data(as_text=True))
        self.assertEqual(post(w, "/worker_login", {"username": "meena_t", "password": "second456"}).status_code, 302)
        page = w.get("/worker_dashboard/Meena").get_data(as_text=True)
        self.assertIn("No tickets assigned yet", page)
        post(admin, f"/delete_staff/{sid}")
        self.assertIn("Invalid", post(A.app.test_client(), "/worker_login",
                                      {"username": "meena_t", "password": "second456"}).get_data(as_text=True))

    def test_waiting_complaints_go_to_new_employee(self):
        admin = admin_client()
        cid = submit(A.app.test_client(), complaint="Salary slip shows wrong tax deduction")
        with config.db() as conn:   # simulate: Finance complaint, nobody in Finance yet
            conn.execute("DELETE FROM staff WHERE department='Finance'")
            conn.execute("UPDATE complaints SET category='Finance', assigned_to='Not Available' WHERE id=?", (cid,))
        r = post(admin, "/add_staff", {"name": "Fin Worker", "department": "Finance",
                                       "username": "fin_t", "password": "fin12345"})
        self.assertIn("were assigned to them", r.get_data(as_text=True))
        self.assertEqual(row(cid)[8], "Fin Worker")
        # removing the only Finance employee puts the ticket back in the waiting pool
        with config.db() as conn:
            sid = conn.execute("SELECT id FROM staff WHERE username='fin_t'").fetchone()[0]
        post(admin, f"/delete_staff/{sid}")
        self.assertEqual(row(cid)[8], "Not Available")

    def test_login_lockout_after_repeated_failures(self):
        try:
            c = A.app.test_client()
            for _ in range(A.MAX_FAILED_LOGINS):
                post(c, "/worker_login", {"username": "nobody", "password": "wrong"})
            r = post(c, "/admin_login", {"username": "admin", "password": ADMIN_PW})
            self.assertEqual(r.status_code, 429)
            self.assertIn("Too many failed login attempts", r.get_data(as_text=True))
        finally:
            A._failed_logins.clear()

    def test_complete_archive_delete(self):
        admin = admin_client()
        cid = submit(A.app.test_client())
        post(admin, f"/complete/{cid}")
        self.assertEqual(row(cid)[7], "Completed")
        post(admin, f"/archive/{cid}")
        self.assertEqual(row(cid)[7], "Archived")
        post(admin, f"/delete/{cid}")
        self.assertIsNone(row(cid))

    def test_correction_retrains_model(self):
        admin = admin_client()
        cid = submit(A.app.test_client(), complaint="Coffee machine is broken in pantry")
        before = len(A.load_history())
        r = post(admin, f"/correct_complaint/{cid}", {"category": "Maintenance", "priority": "Low",
                                                       "estimated_time": "5 Hours"})
        self.assertEqual(r.status_code, 302)
        self.assertEqual(row(cid)[4], "Maintenance")
        self.assertEqual(len(A.load_history()), before + 1)

    def test_ai_lab_add_and_delete(self):
        import pandas as pd
        admin = admin_client()
        n = len(pd.read_csv(config.DATASET_PATH))
        post(admin, "/ai_lab/add", {"complaint": "Lift stuck between floors", "category": "Maintenance",
                                    "priority": "High", "estimated_time": "2 Hours"})
        self.assertEqual(len(pd.read_csv(config.DATASET_PATH)), n + 1)
        post(admin, f"/ai_lab/delete/{n}")
        self.assertEqual(len(pd.read_csv(config.DATASET_PATH)), n)

    def test_hotspot_scan(self):
        self.assertEqual(post(admin_client(), "/hotspots/scan").status_code, 302)

    def test_change_password(self):
        with config.db() as conn:
            conn.execute("INSERT OR REPLACE INTO users(username,password,role) VALUES('pwtest',?,'Manager')",
                         (generate_password_hash("oldpassword"),))
        c = A.app.test_client()
        post(c, "/admin_login", {"username": "pwtest", "password": "oldpassword"})
        r = post(c, "/change_password", {"current_password": "oldpassword",
                                         "new_password": "newpassword1", "confirm_password": "newpassword1"})
        self.assertIn("changed successfully", r.get_data(as_text=True))
        c2 = A.app.test_client()
        r = post(c2, "/admin_login", {"username": "pwtest", "password": "newpassword1"})
        self.assertEqual(r.status_code, 302)

    def test_non_admin_cannot_manage_staff(self):
        with config.db() as conn:
            conn.execute("INSERT OR REPLACE INTO users(username,password,role) VALUES('emp_t',?,'Employee')",
                         (generate_password_hash("emppass12"),))
        c = A.app.test_client()
        post(c, "/admin_login", {"username": "emp_t", "password": "emppass12"})
        self.assertEqual(c.get("/staff").status_code, 403)
        self.assertEqual(c.get("/ai_lab").status_code, 403)

    def test_evidence_upload_is_private(self):
        import io
        c = A.app.test_client()
        data = {"name": "Uploader", "department": "IT", "complaint": "Screen cracked, photo attached",
                "csrf_token": token(c), "attachment": (io.BytesIO(b"%PDF-1.4 test"), "proof.pdf")}
        r = c.post("/submit_complaint", data=data, content_type="multipart/form-data")
        cid = int(r.headers["Location"].rsplit("/", 1)[1])
        path = row(cid)[12]
        self.assertTrue(path.startswith("uploads/"))
        self.assertEqual(A.app.test_client().get("/" + path).status_code, 302)   # public: no
        self.assertEqual(admin_client().get("/" + path).status_code, 200)        # admin: yes


if __name__ == "__main__":
    unittest.main(verbosity=2)
