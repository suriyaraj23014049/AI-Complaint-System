from datetime import datetime
import config

def send_notification(to, subject, message):
    """
    Lightweight notification stub.
    Right now it logs to notifications.log so you can demo/prove
    notifications work without needing real email/SMS credentials.

    To go live for your final demo, replace the body of this function
    with smtplib (email) or an SMS API like Twilio/MSG91 — the rest
    of the app already calls this function everywhere it's needed.
    """
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    entry = f"[{timestamp}] TO: {to} | SUBJECT: {subject} | MESSAGE: {message}\n"

    with open(config.NOTIFY_LOG_PATH, "a", encoding="utf-8") as f:
        f.write(entry)

    print(entry.strip())  # also visible in your terminal during the demo