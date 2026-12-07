"""Production entry point:  gunicorn wsgi:app   (Linux)   |   waitress-serve wsgi:app   (Windows)"""
from app import app  # noqa: F401
