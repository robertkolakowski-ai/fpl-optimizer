"""Gunicorn settings for Render (and local prod-like runs).

Threads instead of many processes: the app keeps FPL data + xPts in memory per
worker, so 2 workers × 4 threads gives concurrency without doubling RAM on the
512 MB free plan. Tune with WEB_CONCURRENCY / GUNICORN_THREADS.
"""
import os

bind = f"0.0.0.0:{os.environ.get('PORT', '8000')}"
workers = int(os.environ.get("WEB_CONCURRENCY", "2"))
worker_class = "gthread"
threads = int(os.environ.get("GUNICORN_THREADS", "4"))
timeout = int(os.environ.get("GUNICORN_TIMEOUT", "120"))   # MILP + first data load can take a while
graceful_timeout = 30
keepalive = 5
max_requests = 1000          # recycle workers to cap memory growth
max_requests_jitter = 100
accesslog = "-"
errorlog = "-"
loglevel = os.environ.get("LOG_LEVEL", "info")
forwarded_allow_ips = "*"    # Render terminates TLS in front of us
