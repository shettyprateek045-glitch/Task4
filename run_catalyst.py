"""Cloud startup bootstrapper for Zoho Catalyst AppSail and containerized deployments.

Ensures vendored `./lib` dependencies (when bundled) and `/tmp/talentpulse_pydeps`
are on `sys.path`. Binds Waitress immediately on `0.0.0.0:$X_ZOHO_CATALYST_LISTEN_PORT`
so AppSail health checks pass in <1s, while ensuring `scikit-learn` is available
(installing into `/tmp/talentpulse_pydeps` in background if not bundled).
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent
LIB_DIR = ROOT_DIR / "lib"
TMP_DEPS_DIR = Path(tempfile.gettempdir()) / "talentpulse_pydeps"

_STATE: dict[str, Any] = {
    "ready": False,
    "app": None,
    "error": "",
    "status_message": "Initializing TalentPulse AI engines...",
}


def _configure_paths() -> None:
    for p in (str(ROOT_DIR), str(LIB_DIR), str(TMP_DEPS_DIR)):
        if p not in sys.path and Path(p).exists():
            sys.path.insert(0, p)


def _install_missing_packages(missing_specs: list[str]) -> None:
    TMP_DEPS_DIR.mkdir(parents=True, exist_ok=True)
    if str(TMP_DEPS_DIR) not in sys.path:
        sys.path.insert(0, str(TMP_DEPS_DIR))
    cmd = [
        sys.executable,
        "-m",
        "pip",
        "install",
        "--no-cache-dir",
        "--prefer-binary",
        "-t",
        str(TMP_DEPS_DIR),
        *missing_specs,
    ]
    print(f"Bootstrapping cloud packages into {TMP_DEPS_DIR}: {missing_specs}", flush=True)
    subprocess.check_call(cmd)


def _prepare_app_worker() -> None:
    try:
        _configure_paths()
        required = [
            ("flask", "Flask>=2.3.0"),
            ("flask_cors", "flask-cors>=4.0.0"),
            ("dotenv", "python-dotenv>=1.0.0"),
            ("pymupdf", "PyMuPDF<2.0,>=1.24.0"),
            ("pypdf", "pypdf>=4.0.0"),
            ("docx", "python-docx>=1.1.0"),
            ("sklearn", "scikit-learn<1.9.0,>=1.5.0"),
            ("numpy", "numpy>=1.26.0"),
            ("requests", "requests>=2.31.0"),
            ("reportlab", "reportlab>=4.0.0"),
            ("PIL", "Pillow>=10.0.0"),
            ("joblib", "joblib>=1.3.0"),
        ]
        missing_specs: list[str] = []
        for mod, spec in required:
            try:
                __import__(mod)
            except ImportError:
                missing_specs.append(spec)

        if missing_specs:
            _STATE["status_message"] = f"Installing cloud ML modules ({len(missing_specs)} package(s))..."
            _install_missing_packages(missing_specs)

        _STATE["status_message"] = "Loading Flask app & ML classifier..."
        from backend.app import app as flask_app

        _STATE["app"] = flask_app
        _STATE["ready"] = True
        print("TalentPulse AI ready to serve requests.", flush=True)
    except Exception as exc:
        _STATE["error"] = str(exc)
        print(f"Bootstrap error: {exc}", flush=True)


def _warmup_wsgi_app(environ: dict[str, Any], start_response: Any) -> list[bytes]:
    if _STATE["ready"] and _STATE["app"] is not None:
        return _STATE["app"](environ, start_response)

    if _STATE["error"]:
        body = f"Startup Error: {_STATE['error']}".encode("utf-8")
        start_response("500 Internal Server Error", [("Content-Type", "text/plain; charset=utf-8")])
        return [body]

    path = environ.get("PATH_INFO", "/")
    if path.startswith("/api/"):
        payload = ('{"error":"Server is warming up ML engines; please retry in a few seconds."}').encode("utf-8")
        start_response("503 Service Unavailable", [("Content-Type", "application/json"), ("Retry-After", "4")])
        return [payload]

    html = f"""<!doctype html>
<html><head><meta charset="utf-8"><meta http-equiv="refresh" content="3">
<title>TalentPulse AI — Starting Up</title>
<style>body{{font-family:system-ui,sans-serif;background:#0b1020;color:#f1f5f9;display:grid;place-items:center;min-height:100vh;margin:0}}
.box{{background:#161f3b;padding:28px 32px;border-radius:14px;border:1px solid rgba(148,163,184,.2);max-width:460px;text-align:center}}</style>
</head><body><div class="box"><h2>TalentPulse AI is warming up…</h2><p>{_STATE['status_message']}</p><p style="color:#94a3b8;font-size:13px;">This first-boot setup runs once and refreshes automatically in 3 seconds.</p></div></body></html>""".encode("utf-8")
    start_response("200 OK", [("Content-Type", "text/html; charset=utf-8")])
    return [html]


def main() -> None:
    _configure_paths()
    # Ensure waitress is importable immediately (from ./lib or system)
    try:
        from waitress import serve
    except ImportError:
        _install_missing_packages(["waitress>=2.1.0"])
        from waitress import serve

    # Try synchronous import first when all packages are already bundled in ./lib
    t = threading.Thread(target=_prepare_app_worker, daemon=True)
    t.start()
    # Wait up to 8s synchronously so warm boots serve directly on request #1
    deadline = time.time() + 8.0
    while not _STATE["ready"] and not _STATE["error"] and time.time() < deadline:
        time.sleep(0.2)

    port = int(
        os.getenv("X_ZOHO_CATALYST_LISTEN_PORT")
        or os.getenv("PORT")
        or "9000"
    )
    host = "0.0.0.0" if os.getenv("X_ZOHO_CATALYST_LISTEN_PORT") else os.getenv("HOST", "127.0.0.1")
    print(f"Listening on {host}:{port} (ready={_STATE['ready']})", flush=True)
    serve(_warmup_wsgi_app, host=host, port=port, threads=8)


if __name__ == "__main__":
    main()
