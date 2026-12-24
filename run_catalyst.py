"""Cloud startup bootstrapper for Zoho Catalyst AppSail and containerized deployments.

Ensures vendored `./lib` dependencies (when bundled) or `/tmp/pydeps` auto-installed
packages are on `sys.path`, then starts the Flask app via Waitress on
`0.0.0.0:$X_ZOHO_CATALYST_LISTEN_PORT` (default 9000).
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
LIB_DIR = ROOT_DIR / "lib"
TMP_DEPS_DIR = Path(tempfile.gettempdir()) / "talentpulse_pydeps"


def _bootstrap_dependencies() -> None:
    if str(ROOT_DIR) not in sys.path:
        sys.path.insert(0, str(ROOT_DIR))
    if LIB_DIR.exists() and str(LIB_DIR) not in sys.path:
        sys.path.insert(0, str(LIB_DIR))
    if TMP_DEPS_DIR.exists() and str(TMP_DEPS_DIR) not in sys.path:
        sys.path.insert(0, str(TMP_DEPS_DIR))

    required_modules = ("flask", "dotenv", "pymupdf", "pypdf", "docx", "sklearn", "reportlab", "PIL", "waitress", "requests")
    missing = []
    for mod in required_modules:
        try:
            __import__(mod)
        except ImportError:
            missing.append(mod)

    if missing:
        print(f"Installing missing cloud dependencies ({', '.join(missing)}) into {TMP_DEPS_DIR}...", flush=True)
        TMP_DEPS_DIR.mkdir(parents=True, exist_ok=True)
        req_file = ROOT_DIR / "requirements.txt"
        subprocess.check_call(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "--no-cache-dir",
                "-r",
                str(req_file),
                "-t",
                str(TMP_DEPS_DIR),
            ]
        )
        if str(TMP_DEPS_DIR) not in sys.path:
            sys.path.insert(0, str(TMP_DEPS_DIR))


def main() -> None:
    _bootstrap_dependencies()
    from waitress import serve
    from backend.app import app

    port = int(
        os.getenv("X_ZOHO_CATALYST_LISTEN_PORT")
        or os.getenv("PORT")
        or "9000"
    )
    host = "0.0.0.0" if os.getenv("X_ZOHO_CATALYST_LISTEN_PORT") else os.getenv("HOST", "127.0.0.1")
    print(f"Starting TalentPulse AI on {host}:{port}", flush=True)
    serve(app, host=host, port=port, threads=8)


if __name__ == "__main__":
    main()
