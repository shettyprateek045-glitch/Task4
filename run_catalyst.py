"""Cloud startup bootstrapper for Zoho Catalyst AppSail and containerized deployments.

Adds bundled `./lib` packages to `sys.path` and launches Waitress immediately on
`0.0.0.0:$X_ZOHO_CATALYST_LISTEN_PORT` (default 9000) with zero runtime `pip install`
disk bloat.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
LIB_DIR = ROOT_DIR / "lib"


def main() -> None:
    if str(ROOT_DIR) not in sys.path:
        sys.path.insert(0, str(ROOT_DIR))
    if LIB_DIR.exists() and str(LIB_DIR) not in sys.path:
        sys.path.insert(0, str(LIB_DIR))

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
