from __future__ import annotations

import os
import subprocess
import sys


def main() -> int:
    host = os.environ.get("KOA_HOST", "127.0.0.1")
    port = os.environ.get("KOA_PORT", "8000")
    print(f"Starting KOA local inference API at http://{host}:{port}")
    return subprocess.call([sys.executable, "-m", "uvicorn", "app:app", "--host", host, "--port", port])


if __name__ == "__main__":
    raise SystemExit(main())
