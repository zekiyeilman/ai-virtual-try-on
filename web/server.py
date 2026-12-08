"""`python -m web.server` → http://127.0.0.1:8000"""
import os
import sys


def main() -> None:
    import uvicorn

    host = os.environ.get("KABIN360_HOST", "127.0.0.1")
    port = int(os.environ.get("KABIN360_PORT", "8000"))
    uvicorn.run("web.backend.app:create_app", factory=True, host=host, port=port, log_level="warning")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    print("Kabin360 → http://127.0.0.1:8000", flush=True)
    main()
