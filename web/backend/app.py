"""FastAPI uygulaması: API + derlenmiş ön yüz."""
from __future__ import annotations

import os

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from . import config


def create_app(background: bool | None = None) -> FastAPI:
    from . import api, jobs
    from .seed import seed
    from .store import get_store

    config.ensure_dirs()
    app = FastAPI(title="Kabin360", docs_url="/api/docs", openapi_url="/api/openapi.json")
    app.include_router(api.router)
    app.mount("/media", StaticFiles(directory=str(config.DATA_DIR)), name="media")

    bg = (os.environ.get("KABIN360_BACKGROUND", "1") != "0") if background is None else background
    st = get_store()
    jobs.recover()
    if bg:
        if not st.value("seeded"):
            seed(st)
        jobs.startup_jobs()
        from . import catalog
        catalog.index()

    dist = config.FRONTEND_DIST
    if dist.exists():
        if (dist / "assets").exists():
            app.mount("/assets", StaticFiles(directory=str(dist / "assets")), name="assets")

        @app.get("/{path:path}", include_in_schema=False)
        def spa(path: str):
            if path.startswith(("api/", "media/")):
                raise HTTPException(404)
            f = (dist / path).resolve()
            if path and f.is_file() and dist.resolve() in f.parents:
                return FileResponse(f)
            return FileResponse(dist / "index.html")
    return app
