"""
NDB Main Application
==========================================================

This module handles the initialization of the NebulonDB API.
It provides endpoints for user registration and authentication.

"""

# === Import routers from API layer ===
import threading

from api import create_app
from contextlib import asynccontextmanager

from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.middleware.base import BaseHTTPMiddleware

from api.routes.auth import router as auth_router
from api.routes.corpus import router as corpus_router
from api.routes.segment import router as segment_router

from api.routes.dashboard import router as dashboard_router, WEB_DIR

from ndb_host.tui.bootstrap import warmup_models

from utils.logger import NebulonDBLogger


# ==========================================================
#        Initialize Logger
# ==========================================================

NebulonDBLogger.configure_server_logging()
logger = NebulonDBLogger().get_logger()

#=========================================================
#        Initialize FastAPI Application
#=========================================================
app = create_app()

@asynccontextmanager
async def _lifespan(app):
    threading.Thread(target=warmup_models, daemon=True).start()
    yield

app.router.lifespan_context = _lifespan

class NoCacheAssetsMiddleware(BaseHTTPMiddleware):
    """Prevent browsers from serving stale HTML/JS/CSS for the web console."""

    _NO_CACHE_PATHS = ("/assets", "/dashboard", "/dashboard.html", "/index", "/")

    async def dispatch(self, request, call_next):
        response = await call_next(request)
        path = request.url.path
        if path.startswith("/assets") or path.startswith("/api/NebulonDB/dashboard") or path in self._NO_CACHE_PATHS:
            response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
            response.headers["Pragma"] = "no-cache"
            response.headers["Expires"] = "0"
        return response

app.add_middleware(NoCacheAssetsMiddleware)

app.mount("/assets", StaticFiles(directory=WEB_DIR / "assets"), name="assets")

_FAVICON_SVG = (
    "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 64 64'>"
    "<rect width='64' height='64' rx='14' fill='#0d1117'/>"
    "<text x='32' y='43' font-family='Arial,sans-serif' font-size='36' "
    "font-weight='bold' fill='#58a6ff' text-anchor='middle'>N</text></svg>"
)


@app.get("/favicon.ico", include_in_schema=False)
async def favicon():
    """Serve the console icon (avoids 404 noise in logs and devtools)."""
    logo = WEB_DIR / "assets" / "img" / "ndb-logo.png"
    if logo.exists():
        return FileResponse(logo, media_type="image/png")
    return Response(content=_FAVICON_SVG, media_type="image/svg+xml")

# === Include route modules ===

app.include_router(auth_router, prefix="/api/NebulonDB/auth", tags=["Authentication"])

app.include_router(corpus_router, prefix="/api/NebulonDB/corpus", tags=["Corpus"])

app.include_router(segment_router, prefix="/api/NebulonDB/segment", tags=["Segment"])

app.include_router(dashboard_router, prefix="/api/NebulonDB/dashboard", tags=["dashboard"])
