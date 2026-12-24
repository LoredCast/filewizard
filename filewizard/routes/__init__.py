"""FastAPI APIRouter builders for FileWizard route groups."""

from filewizard.routes.api_keys import build_api_keys_router
from filewizard.routes.auth import build_auth_router
from filewizard.routes.files import build_files_router
from filewizard.routes.jobs import build_jobs_router
from filewizard.routes.settings import build_settings_router

__all__ = [
    "build_api_keys_router",
    "build_auth_router",
    "build_files_router",
    "build_jobs_router",
    "build_settings_router",
]
