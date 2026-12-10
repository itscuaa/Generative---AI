import importlib.util
import tempfile
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import RedirectResponse

_exercise_path = Path(__file__).with_name("19.10 Module 19 Exercises.py")
_spec = importlib.util.spec_from_file_location("module19_exercises", _exercise_path)
if _spec is None or _spec.loader is None:
    raise ImportError(f"Cannot load exercise module: {_exercise_path}")

_exercise_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_exercise_module)

_db_path = Path(tempfile.gettempdir()) / "module19_exercises_api.db"
_app, _store = _exercise_module.create_exercise_app(str(_db_path))
app: FastAPI = _app
app.router.add_event_handler("shutdown", _store.close)


@app.get("/", include_in_schema=False)
async def root() -> RedirectResponse:
    return RedirectResponse(url="/docs")
