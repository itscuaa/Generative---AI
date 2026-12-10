import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "core_app_19_3", Path(__file__).resolve().parent / "19.3 Core Application.py"
)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
app = _mod.app
