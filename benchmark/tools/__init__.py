import sys
import importlib.util
from pathlib import Path

_tools_py = Path(__file__).parent.parent / "tools.py"
if _tools_py.exists():
    _spec = importlib.util.spec_from_file_location("benchmark._tools_impl", _tools_py)
    if _spec and _spec.loader:
        _mod = importlib.util.module_from_spec(_spec)
        sys.modules["benchmark._tools_impl"] = _mod
        _spec.loader.exec_module(_mod)
        for _attr in dir(_mod):
            if not _attr.startswith("__"):
                globals()[_attr] = getattr(_mod, _attr)
