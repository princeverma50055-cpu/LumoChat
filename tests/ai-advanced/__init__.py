import sys
from pathlib import Path
for _p in ('', 'backend', 'services/api', 'services'):
    _s = str((Path(__file__).resolve().parents[2] / _p).resolve())
    if _s not in sys.path: sys.path.insert(0, _s)
