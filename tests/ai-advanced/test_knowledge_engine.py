import sys
from pathlib import Path
for _p in ('', 'backend', 'services/api', 'services'):
    _s = str((Path(__file__).resolve().parents[2] / _p).resolve())
    if _s not in sys.path: sys.path.insert(0, _s)
from backend.app.core.service_loader import load_domain_module
def test_knowledge_engine_rag():
    r = load_domain_module('knowledge_engine','rag_pipeline')
    assert r is not None
