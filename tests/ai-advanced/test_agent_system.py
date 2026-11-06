import sys
from pathlib import Path
for _p in ('', 'backend', 'services/api', 'services'):
    _s = str((Path(__file__).resolve().parents[2] / _p).resolve())
    if _s not in sys.path: sys.path.insert(0, _s)
from backend.app.core.service_loader import load_domain_module
def test_agent_system_planner_and_tools():
    p = load_domain_module('agent_intelligence','task_planner').TaskPlanner()
    assert p is not None
