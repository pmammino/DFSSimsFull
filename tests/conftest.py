"""Shared test setup.

The saved role files in rosters/ (player_roles_{hitters,pitchers}_2027.csv) are
a hand-level override: the playing-time model applies them after every feed, so
they WIN. That is the point of them — and it is exactly why the tests that
measure what the FEEDS do against the real snapshot must not see them. Without
this, `project_playing_time(..., feed_dir=real feeds)` with the default roster
path would be measuring the saved file, not the feeds.

A test that passes its own `roster_path` (a tmp dir, a named folder) is
untouched; only the default "rosters" is redirected to a folder that does not
exist. `tests/test_fg_usage.py::test_the_saved_role_files_are_well_formed` reads
the real files directly.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


@pytest.fixture(autouse=True)
def _isolate_saved_role_files(monkeypatch):
    import playing_time_model as M
    real = M.role_override_path
    M._real_role_override_path = real

    def isolated(kind, target_year, base="rosters"):
        if str(base) == "rosters":
            base = "tests/_no_saved_roles_here"
        return real(kind, target_year, base)

    monkeypatch.setattr(M, "role_override_path", isolated)


@pytest.fixture(autouse=True)
def _free_agents_open_by_default(monkeypatch):
    """The unsigned-class tests were written for the "open" mode. Production
    runs "share" (each free agent is an average club's member); the tests that
    care about "share" set it themselves, and `test_free_agent_stats.py` pins
    the production default."""
    import playing_time_model as M
    monkeypatch.setattr(M, "FREE_AGENT_PLAYING_TIME", "open")


@pytest.fixture
def saved_roles(monkeypatch):
    """Run a test in the PRODUCTION configuration: the saved role files in
    rosters/ apply. The depth decay and the anchors were refitted (2026-11-18)
    for that configuration — the saved roles put more real platoon and bench
    bats on a club than the feeds alone did — so the calibration guards for it
    must look at it, not at the feeds-only world the autouse isolation gives."""
    import playing_time_model as M
    monkeypatch.setattr(M, "role_override_path", M._real_role_override_path)
