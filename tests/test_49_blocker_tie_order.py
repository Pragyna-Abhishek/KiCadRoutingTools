"""Blocking-obstacles diagnostics must not depend on dict insertion order.

Equal-count blockers used to be cut by `[:5]` in whatever order the blocker
dict happened to be filled, so two identical runs could print different
members. They are now ordered by (-count, name, net id).
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for sub in ('py_router', 'rust_router', ''):
    sys.path.insert(0, os.path.join(ROOT, sub) if sub else ROOT)

from single_ended_routing import _blocker_strs


def _b(name, tracks, pads):
    return (name, tracks + pads, tracks, pads)


def test_equal_count_blockers_print_in_name_order():
    forward = {1: _b("zeta", 0, 1), 2: _b("alpha", 0, 1), 3: _b("mid", 0, 1)}
    backward = dict(reversed(list(forward.items())))
    expected = ["alpha(1 pad)", "mid(1 pad)", "zeta(1 pad)"]
    assert _blocker_strs(forward) == expected
    assert _blocker_strs(backward) == expected


def test_cut_at_five_is_stable_across_insertion_order():
    names = ["n7", "n3", "n9", "n1", "n5", "n2", "n8"]
    d = {i: _b(n, 0, 1) for i, n in enumerate(names)}
    r = {i: _b(n, 0, 1) for i, n in reversed(list(enumerate(names)))}
    assert _blocker_strs(d) == _blocker_strs(r)
    assert _blocker_strs(d) == [f"n{k}(1 pad)" for k in (1, 2, 3, 5, 7)]


def test_higher_count_still_first():
    d = {1: _b("aaa", 0, 1), 2: _b("zzz", 2, 1)}
    assert _blocker_strs(d) == ["zzz(2 track, 1 pad)", "aaa(1 pad)"]


if __name__ == "__main__":
    import pytest
    sys.exit(pytest.main([__file__, "-q"]))
