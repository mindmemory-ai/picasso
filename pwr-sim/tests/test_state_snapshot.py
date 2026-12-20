"""Tests for StateSnapshot dataclass — see api-spec.md §一."""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from state_snapshot import StateSnapshot


def test_default_values():
    snap = StateSnapshot()
    assert snap.t == 0.0
    assert snap.P_th == 3000.0
    assert snap.P_elec == 1050.0
    assert snap.converged is True
    assert snap.scram_active is False


def test_field_types():
    snap = StateSnapshot()
    assert isinstance(snap.t, float)
    assert isinstance(snap.P_th, float)
    assert isinstance(snap.rod_position, int)
    assert isinstance(snap.scram_active, bool)
    assert isinstance(snap.alarms, list)


def test_to_dict():
    snap = StateSnapshot(t=1.0, P_th=2800.0)
    d = snap.to_dict()
    assert d['t'] == 1.0
    assert d['P_th'] == 2800.0
    assert 'P_elec' in d


def test_from_dict():
    d = {'t': 5.0, 'P_th': 2000.0, 'P_elec': 800.0, 'rod_position': 100,
         'scram_active': True, 'alarms': ['WARNING']}
    snap = StateSnapshot.from_dict(d)
    assert snap.t == 5.0
    assert snap.P_th == 2000.0
    assert snap.rod_position == 100
    assert snap.scram_active is True
    assert 'WARNING' in snap.alarms


def test_from_dict_unknown_keys_ignored():
    d = {'t': 1.0, 'P_th': 3000.0, 'unknown_field': 999}
    snap = StateSnapshot.from_dict(d)
    assert snap.t == 1.0


def test_to_dict_roundtrip():
    snap1 = StateSnapshot(
        t=10.0, P_th=2500.0, T_F_avg=900.0, T_out=590.0,
        rod_position=150, boron_ppm=1000.0, scram_active=False)
    snap2 = StateSnapshot.from_dict(snap1.to_dict())
    assert snap2.t == snap1.t
    assert snap2.P_th == snap1.P_th
    assert snap2.T_F_avg == snap1.T_F_avg
    assert snap2.rod_position == snap1.rod_position


def test_repr():
    snap = StateSnapshot(t=1.5, P_th=3000.0, P_elec=1050.0, T_out=595.0)
    r = repr(snap)
    assert 't=1.5s' in r
    assert 'P_th=3000MW' in r
    assert 'P_elec=1050MWe' in r
    assert 'T_out=595K' in r
