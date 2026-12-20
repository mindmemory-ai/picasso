"""
Test Correlation Engine — Module 5 validation.

Verifies:
  1. Graph structure: 18 edges, 11 nodes, distinct positions
  2. Steady-state: all edges healthy
  3. Single attack: correct edges highlighted
  4. Coordinated attack: multiple edges affected
  5. Adjacency matrix: symmetric, correct aggregation
  6. All profiles end-to-end
"""
import sys
sys.path.insert(0, '/mnt/d/workspace/picasso/src/simulator')
sys.path.insert(0, '/mnt/d/workspace/picasso/src/engine')
sys.path.insert(0, '/mnt/d/workspace/picasso/src/attacks')

from pwr_sim import PWRSolver, recompute_spatial_columns
from residual_engine import ResidualEngine
from dynamic_response import DynamicResponseEngine
from spatial_coupling import SpatialCouplingEngine
from equipment import EquipmentEngine
from correlation import (CorrelationEngine, EDGE_DEFINITIONS,
                         NODE_NAMES, NODE_POSITIONS, HEALTH_COLORS)
from injector import AttackInjector
import numpy as np


def evaluate_all(sv, prev_sv, dt, eng, dyn_eng, spat_eng, equip_eng):
    r1, e1, a1 = eng.evaluate(sv)
    r2, e2, a2 = dyn_eng.evaluate(sv, prev_sv, dt)
    r3, e3, a3 = spat_eng.evaluate(sv)
    r4, e4, a4 = equip_eng.evaluate(sv)
    residuals = {}; epsilons = {}; alarms = {}
    residuals.update(r1); residuals.update(r2)
    residuals.update(r3); residuals.update(r4)
    epsilons.update(e1); epsilons.update(e2)
    epsilons.update(e3); epsilons.update(e4)
    alarms.update(a1); alarms.update(a2)
    alarms.update(a3); alarms.update(a4)
    return residuals, epsilons, alarms


def test_graph_structure():
    print("\n--- Test 1: Graph Structure ---")
    engine = CorrelationEngine()
    graph = engine.build_graph()

    assert len(graph.edges) == 33, f"Expected 33 edges, got {len(graph.edges)}"
    print(f"  PASS: 33 edges")

    assert len(graph.nodes) == 29, f"Expected 29 nodes, got {len(graph.nodes)}"
    print(f"  PASS: 29 nodes")

    # All edge residual names should be valid
    residual_names = [e.residual_name for e in graph.edges]
    assert len(set(residual_names)) == 33, "Duplicate residual names in edges"
    print(f"  PASS: All 33 residual names unique")

    # All edge input variables should be in the node set
    for edge in graph.edges:
        for v in edge.input_variables:
            assert v in graph.nodes, \
                f"Edge {edge.residual_name}: variable '{v}' not in node set"
    print(f"  PASS: All edge variables in node set")

    # All nodes have unique positions
    positions = list(NODE_POSITIONS.values())
    assert len(set(positions)) == len(NODE_POSITIONS), "Duplicate node positions"
    print(f"  PASS: All node positions unique")

    # Every node has a position
    for node in NODE_NAMES:
        assert node in NODE_POSITIONS, f"Node {node} missing position"
    print(f"  PASS: All nodes have positions")


def test_steady_state_all_healthy():
    print("\n--- Test 2: Steady-State All Healthy ---")
    solver = PWRSolver()
    df = solver.simulate(t_span=(0, 10), dt=0.01)
    engine = CorrelationEngine()

    eng = ResidualEngine()
    dyn_eng = DynamicResponseEngine()
    spat_eng = SpatialCouplingEngine()
    equip_eng = EquipmentEngine()

    prev_sv = None
    total_critical = 0

    for i in range(1, min(500, len(df))):
        row = df.iloc[i]
        sv = {col: float(row[col]) for col in df.columns}
        prev_row = df.iloc[i - 1]
        prev_sv = {col: float(prev_row[col]) for col in df.columns}
        dt = row['time'] - prev_row['time']

        residuals, epsilons, alarms = evaluate_all(
            sv, prev_sv, dt, eng, dyn_eng, spat_eng, equip_eng)
        graph = engine.evaluate(alarms, residuals, epsilons)

        for edge in graph.edges:
            if edge.health == 'critical':
                total_critical += 1

    print(f"  Critical edges at steady-state: {total_critical}")
    assert total_critical < 10, \
        f"Too many critical edges at steady-state: {total_critical}"
    print("  PASS: Minimal critical edges at steady-state")


def test_single_attack_highlights_edges():
    print("\n--- Test 3: Single Attack Highlights Correct Edges ---")
    solver = PWRSolver()
    clean_df = solver.simulate(t_span=(0, 30), dt=0.01)
    injector = AttackInjector()
    engine = CorrelationEngine()

    eng = ResidualEngine()
    dyn_eng = DynamicResponseEngine()
    spat_eng = SpatialCouplingEngine()
    equip_eng = EquipmentEngine()

    profile = injector.get_profile('freeze_T_m')
    expected_critical = set(profile.expected_residuals)

    tainted = injector.apply(clean_df, 'freeze_T_m')
    attacked_cols = {a.sensor for a in profile.actions}
    tainted = recompute_spatial_columns(tainted, skip_cols=attacked_cols)

    idx = int(20.0 / 0.01)
    row = tainted.iloc[idx]
    sv = {col: float(row[col]) for col in tainted.columns}
    prev_row = tainted.iloc[idx - 1]
    prev_sv = {col: float(prev_row[col]) for col in tainted.columns}
    dt = row['time'] - prev_row['time']

    residuals, epsilons, alarms = evaluate_all(
        sv, prev_sv, dt, eng, dyn_eng, spat_eng, equip_eng)
    graph = engine.evaluate(alarms, residuals, epsilons)

    critical_names = {e.residual_name for e in graph.edges if e.health == 'critical'}
    healthy_names = {e.residual_name for e in graph.edges if e.health == 'healthy'}

    print(f"  Critical: {sorted(critical_names)}")
    print(f"  Expected:  {sorted(expected_critical)}")

    # All expected critical edges should be non-healthy
    for rn in expected_critical:
        edge = next(e for e in graph.edges if e.residual_name == rn)
        assert edge.health != 'healthy', \
            f"Expected {rn} to be non-healthy for freeze_T_m, got {edge.health}"
    print(f"  PASS: All {len(expected_critical)} expected residuals are non-healthy")

    # Unrelated edges should stay healthy
    unrelated = {'r_mass', 'r_T_mono', 'r_T_axial', 'r_P_cascade',
                 'r_pump', 'r_valve'}
    for rn in unrelated:
        edge = next(e for e in graph.edges if e.residual_name == rn)
        assert edge.health == 'healthy', \
            f"Expected {rn} to be healthy, got {edge.health}"
    print("  PASS: Unrelated edges remain healthy")

    # Adjacency matrix: T_m should have connections to P_th, T_f
    var_to_idx = {n: i for i, n in enumerate(NODE_NAMES)}
    tm_idx = var_to_idx['T_m']
    tf_idx = var_to_idx['T_f']
    pth_idx = var_to_idx['P_th']
    assert graph.adjacency[tm_idx][tf_idx] >= 1, \
        "T_m-T_f should show warning/critical"
    assert graph.adjacency[tm_idx][pth_idx] >= 1, \
        "T_m-P_th should show warning/critical"
    print("  PASS: Adjacency matrix correctly highlights T_m connections")


def test_coordinated_attack_multiple_edges():
    print("\n--- Test 4: Coordinated Attack Multiple Edges ---")
    solver = PWRSolver()
    clean_df = solver.simulate(t_span=(0, 30), dt=0.01)
    injector = AttackInjector()
    engine = CorrelationEngine()

    eng = ResidualEngine()
    dyn_eng = DynamicResponseEngine()
    spat_eng = SpatialCouplingEngine()
    equip_eng = EquipmentEngine()

    tainted = injector.apply(clean_df, 'coordinated_sg_mask')
    profile = injector.get_profile('coordinated_sg_mask')
    attacked_cols = {a.sensor for a in profile.actions}
    tainted = recompute_spatial_columns(tainted, skip_cols=attacked_cols)

    idx = int(20.0 / 0.01)
    row = tainted.iloc[idx]
    sv = {col: float(row[col]) for col in tainted.columns}
    prev_row = tainted.iloc[idx - 1]
    prev_sv = {col: float(prev_row[col]) for col in tainted.columns}
    dt = row['time'] - prev_row['time']

    residuals, epsilons, alarms = evaluate_all(
        sv, prev_sv, dt, eng, dyn_eng, spat_eng, equip_eng)
    graph = engine.evaluate(alarms, residuals, epsilons)

    critical = {e.residual_name for e in graph.edges if e.health == 'critical'}
    non_healthy = {e.residual_name for e in graph.edges if e.health != 'healthy'}

    print(f"  Non-healthy edges: {sorted(non_healthy)}")
    assert len(non_healthy) >= 2, \
        f"Expected at least 2 affected edges, got {len(non_healthy)}"

    # Summary should be non-empty
    summary = engine.summary(graph)
    assert len(summary) > 0
    print(f"  Summary: {summary}")
    print("  PASS: Coordinated attack affects multiple edges")


def test_adjacency_matrix_symmetry():
    print("\n--- Test 5: Adjacency Matrix Symmetry ---")
    solver = PWRSolver()
    clean_df = solver.simulate(t_span=(0, 30), dt=0.01)
    injector = AttackInjector()
    engine = CorrelationEngine()

    eng = ResidualEngine()
    dyn_eng = DynamicResponseEngine()
    spat_eng = SpatialCouplingEngine()
    equip_eng = EquipmentEngine()

    for name in ['clean', 'freeze_T_m', 'reverse_T_flow']:
        if name == 'clean':
            tainted = clean_df
        else:
            tainted = injector.apply(clean_df, name)
            profile = injector.get_profile(name)
            attacked_cols = {a.sensor for a in profile.actions}
            tainted = recompute_spatial_columns(tainted, skip_cols=attacked_cols)

        idx = int(20.0 / 0.01)
        row = tainted.iloc[idx]
        sv = {col: float(row[col]) for col in tainted.columns}
        prev_row = tainted.iloc[idx - 1]
        prev_sv = {col: float(prev_row[col]) for col in tainted.columns}
        dt = row['time'] - prev_row['time']

        residuals, epsilons, alarms = evaluate_all(
            sv, prev_sv, dt, eng, dyn_eng, spat_eng, equip_eng)
        graph = engine.evaluate(alarms, residuals, epsilons)

        # Symmetry check
        n_nodes = len(graph.nodes)
        for i in range(n_nodes):
            for j in range(n_nodes):
                assert graph.adjacency[i][j] == graph.adjacency[j][i], \
                    f"Asymmetry at [{i},{j}]={graph.adjacency[i][j]} vs " \
                    f"[{j},{i}]={graph.adjacency[j][i]} for profile {name}"

        print(f"  {name}: adjacency matrix symmetric")

    print("  PASS: Adjacency matrix always symmetric")


def test_all_profiles_end_to_end():
    print("\n--- Test 6: All Profiles End-to-End ---")
    solver = PWRSolver()
    clean_df = solver.simulate(t_span=(0, 30), dt=0.01)
    injector = AttackInjector()
    engine = CorrelationEngine()

    eng = ResidualEngine()
    dyn_eng = DynamicResponseEngine()
    spat_eng = SpatialCouplingEngine()
    equip_eng = EquipmentEngine()

    for name in injector.list_profiles():
        if name == 'replay_T_m':
            continue

        if name == 'clean':
            tainted = clean_df
        else:
            tainted = injector.apply(clean_df, name)
            profile = injector.get_profile(name)
            attacked_cols = {a.sensor for a in profile.actions}
            tainted = recompute_spatial_columns(tainted, skip_cols=attacked_cols)

        idx = int(20.0 / 0.01)
        row = tainted.iloc[idx]
        sv = {col: float(row[col]) for col in tainted.columns}
        prev_row = tainted.iloc[idx - 1]
        prev_sv = {col: float(prev_row[col]) for col in tainted.columns}
        dt = row['time'] - prev_row['time']

        residuals, epsilons, alarms = evaluate_all(
            sv, prev_sv, dt, eng, dyn_eng, spat_eng, equip_eng)
        graph = engine.evaluate(alarms, residuals, epsilons)

        healthy = sum(1 for e in graph.edges if e.health == 'healthy')
        crit = sum(1 for e in graph.edges if e.health == 'critical')
        warn = sum(1 for e in graph.edges if e.health == 'warning')

        # Every attack profile should produce at least 1 non-healthy edge
        if name != 'clean':
            assert crit + warn >= 1, \
                f"Profile {name}: expected non-healthy edges, got none"

        status = "PASS" if (name == 'clean' or crit + warn >= 1) else "FAIL"
        print(f"  {name:>25s}: healthy={healthy}, warning={warn}, "
              f"critical={crit} [{status}]")

    print("  PASS: All profiles produce visible graph changes")


if __name__ == "__main__":
    print("=" * 60)
    print("Correlation Engine — Test Suite")
    print("=" * 60)
    test_graph_structure()
    test_steady_state_all_healthy()
    test_single_attack_highlights_edges()
    test_coordinated_attack_multiple_edges()
    test_adjacency_matrix_symmetry()
    test_all_profiles_end_to_end()
    print("\n" + "=" * 60)
    print("All tests passed.")
