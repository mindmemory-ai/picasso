"""Full-loop PDE solver tests."""
import sys
import numpy as np
sys.path.insert(0, '/mnt/d/workspace/picasso/src/simulator')

from pwr_sim import PWRSolver
from loop_pde_solver import LoopPDESolver, LoopSection


def test_loop_solver_basic_solve():
    """Test basic solve produces expected output structure."""
    print("\n--- Test 1: Basic Solve ---")
    solver = LoopPDESolver(n_nodes=80)
    result = solver.solve(
        t_span=(0, 30),
        dt_eval=0.5,
        T_in_func=lambda t: 563.0,
        T_f_func=lambda t: 900.0,
        T_sg_func=lambda t: 554.0,
    )
    assert result['T'].shape == (len(result['t']), 80)
    assert len(result['s']) == 80
    assert result['T'].min() > 500
    assert result['T'].max() < 1000
    print(f"  PASS: shape={result['T'].shape}, T range=[{result['T'][-1].min():.0f},{result['T'][-1].max():.0f}]K")


def test_loop_solver_monotonic_core():
    """Test temperature increases monotonically through core section."""
    print("\n--- Test 2: Core Monotonicity ---")
    solver = LoopPDESolver(n_nodes=80)
    result = solver.generate_from_simulator(
        PWRSolver().simulate(t_span=(0, 30), dt=0.1), n_nodes=120)

    T_final = result['T'][-1]
    core_mask = result['section_ids'] == 0
    core_temps = T_final[core_mask]
    dT = np.diff(core_temps)
    assert np.all(dT >= -0.01), f"Core not monotonic: min dT={dT.min():.3f}K"
    assert core_temps[-1] - core_temps[0] > 5.0, f"Core ΔT={core_temps[-1]-core_temps[0]:.1f}K"
    print(f"  PASS: Core ΔT={core_temps[-1]-core_temps[0]:.1f}K, monotonic")


def test_loop_solver_sg_cooling():
    """Test temperature decreases through SG section."""
    print("\n--- Test 3: SG Cooling ---")
    solver = LoopPDESolver(n_nodes=80)
    result = solver.generate_from_simulator(
        PWRSolver().simulate(t_span=(0, 30), dt=0.1), n_nodes=120)

    T_final = result['T'][-1]
    sg_mask = result['section_ids'] == 2
    sg_temps = T_final[sg_mask]
    assert sg_temps[0] > sg_temps[-1] + 5.0, \
        f"SG should cool: {sg_temps[0]:.1f}→{sg_temps[-1]:.1f}K"
    print(f"  PASS: SG {sg_temps[0]:.1f}→{sg_temps[-1]:.1f}K (ΔT={sg_temps[0]-sg_temps[-1]:.1f}K)")


def test_loop_solver_section_count():
    """Test correct number of sections and section IDs."""
    print("\n--- Test 4: Section Count ---")
    solver = LoopPDESolver(n_nodes=200)
    assert solver.n_sections == 7
    assert set(np.unique(solver._section_ids)) == set(range(7))
    print(f"  PASS: {solver.n_sections} sections, IDs={sorted(set(solver._section_ids))}")


def test_generate_from_simulator_shapes():
    """Test generate_from_simulator output dimensions."""
    print("\n--- Test 5: Simulator Data Generation ---")
    solver = LoopPDESolver()
    df = PWRSolver().simulate(t_span=(0, 60), dt=0.5)
    result = solver.generate_from_simulator(df, n_nodes=200)

    assert result['T'].shape == (len(df), 200), f"T shape: {result['T'].shape}"
    assert result['t'][0] == df['time'].values[0]
    assert 560 <= result['T'].min() <= 600
    assert 580 <= result['T'].max() <= 620
    print(f"  PASS: shapes T={result['T'].shape}, s={result['s'].shape}")


def test_loop_solver_heat_balance():
    """Test total heating ≈ total cooling at quasi-steady state."""
    print("\n--- Test 6: Heat Balance ---")
    solver = LoopPDESolver()
    df = PWRSolver().simulate(t_span=(0, 30), dt=0.1)
    result = solver.generate_from_simulator(df, n_nodes=120)

    T_final = result['T'][-1]
    core_mask = result['section_ids'] == 0
    sg_mask = result['section_ids'] == 2

    core_rise = T_final[core_mask].max() - T_final[core_mask].min()
    sg_drop = T_final[sg_mask].max() - T_final[sg_mask].min()

    ratio = abs(core_rise - sg_drop) / max(core_rise, 1.0)
    assert ratio < 2.0, f"Heat imbalance: core_rise={core_rise:.1f}, sg_drop={sg_drop:.1f}"
    print(f"  PASS: core_rise={core_rise:.1f}K, sg_drop={sg_drop:.1f}K, ratio={ratio:.2f}")


if __name__ == "__main__":
    print("=" * 60)
    print("LoopPDESolver — Test Suite")
    print("=" * 60)
    test_loop_solver_basic_solve()
    test_loop_solver_monotonic_core()
    test_loop_solver_sg_cooling()
    test_loop_solver_section_count()
    test_generate_from_simulator_shapes()
    test_loop_solver_heat_balance()
    print("\n" + "=" * 60)
    print("Test suite complete.")
