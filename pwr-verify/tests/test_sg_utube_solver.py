"""Test SG U-Tube PDE Solver — Phase 4 foundation.

Verifies:
  1. Steady-state T_p(x) profile is monotonically decreasing
  2. T_p(L) close to expected cold leg temperature
  3. Heat balance: Q ≈ mdot * cp * ΔT
  4. Economizer region exists (x_sat < L_tube)
  5. generate_from_simulator returns correct shapes
  6. Fouling sensitivity: fouling_factor=0.5 gives less ΔT
"""
import sys
import numpy as np

sys.path.insert(0, '/mnt/d/workspace/picasso/src/simulator')
from sg_utube_solver import SGUtubeSolver, SGParams


def test_steady_state_profile_monotonic():
    """T_p(x) should be monotonically decreasing along the tube."""
    print("\n--- Test 1: Steady-State Profile Monotonically Decreasing ---")
    solver = SGUtubeSolver(n_nodes=100)
    result = solver.solve_steady(T_p_in=591.0, T_sat=554.0)

    T_p = result['T_p']
    diffs = np.diff(T_p)
    assert np.all(diffs < 0), f"T_p(x) not monotonic: max diff={diffs.max():.2f}"
    print(f"  PASS: T_p decreases monotonically from {T_p[0]:.1f}K to {T_p[-1]:.1f}K")


def test_u_bend_temperature():
    """T_p(L) should be reasonably close to cold leg temperature ~563K."""
    print("\n--- Test 2: U-Bend Temperature ---")
    solver = SGUtubeSolver(n_nodes=100)
    result = solver.solve_steady(T_p_in=591.0, T_sat=554.0)

    T_p_out = result['T_p'][-1]
    delta_T = result['T_p'][0] - T_p_out
    assert 15.0 <= delta_T <= 40.0, f"ΔT={delta_T:.1f}K out of expected range [15, 40]"
    print(f"  PASS: T_p(L)={T_p_out:.1f}K, ΔT={delta_T:.1f}K")


def test_heat_balance():
    """Heat transferred ≈ mdot * cp * ΔT per tube, scaled to total."""
    print("\n--- Test 3: Heat Balance ---")
    solver = SGUtubeSolver(n_nodes=100)
    result = solver.solve_steady(T_p_in=591.0, T_sat=554.0)

    mdot_tube = solver.mdot_tube
    cp = solver.p.cp_p
    delta_T = result['T_p'][0] - result['T_p'][-1]
    Q_per_tube = mdot_tube * cp * delta_T
    Q_total = Q_per_tube * solver.p.N_tubes

    # Should be in the GW range
    assert 2.0e9 <= Q_total <= 3.5e9, f"Q_total={Q_total/1e9:.2f} GW out of range [2.0, 3.5]"
    print(f"  PASS: Q_total={Q_total/1e9:.2f} GW")


def test_economizer_region_exists():
    """x_sat should be < L_tube, indicating an economizer section exists."""
    print("\n--- Test 4: Economizer Region Exists ---")
    solver = SGUtubeSolver(n_nodes=100)
    result = solver.solve_steady(T_p_in=591.0, T_sat=554.0)

    x_sat = result['x_sat']
    L = solver.p.L_tube
    assert 0.6 * L <= x_sat < L, f"x_sat={x_sat:.1f}m out of range [{0.6*L:.0f}, {L:.0f}]"
    print(f"  PASS: x_sat={x_sat:.1f}m ({100*x_sat/L:.0f}% of tube)")


def test_generate_from_simulator():
    """generate_from_simulator returns correct shapes."""
    print("\n--- Test 5: generate_from_simulator ---")
    from pwr_sim import PWRSolver

    pwr = PWRSolver()
    df = pwr.simulate(t_span=(0, 5), dt=0.5)
    solver = SGUtubeSolver(n_nodes=50)
    gen = solver.generate_from_simulator(df, n_nodes=50)

    n_t = len(df)
    assert gen['T_p'].shape == (n_t, 50), f"T_p shape mismatch: {gen['T_p'].shape}"
    assert gen['T_s'].shape == (n_t, 50)
    assert gen['U_x'].shape == (n_t, 50)
    assert len(gen['x']) == 50
    assert len(gen['t']) == n_t
    assert len(gen['x_sat']) == n_t
    assert np.all(gen['T_p'][0] > 500)
    print(f"  PASS: shapes correct: T_p={gen['T_p'].shape}, T_s={gen['T_s'].shape}")


def test_fouling_sensitivity():
    """Fouling factor 0.5 should give significantly less ΔT."""
    print("\n--- Test 6: Fouling Sensitivity ---")
    solver_clean = SGUtubeSolver(n_nodes=100)
    result_clean = solver_clean.solve_steady(T_p_in=591.0, T_sat=554.0)

    solver_fouled = SGUtubeSolver(n_nodes=100,
                                  params=SGParams(fouling_factor=0.5))
    result_fouled = solver_fouled.solve_steady(T_p_in=591.0, T_sat=554.0)

    delta_clean = result_clean['T_p'][0] - result_clean['T_p'][-1]
    delta_fouled = result_fouled['T_p'][0] - result_fouled['T_p'][-1]

    assert delta_fouled < delta_clean, \
        f"Fouled ΔT ({delta_fouled:.1f}) should be less than clean ({delta_clean:.1f})"
    ratio = delta_fouled / delta_clean
    assert 0.3 < ratio < 0.9, f"Fouled/clean ratio={ratio:.2f} out of expected range"
    print(f"  PASS: clean ΔT={delta_clean:.1f}K, fouled ΔT={delta_fouled:.1f}K, "
          f"ratio={ratio:.2f}")


if __name__ == "__main__":
    print("=" * 60)
    print("SG U-Tube Solver — Test Suite")
    print("=" * 60)
    test_steady_state_profile_monotonic()
    test_u_bend_temperature()
    test_heat_balance()
    test_economizer_region_exists()
    test_generate_from_simulator()
    test_fouling_sensitivity()
    print("\n" + "=" * 60)
    print("All tests passed.")
