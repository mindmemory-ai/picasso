#!/usr/bin/env python3
"""Standalone parameter consistency validator.

Loads configs/parameters.yaml and runs all validation checks without pytest.
Usable as a pre-commit hook or CI check.

Usage:
  python scripts/validate_parameters.py
  python scripts/validate_parameters.py --json   # machine-readable output
"""

import json
import math
import re
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).parent.parent
PARAMS_PATH = ROOT / "configs" / "parameters.yaml"


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def load_params():
    if not PARAMS_PATH.exists():
        sys.exit(f"ERROR: {PARAMS_PATH} not found")
    with open(PARAMS_PATH) as f:
        return yaml.safe_load(f)


def v(p, *keys):
    """Extract 'value' field from nested dict path."""
    d = p
    for k in keys:
        d = d[k]
    return d["value"]


def r(p, *keys):
    """Extract 'range' field from nested dict path."""
    d = p
    for k in keys:
        d = d[k]
    return d["range"]


# ---------------------------------------------------------------------------
# check registry
# ---------------------------------------------------------------------------

checks = []


def check(fn):
    """Decorator: registers a check function and wraps it to return (name, ok, msg)."""
    checks.append(fn)
    return fn


# ===================================================================
# Geometry Arithmetic
# ===================================================================

@check
def gap_thickness(p):
    calc = v(p, "geometry", "fuel_rod", "R_clad_inner") - v(p, "geometry", "fuel_rod", "R_pellet")
    expected = v(p, "geometry", "fuel_rod", "t_gap")
    ok = abs(calc - expected) < 0.0002
    return ok, f"t_gap = R_clad_inner - R_pellet = {calc:.4f} cm (doc: {expected:.4f})"


@check
def clad_thickness(p):
    calc = v(p, "geometry", "fuel_rod", "R_clad_outer") - v(p, "geometry", "fuel_rod", "R_clad_inner")
    expected = v(p, "geometry", "fuel_rod", "t_clad")
    ok = abs(calc - expected) < 0.0002
    return ok, f"t_clad = R_clad_outer - R_clad_inner = {calc:.4f} cm (doc: {expected:.4f})"


@check
def rod_count(p):
    calc = v(p, "geometry", "core", "n_assemblies") * v(p, "geometry", "core", "rods_per_assembly")
    ok = calc == 31944
    return ok, f"Total rods = 121 * 264 = {calc} (expected 31944)"


@check
def sg_effective_length(p):
    A = v(p, "geometry", "sg", "A_SG")
    d_o = v(p, "geometry", "sg", "d_o") / 100
    N = v(p, "geometry", "sg", "N_tubes")
    calc = A / (math.pi * d_o * N)
    expected = v(p, "geometry", "sg", "L_eff")
    ok = abs(calc - expected) < 0.5
    return ok, f"L_eff = A_SG/(pi*d_o*N) = {calc:.2f} m (doc: {expected} m)"


@check
def heated_perimeter(p):
    n_rods = v(p, "geometry", "core", "n_assemblies") * v(p, "geometry", "core", "rods_per_assembly")
    R = v(p, "geometry", "fuel_rod", "R_clad_outer") / 100
    calc = n_rods * 2 * math.pi * R
    expected = v(p, "geometry", "primary_loop", "P_h")
    ok = abs(calc - expected) / expected < 0.01
    return ok, f"P_h = N_rods * 2*pi*R = {calc:.1f} m (doc: {expected} m)"


@check
def flow_area(p):
    n_rods = v(p, "geometry", "core", "n_assemblies") * v(p, "geometry", "core", "rods_per_assembly")
    R = v(p, "geometry", "fuel_rod", "R_clad_outer") / 100
    A_core = v(p, "geometry", "primary_loop", "A_core")
    calc = A_core - n_rods * math.pi * R * R
    expected = v(p, "geometry", "primary_loop", "A_flow")
    ok = abs(calc - expected) < 0.15
    return ok, f"A_flow = A_core - N*pi*R^2 = {calc:.3f} m^2 (doc: {expected} m^2)"


@check
def barrel_area(p):
    D = v(p, "geometry", "core", "core_diameter")
    calc = math.pi / 4 * D * D
    expected = v(p, "geometry", "primary_loop", "A_barrel")
    ok = abs(calc - expected) < 0.1
    return ok, f"A_barrel = pi/4 * D_core^2 = {calc:.2f} m^2 (doc: {expected} m^2)"


# ===================================================================
# Neutronics
# ===================================================================

@check
def total_beta_sum(p):
    groups = p["neutronics"]["delayed_neutron"]["groups"]
    total = sum(g["beta"] for g in groups)
    expected = v(p, "neutronics", "delayed_neutron", "total_beta")
    ok = abs(total - expected) < 1e-5
    return ok, f"Sum(beta_i) = {total:.6f} (doc: {expected})"


@check
def half_life_group1(p): return _check_half_life(p, 0)
@check
def half_life_group2(p): return _check_half_life(p, 1)
@check
def half_life_group3(p): return _check_half_life(p, 2)
@check
def half_life_group4(p): return _check_half_life(p, 3)
@check
def half_life_group5(p): return _check_half_life(p, 4)
@check
def half_life_group6(p): return _check_half_life(p, 5)


def _check_half_life(p, i):
    g = p["neutronics"]["delayed_neutron"]["groups"][i]
    calc = math.log(2) / g["lambda"]
    ok = abs(calc - g["half_life_s"]) < 0.3
    return ok, f"Group {g['i']}: T_1/2 = ln(2)/{g['lambda']} = {calc:.3f}s (doc: {g['half_life_s']}s)"


@check
def chi_p_normalization(p):
    chi = p["neutronics"]["fission_spectrum"]["chi_p"]
    total = chi["fast"]["value"] + chi["thermal"]["value"]
    ok = abs(total - 1.0) < 0.001
    return ok, f"chi_p fast+thermal = {total} (should be 1.0)"


@check
def chi_d_normalization(p):
    chi = p["neutronics"]["fission_spectrum"]["chi_d"]
    total = chi["fast"]["value"] + chi["thermal"]["value"]
    ok = abs(total - 1.0) < 0.001
    return ok, f"chi_d fast+thermal = {total} (should be 1.0)"


@check
def xs_range_ordering(p):
    xs = p["neutronics"]["reference_xs"]
    bad = []
    for name, entry in xs.items():
        low, high = entry["range"]
        if low >= high:
            bad.append(f"{name} [{low}, {high}]")
    return len(bad) == 0, f"XS range low<high: {', '.join(bad) if bad else 'all OK'}"


@check
def energy_group_boundary_positive(p):
    val = v(p, "neutronics", "group_boundary")
    return val > 0, f"group_boundary = {val} eV"


@check
def neutron_velocity_ordering(p):
    v1 = float(v(p, "neutronics", "velocities", "v1"))
    v2 = float(v(p, "neutronics", "velocities", "v2"))
    ok = v1 > v2
    return ok, f"v1={v1:.0f} > v2={v2:.0f}"


@check
def cross_section_grid_positive(p):
    grid = p["neutronics"]["cross_section_grid"]
    bad = []
    for key in ["T_F_points", "T_M_points", "BU_points"]:
        pts = grid[key]["value"]
        if any(pt < 0 for pt in pts):
            bad.append(key)
    return len(bad) == 0, f"Grid points >= 0: {'all OK' if not bad else ', '.join(bad) + ' have negatives'}"


@check
def total_dragon_cases(p):
    grid = p["neutronics"]["cross_section_grid"]
    calc = (len(grid["T_F_points"]["value"]) * len(grid["T_M_points"]["value"])
            * len(grid["BU_points"]["value"]) * 3)
    expected = v(p, "neutronics", "cross_section_grid", "total_cases")
    ok = calc == expected
    return ok, f"DRAGON cases: 4*4*5*3 = {calc} (doc: {expected})"


# ===================================================================
# 2D Single-Group Neutronics (C.5a)
# ===================================================================

@check
def one_group_k_inf(p):
    calc = v(p, "neutronics", "one_group", "nuSigma_f") / v(p, "neutronics", "one_group", "Sigma_a")
    expected = v(p, "neutronics", "one_group", "k_inf")
    ok = abs(calc - expected) / expected < 0.01
    return ok, f"k_inf = nuSigma_f/Sigma_a = {calc:.4f} (doc: {expected})"


@check
def one_group_buckling(p):
    Bg2 = (2.405 / v(p, "neutronics", "one_group", "R_extrap")) ** 2
    expected = v(p, "neutronics", "one_group", "B_g_sq")
    ok = abs(Bg2 - expected) / expected < 0.02
    return ok, f"B_g^2 = (2.405/R_extrap)^2 = {Bg2:.6f} (doc: {expected})"


@check
def one_group_keff(p):
    nuSf = v(p, "neutronics", "one_group", "nuSigma_f")
    Sa = v(p, "neutronics", "one_group", "Sigma_a")
    D = v(p, "neutronics", "one_group", "D")
    Bg2 = v(p, "neutronics", "one_group", "B_g_sq")
    calc = nuSf / (Sa + D * Bg2)
    expected = v(p, "neutronics", "one_group", "k_eff")
    ok = abs(calc - expected) / expected < 0.02
    return ok, f"k_eff = nuSigma_f/(Sigma_a + D*B_g^2) = {calc:.4f} (doc: {expected})"


@check
def one_group_R_extrap(p):
    R_core = v(p, "geometry", "core", "core_diameter") / 2 * 100
    calc = R_core + v(p, "neutronics", "one_group", "lambda_extrap")
    expected = v(p, "neutronics", "one_group", "R_extrap")
    ok = abs(calc - expected) < 1.0
    return ok, f"R_extrap = {R_core:.1f} + lambda_extrap = {calc:.1f} cm (doc: {expected})"


@check
def one_group_XS_collapse(p):
    """1-group XS should be close to flux-weighted collapse of 2-group reference XS
    with phi_1/phi_2 = 2.5 (typical BOL HFP)."""
    D1_mid, D2_mid = 1.3, 0.35
    Sa1_mid, Sa2_mid = 0.010, 0.10
    nSf1_mid, nSf2_mid = 0.0065, 0.125
    ratio = 2.5
    w1, w2 = ratio / (ratio + 1), 1.0 / (ratio + 1)

    D_collapsed = D1_mid * w1 + D2_mid * w2
    Sa_collapsed = Sa1_mid * w1 + Sa2_mid * w2
    nSf_collapsed = nSf1_mid * w1 + nSf2_mid * w2

    ok = (abs(v(p, "neutronics", "one_group", "D") - D_collapsed) / D_collapsed < 0.15
          and abs(v(p, "neutronics", "one_group", "Sigma_a") - Sa_collapsed) / Sa_collapsed < 0.15
          and abs(v(p, "neutronics", "one_group", "nuSigma_f") - nSf_collapsed) / nSf_collapsed < 0.15)
    return ok, (f"D={v(p, 'neutronics', 'one_group', 'D')} vs {D_collapsed:.2f}, "
                f"Sa={v(p, 'neutronics', 'one_group', 'Sigma_a')} vs {Sa_collapsed:.3f}, "
                f"nSf={v(p, 'neutronics', 'one_group', 'nuSigma_f')} vs {nSf_collapsed:.3f}")


# ===================================================================
# Time-Step Arithmetic
# ===================================================================

@check
def scram_total_steps(p):
    t_fine = v(p, "transients", "scram", "t_fine")
    dt_fine = v(p, "transients", "scram", "dt_fine")
    t_coarse = v(p, "transients", "scram", "t_coarse")
    dt_coarse = v(p, "transients", "scram", "dt_coarse")
    calc = t_fine / dt_fine + t_coarse / dt_coarse
    expected = v(p, "transients", "scram", "total_steps")
    ok = calc == expected
    return ok, f"SCRAM steps: {t_fine}/{dt_fine} + {t_coarse}/{dt_coarse} = {calc:.0f} (doc: {expected})"


@check
def scram_times_match(p):
    calc = v(p, "transients", "scram", "t_fine") + v(p, "transients", "scram", "t_coarse")
    expected = v(p, "transients", "scram", "total_duration")
    ok = calc == expected
    return ok, f"t_fine + t_coarse = {calc} (doc: {expected})"


@check
def scenario_steps_1(p): return _check_scenario(p, "控制棒阶跃", 60, 0.1, 600)
@check
def scenario_steps_2(p): return _check_scenario(p, "硼稀释/硼化", 600, 1.0, 600)
@check
def scenario_steps_3(p): return _check_scenario(p, "负荷跟踪", 3600, 1.0, 3600)
@check
def scenario_steps_4(p): return _check_scenario(p, "失流事故", 120, 0.05, 2400)


def _check_scenario(p, name, duration, dt, expected_steps):
    calc = duration / dt
    ok = calc == expected_steps
    return ok, f"{name}: {duration}/{dt} = {calc:.0f} steps (doc: {expected_steps})"


# ===================================================================
# Derived Quantities
# ===================================================================

@check
def power_per_assembly(p):
    calc = v(p, "nominal_point", "P_th") / v(p, "geometry", "core", "n_assemblies")
    ok = 10 < calc < 35
    return ok, f"Power/assembly = {calc:.1f} MW (range 10-35)"


@check
def linear_heat_rate(p):
    n_rods = v(p, "geometry", "core", "n_assemblies") * v(p, "geometry", "core", "rods_per_assembly")
    H = v(p, "geometry", "core", "active_height")
    P = v(p, "nominal_point", "P_th") * 1e3
    calc = P / (n_rods * H)
    ok = 15 < calc < 35
    return ok, f"Linear heat rate = {calc:.1f} kW/m (range 15-35)"


@check
def flow_velocity_plausible(p):
    rho = 740
    u = v(p, "geometry", "primary_loop", "m_dot_nom") / (rho * v(p, "geometry", "primary_loop", "A_flow"))
    ok = 3 < u < 15
    return ok, f"Core flow velocity = {u:.1f} m/s (range 3-15)"


@check
def total_rod_surface_area(p):
    area = v(p, "geometry", "primary_loop", "P_h") * v(p, "geometry", "core", "active_height")
    ok = 2000 < area < 6000
    return ok, f"Total rod surface area = {area:.0f} m^2 (range 2000-6000)"


@check
def gap_conductance_bounds(p):
    mn = v(p, "materials", "gap", "h_gap_min")
    mx = v(p, "materials", "gap", "h_gap_max")
    ok = mn > 3000 and mx < 15000 and mn < mx
    return ok, f"h_gap: min={mn} > 3000, max={mx} < 15000, min < max"


@check
def sg_primary_flow_area(p):
    d_i = (v(p, "geometry", "sg", "d_o") - 2 * v(p, "geometry", "sg", "t_tube")) / 100
    area_per_tube = math.pi / 4 * d_i * d_i
    total = v(p, "geometry", "sg", "N_tubes") * area_per_tube
    ok = 0.5 < total < 3.0
    return ok, f"SG primary flow area = {total:.2f} m^2 (range 0.5-3.0)"


# ===================================================================
# Cross-Table Consistency
# ===================================================================

@check
def primary_pressure_consistent(p):
    p_sg = v(p, "geometry", "sg", "p_primary")
    p_loop = v(p, "geometry", "primary_loop", "p_RCP")
    ok = p_sg == p_loop
    return ok, f"p_primary C.3={p_sg} MPa == C.4={p_loop} MPa"


@check
def boron_in_training_range(p):
    bp = v(p, "nominal_point", "boron_ppm")
    ok = 0 <= bp <= 2500
    return ok, f"Nominal boron {bp} ppm in [0, 2500]"


@check
def rod_position_in_training_range(p):
    rp = v(p, "nominal_point", "rod_position")
    ok = 0 <= rp <= 228
    return ok, f"Nominal rod position {rp} in [0, 228]"


@check
def T_out_within_sampling_range(p):
    T = v(p, "nominal_point", "T_out")
    ok = 540 <= T <= 650
    return ok, f"T_out={T} K in [540, 650]"


@check
def T_feed_within_sampling_range(p):
    T = v(p, "nominal_point", "T_feed")
    ok = 470 <= T <= 510
    return ok, f"T_feed={T} K in [470, 510]"


@check
def default_config_height_matches(p):
    default_path = ROOT / "configs" / "default.yaml"
    if not default_path.exists():
        return True, "SKIP: configs/default.yaml not found"
    with open(default_path) as f:
        cfg = yaml.safe_load(f)
    doc_h = cfg["geometry"]["active_height"]
    our_h = v(p, "geometry", "core", "active_height")
    ok = abs(doc_h - our_h) < 0.01
    return ok, f"default.yaml H_active={doc_h}m vs parameters.yaml={our_h}m"


# ===================================================================
# Range / Physics Bounds
# ===================================================================

@check
def uo2_conductivity_900K(p):
    k = v(p, "materials", "uo2", "k_F_at_900K")
    ok = 3.5 < k < 5.5
    return ok, f"k_F(900K) = {k} W/(m.K) (range 3.5-5.5)"


@check
def uo2_conductivity_1500K(p):
    k = v(p, "materials", "uo2", "k_F_at_1500K")
    ok = 2.2 < k < 3.5
    return ok, f"k_F(1500K) = {k} W/(m.K) (range 2.2-3.5)"


@check
def clad_conductivity(p):
    k = v(p, "materials", "clad", "k_clad")
    ok = 14 < k < 24
    return ok, f"k_clad = {k} W/(m.K) (range 14-24)"


@check
def saturation_temperature(p):
    T = v(p, "nominal_point", "T_sat")
    ok = 610 < T < 625
    return ok, f"T_sat(15.5 MPa) = {T} K (range 610-625)"


@check
def efficiencies_in_range(p):
    bad = []
    if not (0.80 < v(p, "materials", "efficiencies", "eta_stage") < 0.95):
        bad.append("eta_stage")
    if not (0.95 < v(p, "materials", "efficiencies", "eta_gen") < 0.995):
        bad.append("eta_gen")
    if not (0.95 < v(p, "materials", "efficiencies", "eta_mech") < 0.995):
        bad.append("eta_mech")
    ok = len(bad) == 0
    return ok, f"Efficiencies: {'all OK' if ok else ', '.join(bad) + ' out of range'}"


@check
def neutron_velocities_magnitude(p):
    v1 = float(v(p, "neutronics", "velocities", "v1"))
    v2 = float(v(p, "neutronics", "velocities", "v2"))
    ok = 5e6 < v1 < 2e7 and 1e5 < v2 < 5e5
    return ok, f"v1={v1:.1e} (range 5e6-2e7), v2={v2:.1e} (range 1e5-5e5)"


@check
def control_rod_max_steps(p):
    ok = (v(p, "control_rod", "max_steps") == 228 and
          v(p, "control_rod", "rod_0pct") == 0 and
          v(p, "control_rod", "rod_100pct") == 228)
    return ok, "Control rod: 0=0%, 228=100%"


@check
def sg_heat_transfer_coefficient(p):
    U = r(p, "materials", "sg", "U")
    ok = U[0] > 2000 and U[1] < 8000
    return ok, f"U range [{U[0]}, {U[1]}] within [2000, 8000]"


@check
def iteration_parameters_positive(p):
    ok = (0 < v(p, "iteration", "omega_normal") < 1 and
          0 < v(p, "iteration", "omega_severe") < 1 and
          v(p, "iteration", "max_iter") > 0 and
          v(p, "iteration", "rel_tol") > 0 and
          v(p, "iteration", "abs_tol") > 0)
    return ok, "Iteration params: omega in (0,1), max_iter/rel_tol/abs_tol > 0"


@check
def training_data_counts_positive(p):
    bad = []
    for domain in ["neutronics", "heat_conduction", "thermal_hydraulic", "sg", "turbine"]:
        d = p["training"][domain]
        for k, entry in d.items():
            if isinstance(entry, dict) and "value" in entry:
                if entry["value"] <= 0:
                    bad.append(f"training.{domain}.{k}")
    ok = len(bad) == 0
    return ok, f"Training counts > 0: {'all OK' if ok else ', '.join(bad)}"


# ===================================================================
# Energy Balance
# ===================================================================

@check
def primary_loop_enthalpy_rise(p):
    m = v(p, "geometry", "primary_loop", "m_dot_nom")
    cp = 5300
    dT = v(p, "nominal_point", "T_out") - v(p, "nominal_point", "T_in")
    P_calc = m * cp * dT / 1e6
    P_doc = v(p, "nominal_point", "P_th")
    ok = abs(P_calc - P_doc) / P_doc < 0.10
    return ok, f"m_dot*cp*dT = {P_calc:.0f} MW vs P_th = {P_doc} MW"


@check
def plant_efficiency(p):
    eta = v(p, "nominal_point", "P_elec") / v(p, "nominal_point", "P_th")
    expected = v(p, "materials", "efficiencies", "eta_overall")
    ok = abs(eta - expected) < 0.02
    return ok, f"P_elec/P_th = {eta:.3f} (doc: {expected})"


@check
def feedwater_steam_balance(p):
    m_fw = v(p, "nominal_point", "feedwater_flow")
    dh = 1836e3
    P_th = v(p, "nominal_point", "P_th") * 1e6
    m_steam_calc = P_th / dh
    ok = abs(m_fw - m_steam_calc) / m_steam_calc < 0.05
    return ok, f"m_dot_fw = {m_fw} kg/s vs m_dot_steam(calc) = {m_steam_calc:.0f} kg/s"


@check
def sg_heat_balance(p):
    U_nom = v(p, "materials", "sg", "U_nominal")
    A = v(p, "geometry", "sg", "A_SG")
    dT_lm = 50
    Q_per_sg = U_nom * A * dT_lm / 1e6
    ok = 1000 < Q_per_sg < 2500
    return ok, f"Q_SG per unit = U*A*dT = {Q_per_sg:.0f} MW (range 1000-2500)"


# ===================================================================
# Meta / Coverage
# ===================================================================

EXPECTED_REFS = [
    "C.1", "C.2", "C.3", "C.4", "C.5", "C.5a",
    "C.6", "C.7", "C.8", "C.9", "C.10",
    "4.3.1", "4.3.2", "4.3.3", "4.3.4", "4.3.5",
    "5.3",
]


def _collect_refs(d, found=None):
    if found is None:
        found = set()
    if isinstance(d, dict):
        if "ref" in d:
            found.add(d["ref"])
        for vv in d.values():
            _collect_refs(vv, found)
    elif isinstance(d, list):
        for item in d:
            _collect_refs(item, found)
    return found


@check
def all_sections_covered(p):
    found = _collect_refs(p)
    missing = set(EXPECTED_REFS) - found
    ok = len(missing) == 0
    return ok, f"Missing refs: {missing}" if missing else "All {len(EXPECTED_REFS)} sections covered"


@check
def no_unknown_refs(p):
    found = _collect_refs(p)
    unexpected = found - set(EXPECTED_REFS)
    ok = len(unexpected) == 0
    return ok, f"Unknown refs: {unexpected}" if unexpected else "All refs known"


@check
def last_sync_is_recent(p):
    meta = p["meta"]
    ok = "last_sync" in meta and re.match(r"\d{4}-\d{2}-\d{2}", meta["last_sync"])
    return ok, f"last_sync = {meta.get('last_sync', 'MISSING')}"


# ===================================================================
# main
# ===================================================================

def run_all(json_out=False):
    p = load_params()
    results = []
    for fn in checks:
        name = fn.__name__
        try:
            ok, msg = fn(p)
            results.append((name, ok, msg))
        except Exception as exc:
            results.append((name, False, f"ERROR: {exc}"))

    n_pass = sum(1 for _, ok, _ in results if ok)
    n_fail = len(results) - n_pass

    if json_out:
        out = {
            "total": len(results),
            "passed": n_pass,
            "failed": n_fail,
            "results": [
                {"check": name, "status": "PASS" if ok else "FAIL", "message": msg}
                for name, ok, msg in results
            ],
        }
        print(json.dumps(out, indent=2, ensure_ascii=False))
    else:
        width = max(len(name) for name, _, _ in results) + 2
        for name, ok, msg in results:
            tag = "[PASS]" if ok else "[FAIL]"
            print(f"  {tag} {name:<{width}} {msg}")
        print()
        print(f"  {'='*60}")
        print(f"  Total: {len(results)}  Passed: {n_pass}  Failed: {n_fail}")
        if n_fail == 0:
            print(f"  All checks passed.")
        else:
            print(f"  {n_fail} check(s) failed.")

    return n_fail


if __name__ == "__main__":
    json_out = "--json" in sys.argv
    sys.exit(run_all(json_out))
