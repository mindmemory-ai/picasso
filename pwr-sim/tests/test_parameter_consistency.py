"""Parameter consistency validation for parameter-traceability.md.

Verifies physical self-consistency of ~100 numerical parameters across
geometric arithmetic, neutronics, energy balance, cross-table consistency,
range checks, and time-step counting.

Run: pytest tests/test_parameter_consistency.py -v
"""

import math
import os
import sys
from pathlib import Path

import pytest
import yaml

# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

_PARAMS = None


def _load():
    """Load parameters.yaml once, cache for all tests."""
    global _PARAMS
    if _PARAMS is None:
        path = Path(__file__).parent.parent / "configs" / "parameters.yaml"
        if not path.exists():
            pytest.skip(f"parameters.yaml not found at {path}")
        with open(path) as f:
            _PARAMS = yaml.safe_load(f)
    return _PARAMS


def v(*keys):
    """Extract the 'value' field from a nested dict path.

    v('geometry', 'fuel_rod', 'R_pellet') -> 0.4096
    """
    d = _load()
    for k in keys:
        d = d[k]
    return d["value"]


def r(*keys):
    """Extract the 'range' field from a nested dict path."""
    d = _load()
    for k in keys:
        d = d[k]
    return d["range"]


def ref_of(*keys):
    """Return the doc reference string for a parameter."""
    d = _load()
    for k in keys:
        d = d[k]
    return d.get("ref", "")


# ===================================================================
# 1. Geometry Arithmetic (C.1–C.4)
# ===================================================================


class TestGeometryArithmetic:
    """Pure-arithmetic checks on geometric parameters."""

    def test_gap_thickness(self):
        calc = v("geometry", "fuel_rod", "R_clad_inner") - v(
            "geometry", "fuel_rod", "R_pellet"
        )
        assert calc == pytest.approx(v("geometry", "fuel_rod", "t_gap"), abs=0.0002), (
            f"t_gap should be R_clad_inner - R_pellet = {calc:.4f} cm"
        )

    def test_clad_thickness(self):
        calc = v("geometry", "fuel_rod", "R_clad_outer") - v(
            "geometry", "fuel_rod", "R_clad_inner"
        )
        assert calc == pytest.approx(
            v("geometry", "fuel_rod", "t_clad"), abs=0.0002
        ), f"t_clad should be R_clad_outer - R_clad_inner = {calc:.4f} cm"

    def test_rod_count(self):
        calc = v("geometry", "core", "n_assemblies") * v(
            "geometry", "core", "rods_per_assembly"
        )
        assert calc == 31944, f"Total rods should be 121×264 = 31944, got {calc}"

    def test_sg_effective_length(self):
        A = v("geometry", "sg", "A_SG")
        d_o = v("geometry", "sg", "d_o") / 100  # cm -> m
        N = v("geometry", "sg", "N_tubes")
        calc = A / (math.pi * d_o * N)
        assert calc == pytest.approx(v("geometry", "sg", "L_eff"), abs=0.5), (
            f"L_eff = A_SG/(pi*d_o*N) = {calc:.2f} m"
        )

    def test_heated_perimeter(self):
        n_rods = v("geometry", "core", "n_assemblies") * v(
            "geometry", "core", "rods_per_assembly"
        )
        R = v("geometry", "fuel_rod", "R_clad_outer") / 100  # cm -> m
        calc = n_rods * 2 * math.pi * R
        assert calc == pytest.approx(v("geometry", "primary_loop", "P_h"), rel=0.01), (
            f"P_h = N_rods * 2*pi*R = {calc:.1f} m"
        )

    def test_flow_area(self):
        n_rods = v("geometry", "core", "n_assemblies") * v(
            "geometry", "core", "rods_per_assembly"
        )
        R = v("geometry", "fuel_rod", "R_clad_outer") / 100  # cm -> m
        A_core = v("geometry", "primary_loop", "A_core")
        calc = A_core - n_rods * math.pi * R * R
        assert calc == pytest.approx(
            v("geometry", "primary_loop", "A_flow"), abs=0.15
        ), f"A_flow = A_core - N*pi*R^2 = {calc:.3f} m^2"

    def test_barrel_area(self):
        D = v("geometry", "core", "core_diameter")
        calc = math.pi / 4 * D * D
        assert calc == pytest.approx(
            v("geometry", "primary_loop", "A_barrel"), abs=0.1
        ), f"A_barrel = pi/4 * D_core^2 = {calc:.2f} m^2"


# ===================================================================
# 2. Neutronics (C.5)
# ===================================================================


class TestNeutronicsConsistency:
    """Delayed neutron data, fission spectrum, cross-section ranges."""

    def test_total_beta_sum(self):
        groups = _load()["neutronics"]["delayed_neutron"]["groups"]
        total = sum(g["beta"] for g in groups)
        assert total == pytest.approx(
            v("neutronics", "delayed_neutron", "total_beta"), abs=1e-5
        ), f"Sum of beta_i = {total:.6f}"

    @pytest.mark.parametrize("i", [0, 1, 2, 3, 4, 5])
    def test_half_life_from_lambda(self, i):
        g = _load()["neutronics"]["delayed_neutron"]["groups"][i]
        calc = math.log(2) / g["lambda"]
        assert calc == pytest.approx(g["half_life_s"], abs=0.3), (
            f"Group {g['i']}: T_1/2 = ln(2)/{g['lambda']} = {calc:.3f}s, "
            f"doc says {g['half_life_s']}s"
        )

    def test_chi_p_normalization(self):
        chi = _load()["neutronics"]["fission_spectrum"]["chi_p"]
        total = chi["fast"]["value"] + chi["thermal"]["value"]
        assert total == pytest.approx(1.0, abs=0.001), (
            f"chi_p fast+thermal = {total}, should be 1.0"
        )

    def test_chi_d_normalization(self):
        chi = _load()["neutronics"]["fission_spectrum"]["chi_d"]
        total = chi["fast"]["value"] + chi["thermal"]["value"]
        assert total == pytest.approx(1.0, abs=0.001), (
            f"chi_d fast+thermal = {total}, should be 1.0"
        )

    def test_xs_range_ordering(self):
        xs = _load()["neutronics"]["reference_xs"]
        for name, entry in xs.items():
            low, high = entry["range"]
            assert low < high, (
                f"{name} range [{low}, {high}] should satisfy low < high"
            )

    def test_energy_group_boundary_positive(self):
        assert v("neutronics", "group_boundary") > 0

    def test_neutron_velocity_ordering(self):
        assert float(v("neutronics", "velocities", "v1")) > float(
            v("neutronics", "velocities", "v2")
        ), "Fast group velocity must exceed thermal group velocity"

    def test_cross_section_grid_points_positive(self):
        grid = _load()["neutronics"]["cross_section_grid"]
        for key in ["T_F_points", "T_M_points", "BU_points"]:
            pts = grid[key]["value"]
            assert all(p >= 0 for p in pts), f"{key} must all be >= 0 (BU=0 is fresh fuel)"

    def test_total_dragon_cases(self):
        grid = _load()["neutronics"]["cross_section_grid"]
        calc = (
            len(grid["T_F_points"]["value"])
            * len(grid["T_M_points"]["value"])
            * len(grid["BU_points"]["value"])
            * 3  # 3 enrichment zones
        )
        assert calc == v("neutronics", "cross_section_grid", "total_cases"), (
            f"DRAGON cases: 4×4×5×3 = {calc}"
        )


# ===================================================================
# 2a. 2D Single-Group Neutronics (C.5a)
# ===================================================================


class TestOneGroupNeutronics:
    """2D single-group collapsed parameters for Phase 1 pipeline validation."""

    def test_k_inf_consistency(self):
        """k_inf = nuSigma_f / Sigma_a."""
        calc = v("neutronics", "one_group", "nuSigma_f") / v(
            "neutronics", "one_group", "Sigma_a"
        )
        expected = v("neutronics", "one_group", "k_inf")
        assert calc == pytest.approx(expected, rel=0.01), (
            f"k_inf = nuSigma_f/Sigma_a = {calc:.4f}, doc says {expected}"
        )

    def test_buckling_consistency(self):
        """B_g^2 = (2.405 / R_extrap)^2."""
        Bg2 = (2.405 / v("neutronics", "one_group", "R_extrap")) ** 2
        expected = v("neutronics", "one_group", "B_g_sq")
        assert Bg2 == pytest.approx(expected, rel=0.02), (
            f"B_g^2 = (2.405/R_extrap)^2 = {Bg2:.6f}, doc says {expected}"
        )

    def test_keff_consistency(self):
        """k_eff = nuSigma_f / (Sigma_a + D * B_g^2)."""
        nuSf = v("neutronics", "one_group", "nuSigma_f")
        Sa = v("neutronics", "one_group", "Sigma_a")
        D = v("neutronics", "one_group", "D")
        Bg2 = v("neutronics", "one_group", "B_g_sq")
        calc = nuSf / (Sa + D * Bg2)
        expected = v("neutronics", "one_group", "k_eff")
        assert calc == pytest.approx(expected, rel=0.02), (
            f"k_eff = nuSigma_f/(Sigma_a+D*B_g^2) = {calc:.4f}, doc says {expected}"
        )

    def test_R_extrap_consistency(self):
        """R_extrap = R_core + lambda_extrap = 152 + 2 = 154 cm."""
        R_core = v("geometry", "core", "core_diameter") / 2 * 100  # m → cm
        calc = R_core + v("neutronics", "one_group", "lambda_extrap")
        expected = v("neutronics", "one_group", "R_extrap")
        assert calc == pytest.approx(expected, abs=1.0), (
            f"R_extrap = {R_core:.1f} + lambda_extrap = {calc:.1f} cm, doc says {expected}"
        )

    def test_one_group_XS_from_two_group_collapse(self):
        """Verify 1-group XS ≈ flux-weighted collapse of 2-group reference XS
        with phi_1/phi_2 ≈ 2.5 (typical BOL HFP spectrum).

        Collapse formula: X̄ = (X₁·φ₁ + X₂·φ₂) / (φ₁ + φ₂)
        Using 2-group reference midpoints."""
        # Midpoints of 2-group reference ranges
        D1_mid = 1.3
        D2_mid = 0.35
        Sa1_mid = 0.010
        Sa2_mid = 0.10
        nSf1_mid = 0.0065
        nSf2_mid = 0.125

        ratio = 2.5  # phi_1/phi_2 at BOL HFP
        w1 = ratio / (ratio + 1)  # 2.5/3.5 ≈ 0.714
        w2 = 1.0 / (ratio + 1)    # 1.0/3.5 ≈ 0.286

        D_collapsed = D1_mid * w1 + D2_mid * w2
        Sa_collapsed = Sa1_mid * w1 + Sa2_mid * w2
        nSf_collapsed = nSf1_mid * w1 + nSf2_mid * w2

        # The stored 1-group values should be within ±15% of exact collapse
        assert v("neutronics", "one_group", "D") == pytest.approx(D_collapsed, rel=0.15)
        assert v("neutronics", "one_group", "Sigma_a") == pytest.approx(Sa_collapsed, rel=0.15)
        assert v("neutronics", "one_group", "nuSigma_f") == pytest.approx(nSf_collapsed, rel=0.15)


# ===================================================================
# 3. Time-Step Arithmetic (C.9)
# ===================================================================


class TestTimeStepArithmetic:
    """Verify step counts in transient scenario specifications."""

    def test_scram_total_steps(self):
        t_fine = v("transients", "scram", "t_fine")
        dt_fine = v("transients", "scram", "dt_fine")
        t_coarse = v("transients", "scram", "t_coarse")
        dt_coarse = v("transients", "scram", "dt_coarse")
        calc = t_fine / dt_fine + t_coarse / dt_coarse
        assert calc == v("transients", "scram", "total_steps"), (
            f"SCRAM steps: {t_fine}/{dt_fine} + {t_coarse}/{dt_coarse} = {calc}"
        )

    @pytest.mark.parametrize(
        "name,duration,dt,expected",
        [
            ("控制棒阶跃", 60, 0.1, 600),
            ("硼稀释/硼化", 600, 1.0, 600),
            ("负荷跟踪", 3600, 1.0, 3600),
            ("失流事故", 120, 0.05, 2400),
        ],
    )
    def test_scenario_steps(self, name, duration, dt, expected):
        calc = duration / dt
        assert calc == expected, f"{name}: {duration}/{dt} = {calc}, expected {expected}"

    def test_scram_times_match(self):
        """t_fine + t_coarse should equal total SCRAM duration."""
        assert v("transients", "scram", "t_fine") + v(
            "transients", "scram", "t_coarse"
        ) == v("transients", "scram", "total_duration")


# ===================================================================
# 4. Derived Quantities
# ===================================================================


class TestDerivedQuantities:
    """Physical plausibility of computed quantities."""

    def test_power_per_assembly(self):
        calc = v("nominal_point", "P_th") / v("geometry", "core", "n_assemblies")
        assert 10 < calc < 35, (
            f"Power per assembly = {calc:.1f} MW, expected 10-35 MW"
        )

    def test_linear_heat_rate(self):
        n_rods = v("geometry", "core", "n_assemblies") * v(
            "geometry", "core", "rods_per_assembly"
        )
        H = v("geometry", "core", "active_height")
        P = v("nominal_point", "P_th") * 1e3  # MW -> kW
        calc = P / (n_rods * H)
        assert 15 < calc < 35, (
            f"Average linear heat rate = {calc:.1f} kW/m, expected 15-35 kW/m"
        )

    def test_flow_velocity_plausible(self):
        # u = m_dot / (rho * A), rho ~ 740 kg/m3 at 15.5 MPa, ~580K
        rho = 740
        u = v("geometry", "primary_loop", "m_dot_nom") / (
            rho * v("geometry", "primary_loop", "A_flow")
        )
        assert 3 < u < 15, (
            f"Core flow velocity = {u:.1f} m/s, expected 3-15 m/s for PWR"
        )

    def test_total_rod_surface_area(self):
        P_h = v("geometry", "primary_loop", "P_h")
        H = v("geometry", "core", "active_height")
        area = P_h * H
        assert 2000 < area < 6000, (
            f"Total rod surface area = {area:.0f} m^2, expected 2000-6000"
        )

    def test_gap_conductance_bounds(self):
        assert v("materials", "gap", "h_gap_min") > 3000
        assert v("materials", "gap", "h_gap_max") < 15000
        assert v("materials", "gap", "h_gap_min") < v("materials", "gap", "h_gap_max")

    def test_sg_primary_flow_area(self):
        """SG tube primary side flow area should be physically plausible."""
        d_i = (
            v("geometry", "sg", "d_o") - 2 * v("geometry", "sg", "t_tube")
        ) / 100  # cm -> m
        area_per_tube = math.pi / 4 * d_i * d_i
        total = v("geometry", "sg", "N_tubes") * area_per_tube
        assert 0.5 < total < 3.0, (
            f"SG primary flow area = {total:.2f} m^2 per SG, expected 0.5-3.0"
        )


# ===================================================================
# 5. Cross-Table Consistency
# ===================================================================


class TestCrossTableConsistency:
    """Same parameter should agree across different tables."""

    def test_primary_pressure_consistent(self):
        assert v("geometry", "sg", "p_primary") == v(
            "geometry", "primary_loop", "p_RCP"
        ), "Primary pressure in C.3 and C.4 must agree"

    def test_boron_in_training_range(self):
        bp = v("nominal_point", "boron_ppm")
        assert 0 <= bp <= 2500, (
            f"Nominal boron {bp} ppm should be in training range [0, 2500]"
        )

    def test_rod_position_in_training_range(self):
        rp = v("nominal_point", "rod_position")
        assert 0 <= rp <= 228, (
            f"Nominal rod position {rp} should be in training range [0, 228]"
        )

    def test_T_out_within_TH_sampling_range(self):
        T = v("nominal_point", "T_out")
        assert 540 <= T <= 650, (
            f"T_out={T} K should be within SG sampling range [540, 650]"
        )

    def test_T_feed_within_sg_sampling_range(self):
        T = v("nominal_point", "T_feed")
        assert 470 <= T <= 510, (
            f"T_feed={T} K should be within SG sampling range [470, 510]"
        )

    def test_default_config_height_matches(self):
        """H_active in configs/default.yaml should match parameters.yaml."""
        default_path = (
            Path(__file__).parent.parent / "configs" / "default.yaml"
        )
        if default_path.exists():
            with open(default_path) as f:
                cfg = yaml.safe_load(f)
            doc_h = cfg["geometry"]["active_height"]
            our_h = v("geometry", "core", "active_height")
            assert doc_h == pytest.approx(our_h, abs=0.01), (
                f"default.yaml H_active={doc_h}m vs parameters.yaml={our_h}m"
            )


# ===================================================================
# 6. Range / Physics Bounds
# ===================================================================


class TestRangeChecks:
    """Physics-informed range validation."""

    def test_uo2_conductivity_900K(self):
        k = v("materials", "uo2", "k_F_at_900K")
        assert 3.5 < k < 5.5, f"k_F(900K) = {k}, expected 3.5-5.5"

    def test_uo2_conductivity_1500K(self):
        k = v("materials", "uo2", "k_F_at_1500K")
        assert 2.2 < k < 3.5, f"k_F(1500K) = {k}, expected 2.2-3.5"

    def test_clad_conductivity(self):
        k = v("materials", "clad", "k_clad")
        assert 14 < k < 24, f"k_clad = {k}, expected 14-24 for Zircaloy-4"

    def test_saturation_temperature(self):
        T = v("nominal_point", "T_sat")
        assert 610 < T < 625, f"T_sat(15.5 MPa) = {T} K, expected 610-625"

    def test_efficiencies_in_range(self):
        assert 0.80 < v("materials", "efficiencies", "eta_stage") < 0.95
        assert 0.95 < v("materials", "efficiencies", "eta_gen") < 0.995
        assert 0.95 < v("materials", "efficiencies", "eta_mech") < 0.995

    def test_neutron_velocities_magnitude(self):
        v1 = float(v("neutronics", "velocities", "v1"))
        v2 = float(v("neutronics", "velocities", "v2"))
        assert 5e6 < v1 < 2e7, f"v1={v1} out of range"
        assert 1e5 < v2 < 5e5, f"v2={v2} out of range"

    def test_control_rod_max_steps(self):
        assert v("control_rod", "max_steps") == 228
        assert v("control_rod", "rod_0pct") == 0
        assert v("control_rod", "rod_100pct") == 228

    def test_SG_heat_transfer_coefficient(self):
        U = r("materials", "sg", "U")
        assert U[0] > 2000 and U[1] < 8000, f"U range {U} should be within 2000-8000"

    def test_iteration_parameters_positive(self):
        assert v("iteration", "omega_normal") > 0
        assert v("iteration", "omega_normal") < 1
        assert v("iteration", "omega_severe") > 0
        assert v("iteration", "omega_severe") < 1
        assert v("iteration", "max_iter") > 0
        assert v("iteration", "rel_tol") > 0
        assert v("iteration", "abs_tol") > 0

    def test_training_data_counts_positive(self):
        """All training data counts should be positive integers."""
        for domain in ["neutronics", "heat_conduction", "thermal_hydraulic", "sg", "turbine"]:
            d = _load()["training"][domain]
            for k, entry in d.items():
                if isinstance(entry, dict) and "value" in entry:
                    assert entry["value"] > 0, (
                        f"training.{domain}.{k} should be > 0"
                    )


# ===================================================================
# 7. Energy Balance
# ===================================================================


class TestEnergyBalance:
    """First-law closure checks with reasonable tolerances."""

    def test_primary_loop_enthalpy_rise(self):
        m = v("geometry", "primary_loop", "m_dot_nom")
        cp = 5300  # J/(kg.K) at 15.5 MPa, ~580K (approximate)
        dT = v("nominal_point", "T_out") - v("nominal_point", "T_in")
        P_calc = m * cp * dT / 1e6  # W -> MW
        P_doc = v("nominal_point", "P_th")
        assert P_calc == pytest.approx(P_doc, rel=0.10), (
            f"Primary loop: m_dot*cp*dT = {P_calc:.0f} MW vs P_th = {P_doc} MW "
            f"(~50 MW pump heating accounts for ~2% gap)"
        )

    def test_plant_efficiency(self):
        eta = v("nominal_point", "P_elec") / v("nominal_point", "P_th")
        assert eta == pytest.approx(
            v("materials", "efficiencies", "eta_overall"), abs=0.02
        ), f"P_elec/P_th = {eta:.3f}"

    def test_feedwater_steam_balance(self):
        """At steady state, m_dot_fw should approximately equal m_dot_steam.

        Uses the SG heat balance: Q_SG = m_dot_steam * (h_steam - h_fw)
        At 6.5 MPa: h_steam ~ 2776 kJ/kg, h_fw(493K) ~ 940 kJ/kg
        Q_SG_total ~ 3000 MW (both SGs) -> m_dot_steam ~ 3000e6 / 1836e3 ~ 1634 kg/s
        """
        m_fw = v("nominal_point", "feedwater_flow")
        # Approximate: m_dot_steam = P_th / (h_steam - h_fw)
        # h_steam at 6.5 MPa saturated ~ 2776 kJ/kg
        # h_fw at 493K ~ 940 kJ/kg
        dh = 1836e3  # J/kg
        P_th = v("nominal_point", "P_th") * 1e6  # MW -> W
        m_steam_calc = P_th / dh
        assert m_fw == pytest.approx(m_steam_calc, rel=0.05), (
            f"m_dot_fw = {m_fw} kg/s, m_dot_steam(calc) = {m_steam_calc:.0f} kg/s"
        )

    def test_sg_heat_balance(self):
        """Per-SG heat transfer should match U*A*deltaT_lm order of magnitude."""
        U_nom = v("materials", "sg", "U_nominal")
        A = v("geometry", "sg", "A_SG")
        # Rough deltaT_lm ~ 30 K (hot side: 595-558=37, cold side: 565-493=72)
        dT_lm = 50  # K approximate
        Q_per_sg = U_nom * A * dT_lm / 1e6  # W -> MW
        # Per SG handles half of total: ~1500 MW
        assert 1000 < Q_per_sg < 2500, (
            f"Q_SG per unit = U*A*deltaT = {Q_per_sg:.0f} MW, "
            f"expected 1000-2500 MW for 1500 MW nominal"
        )


# ===================================================================
# 8. Meta / Coverage
# ===================================================================


class TestMetaCoverage:
    """Ensure all document sections are represented in the data file."""

    EXPECTED_REFS = [
        "C.1", "C.2", "C.3", "C.4", "C.5", "C.5a",
        "C.6", "C.7", "C.8", "C.9", "C.10",
        "4.3.1", "4.3.2", "4.3.3", "4.3.4", "4.3.5",
        "5.3",
    ]

    def test_all_sections_covered(self):
        """Collect all unique ref tags and verify expected sections present."""
        found = set()

        def _collect(d):
            if isinstance(d, dict):
                if "ref" in d:
                    found.add(d["ref"])
                for vv in d.values():
                    _collect(vv)
            elif isinstance(d, list):
                for item in d:
                    _collect(item)

        _collect(_load())

        missing = set(self.EXPECTED_REFS) - found
        assert not missing, (
            f"Doc sections not represented in parameters.yaml: {missing}"
        )

    def test_no_unknown_refs(self):
        """All ref tags should be in the expected list."""
        found = set()

        def _collect(d):
            if isinstance(d, dict):
                if "ref" in d:
                    found.add(d["ref"])
                for vv in d.values():
                    _collect(vv)
            elif isinstance(d, list):
                for item in d:
                    _collect(item)

        _collect(_load())

        unexpected = found - set(self.EXPECTED_REFS)
        assert not unexpected, (
            f"Unknown ref tags in parameters.yaml: {unexpected}. "
            f"Add them to EXPECTED_REFS or fix the ref."
        )

    def test_last_sync_is_recent(self):
        """last_sync should be a valid date string."""
        meta = _load()["meta"]
        assert "last_sync" in meta
        # Should look like "2026-XX-XX"
        import re

        assert re.match(r"\d{4}-\d{2}-\d{2}", meta["last_sync"]), (
            f"last_sync '{meta['last_sync']}' does not match YYYY-MM-DD"
        )
