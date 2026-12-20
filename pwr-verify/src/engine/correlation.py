"""
Multi-dimensional State Correlation Matrix — Module 5 of the Physical
Consistency Verification System.

Builds a constraint graph where:
  - Nodes = 11 key sensor variables
  - Edges = 18 physical constraints (one per residual)

Each edge is colored by its residual's violation severity: green (healthy),
yellow (warning: 50-100% of epsilon), red (critical: above epsilon).

This complements the Attribution Engine (Phase 4): Phase 4 answers "which
SENSOR is attacked", Phase 5 shows "which PHYSICAL RELATIONSHIPS are broken".

Two output formats:
  - Edge list for network graph visualization
  - 11x11 adjacency matrix for health heatmap
"""
import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional
from copy import deepcopy


# ============================================================
# Edge definitions: residual → (physical_law, input_vars, validated_var)
# ============================================================
EDGE_DEFINITIONS: List[Tuple[str, str, List[str], str]] = [
    # Static Conservation (10)
    ('r_mass',       'mass_conservation',     ['mdot_fw', 'mdot_steam'],     'mdot_fw↔mdot_steam'),
    ('r_core',       'energy_conservation',   ['P_th', 'T_f', 'T_m'],        'P_th'),
    ('r_sg',         'energy_conservation',   ['T_f', 'T_m'],                'T_f↔T_m'),
    ('r_sg_steam',   'energy_conservation',   ['T_m', 'mdot_steam'],         'mdot_steam'),
    ('r_turb',       'energy_conservation',   ['T_m', 'P_elec'],             'P_elec'),
    ('r_cool',       'energy_conservation',   ['P_th', 'mdot_M', 'T_out', 'T_in'], 'P_th'),
    ('r_equil',      'energy_conservation',   ['P_th', 'T_m'],               'P_th↔T_m'),
    ('r_sg_saturation',     'thermodynamic_consistency',  ['P_sg', 'T_sat'],  'P_sg↔T_sat'),
    ('r_reactivity_balance','reactivity_balance', ['rho_ext', 'T_f', 'T_m'], 'rho_ext'),
    ('r_subcooling', 'pressure_temperature_consistency', ['P_rcp', 'T_m'],    'P_rcp↔T_m'),

    # Dynamic Response (3)
    ('r_dTf_dt',     'thermal_inertia',       ['P_th', 'T_f', 'T_m'],        'T_f'),
    ('r_dTm_dt',     'thermal_inertia',       ['P_th', 'T_f', 'T_m'],        'T_m'),
    ('r_causal',     'causal_lag',            ['P_th', 'T_f'],               'T_f'),

    # Spatial Coupling (8)
    ('r_T_mono',     'spatial_monotonicity',  ['T_in', 'T_out', 'T_cold_leg', 'T_hot_leg'], 'T_in→T_out'),
    ('r_T_axial',    'spatial_monotonicity',  ['T_f', 'T_f_mid'],            'T_f_mid'),
    ('r_P_cascade',  'spatial_monotonicity',  ['P_pump_discharge', 'P_pump_suction'], 'P_pump_discharge'),
    ('r_mdot_dir',   'spatial_monotonicity',  ['mdot_M', 'mdot_steam'],      'mdot_M,mdot_steam'),
    ('r_transport',  'heat_transfer',         ['T_in', 'T_out'],             'T_out'),
    ('r_fuel_cosine',     'spatial_monotonicity', ['T_f_bottom', 'T_f_mid', 'T_f_top'], 'T_f_mid'),
    ('r_coolant_axial',   'spatial_monotonicity', ['T_m_bottom', 'T_m_mid', 'T_m_top'], 'T_m_mid'),
    ('r_leg_consistency', 'measurement_consistency', ['T_hot_leg', 'T_cold_leg', 'T_in', 'T_out'], 'T_hot_leg↔T_out'),
    ('r_pinn_spatial_tamper', 'spatial_consistency', ['T_in', 'T_m', 'T_out'], 'T_in→T_m→T_out'),

    # Equipment Characteristics (4)
    ('r_pump',       'pump_characteristic',   ['P_pump_discharge', 'mdot_M'],'P_pump_discharge'),
    ('r_valve',      'valve_characteristic',  ['mdot_steam'],                'mdot_steam'),
    ('r_U_sg',       'heat_transfer',         ['mdot_steam', 'T_m'],         'mdot_steam↔T_m'),
    ('r_pump_head',  'pump_characteristic',   ['P_pump_discharge', 'P_pump_suction', 'pump_head'], 'pump_head'),

    # Pressurizer (2)
    ('r_pzr_pressure', 'thermodynamic_consistency', ['P_rcp', 'T_l'], 'P_rcp↔T_l'),
    ('r_pzr_level',    'mass_balance',             ['L_pzr', 'M_l'], 'L_pzr↔M_l'),

    # Xenon/Iodine (1)
    ('r_xe_balance',   'xenon_equilibrium',        ['P_th', 'Xe_135'], 'P_th→Xe'),

    # PINN (add missing)
    ('r_pinn_axial_power', 'spatial_consistency', ['T_f', 'T_m', 'rho_ext'], 'ΔF_z'),
    ('r_pinn_fuel_radial', 'spatial_consistency', ['P_th'], 'T_centerline'),
    ('r_pinn_loop_th', 'spatial_consistency', ['T_in', 'T_m', 'T_out', 'T_hot_leg', 'T_cold_leg'], 'T_loop'),
    ('r_pinn_sg_utube', 'heat_transfer', ['T_hot_leg', 'T_cold_leg', 'P_sg', 'mdot_M', 'mdot_steam'], 'T_sg_utube'),
]

# 29 key sensor variables
NODE_NAMES = ['P_th', 'T_f', 'T_f_mid', 'T_f_bottom', 'T_f_top',
              'T_m', 'T_m_bottom', 'T_m_mid', 'T_m_top',
              'mdot_M', 'P_pump_discharge', 'P_pump_suction', 'pump_head',
              'T_in', 'T_out', 'T_cold_leg', 'T_hot_leg',
              'mdot_fw', 'mdot_steam', 'P_elec',
              'P_sg', 'T_sat', 'P_rcp', 'rho_ext',
              'T_l', 'M_l', 'L_pzr', 'Xe_135', 'I_135']

# Predefined positions along the PWR physical process flow (left to right)
NODE_POSITIONS: Dict[str, Tuple[float, float]] = {
    'P_th':               (0.05, 0.55),   # Core Power

    'T_f':                (0.12, 0.35),   # Fuel avg
    'T_f_mid':            (0.12, 0.55),   # Fuel mid (peak)
    'T_f_bottom':         (0.12, 0.15),   # Fuel bottom
    'T_f_top':            (0.12, 0.75),   # Fuel top

    'T_m':                (0.28, 0.55),   # Coolant avg
    'T_m_bottom':         (0.28, 0.15),   # Coolant bottom
    'T_m_mid':            (0.28, 0.40),   # Coolant mid
    'T_m_top':            (0.28, 0.72),   # Coolant top

    'rho_ext':            (0.08, 0.88),   # External reactivity

    'mdot_M':             (0.36, 0.88),   # Primary flow
    'P_pump_discharge':   (0.42, 0.92),   # Pump discharge
    'P_pump_suction':     (0.42, 0.15),   # Pump suction
    'pump_head':          (0.48, 0.55),   # Pump head

    'P_rcp':              (0.22, 0.88),   # Primary pressure
    'P_sg':               (0.72, 0.88),   # SG pressure
    'T_sat':              (0.72, 0.22),   # SG saturation T

    'T_in':               (0.50, 0.15),   # Cold leg
    'T_cold_leg':         (0.46, 0.05),   # Cold leg (alt)
    'T_out':              (0.58, 0.50),   # Hot leg
    'T_hot_leg':          (0.62, 0.38),   # Hot leg (alt)

    'mdot_fw':            (0.72, 0.60),   # Feedwater
    'mdot_steam':         (0.78, 0.78),   # Steam flow
    'P_elec':             (0.95, 0.55),   # Electric output

    'T_l':                (0.22, 0.78),   # PZR liquid temp
    'M_l':                (0.28, 0.82),   # PZR liquid mass
    'L_pzr':              (0.34, 0.72),   # PZR water level
    'Xe_135':             (0.15, 0.92),   # Xe-135 concentration
    'I_135':              (0.10, 0.88),   # I-135 concentration
}

# Color mapping
HEALTH_COLORS = {'healthy': '#43a047', 'warning': '#fdd835', 'critical': '#e53935'}
HEALTH_CODE = {'healthy': 0, 'warning': 1, 'critical': 2}


@dataclass
class ConstraintEdge:
    """A single physical constraint linking sensor variables."""
    residual_name: str
    physical_law: str
    input_variables: List[str]
    validated_variable: str
    health: str = 'healthy'     # healthy | warning | critical
    residual_value: float = 0.0
    epsilon: float = 0.0
    excess: float = 0.0         # normalized: (r - eps) / eps


@dataclass
class ConstraintGraph:
    """Complete constraint graph with 18 edges and 11 nodes."""
    edges: List[ConstraintEdge] = field(default_factory=list)
    nodes: List[str] = field(default_factory=lambda: list(NODE_NAMES))
    adjacency: np.ndarray = field(default_factory=lambda: np.zeros((len(NODE_NAMES), len(NODE_NAMES)), dtype=int))
    node_positions: Dict[str, Tuple[float, float]] = field(
        default_factory=lambda: dict(NODE_POSITIONS))


class CorrelationEngine:
    """Builds and evaluates the multi-dimensional state correlation matrix.

    Maps each of the 18 physical residuals onto a constraint graph where
    nodes are sensor variables and edges are the physical laws connecting
    them. Edge health is updated in real-time from residual evaluation.
    """

    def __init__(self):
        self.base_graph = self.build_graph()

    @staticmethod
    def build_graph() -> ConstraintGraph:
        """Construct the static constraint graph from edge definitions."""
        edges = []
        for name, law, inputs, validated in EDGE_DEFINITIONS:
            edges.append(ConstraintEdge(
                residual_name=name,
                physical_law=law,
                input_variables=inputs,
                validated_variable=validated,
            ))
        return ConstraintGraph(edges=edges)

    def evaluate(self, alarms: Dict[str, bool],
                 residuals: Dict[str, float],
                 epsilons: Dict[str, float]) -> ConstraintGraph:
        """Evaluate edge health states from current residual values.

        Health states:
          - healthy:  residual < 50% of epsilon
          - warning:  50% <= residual <= epsilon
          - critical: residual > epsilon (alarm)
        """
        graph = ConstraintGraph(
            edges=[],  # filled below
            nodes=list(NODE_NAMES),
            adjacency=np.zeros((len(NODE_NAMES), len(NODE_NAMES)), dtype=int),
            node_positions=dict(NODE_POSITIONS),
        )

        var_to_idx = {name: i for i, name in enumerate(NODE_NAMES)}

        for base_edge in self.base_graph.edges:
            rn = base_edge.residual_name
            r_val = residuals.get(rn, 0.0)
            eps = epsilons.get(rn, 1e-10)

            excess = max(0.0, (r_val - eps) / max(eps, 1e-10))

            if r_val < 0.5 * eps:
                health = 'healthy'
            elif r_val <= eps:
                health = 'warning'
            else:
                health = 'critical'

            edge = ConstraintEdge(
                residual_name=rn,
                physical_law=base_edge.physical_law,
                input_variables=list(base_edge.input_variables),
                validated_variable=base_edge.validated_variable,
                health=health,
                residual_value=r_val,
                epsilon=eps,
                excess=excess,
            )
            graph.edges.append(edge)

            code = HEALTH_CODE[health]

            # Update adjacency for all variable pairs connected by this edge
            vars_in = edge.input_variables
            for i in range(len(vars_in)):
                for j in range(i + 1, len(vars_in)):
                    vi, vj = vars_in[i], vars_in[j]
                    if vi in var_to_idx and vj in var_to_idx:
                        ii, jj = var_to_idx[vi], var_to_idx[vj]
                        current = graph.adjacency[ii][jj]
                        graph.adjacency[ii][jj] = max(current, code)
                        graph.adjacency[jj][ii] = max(current, code)

            # Single-variable edge: mark diagonal
            if len(vars_in) == 1 and vars_in[0] in var_to_idx:
                idx = var_to_idx[vars_in[0]]
                graph.adjacency[idx][idx] = max(graph.adjacency[idx][idx], code)

        return graph

    def to_edge_list(self, graph: ConstraintGraph) -> List[dict]:
        """Convert graph edges to dicts for network visualization.

        Each edge produces one or more line segments (for multi-input edges,
        one segment per variable pair).
        """
        segments = []
        for edge in graph.edges:
            vars_in = edge.input_variables
            color = HEALTH_COLORS[edge.health]
            width = {'healthy': 1, 'warning': 2, 'critical': 3}[edge.health]

            if len(vars_in) >= 2:
                for i in range(len(vars_in)):
                    for j in range(i + 1, len(vars_in)):
                        segments.append({
                            'source': vars_in[i],
                            'target': vars_in[j],
                            'health': edge.health,
                            'color': color,
                            'width': width,
                            'residual_name': edge.residual_name,
                            'physical_law': edge.physical_law,
                            'residual_value': edge.residual_value,
                            'epsilon': edge.epsilon,
                            'excess': edge.excess,
                        })
            elif len(vars_in) == 1:
                segments.append({
                    'source': vars_in[0],
                    'target': vars_in[0],  # self-loop
                    'health': edge.health,
                    'color': color,
                    'width': width,
                    'residual_name': edge.residual_name,
                    'physical_law': edge.physical_law,
                    'residual_value': edge.residual_value,
                    'epsilon': edge.epsilon,
                    'excess': edge.excess,
                })
        return segments

    def to_adjacency_matrix(self, graph: ConstraintGraph
                            ) -> Tuple[np.ndarray, List[str], List[str]]:
        """Return the 11x11 health matrix with labels."""
        return graph.adjacency.copy(), list(NODE_NAMES), list(NODE_NAMES)

    def summary(self, graph: ConstraintGraph) -> str:
        """Text summary of violated constraints."""
        critical = [e for e in graph.edges if e.health == 'critical']
        warnings = [e for e in graph.edges if e.health == 'warning']

        parts = []
        if critical:
            names = ', '.join(e.residual_name for e in critical)
            parts.append(f"违规约束({len(critical)}): {names}")
        if warnings:
            names = ', '.join(e.residual_name for e in warnings)
            parts.append(f"预警约束({len(warnings)}): {names}")
        if not parts:
            return "所有约束正常"

        return ' | '.join(parts)


# ============================================================
# Smoke test
# ============================================================

if __name__ == "__main__":
    import sys
    sys.path.insert(0, '/mnt/d/workspace/picasso/src/simulator')
    sys.path.insert(0, '/mnt/d/workspace/picasso/src/attacks')
    from pwr_sim import PWRSolver, recompute_spatial_columns
    from residual_engine import ResidualEngine
    from dynamic_response import DynamicResponseEngine
    from spatial_coupling import SpatialCouplingEngine
    from equipment import EquipmentEngine
    from injector import AttackInjector

    print("=" * 70)
    print("Correlation Engine — Smoke Test")
    print("=" * 70)

    solver = PWRSolver()
    clean_df = solver.simulate(t_span=(0, 30), dt=0.01)
    injector = AttackInjector()
    corr_engine = CorrelationEngine()

    eng = ResidualEngine()
    dyn_eng = DynamicResponseEngine()
    spat_eng = SpatialCouplingEngine()
    equip_eng = EquipmentEngine()

    for name in injector.list_profiles():
        if name == 'replay_T_m':
            continue

        profile = injector.get_profile(name)
        tainted = injector.apply(clean_df, name)
        attacked_cols = {a.sensor for a in profile.actions}
        tainted = recompute_spatial_columns(tainted, skip_cols=attacked_cols)

        idx = int(20.0 / 0.01)
        if idx >= len(tainted):
            idx = len(tainted) - 1
        row = tainted.iloc[idx]
        sv = {col: float(row[col]) for col in tainted.columns}
        prev_row = tainted.iloc[idx - 1]
        prev_sv = {col: float(prev_row[col]) for col in tainted.columns}
        dt = row['time'] - prev_row['time']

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

        graph = corr_engine.evaluate(alarms, residuals, epsilons)

        healthy = sum(1 for e in graph.edges if e.health == 'healthy')
        crit = sum(1 for e in graph.edges if e.health == 'critical')
        warn = sum(1 for e in graph.edges if e.health == 'warning')

        print(f"\n{name}: healthy={healthy}, warning={warn}, critical={crit}")
        print(f"  {corr_engine.summary(graph)}")

        # Show adjacency matrix non-zero count
        nz = np.count_nonzero(graph.adjacency)
        print(f"  Adjacency non-zero cells: {nz}/121")

    print(f"\n{'=' * 70}")
    print("Smoke test complete.")
