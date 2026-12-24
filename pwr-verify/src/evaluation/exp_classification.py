"""
Experiment 2.8: Attack Classification Taxonomy.

Classifies all 28 attack profiles along five dimensions:
1. Attack target: which sensor or physical quantity is manipulated
2. Manipulation method: offset, ramp, freeze, noise, replay
3. Stealth level: whether individual readings stay within normal bounds
4. Physics domain: which part of the reactor system is affected
5. Residual type: which category of detection residual triggers

Produces attack taxonomy table, treemap, and coverage gap analysis.
"""
import sys, os, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from collections import defaultdict

from common import results_dir, ODE_ONLY
from injector import AttackInjector

SEED = 42
np.random.seed(SEED)
OUT_DIR = results_dir('exp_classification')

# ---- Dimension definitions ----
PHYSICS_DOMAINS = {
    'core': ['P_th', 'T_f', 'T_m', 'rho_ext', 'T_f_bottom', 'T_f_mid', 'T_f_top',
             'T_m_bottom', 'T_m_mid', 'T_m_top'],
    'primary_loop': ['T_in', 'T_out', 'mdot_M', 'P_pump_discharge', 'P_pump_suction',
                    'pump_head', 'T_hot_leg', 'T_cold_leg', 'P_rcp'],
    'steam_generator': ['L_sg', 'mdot_fw', 'P_sg', 'T_sat'],
    'secondary_loop': ['mdot_steam', 'P_elec'],
}

STEALTH_LEVELS = {
    'high': ['coordinated_sg_mask', 'coordinated_power_mask', 'coordinated_multisystem',
            'flat_axial', 'reactivity_injection'],
    'medium': ['freeze_T_m', 'ramp_power_down', 'sg_fouling', 'sg_pressure_tamper',
              'spatial_reshape', 'causal_violation', 'pinn_spatial_tamper',
              'pump_curve_violation', 'subcooling_violation', 'valve_characteristic_violation'],
    'low': ['offset_steam_flow', 'reverse_T_flow', 'noise_injection',
           'pressure_cascade_violation', 'flow_reversal', 'transport_delay_violation',
           'leg_consistency_violation', 'pump_head_violation'],
}

ENGINE_CATEGORIES = {
    'static': ['r_mass', 'r_core', 'r_sg', 'r_sg_steam', 'r_turb', 'r_cool',
               'r_equil', 'r_sg_saturation', 'r_reactivity_balance', 'r_subcooling',
               'r_pzr_pressure', 'r_pzr_level', 'r_xe_balance'],
    'dynamic': ['r_dTf_dt', 'r_dTm_dt', 'r_causal'],
    'spatial': ['r_T_mono', 'r_T_axial', 'r_P_cascade', 'r_mdot_dir',
                'r_transport', 'r_fuel_cosine', 'r_coolant_axial', 'r_leg_consistency'],
    'equipment': ['r_pump', 'r_valve', 'r_U_sg', 'r_pump_head'],
    'pinn': ['r_pinn_spatial_tamper', 'r_pinn_axial_power', 'r_pinn_fuel_radial',
             'r_pinn_loop_th', 'r_pinn_sg_utube'],
}
if ODE_ONLY:
    # ODE paper: coverage analysis spans the 28 ODE residuals only.
    ENGINE_CATEGORIES.pop('pinn', None)

ATTACK_TARGETS = {
    'temperature': ['T_m', 'T_in', 'T_out', 'T_f', 'T_sat', 'T_f_bottom', 'T_f_mid',
                   'T_f_top', 'T_hot_leg', 'T_cold_leg'],
    'pressure': ['P_sg', 'P_rcp', 'P_pump_discharge', 'P_pump_suction', 'pump_head'],
    'flow': ['mdot_steam', 'mdot_M', 'mdot_fw'],
    'power': ['P_th', 'P_elec'],
    'level': ['L_sg'],
    'reactivity': ['rho_ext'],
    'multi': [],  # profiles attacking multiple categories
}


def classify_profile(profile):
    """Classify a single attack profile across all dimensions."""
    attacked_sensors = set(profile.attacked_sensors)

    # Physics domains
    domains = set()
    for domain, sensors in PHYSICS_DOMAINS.items():
        if attacked_sensors & set(sensors):
            domains.add(domain)
    if len(domains) > 1:
        domains_str = 'multi:' + '+'.join(sorted(domains))
    else:
        domains_str = list(domains)[0] if domains else 'unknown'

    # Stealth level
    stealth = 'medium'
    for level, names in STEALTH_LEVELS.items():
        if profile.name in names:
            stealth = level
            break

    # Manipulation methods
    methods = set()
    for action in profile.actions:
        methods.add(action.action)
    method_str = '+'.join(sorted(methods))

    # Attack targets
    targets = set()
    for cat, sensors in ATTACK_TARGETS.items():
        if attacked_sensors & set(sensors):
            targets.add(cat)
    if len(targets) > 1:
        targets_str = 'multi:' + '+'.join(sorted(targets))
    else:
        targets_str = list(targets)[0] if targets else 'unknown'

    # Residual categories triggered
    expected = set(profile.expected_residuals)
    residual_cats = set()
    for cat, residuals in ENGINE_CATEGORIES.items():
        if expected & set(residuals):
            residual_cats.add(cat)

    # Number of attacked sensors
    n_sensors = len(attacked_sensors)

    # Attack complexity
    if n_sensors == 1:
        complexity = 'simple'
    elif n_sensors <= 3:
        complexity = 'moderate'
    else:
        complexity = 'complex'

    return {
        'profile': profile.name,
        'n_sensors': n_sensors,
        'attacked_sensors': sorted(attacked_sensors),
        'methods': method_str,
        'stealth': stealth,
        'physics_domain': domains_str,
        'attack_target': targets_str,
        'residual_categories': '+'.join(sorted(residual_cats)),
        'n_expected_residuals': len(expected),
        'expected_residuals': sorted(expected),
        'complexity': complexity,
    }


def run():
    print("=" * 60)
    print("Experiment 2.8: Attack Classification Taxonomy")
    print("=" * 60)

    injector = AttackInjector()
    profile_names = [n for n in injector.list_profiles() if n != 'replay_T_m']

    # Classify each profile
    classifications = []
    for pn in profile_names:
        profile = injector.get_profile(pn)
        cls = classify_profile(profile)
        classifications.append(cls)

    taxo_df = pd.DataFrame(classifications)
    taxo_df.to_csv(f'{OUT_DIR}/attack_taxonomy.csv', index=False)
    print(f"\nTaxonomy saved to {OUT_DIR}/attack_taxonomy.csv")
    print(f"Table: {len(classifications)} profiles × {len(classifications[0])} dimensions")

    # ---- Dimension summaries ----
    print("\n--- Dimension Summaries ---")

    # By physics domain
    domain_counts = defaultdict(int)
    for c in classifications:
        for d in c['physics_domain'].replace('multi:', '').split('+'):
            if d and d != 'unknown':
                domain_counts[d] += 1

    print("\nPhysics domains:")
    for d, n in sorted(domain_counts.items(), key=lambda x: -x[1]):
        print(f"  {d}: {n} profiles")

    # By stealth
    stealth_counts = defaultdict(int)
    for c in classifications:
        stealth_counts[c['stealth']] += 1
    print("\nStealth level:")
    for s, n in sorted(stealth_counts.items()):
        print(f"  {s}: {n} profiles")

    # By method
    method_counts = defaultdict(int)
    for c in classifications:
        for m in c['methods'].split('+'):
            method_counts[m] += 1
    print("\nAttack methods:")
    for m, n in sorted(method_counts.items(), key=lambda x: -x[1]):
        print(f"  {m}: {n} profiles")

    # By residual category
    residual_cat_counts = defaultdict(int)
    for c in classifications:
        for rc in c['residual_categories'].split('+'):
            residual_cat_counts[rc] += 1
    print("\nResidual categories:")
    for rc, n in sorted(residual_cat_counts.items(), key=lambda x: -x[1]):
        print(f"  {rc}: {n} profiles")

    # By complexity
    complexity_counts = defaultdict(int)
    for c in classifications:
        complexity_counts[c['complexity']] += 1
    print("\nComplexity:")
    for cx, n in sorted(complexity_counts.items()):
        print(f"  {cx}: {n} profiles")

    # ---- Coverage gap analysis ----
    # Which residuals are never triggered?
    all_residuals_list = set()
    for cat_res in ENGINE_CATEGORIES.values():
        all_residuals_list.update(cat_res)

    triggered = set()
    for c in classifications:
        triggered.update(c['expected_residuals'])

    uncovered = all_residuals_list - triggered
    print(f"\nResiduals never triggered by any profile: {sorted(uncovered) if uncovered else 'NONE'}")

    # Which attack targets are not tested?
    all_sensors_attacked = set()
    for c in classifications:
        all_sensors_attacked.update(c['attacked_sensors'])

    all_sensors_defined = set()
    for sensors in ATTACK_TARGETS.values():
        all_sensors_defined.update(sensors)
    # Remove 'multi' sentinel
    all_sensors_defined.discard('multi')

    untested_sensors = all_sensors_defined - all_sensors_attacked
    print(f"Sensors never attacked: {sorted(untested_sensors) if untested_sensors else 'NONE'}")

    # ---- Plot 1: Attack taxonomy treemap (bar chart grouped by dimension) ----
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))

    # Physics domain distribution
    ax = axes[0, 0]
    domains_sorted = sorted(domain_counts.items(), key=lambda x: -x[1])
    colors_domain = plt.cm.Set3(np.linspace(0, 1, len(domains_sorted)))
    ax.bar([d for d, _ in domains_sorted], [n for _, n in domains_sorted],
           color=colors_domain)
    ax.set_title('Physics Domain Distribution')
    ax.set_ylabel('Number of Profiles')
    ax.tick_params(axis='x', rotation=30)

    # Stealth level
    ax = axes[0, 1]
    stealth_order = ['low', 'medium', 'high']
    colors_stealth = {'low': '#2ca02c', 'medium': '#ff7f0e', 'high': '#d62728'}
    ax.bar(stealth_order, [stealth_counts.get(s, 0) for s in stealth_order],
           color=[colors_stealth[s] for s in stealth_order])
    ax.set_title('Stealth Level Distribution')
    ax.set_ylabel('Number of Profiles')

    # Attack method
    ax = axes[0, 2]
    methods_sorted = sorted(method_counts.items(), key=lambda x: -x[1])
    ax.bar([m for m, _ in methods_sorted], [n for _, n in methods_sorted],
           color='#1f77b4')
    ax.set_title('Attack Method Distribution')
    ax.set_ylabel('Number of Profiles')
    ax.tick_params(axis='x', rotation=30)

    # Residual category
    ax = axes[1, 0]
    rc_sorted = sorted(residual_cat_counts.items(), key=lambda x: -x[1])
    colors_rc = plt.cm.Set2(np.linspace(0, 1, len(rc_sorted)))
    ax.bar([rc for rc, _ in rc_sorted], [n for _, n in rc_sorted], color=colors_rc)
    ax.set_title('Detection by Residual Category')
    ax.set_ylabel('Number of Profiles')

    # Complexity
    ax = axes[1, 1]
    cx_order = ['simple', 'moderate', 'complex']
    ax.bar(cx_order, [complexity_counts.get(c, 0) for c in cx_order],
           color=['#1f77b4', '#ff7f0e', '#d62728'])
    ax.set_title('Attack Complexity Distribution')
    ax.set_ylabel('Number of Profiles')

    # N sensors distribution
    ax = axes[1, 2]
    sensor_counts = defaultdict(int)
    for c in classifications:
        sensor_counts[c['n_sensors']] += 1
    n_range = range(1, max(sensor_counts.keys()) + 1)
    ax.bar(n_range, [sensor_counts.get(n, 0) for n in n_range], color='#9467bd')
    ax.set_title('Sensors per Attack')
    ax.set_xlabel('Number of Attacked Sensors')
    ax.set_ylabel('Number of Profiles')
    ax.set_xticks(list(n_range))

    plt.suptitle('Attack Profile Taxonomy Summary', fontsize=14, fontweight='bold')
    plt.tight_layout()
    fig.savefig(f'{OUT_DIR}/attack_taxonomy_tree.png', dpi=150)
    plt.close()
    print(f"\nTaxonomy charts saved to {OUT_DIR}/attack_taxonomy_tree.png")

    # ---- Plot 2: Coverage heatmap ----
    # Rows = profiles, Cols = residual categories, value = does profile trigger?
    categories_list = sorted(residual_cat_counts.keys())
    n_cats = len(categories_list)
    cat_idx = {c: i for i, c in enumerate(categories_list)}

    coverage_mat = np.zeros((len(classifications), n_cats))
    for i, c in enumerate(classifications):
        for rc in c['residual_categories'].split('+'):
            if rc in cat_idx:
                coverage_mat[i, cat_idx[rc]] = 1

    fig, ax = plt.subplots(figsize=(10, 14))
    im = ax.imshow(coverage_mat, aspect='auto', cmap='Blues', vmin=0, vmax=1)
    ax.set_xticks(range(n_cats))
    ax.set_xticklabels(categories_list, rotation=45, ha='right', fontsize=9)
    ax.set_yticks(range(len(classifications)))
    ax.set_yticklabels([c['profile'] for c in classifications], fontsize=7)
    ax.set_title('Profile × Residual Category Coverage Matrix')
    ax.set_xlabel('Residual Category')
    ax.set_ylabel('Attack Profile')
    plt.colorbar(im, ax=ax, label='Covered')
    plt.tight_layout()
    fig.savefig(f'{OUT_DIR}/coverage_gap.png', dpi=150)
    plt.close()
    print(f"Coverage matrix saved to {OUT_DIR}/coverage_gap.png")

    # ---- Summary ----
    coverage_gaps = {
        'uncovered_residuals': sorted(uncovered),
        'untested_sensors': sorted(untested_sensors),
        'coverage_by_domain': {d: n / len(classifications) for d, n in domain_counts.items()},
    }

    summary = {
        'n_profiles': len(classifications),
        'n_physics_domains': len(domain_counts),
        'n_stealth_levels': len(stealth_counts),
        'n_attack_methods': len(method_counts),
        'n_residual_categories_covered': len(residual_cat_counts),
        'n_total_residual_categories': len(ENGINE_CATEGORIES),
        'dimension_counts': {
            'physics_domains': dict(domain_counts),
            'stealth': dict(stealth_counts),
            'methods': dict(method_counts),
            'residual_categories': dict(residual_cat_counts),
            'complexity': dict(complexity_counts),
        },
        'coverage_gaps': coverage_gaps,
    }
    with open(f'{OUT_DIR}/summary.json', 'w') as f:
        json.dump(summary, f, indent=2)

    # Save coverage gap
    with open(f'{OUT_DIR}/coverage_gap.json', 'w') as f:
        json.dump(coverage_gaps, f, indent=2)

    print("\n" + "=" * 60)
    print("Experiment 2.8 complete.")
    print(f"Profiles: {len(classifications)} classified across 5 dimensions")
    print(f"Physics domains covered: {len(domain_counts)}")
    print(f"Residual categories covered: {len(residual_cat_counts)}/{len(ENGINE_CATEGORIES)}")
    if uncovered:
        print(f"Coverage gaps (untested residuals): {sorted(uncovered)}")
    print("=" * 60)
    return classifications, summary


if __name__ == '__main__':
    run()
