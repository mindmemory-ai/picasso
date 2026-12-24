"""
Experiment 2.4: Optimal Evasion Analysis.

Analyzes the sensor-residual bipartite graph to determine:
1. Minimum evasion set: smallest set of sensors an attacker must compromise
   to suppress all residual alarms (minimum vertex cover approximation).
2. Sensor criticality: how many residuals each sensor uniquely covers.
3. Evasion cost: how many sensors needed to evade k residuals.

Uses the SIGNATURE_MATRIX from attribution.py as the ground-truth
sensor→residual influence mapping.
"""
import sys, os, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import networkx as nx
from collections import defaultdict

from common import results_dir, ODE_ONLY, PINN_RESIDUALS
from attribution import SIGNATURE_MATRIX

if ODE_ONLY:
    # ODE paper: the bipartite graph only spans the 28 ODE residuals.
    SIGNATURE_MATRIX = {
        s: {r: w for r, w in res.items() if r not in PINN_RESIDUALS}
        for s, res in SIGNATURE_MATRIX.items()
    }

SEED = 42
np.random.seed(SEED)
OUT_DIR = results_dir('exp_evasion')


def build_bipartite_graph(signature_matrix, min_weight=0.5):
    """Build sensor→residual bipartite graph.

    Args:
        signature_matrix: {sensor: {residual: weight}}
        min_weight: minimum weight to include an edge

    Returns:
        G: networkx bipartite graph (sensors in partition 0, residuals in 1)
        sensors: list of sensor names
        residuals: list of residual names
    """
    G = nx.Graph()
    sensors = []
    residuals_set = set()

    for sensor, res_dict in signature_matrix.items():
        sensors.append(sensor)
        G.add_node(sensor, bipartite=0, type='sensor')
        for res, weight in res_dict.items():
            if weight >= min_weight:
                G.add_node(res, bipartite=1, type='residual')
                G.add_edge(sensor, res, weight=weight)
                residuals_set.add(res)

    residuals = sorted(residuals_set)
    return G, sensors, residuals


def minimum_vertex_cover_approx(G, sensors, residuals):
    """Approximate minimum vertex cover on the sensor side.

    Uses the classic 2-approximation via maximal matching.
    We restrict the cover to sensor nodes (attacker compromises sensors,
    not residuals).
    """
    matching = nx.maximal_matching(G)
    cover = set()

    for u, v in matching:
        # If one endpoint is a sensor, add it to cover
        if u in sensors:
            cover.add(u)
        elif v in sensors:
            cover.add(v)
        else:
            cover.add(u)  # both residuals, pick one

    # Verify: the cover must touch all edges
    covered_edges = 0
    total_edges = G.number_of_edges()
    for u, v in G.edges():
        if u in cover or v in cover:
            covered_edges += 1

    return cover, covered_edges == total_edges


def greedy_sensor_cover(G, sensors, residuals):
    """Greedy minimum sensor cover: iteratively pick sensor covering most
    uncovered residuals."""
    uncovered = set(residuals)
    cover = []
    remaining_sensors = set(sensors)

    # Build adjacency: sensor -> set of residuals
    adj = defaultdict(set)
    for s in sensors:
        for r in G.neighbors(s):
            if r in residuals:
                adj[s].add(r)

    while uncovered:
        best_sensor = None
        best_cover = set()
        for s in remaining_sensors:
            new = adj[s] & uncovered
            if len(new) > len(best_cover):
                best_cover = new
                best_sensor = s
        if best_sensor is None or len(best_cover) == 0:
            break
        cover.append(best_sensor)
        uncovered -= best_cover
        remaining_sensors.remove(best_sensor)

    return cover, len(uncovered) == 0


def compute_sensor_criticality(G, signature_matrix, sensors, residuals, min_weight=0.5):
    """Compute how critical each sensor is.

    Metrics:
    - degree: number of residuals influenced
    - unique_coverage: residuals ONLY this sensor influences
    - criticality_score: degree * unique_coverage_weight
    - must_compromise: sensors with unique coverage (can't be substituted)
    """
    adj = defaultdict(set)
    for s in sensors:
        for r in G.neighbors(s):
            if r in residuals:
                adj[s].add(r)

    criticality = []
    for s in sensors:
        covered = adj[s]
        unique = set()
        for r in covered:
            # Check if any other sensor also covers this residual
            others = [s2 for s2 in sensors if s2 != s and r in adj[s2]]
            if len(others) == 0:
                unique.add(r)

        # Weight by the signature strength
        weighted_degree = sum(signature_matrix.get(s, {}).get(r, 0) for r in covered)

        criticality.append({
            'sensor': s,
            'degree': len(covered),
            'weighted_degree': round(weighted_degree, 2),
            'unique_coverage': len(unique),
            'unique_residuals': list(unique),
            'must_compromise': len(unique) > 0,
        })

    return sorted(criticality, key=lambda x: (-x['unique_coverage'], -x['degree']))


def stepwise_evasion_cost(G, sensors, residuals):
    """Compute how many residuals remain covered as attacker compromises
    sensors one by one (in greedy order)."""
    adj = defaultdict(set)
    for s in sensors:
        for r in G.neighbors(s):
            if r in residuals:
                adj[s].add(r)

    # Greedy order: pick sensor with most uncovered residuals each step
    uncovered = set(residuals)
    order = []
    remaining = set(sensors)
    coverage_curve = []

    while uncovered and remaining:
        best_s = max(remaining, key=lambda s: len(adj[s] & uncovered))
        newly_covered = adj[best_s] & uncovered
        if len(newly_covered) == 0:
            break
        uncovered -= newly_covered
        remaining.remove(best_s)
        order.append(best_s)
        coverage_curve.append({
            'step': len(order),
            'sensor': best_s,
            'newly_covered': len(newly_covered),
            'remaining_uncovered': len(uncovered),
            'total_covered': len(residuals) - len(uncovered),
        })

    return order, coverage_curve


def run():
    print("=" * 60)
    print("Experiment 2.4: Optimal Evasion Analysis")
    print("=" * 60)

    # ---- Build bipartite graph ----
    print("\n[1] Building sensor→residual bipartite graph...")
    G, sensors, residuals = build_bipartite_graph(SIGNATURE_MATRIX, min_weight=0.5)

    n_sensors = len(sensors)
    n_residuals = len(residuals)
    n_edges = G.number_of_edges()
    print(f"  Graph: {n_sensors} sensors, {n_residuals} residuals, {n_edges} edges")

    # ---- Minimum vertex cover (2-approximation) ----
    print("\n[2] Computing minimum evasion set...")
    mvc_cover, mvc_valid = minimum_vertex_cover_approx(G, sensors, residuals)
    greedy_cover, greedy_valid = greedy_sensor_cover(G, sensors, residuals)

    print(f"  MVC approximation: {len(mvc_cover)} sensors, valid={mvc_valid}")
    print(f"  Greedy cover: {len(greedy_cover)} sensors, valid={greedy_valid}")
    print(f"  Coverage ratio: {len(greedy_cover)}/{n_sensors} = {len(greedy_cover)/n_sensors:.1%}")

    # ---- Sensor criticality ranking ----
    print("\n[3] Computing sensor criticality...")
    criticality = compute_sensor_criticality(G, SIGNATURE_MATRIX, sensors, residuals)

    crit_df = pd.DataFrame(criticality)
    crit_df.to_csv(f'{OUT_DIR}/sensor_criticality.csv', index=False)
    print(f"  Top 5 most critical sensors:")
    for c in criticality[:5]:
        marker = " [MUST COMPROMISE]" if c['must_compromise'] else ""
        print(f"    {c['sensor']:>20s}: deg={c['degree']:2d}, "
              f"unique={c['unique_coverage']:2d}{marker}")
        if c['unique_residuals']:
            print(f"      uniquely covers: {c['unique_residuals']}")

    # ---- Stepwise evasion cost ----
    print("\n[4] Computing stepwise evasion cost...")
    order, coverage_curve = stepwise_evasion_cost(G, sensors, residuals)
    print(f"  Need {len(order)} sensors to cover all {n_residuals} residuals")

    # ---- Minimum evasion set ----
    evasion_set_df = pd.DataFrame([
        {'sensor': s, 'rank': i + 1} for i, s in enumerate(greedy_cover)
    ])
    evasion_set_df.to_csv(f'{OUT_DIR}/minimum_evasion_set.csv', index=False)

    # ---- Evasion cost analysis ----
    cost_rows = []
    for s in sensors:
        adj_residuals = [r for r in G.neighbors(s) if r in residuals]
        n_covered = len(adj_residuals)
        unique_count = sum(1 for r in adj_residuals
                          if sum(1 for s2 in sensors if s2 != s and r in G.neighbors(s2)) == 0)
        redundancy = n_covered - unique_count
        cost_rows.append({
            'sensor': s,
            'residuals_covered': n_covered,
            'uniquely_covered': unique_count,
            'redundant_covered': redundancy,
            'uniqueness_ratio': round(unique_count / max(n_covered, 1), 3),
            'evasion_priority': 'HIGH' if unique_count > 0 else ('MEDIUM' if n_covered >= 3 else 'LOW'),
        })

    cost_df = pd.DataFrame(cost_rows)
    cost_df = cost_df.sort_values('uniquely_covered', ascending=False)
    cost_df.to_csv(f'{OUT_DIR}/evasion_cost_analysis.csv', index=False)

    # ---- Plot 1: Bipartite graph ----
    print("\n[5] Plotting bipartite graph...")
    fig, ax = plt.subplots(figsize=(20, 14))

    # Layout: sensors on left, residuals on right
    pos = {}
    for i, s in enumerate(sensors):
        pos[s] = (-1.0, i - len(sensors)/2)
    for j, r in enumerate(residuals):
        pos[r] = (1.0, j - len(residuals)/2)

    # Edge colors by weight
    edge_colors = []
    edge_widths = []
    for u, v in G.edges():
        w = G[u][v].get('weight', 0.5)
        edge_colors.append(plt.cm.YlOrRd(w))
        edge_widths.append(w * 2)

    nx.draw_networkx_nodes(G, pos, nodelist=sensors, node_color='#1f77b4',
                          node_size=200, node_shape='s', label='Sensors', ax=ax)
    nx.draw_networkx_nodes(G, pos, nodelist=residuals, node_color='#ff7f0e',
                          node_size=150, node_shape='o', label='Residuals', ax=ax)
    nx.draw_networkx_edges(G, pos, edge_color=edge_colors, width=edge_widths,
                          alpha=0.4, ax=ax)
    nx.draw_networkx_labels(G, pos, {n: n for n in sensors},
                           font_size=6, font_weight='bold', ax=ax)
    nx.draw_networkx_labels(G, pos, {n: n for n in residuals},
                           font_size=5, ax=ax)

    ax.set_title('Sensor→Residual Bipartite Influence Graph', fontsize=14, fontweight='bold')
    ax.legend(scatterpoints=1, loc='upper right')
    ax.axis('off')
    plt.tight_layout()
    fig.savefig(f'{OUT_DIR}/bipartite_graph.png', dpi=150)
    plt.close()
    print(f"  Bipartite graph saved to {OUT_DIR}/bipartite_graph.png")

    # ---- Plot 2: Sensor criticality bar chart ----
    fig, ax = plt.subplots(figsize=(12, 6))
    top_n = min(15, len(criticality))
    names = [c['sensor'] for c in criticality[:top_n]]
    degrees = [c['degree'] for c in criticality[:top_n]]
    uniques = [c['unique_coverage'] for c in criticality[:top_n]]

    x = np.arange(top_n)
    width = 0.35
    bars1 = ax.bar(x - width/2, degrees, width, label='Total residuals covered',
                   color='#1f77b4', alpha=0.8)
    bars2 = ax.bar(x + width/2, uniques, width, label='Uniquely covered',
                   color='#d62728', alpha=0.8)

    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=45, ha='right', fontsize=9)
    ax.set_ylabel('Number of Residuals')
    ax.set_title('Sensor Criticality: Total vs Unique Residual Coverage')
    ax.legend()

    for bar, val in zip(bars2, uniques):
        if val > 0:
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                    str(val), ha='center', fontsize=8, fontweight='bold')

    plt.tight_layout()
    fig.savefig(f'{OUT_DIR}/sensor_criticality.png', dpi=150)
    plt.close()
    print(f"  Criticality chart saved to {OUT_DIR}/sensor_criticality.png")

    # ---- Plot 3: Stepwise evasion cost curve ----
    fig, ax = plt.subplots(figsize=(10, 6))
    steps = [c['step'] for c in coverage_curve]
    covered = [c['total_covered'] for c in coverage_curve]
    remaining = [c['remaining_uncovered'] for c in coverage_curve]

    ax.fill_between(steps, 0, covered, alpha=0.3, color='#2ca02c', label='Covered residuals')
    ax.fill_between(steps, covered, n_residuals, alpha=0.3, color='#d62728', label='Remaining residuals')
    ax.plot(steps, covered, 'o-', color='#2ca02c', linewidth=2, markersize=6)
    ax.set_xlabel('Number of Sensors Compromised')
    ax.set_ylabel('Residuals')
    ax.set_title('Stepwise Evasion Cost: Residuals Covered by Compromising Top Sensors')
    ax.set_ylim(0, n_residuals + 1)
    ax.set_xlim(0.5, len(steps) + 0.5)
    ax.axhline(y=n_residuals, color='gray', linestyle='--', alpha=0.4)
    ax.legend(loc='lower right')
    ax.grid(True, alpha=0.3)

    # Annotate each step with sensor name
    for c in coverage_curve:
        ax.annotate(c['sensor'], (c['step'], c['total_covered']),
                   textcoords="offset points", xytext=(5, 10),
                   fontsize=7, rotation=30, ha='left')

    plt.tight_layout()
    fig.savefig(f'{OUT_DIR}/evasion_cost_curve.png', dpi=150)
    plt.close()
    print(f"  Evasion cost curve saved to {OUT_DIR}/evasion_cost_curve.png")

    # ---- Plot 4: Compromised sensor coverage heatmap-like summary ----
    fig, ax = plt.subplots(figsize=(14, 8))
    # Show top-k sensors and which residuals they cover
    top_sensors = [c['sensor'] for c in criticality]
    coverage_mat = np.zeros((len(residuals), len(top_sensors)))
    for j, s in enumerate(top_sensors):
        for i, r in enumerate(residuals):
            w = SIGNATURE_MATRIX.get(s, {}).get(r, 0.0)
            coverage_mat[i, j] = w

    im = ax.imshow(coverage_mat, aspect='auto', cmap='YlOrRd', vmin=0, vmax=1)
    ax.set_xticks(range(len(top_sensors)))
    ax.set_xticklabels(top_sensors, rotation=45, ha='right', fontsize=8)
    ax.set_yticks(range(len(residuals)))
    ax.set_yticklabels(residuals, fontsize=7)
    ax.set_title('Sensor→Residual Influence Matrix (SIGNATURE_MATRIX weights)')
    plt.colorbar(im, ax=ax, label='Influence weight')
    plt.tight_layout()
    fig.savefig(f'{OUT_DIR}/signature_heatmap.png', dpi=150)
    plt.close()
    print(f"  Signature heatmap saved to {OUT_DIR}/signature_heatmap.png")

    # ---- Summary ----
    must_compromise = [c for c in criticality if c['must_compromise']]
    summary = {
        'n_sensors': n_sensors,
        'n_residuals': n_residuals,
        'n_edges': n_edges,
        'mvc_size': len(mvc_cover),
        'greedy_cover_size': len(greedy_cover),
        'greedy_cover': greedy_cover,
        'must_compromise_sensors': [c['sensor'] for c in must_compromise],
        'avg_sensor_degree': n_edges / max(n_sensors, 1),
        'unique_coverage_total': sum(c['unique_coverage'] for c in criticality),
    }
    with open(f'{OUT_DIR}/summary.json', 'w') as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 60)
    print("Experiment 2.4 complete.")
    print(f"Minimum evasion set: {len(greedy_cover)}/{n_sensors} sensors")
    print(f"Must-compromise sensors: {[c['sensor'] for c in must_compromise]}")
    print(f"Sensors that can cover all {n_residuals} residuals: {greedy_cover}")
    print("=" * 60)
    return G, summary


if __name__ == '__main__':
    run()
