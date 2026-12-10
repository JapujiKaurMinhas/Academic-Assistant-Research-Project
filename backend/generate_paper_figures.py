"""
Publication-Grade High-Resolution Scientific Figure Generator
Generates 5 IEEE-style 300 DPI figures from empirical optimization benchmarks:
1. Fig 1: Convergence Trajectories across Metaheuristics
2. Fig 2: NSGA-II 3-Objective Pareto Optimal Frontier
3. Fig 3: Parameter Sensitivity Curves (Top-K, Chunk Size, Similarity Threshold)
4. Fig 4: 5-Stage Component Ablation Progression Bar Chart
5. Fig 5: Multi-Run Stochastic Variance & Box Plot Distribution (N=5)
"""

import os
import sys
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

# Set professional scientific publication styling
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'Helvetica']
plt.rcParams['axes.edgecolor'] = '#94A3B8'
plt.rcParams['axes.linewidth'] = 0.8
plt.rcParams['grid.color'] = '#E2E8F0'
plt.rcParams['grid.linestyle'] = '--'
plt.rcParams['grid.alpha'] = 0.7

def generate_all_figures(data_path: str = None, output_dir: str = None):
    backend_dir = os.path.dirname(os.path.abspath(__file__))
    if data_path is None:
        data_path = os.path.join(backend_dir, "paper_experiment_results.json")
    if output_dir is None:
        output_dir = os.path.join(backend_dir, "figures")
        
    os.makedirs(output_dir, exist_ok=True)
    
    with open(data_path, "r", encoding="utf-8") as f:
        data = json.load(f)
        
    generated_files = []

    # =========================================================================
    # FIGURE 1: Convergence Curves across Metaheuristics
    # =========================================================================
    fig, ax = plt.subplots(figsize=(6.5, 4.2), dpi=300)
    
    algo_meta = {
        "baseline": {"label": "Baseline (Deterministic)", "color": "#64748B", "linestyle": "--", "marker": "s"},
        "ga": {"label": "Genetic Algorithm (GA)", "color": "#0284C7", "linestyle": "-", "marker": "o"},
        "pso": {"label": "Particle Swarm (PSO)", "color": "#059669", "linestyle": "-", "marker": "^"},
        "gwo": {"label": "Grey Wolf (GWO)", "color": "#D97706", "linestyle": "-", "marker": "d"},
        "hybrid": {"label": "Hybrid GA+PSO", "color": "#7C3AED", "linestyle": "-", "marker": "p"}
    }
    
    # Baseline line across iterations
    base_fit = data["algorithms"]["baseline"]["best_fitness"]
    ax.axhline(y=base_fit, color="#64748B", linestyle="--", linewidth=1.5, label="Baseline (0.1983)", alpha=0.9)

    for k in ["ga", "pso", "gwo", "hybrid"]:
        history = data["algorithms"][k]["convergence_history"]
        iters = [h["iteration"] for h in history]
        fits = [h["best_fitness"] for h in history]
        meta = algo_meta[k]
        ax.plot(iters, fits, label=meta["label"], color=meta["color"], 
                linestyle=meta["linestyle"], marker=meta["marker"], markersize=5.5, linewidth=2)
        
    ax.set_title("Figure 1. Metaheuristic Convergence Trajectories across Optimization Iterations", fontsize=11, fontweight='bold', pad=10, color='#0F172A')
    ax.set_xlabel("Iteration Number ($t$)", fontsize=9.5, fontweight='bold', color='#334155')
    ax.set_ylabel("Composite Fitness Score ($F$)", fontsize=9.5, fontweight='bold', color='#334155')
    ax.set_ylim(0.15, 0.60)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.legend(loc="lower right", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=8.5)
    plt.tight_layout()
    f1_path = os.path.join(output_dir, "fig1_convergence_curves.png")
    fig.savefig(f1_path, dpi=300)
    plt.close(fig)
    generated_files.append(f1_path)
    print(f"Generated: {f1_path}")

    # =========================================================================
    # FIGURE 2: NSGA-II 3-Objective Pareto Optimal Frontier
    # =========================================================================
    fig, ax = plt.subplots(figsize=(6.5, 4.2), dpi=300)
    pareto_pts = data["algorithms"]["nsga2"]["pareto_front"]
    
    qualities = [p["quality"] for p in pareto_pts]
    tokens = [p["tokens"] for p in pareto_pts]
    latencies = [p["latency_ms"] for p in pareto_pts]
    
    scatter = ax.scatter(tokens, qualities, c=latencies, cmap="viridis", s=130, edgecolors="#1E293B", linewidths=1.2, zorder=4)
    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label("Execution Latency (ms)", fontsize=8.5, fontweight='bold', color='#334155')
    cbar.ax.tick_params(labelsize=8)

    # Sort pareto front by tokens for connecting line
    sorted_pairs = sorted(zip(tokens, qualities), key=lambda x: x[0])
    p_tok, p_qual = zip(*sorted_pairs)
    ax.plot(p_tok, p_qual, linestyle=":", color="#94A3B8", linewidth=1.5, zorder=3, alpha=0.8)

    # Annotate key trade-off points
    ax.annotate("Max Quality\n(0.7530, 44 tok)", xy=(44, 0.7530), xytext=(80, 0.74),
                arrowprops=dict(arrowstyle="->", color="#0F172A", lw=1), fontsize=7.5, fontweight='bold', color='#0F172A')
    ax.annotate("Ultra-Fast Knee\n(0.6720, 39 tok, 0.3ms)", xy=(39, 0.6720), xytext=(120, 0.66),
                arrowprops=dict(arrowstyle="->", color="#0F172A", lw=1), fontsize=7.5, color='#334155')
    ax.annotate("Minimum Token Footprint\n(0.5312, 13 tok)", xy=(13, 0.5312), xytext=(60, 0.52),
                arrowprops=dict(arrowstyle="->", color="#0F172A", lw=1), fontsize=7.5, color='#334155')

    ax.set_title("Figure 2. NSGA-II Non-Dominated Pareto Frontier (Quality vs. Token Overhead)", fontsize=11, fontweight='bold', pad=10, color='#0F172A')
    ax.set_xlabel(r"Context Token Consumption ($f_3 \downarrow$)", fontsize=9.5, fontweight='bold', color='#334155')
    ax.set_ylabel(r"Retrieval Quality Composite ($f_1 \uparrow$)", fontsize=9.5, fontweight='bold', color='#334155')
    ax.set_ylim(0.48, 0.78)
    plt.tight_layout()
    f2_path = os.path.join(output_dir, "fig2_nsga2_pareto_front.png")
    fig.savefig(f2_path, dpi=300)
    plt.close(fig)
    generated_files.append(f2_path)
    print(f"Generated: {f2_path}")

    # =========================================================================
    # FIGURE 3: Parameter Sensitivity Sweeps (3-Panel Subplot)
    # =========================================================================
    fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.6), dpi=300)
    
    # 3A: Top-K sweep
    top_k_data = data["sensitivity"]["top_k_sensitivity"]
    k_vals = [d["top_k"] for d in top_k_data]
    k_qual = [d["retrieval_quality"] for d in top_k_data]
    k_tok = [d["estimated_tokens"] for d in top_k_data]
    
    ax1 = axes[0]
    ax1.plot(k_vals, k_qual, color="#0284C7", marker="o", linewidth=1.8, markersize=5, label="Quality")
    ax1.set_xlabel("Top-K Candidates ($k$)", fontsize=9, fontweight='bold')
    ax1.set_ylabel("Retrieval Quality", fontsize=9, fontweight='bold', color="#0284C7")
    ax1.tick_params(axis='y', labelcolor="#0284C7")
    ax1.set_title("(a) Top-K Saturation", fontsize=9.5, fontweight='bold', color="#0F172A")
    ax1_twin = ax1.twinx()
    ax1_twin.plot(k_vals, k_tok, color="#E11D48", linestyle="--", marker="s", markersize=4, label="Tokens")
    ax1_twin.set_ylabel("Context Tokens", fontsize=9, fontweight='bold', color="#E11D48")
    ax1_twin.tick_params(axis='y', labelcolor="#E11D48")
    ax1_twin.grid(False)

    # 3B: Chunk Size sweep
    chunk_data = data["sensitivity"]["chunk_size_sensitivity"]
    c_vals = [d["chunk_size"] for d in chunk_data]
    c_qual = [d["retrieval_quality"] for d in chunk_data]
    
    ax2 = axes[1]
    ax2.plot(c_vals, c_qual, color="#059669", marker="^", linewidth=1.8, markersize=5)
    ax2.axvline(x=200, color="#059669", linestyle=":", label="PSO Optimum (200)")
    ax2.axvline(x=800, color="#64748B", linestyle="--", label="Baseline (800)")
    ax2.set_xlabel("Chunk Size (Characters)", fontsize=9, fontweight='bold')
    ax2.set_ylabel("Retrieval Quality", fontsize=9, fontweight='bold')
    ax2.set_title("(b) Chunk Granularity", fontsize=9.5, fontweight='bold', color="#0F172A")
    ax2.legend(fontsize=7.5, loc="lower right")

    # 3C: Threshold sweep
    thresh_data = data["sensitivity"]["threshold_sensitivity"]
    t_vals = [d["similarity_threshold"] for d in thresh_data]
    t_qual = [d["retrieval_quality"] for d in thresh_data]
    t_ret = [d["avg_retrieved_chunks"] for d in thresh_data]

    ax3 = axes[2]
    ax3.plot(t_vals, t_qual, color="#7C3AED", marker="d", linewidth=1.8, markersize=5)
    ax3.set_xlabel("Similarity Threshold ($\\theta$)", fontsize=9, fontweight='bold')
    ax3.set_ylabel("Retrieval Quality", fontsize=9, fontweight='bold', color="#7C3AED")
    ax3.tick_params(axis='y', labelcolor="#7C3AED")
    ax3.set_title("(c) Filtering Cutoff", fontsize=9.5, fontweight='bold', color="#0F172A")
    ax3_twin = ax3.twinx()
    ax3_twin.plot(t_vals, t_ret, color="#D97706", linestyle="--", marker="x", markersize=5)
    ax3_twin.set_ylabel("Retrieved Chunks", fontsize=9, fontweight='bold', color="#D97706")
    ax3_twin.tick_params(axis='y', labelcolor="#D97706")
    ax3_twin.grid(False)

    plt.suptitle("Figure 3. Univariate Parameter Sensitivity Sweeps on Academic Retrieval Quality", fontsize=11, fontweight='bold', y=1.03, color='#0F172A')
    plt.tight_layout()
    f3_path = os.path.join(output_dir, "fig3_parameter_sensitivity.png")
    fig.savefig(f3_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    generated_files.append(f3_path)
    print(f"Generated: {f3_path}")

    # =========================================================================
    # FIGURE 4: 5-Stage Component Ablation Progression
    # =========================================================================
    fig, ax = plt.subplots(figsize=(6.8, 4.2), dpi=300)
    ab_data = data["ablation"]
    
    stages = [f"Stage {s['stage']}\n{s['name'].replace(' Optimization', '')}" for s in ab_data]
    fits = [s["fitness"] for s in ab_data]
    base_ab_fit = fits[0]
    
    colors = ["#94A3B8", "#38BDF8", "#0284C7", "#0EA5E9", "#059669"]
    bars = ax.bar(stages, fits, color=colors, edgecolor="#1E293B", linewidth=1.1, width=0.55)

    for i, bar in enumerate(bars):
        h = bar.get_height()
        gain = ((h - base_ab_fit) / base_ab_fit) * 100
        gain_text = f"+{gain:.1f}%" if i > 0 else "Base"
        ax.annotate(f"{h:.4f}\n({gain_text})",
                    xy=(bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 4), textcoords="offset points",
                    ha='center', va='bottom', fontsize=8, fontweight='bold',
                    color="#0F172A" if i == 4 else "#334155")

    ax.set_title("Figure 4. 5-Stage Component Ablation Progression: Isolated vs. Joint Co-Optimization", fontsize=10.5, fontweight='bold', pad=12, color='#0F172A')
    ax.set_ylabel("Composite Fitness Score ($F$)", fontsize=9.5, fontweight='bold', color='#334155')
    ax.set_ylim(0.0, 0.68)
    plt.tight_layout()
    f4_path = os.path.join(output_dir, "fig4_ablation_progression.png")
    fig.savefig(f4_path, dpi=300)
    plt.close(fig)
    generated_files.append(f4_path)
    print(f"Generated: {f4_path}")

    # =========================================================================
    # FIGURE 5: Multi-Run Stochastic Variance & Box Plot Distribution (N=5)
    # =========================================================================
    fig, ax = plt.subplots(figsize=(6.5, 4.2), dpi=300)
    stats_dict = data["statistical_analysis"]
    
    box_data = [
        [base_fit] * 5,  # Baseline control reference
        [r["fitness"] for r in stats_dict["ga"]["runs"]],
        [r["fitness"] for r in stats_dict["pso"]["runs"]],
        [r["fitness"] for r in stats_dict["gwo"]["runs"]],
        [r["fitness"] for r in stats_dict["hybrid"]["runs"]],
    ]
    labels = ["Baseline\n(Control)", "GA\n(***)", "PSO\n(**)", "GWO\n(***)", "Hybrid\n(***)"]
    
    bplot = ax.boxplot(box_data, patch_artist=True, tick_labels=labels, widths=0.5,
                       medianprops=dict(color="#0F172A", linewidth=1.5),
                       boxprops=dict(edgecolor="#1E293B", linewidth=1.1))

    palette = ["#94A3B8", "#BAE6FD", "#A7F3D0", "#FDE68A", "#DDD6FE"]
    for patch, color in zip(bplot['boxes'], palette):
        patch.set_facecolor(color)

    # Plot individual run points on top
    for i, pts in enumerate(box_data):
        x = np.random.normal(i + 1, 0.04, size=len(pts))
        ax.plot(x, pts, 'o', color="#0F172A", alpha=0.7, markersize=5)

    ax.set_title("Figure 5. Multi-Run Stochastic Distribution (N=5 Independent Seeds with Significance)", fontsize=10.5, fontweight='bold', pad=12, color='#0F172A')
    ax.set_ylabel("Composite Fitness Score ($F$)", fontsize=9.5, fontweight='bold', color='#334155')
    ax.set_ylim(0.15, 0.65)
    plt.tight_layout()
    f5_path = os.path.join(output_dir, "fig5_statistical_boxplots.png")
    fig.savefig(f5_path, dpi=300)
    plt.close(fig)
    generated_files.append(f5_path)
    print(f"Generated: {f5_path}")

    return generated_files

if __name__ == "__main__":
    generate_all_figures()
