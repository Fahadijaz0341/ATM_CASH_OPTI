"""
Evaluation & Visualization Module
==================================
Comprehensive evaluation metrics and publication-quality visualizations
for the ATM Cash Optimization project.
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from pathlib import Path

# Font setup
try:
    fm.fontManager.addfont('/usr/share/fonts/truetype/chinese/SarasaMonoSC-Regular.ttf')
except Exception:
    pass
try:
    fm.fontManager.addfont('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')
except Exception:
    pass

plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Sarasa Mono SC']
plt.rcParams['axes.unicode_minus'] = False

# Color palette
COLORS = {
    "primary": "#3b82f6",
    "secondary": "#8b5cf6",
    "accent": "#06b6d4",
    "success": "#22c55e",
    "danger": "#ef4444",
    "warning": "#f59e0b",
    "dark": "#0f172a",
    "card": "#1e293b",
    "text": "#e2e8f0",
    "muted": "#94a3b8",
}


def plot_withdrawal_distribution(transactions: pd.DataFrame,
                                 atm_info: pd.DataFrame,
                                 save_path: str = None) -> plt.Figure:
    """Plot withdrawal distribution by ATM type."""
    df = transactions.merge(atm_info[["atm_id", "atm_type"]], on="atm_id")

    fig, axes = plt.subplots(2, 2, figsize=(14, 10), facecolor=COLORS["dark"])
    atm_types = ["commercial", "residential", "touristic", "mixed"]

    for ax, atm_type in zip(axes.flat, atm_types):
        subset = df[df["atm_type"] == atm_type]
        ax.hist(subset["withdrawal"], bins=50, color=COLORS["primary"],
                alpha=0.7, edgecolor="none")
        ax.set_title(f"{atm_type.title()} ATMs", fontsize=14,
                     fontweight="bold", color=COLORS["text"])
        ax.set_xlabel("Daily Withdrawal (TRY)", color=COLORS["muted"])
        ax.set_ylabel("Frequency", color=COLORS["muted"])
        ax.set_facecolor(COLORS["card"])
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["bottom"].set_color(COLORS["muted"])
        ax.spines["left"].set_color(COLORS["muted"])
        ax.tick_params(colors=COLORS["muted"])

    fig.suptitle("Withdrawal Distribution by ATM Type", fontsize=18,
                 fontweight="bold", color=COLORS["text"], y=1.02)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches="tight", facecolor=COLORS["dark"])
    return fig


def plot_cluster_map(atm_info: pd.DataFrame,
                     save_path: str = None) -> plt.Figure:
    """Plot ATM locations colored by cluster."""
    fig, ax = plt.subplots(figsize=(12, 10), facecolor=COLORS["dark"])
    ax.set_facecolor(COLORS["card"])

    n_clusters = atm_info["cluster_id"].nunique()
    cmap = plt.cm.get_cmap("tab20", n_clusters)

    for cluster_id in range(n_clusters):
        subset = atm_info[atm_info["cluster_id"] == cluster_id]
        ax.scatter(subset["longitude"], subset["latitude"],
                   c=[cmap(cluster_id)], s=60, alpha=0.8,
                   label=f"Cluster {cluster_id}", edgecolors="white",
                   linewidth=0.5)

    ax.set_xlabel("Longitude", fontsize=12, color=COLORS["muted"])
    ax.set_ylabel("Latitude", fontsize=12, color=COLORS["muted"])
    ax.set_title("ATM Clusters in Istanbul", fontsize=18,
                 fontweight="bold", color=COLORS["text"])
    ax.tick_params(colors=COLORS["muted"])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["bottom"].set_color(COLORS["muted"])
    ax.spines["left"].set_color(COLORS["muted"])

    # Compact legend
    if n_clusters <= 15:
        ax.legend(loc="best", fontsize=8, frameon=False, labelcolor=COLORS["text"],
                  ncol=2)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches="tight", facecolor=COLORS["dark"])
    return fig


def plot_model_comparison(results_df: pd.DataFrame,
                          save_path: str = None) -> plt.Figure:
    """Plot model comparison (MAPE and R² side by side)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6), facecolor=COLORS["dark"])

    models = results_df["Model"].values
    x = np.arange(len(models))

    # MAPE
    bars1 = ax1.bar(x, results_df["MAPE"], color=COLORS["danger"], alpha=0.85,
                     width=0.5, edgecolor="none")
    ax1.set_ylabel("MAPE (%)", fontsize=12, color=COLORS["muted"])
    ax1.set_title("MAPE (Lower is Better)", fontsize=14,
                   fontweight="bold", color=COLORS["text"])
    ax1.set_xticks(x)
    ax1.set_xticklabels(models, fontsize=10, color=COLORS["muted"])
    for bar, val in zip(bars1, results_df["MAPE"]):
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                 f"{val:.1f}%", ha="center", fontsize=11, color=COLORS["text"],
                 fontweight="bold")

    # R²
    bars2 = ax2.bar(x, results_df["R2"], color=COLORS["primary"], alpha=0.85,
                     width=0.5, edgecolor="none")
    ax2.set_ylabel("R-Squared", fontsize=12, color=COLORS["muted"])
    ax2.set_title("R-Squared (Higher is Better)", fontsize=14,
                   fontweight="bold", color=COLORS["text"])
    ax2.set_xticks(x)
    ax2.set_xticklabels(models, fontsize=10, color=COLORS["muted"])
    for bar, val in zip(bars2, results_df["R2"]):
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                 f"{val:.3f}", ha="center", fontsize=11, color=COLORS["text"],
                 fontweight="bold")

    for ax in [ax1, ax2]:
        ax.set_facecolor(COLORS["card"])
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["bottom"].set_color(COLORS["muted"])
        ax.spines["left"].set_color(COLORS["muted"])
        ax.tick_params(colors=COLORS["muted"])

    fig.suptitle("Model Performance Comparison", fontsize=18,
                 fontweight="bold", color=COLORS["text"], y=1.02)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches="tight", facecolor=COLORS["dark"])
    return fig


def plot_forecast_vs_actual(y_true: np.ndarray, y_pred: np.ndarray,
                            model_name: str = "Model",
                            save_path: str = None) -> plt.Figure:
    """Plot actual vs forecasted values over time."""
    fig, ax = plt.subplots(figsize=(14, 6), facecolor=COLORS["dark"])
    ax.set_facecolor(COLORS["card"])

    n_show = min(100, len(y_true))
    ax.plot(range(n_show), y_true[:n_show], color=COLORS["text"],
            alpha=0.7, linewidth=1.5, label="Actual")
    ax.plot(range(n_show), y_pred[:n_show], color=COLORS["primary"],
            alpha=0.9, linewidth=1.5, label="Forecast")

    ax.fill_between(range(n_show), y_true[:n_show], y_pred[:n_show],
                    alpha=0.15, color=COLORS["danger"])

    ax.set_xlabel("Time Period", fontsize=12, color=COLORS["muted"])
    ax.set_ylabel("Withdrawal Amount (TRY)", fontsize=12, color=COLORS["muted"])
    ax.set_title(f"Forecast vs Actual — {model_name}", fontsize=16,
                 fontweight="bold", color=COLORS["text"])
    ax.legend(loc="best", fontsize=11, frameon=False, labelcolor=COLORS["text"])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["bottom"].set_color(COLORS["muted"])
    ax.spines["left"].set_color(COLORS["muted"])
    ax.tick_params(colors=COLORS["muted"])

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches="tight", facecolor=COLORS["dark"])
    return fig


def plot_cost_comparison(cost_df: pd.DataFrame,
                         save_path: str = None) -> plt.Figure:
    """Plot cost comparison across strategies."""
    fig, ax = plt.subplots(figsize=(10, 6), facecolor=COLORS["dark"])
    ax.set_facecolor(COLORS["card"])

    strategies = cost_df["Strategy"].values
    x = np.arange(len(strategies))

    # Stacked bar chart
    width = 0.5
    ax.bar(x, cost_df["interest_cost"], width, label="Interest Cost",
           color=COLORS["primary"], alpha=0.85)
    ax.bar(x, cost_df["replenishment_cost"], width,
           bottom=cost_df["interest_cost"], label="Replenishment Cost",
           color=COLORS["secondary"], alpha=0.85)
    ax.bar(x, cost_df["dissatisfaction_cost"], width,
           bottom=cost_df["interest_cost"] + cost_df["replenishment_cost"],
           label="Dissatisfaction Cost", color=COLORS["danger"], alpha=0.85)

    # Add total labels
    for i, total in enumerate(cost_df["total_cost"]):
        ax.text(i, total + 100, f"${total:,.0f}", ha="center",
                fontsize=12, fontweight="bold", color=COLORS["text"])

    ax.set_ylabel("Cost (TRY)", fontsize=12, color=COLORS["muted"])
    ax.set_title("Replenishment Cost Comparison", fontsize=16,
                 fontweight="bold", color=COLORS["text"])
    ax.set_xticks(x)
    ax.set_xticklabels(strategies, fontsize=10, color=COLORS["muted"])
    ax.legend(loc="best", fontsize=10, frameon=False, labelcolor=COLORS["text"])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["bottom"].set_color(COLORS["muted"])
    ax.spines["left"].set_color(COLORS["muted"])
    ax.tick_params(colors=COLORS["muted"])

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches="tight", facecolor=COLORS["dark"])
    return fig


def plot_feature_importance(importance_df: pd.DataFrame,
                            top_n: int = 15,
                            save_path: str = None) -> plt.Figure:
    """Plot top N feature importances."""
    fig, ax = plt.subplots(figsize=(10, 8), facecolor=COLORS["dark"])
    ax.set_facecolor(COLORS["card"])

    top_features = importance_df.head(top_n)
    y_pos = range(len(top_features))

    ax.barh(y_pos, top_features["importance"], color=COLORS["primary"],
            alpha=0.85, height=0.6, edgecolor="none")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(top_features["feature"], fontsize=10, color=COLORS["text"])
    ax.invert_yaxis()
    ax.set_xlabel("Importance", fontsize=12, color=COLORS["muted"])
    ax.set_title(f"Top {top_n} Feature Importances", fontsize=16,
                 fontweight="bold", color=COLORS["text"])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["bottom"].set_color(COLORS["muted"])
    ax.spines["left"].set_color(COLORS["muted"])
    ax.tick_params(colors=COLORS["muted"])

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches="tight", facecolor=COLORS["dark"])
    return fig


def plot_weekly_vs_daily(cluster_stats: pd.DataFrame,
                         save_path: str = None) -> plt.Figure:
    """Compare daily vs weekly withdrawal patterns for a cluster."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8), facecolor=COLORS["dark"])

    # Daily pattern
    daily_data = cluster_stats.sort_values("date")
    ax1.plot(range(len(daily_data)), daily_data["avg_withdrawal"],
             color=COLORS["text"], alpha=0.5, linewidth=0.8)
    ax1.set_title("Daily Average Withdrawals (Volatile)", fontsize=14,
                   fontweight="bold", color=COLORS["text"])
    ax1.set_ylabel("Amount (TRY)", color=COLORS["muted"])

    # Weekly pattern
    if "weekly_avg_daily" in cluster_stats.columns:
        weekly_data = cluster_stats.groupby("year_week")["weekly_avg_daily"].mean().reset_index()
        ax2.plot(range(len(weekly_data)), weekly_data["weekly_avg_daily"],
                 color=COLORS["primary"], linewidth=1.5)
        ax2.set_title("Weekly Average Withdrawals (Smoother)", fontsize=14,
                       fontweight="bold", color=COLORS["text"])
        ax2.set_ylabel("Amount (TRY)", color=COLORS["muted"])

    for ax in [ax1, ax2]:
        ax.set_facecolor(COLORS["card"])
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["bottom"].set_color(COLORS["muted"])
        ax.spines["left"].set_color(COLORS["muted"])
        ax.tick_params(colors=COLORS["muted"])

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches="tight", facecolor=COLORS["dark"])
    return fig


def generate_evaluation_report(model_results: dict,
                               cost_results: pd.DataFrame,
                               optimizer_results: pd.DataFrame,
                               save_dir: str = "outputs/reports") -> str:
    """Generate a comprehensive text evaluation report."""
    save_path = Path(save_dir)
    save_path.mkdir(parents=True, exist_ok=True)

    report_lines = [
        "=" * 60,
        "  ATM CASH OPTIMIZATION — EVALUATION REPORT",
        "=" * 60,
        "",
        "1. FORECASTING MODEL COMPARISON",
        "-" * 40,
    ]

    for approach, df in model_results.items():
        report_lines.append(f"\n  {approach}:")
        report_lines.append(df.to_string(index=False))

    report_lines.extend([
        "",
        "2. COST COMPARISON",
        "-" * 40,
        cost_results.to_string(index=False),
        "",
        "3. OPTIMAL REPLENISHMENT INTERVALS",
        "-" * 40,
        optimizer_results.to_string(index=False),
        "",
        "=" * 60,
    ])

    report_text = "\n".join(report_lines)
    report_file = save_path / "evaluation_report.txt"
    report_file.write_text(report_text)
    print(f"✅ Report saved to {report_file}")
    return str(report_file)
