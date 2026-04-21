"""
Branch & ATM Cash Optimization — ML Pipeline
==============================================
End-to-end pipeline for ATM cash demand forecasting and optimization.
"""

import os
import sys
import time
import warnings
warnings.filterwarnings('ignore')

# ── Fix imports for Windows paths with spaces ──────────────────────
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(PROJECT_DIR)
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)
SRC_DIR = os.path.join(PROJECT_DIR, 'src')
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

# ── Imports ────────────────────────────────────────────────────────
from data_simulation import generate_atm_data
from clustering import cluster_atms, plot_clusters
from feature_engineering import build_features
from forecasting import train_forecasting_models
from optimization import optimize_replenishment
from evaluation import (
    plot_withdrawal_distribution,
    plot_cluster_map,
    plot_model_comparison,
    plot_forecast_vs_actual,
    plot_cost_comparison,
    plot_feature_importance,
    generate_evaluation_report,
)


def log(msg):
    """Print with flush so output shows immediately on Windows."""
    print(msg, flush=True)


def banner():
    log("=" * 65)
    log("   Branch & ATM Cash Optimization — ML Pipeline")
    log("   Istanbul Metro Area · 80 ATMs · 12-Month Simulation")
    log("=" * 65)
    log("")


# ══════════════════════════════════════════════════════════════════
# STEP 1 — Simulate ATM Data
# ══════════════════════════════════════════════════════════════════
def step1_data_generation():
    log("─" * 60)
    log("STEP 1  ▸  Simulating ATM Transaction Data")
    log("─" * 60)
    t0 = time.time()

    df = generate_atm_data(
        n_atms=80,
        start_date='2023-01-01',
        end_date='2023-12-31',
        seed=42
    )

    out_dir = os.path.join(PROJECT_DIR, 'data')
    os.makedirs(out_dir, exist_ok=True)
    df.to_csv(os.path.join(out_dir, 'atm_transactions.csv'), index=False)

    elapsed = time.time() - t0
    log(f"  ✓ Generated {len(df):,} daily records for {df['atm_id'].nunique()} ATMs")
    log(f"  ✓ Date range : {df['date'].min()} → {df['date'].max()}")
    log(f"  ✓ Avg daily withdrawal per ATM : ${df['withdrawal_amount'].mean():,.0f}")
    log(f"  ✓ Saved → data/atm_transactions.csv")
    log(f"  ⏱  {elapsed:.1f}s\n")
    return df


# ══════════════════════════════════════════════════════════════════
# STEP 2 — Cluster ATMs by Geography & Demand Profile
# ══════════════════════════════════════════════════════════════════
def step2_clustering(df):
    log("─" * 60)
    log("STEP 2  ▸  Clustering ATMs by Geography & Demand Profile")
    log("─" * 60)
    t0 = time.time()

    cluster_result = cluster_atms(df, n_clusters=6)
    df_clustered = cluster_result['df_clustered']

    out_dir = os.path.join(PROJECT_DIR, 'outputs')
    os.makedirs(out_dir, exist_ok=True)
    plot_clusters(cluster_result, save_path=os.path.join(out_dir, 'cluster_map.png'))

    elapsed = time.time() - t0
    log(f"  ✓ Formed {cluster_result['n_clusters']} clusters")
    for cid, count in df_clustered['cluster_id'].value_counts().sort_index().items():
        log(f"      Cluster {cid}: {count} ATMs")
    log(f"  ✓ Silhouette score : {cluster_result['silhouette_score']:.3f}")
    log(f"  ✓ Saved → outputs/cluster_map.png")
    log(f"  ⏱  {elapsed:.1f}s\n")
    return cluster_result


# ══════════════════════════════════════════════════════════════════
# STEP 3 — Feature Engineering
# ══════════════════════════════════════════════════════════════════
def step3_feature_engineering(df, cluster_result):
    log("─" * 60)
    log("STEP 3  ▸  Building Forecasting Features")
    log("─" * 60)
    t0 = time.time()

    df_features = build_features(df, cluster_result)

    out_dir = os.path.join(PROJECT_DIR, 'data')
    df_features.to_csv(os.path.join(out_dir, 'features.csv'), index=False)

    elapsed = time.time() - t0
    log(f"  ✓ Feature matrix shape : {df_features.shape}")
    log(f"  ✓ Features created     : {df_features.shape[1]}")
    log(f"  ✓ Saved → data/features.csv")
    log(f"  ⏱  {elapsed:.1f}s\n")
    return df_features


# ══════════════════════════════════════════════════════════════════
# STEP 4 — Train Forecasting Models
# ══════════════════════════════════════════════════════════════════
def step4_forecasting(df_features, cluster_result):
    log("─" * 60)
    log("STEP 4  ▸  Training Forecasting Models")
    log("─" * 60)
    t0 = time.time()

    results = train_forecasting_models(df_features, cluster_result)

    out_dir = os.path.join(PROJECT_DIR, 'outputs')
    os.makedirs(out_dir, exist_ok=True)

    # Model comparison chart
    plot_model_comparison(results, save_path=os.path.join(out_dir, 'model_comparison.png'))

    # Forecast vs Actual for best model
    plot_forecast_vs_actual(results, save_path=os.path.join(out_dir, 'forecast_vs_actual.png'))

    # Feature importance
    plot_feature_importance(results, save_path=os.path.join(out_dir, 'feature_importance.png'))

    elapsed = time.time() - t0
    log(f"  ✓ Models trained : Ridge, Random Forest, XGBoost, LSTM")
    log(f"  ┌────────────────────┬─────────┬────────┐")
    log(f"  │ Model              │  MAPE   │   R²   │")
    log(f"  ├────────────────────┼─────────┼────────┤")
    for model_name, metrics in results['model_metrics'].items():
        mape = metrics.get('mape', 0)
        r2 = metrics.get('r2', 0)
        log(f"  │ {model_name:<18s} │ {mape:>6.1f}% │ {r2:>6.3f} │")
    log(f"  └────────────────────┴─────────┴────────┘")
    log(f"  ✓ Best model : {results['best_model']}")
    log(f"  ✓ Saved → outputs/model_comparison.png")
    log(f"  ✓ Saved → outputs/forecast_vs_actual.png")
    log(f"  ✓ Saved → outputs/feature_importance.png")
    log(f"  ⏱  {elapsed:.1f}s\n")
    return results


# ══════════════════════════════════════════════════════════════════
# STEP 5 — Cash Replenishment Optimization
# ══════════════════════════════════════════════════════════════════
def step5_optimization(df, forecast_results):
    log("─" * 60)
    log("STEP 5  ▸  Optimizing Cash Replenishment Schedules")
    log("─" * 60)
    t0 = time.time()

    opt_result = optimize_replenishment(df, forecast_results)

    out_dir = os.path.join(PROJECT_DIR, 'outputs')
    plot_cost_comparison(opt_result, save_path=os.path.join(out_dir, 'cost_comparison.png'))

    elapsed = time.time() - t0
    log(f"  ✓ Optimization method : Linear Programming")
    log(f"  ✓ Baseline cost       : ${opt_result['baseline_cost']:>12,.0f}")
    log(f"  ✓ Optimized cost      : ${opt_result['optimized_cost']:>12,.0f}")
    log(f"  ✓ Cost reduction      : {opt_result['cost_reduction_pct']:.1f}%")
    log(f"  ✓ Stockout events     : {opt_result['stockout_events']} (baseline: {opt_result['baseline_stockouts']})")
    log(f"  ✓ Saved → outputs/cost_comparison.png")
    log(f"  ⏱  {elapsed:.1f}s\n")
    return opt_result


# ══════════════════════════════════════════════════════════════════
# STEP 6 — Generate Evaluation Report & Visualizations
# ══════════════════════════════════════════════════════════════════
def step6_evaluation(df, cluster_result, forecast_results, opt_result):
    log("─" * 60)
    log("STEP 6  ▸  Generating Evaluation Report & Visualizations")
    log("─" * 60)
    t0 = time.time()

    out_dir = os.path.join(PROJECT_DIR, 'outputs')

    plot_withdrawal_distribution(df, save_path=os.path.join(out_dir, 'withdrawal_distribution.png'))
    plot_cluster_map(cluster_result, save_path=os.path.join(out_dir, 'cluster_analysis.png'))

    report = generate_evaluation_report(
        df=df,
        cluster_result=cluster_result,
        forecast_results=forecast_results,
        opt_result=opt_result,
        save_path=os.path.join(out_dir, 'evaluation_report.txt')
    )

    elapsed = time.time() - t0
    log(f"  ✓ Withdrawal distribution → outputs/withdrawal_distribution.png")
    log(f"  ✓ Cluster analysis        → outputs/cluster_analysis.png")
    log(f"  ✓ Evaluation report       → outputs/evaluation_report.txt")
    log(f"  ⏱  {elapsed:.1f}s\n")
    return report


# ══════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════
def main():
    banner()
    total_t0 = time.time()

    # Step 1
    df = step1_data_generation()

    # Step 2
    cluster_result = step2_clustering(df)

    # Step 3
    df_features = step3_feature_engineering(df, cluster_result)

    # Step 4
    forecast_results = step4_forecasting(df_features, cluster_result)

    # Step 5
    opt_result = step5_optimization(df, forecast_results)

    # Step 6
    report = step6_evaluation(df, cluster_result, forecast_results, opt_result)

    total_elapsed = time.time() - total_t0
    log("=" * 65)
    log(f"  ✅  Pipeline Complete — {total_elapsed:.1f}s total")
    log("=" * 65)
    log("")
    log("  Key Results:")
    log(f"    • Best Model        : {forecast_results['best_model']}")
    best_metrics = forecast_results['model_metrics'][forecast_results['best_model']]
    log(f"    • MAPE              : {best_metrics.get('mape', 0):.1f}%")
    log(f"    • R²                : {best_metrics.get('r2', 0):.3f}")
    log(f"    • Cost Savings      : {opt_result['cost_reduction_pct']:.1f}%")
    log(f"    • Stockout Reduction: {opt_result['baseline_stockouts'] - opt_result['stockout_events']} events")
    log("")
    log(f"  All outputs saved to: {os.path.join(PROJECT_DIR, 'outputs')}")
    log("")


if __name__ == '__main__':
    main()
