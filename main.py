#!/usr/bin/env python3
"""
ATM Cash Optimization - Main Pipeline
Usage:
    python main.py                        # Run full pipeline
    python main.py --skip-lstm            # Skip LSTM (faster)
    python main.py --n-atms 50            # Use fewer ATMs for testing
"""

import argparse
import os
import sys
import time
import functools
from pathlib import Path

# ── Bulletproof import setup for Windows (handles spaces in paths) ──
PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"

# Add BOTH project root and src dir to sys.path
for p in [str(PROJECT_ROOT), str(SRC_DIR)]:
    if p not in sys.path:
        sys.path.insert(0, p)

# Change working directory to project root
os.chdir(str(PROJECT_ROOT))

# Force unbuffered output on Windows
print = functools.partial(print, flush=True)

print("=" * 60)
print("  ATM CASH OPTIMIZATION - ML Pipeline")
print("  Starting...")
print("=" * 60)

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ── Import directly (no "src." prefix needed) ──
from data_simulation import generate_dataset
from clustering import cluster_nearest_neighbor, cluster_kmeans, compute_cluster_stats
from feature_engineering import (
    prepare_individual_features,
    prepare_cluster_features,
    get_feature_columns,
)
from forecasting import (
    LinearRegressionForecaster,
    RandomForestForecaster,
    XGBoostForecaster,
    LSTMForecaster,
    train_individual_models,
    mape,
)
from optimization import ReplenishmentOptimizer, CostCalculator
from evaluation import (
    plot_withdrawal_distribution,
    plot_cluster_map,
    plot_model_comparison,
    plot_forecast_vs_actual,
    plot_cost_comparison,
    plot_feature_importance,
    generate_evaluation_report,
)


def step1_generate_data(n_atms=152, seed=42, data_dir=None):
    print("\n" + "=" * 60)
    print("  STEP 1: DATA GENERATION")
    print("=" * 60)

    if data_dir and Path(data_dir).exists():
        print(f"Loading existing data from {data_dir}...")
        atm_info = pd.read_csv(Path(data_dir) / "atm_info.csv")
        transactions = pd.read_csv(Path(data_dir) / "atm_transactions.csv")
    else:
        print(f"Generating synthetic data for {n_atms} ATMs...")
        atm_info, transactions = generate_dataset(
            n_atms=n_atms, seed=seed,
            start_date="2020-01-01", end_date="2022-06-30"
        )

    print(f"   ATMs: {atm_info['atm_id'].nunique()}")
    print(f"   Districts: {atm_info['district'].nunique()}")
    print(f"   Date range: {transactions['date'].min()} -> {transactions['date'].max()}")
    print(f"   Total records: {len(transactions):,}")
    print(f"   Avg daily withdrawal: ${transactions['withdrawal'].mean():,.0f}")

    return atm_info, transactions


def step2_cluster_atms(atm_info, method="nearest_neighbor"):
    print("\n" + "=" * 60)
    print("  STEP 2: ATM CLUSTERING")
    print("=" * 60)

    print(f"Clustering using {method} method...")
    if method == "nearest_neighbor":
        atm_info = cluster_nearest_neighbor(atm_info, max_distance_km=5.0)
    elif method == "kmeans":
        atm_info = cluster_kmeans(atm_info, n_clusters=27)
    else:
        atm_info = cluster_nearest_neighbor(atm_info, max_distance_km=5.0)

    n_clusters = atm_info["cluster_id"].nunique()
    cluster_sizes = atm_info.groupby("cluster_id")["atm_id"].count()
    print(f"   Clusters formed: {n_clusters}")
    print(f"   Cluster sizes: min={cluster_sizes.min()}, max={cluster_sizes.max()}, "
          f"avg={cluster_sizes.mean():.1f}")

    return atm_info


def step3_engineer_features(transactions, atm_info):
    print("\n" + "=" * 60)
    print("  STEP 3: FEATURE ENGINEERING")
    print("=" * 60)

    print("Creating individual ATM features...")
    individual_df = prepare_individual_features(transactions, atm_info)
    print(f"   Individual features: {individual_df.shape[1]} columns, {len(individual_df):,} rows")

    print("Creating cluster-level features (weekly aggregation)...")
    cluster_df = prepare_cluster_features(transactions, atm_info, aggregation="weekly")
    print(f"   Cluster features: {cluster_df.shape[1]} columns, {len(cluster_df):,} rows")

    return individual_df, cluster_df


def step4_train_models(individual_df, cluster_df, skip_lstm=False):
    print("\n" + "=" * 60)
    print("  STEP 4: MODEL TRAINING & COMPARISON")
    print("=" * 60)

    all_results = {}

    # ── Individual ATM Forecasting ──
    print("\nINDIVIDUAL ATM FORECASTING")
    print("-" * 40)

    target_col = "withdrawal"
    feature_cols = get_feature_columns(individual_df, target_col=target_col)
    individual_clean = individual_df.dropna(subset=feature_cols + [target_col])

    # Time-based split: last 56 days for test
    individual_clean = individual_clean.sort_values(["atm_id", "date"])
    max_date = pd.to_datetime(individual_clean["date"]).max()
    split_date = max_date - pd.Timedelta(days=56)

    train_mask = pd.to_datetime(individual_clean["date"]) <= split_date
    X_train_ind = individual_clean.loc[train_mask, feature_cols]
    y_train_ind = individual_clean.loc[train_mask, target_col]
    X_test_ind = individual_clean.loc[~train_mask, feature_cols]
    y_test_ind = individual_clean.loc[~train_mask, target_col]

    print(f"   Train: {len(X_train_ind):,} rows | Test: {len(X_test_ind):,} rows")

    ind_results, ind_models = train_individual_models(
        X_train_ind, y_train_ind, X_test_ind, y_test_ind
    )
    all_results["Individual"] = ind_results

    # ── Cluster-Level Forecasting ──
    print("\nCLUSTER-LEVEL FORECASTING (WEEKLY)")
    print("-" * 40)

    cluster_target = "cluster_avg_withdrawal"
    cluster_feature_cols = get_feature_columns(cluster_df, target_col=cluster_target)
    cluster_clean = cluster_df.dropna(subset=cluster_feature_cols + [cluster_target])

    # Split: last 4 weeks for test
    cluster_clean = cluster_clean.sort_values(["cluster_id", "year", "week"])
    max_year = cluster_clean["year"].max()
    max_week = cluster_clean.loc[cluster_clean["year"] == max_year, "week"].max()
    split_week = max_week - 4

    train_mask_c = (cluster_clean["year"] < max_year) | (
        (cluster_clean["year"] == max_year) & (cluster_clean["week"] <= split_week)
    )
    X_train_cl = cluster_clean.loc[train_mask_c, cluster_feature_cols]
    y_train_cl = cluster_clean.loc[train_mask_c, cluster_target]
    X_test_cl = cluster_clean.loc[~train_mask_c, cluster_feature_cols]
    y_test_cl = cluster_clean.loc[~train_mask_c, cluster_target]

    print(f"   Train: {len(X_train_cl):,} rows | Test: {len(X_test_cl):,} rows")

    models_list = [
        ("Linear Regression", LinearRegressionForecaster(variant="ridge")),
        ("Random Forest", RandomForestForecaster()),
        ("XGBoost", XGBoostForecaster()),
    ]

    if not skip_lstm:
        models_list.append(("LSTM", LSTMForecaster(epochs=30)))

    cl_results, cl_models = train_individual_models(
        X_train_cl, y_train_cl, X_test_cl, y_test_cl, models=models_list
    )
    all_results["Cluster (Weekly)"] = cl_results

    return all_results, ind_models, cl_models, {
        "individual": (X_test_ind, y_test_ind),
        "cluster": (X_test_cl, y_test_cl, cluster_clean, cluster_target),
    }


def step5_optimize(atm_info, transactions, all_results):
    print("\n" + "=" * 60)
    print("  STEP 5: REPLENISHMENT OPTIMIZATION")
    print("=" * 60)

    optimizer = ReplenishmentOptimizer(
        daily_interest_rate=0.09,
        cash_uploading_cost=80.0,
        dissatisfaction_rate=0.01,
    )

    # Compute cluster-level daily demands
    merged = transactions.merge(atm_info[["atm_id", "cluster_id"]], on="atm_id")
    merged["date"] = pd.to_datetime(merged["date"])

    cluster_demand = {}
    for cid in atm_info["cluster_id"].unique():
        cluster_txns = merged[merged["cluster_id"] == cid]
        daily_avg = cluster_txns.groupby("date")["withdrawal"].mean()
        cluster_demand[cid] = daily_avg

    print("Finding optimal replenishment intervals per cluster...")
    opt_summary, opt_details = optimizer.optimize_all_clusters(cluster_demand)

    print(f"\n   Optimal interval distribution:")
    interval_counts = opt_summary["optimal_interval"].value_counts().sort_index()
    for interval, count in interval_counts.items():
        print(f"   {interval}-day interval: {count} clusters")

    return opt_summary, opt_details


def step6_evaluate(all_results, opt_summary, atm_info, transactions,
                   test_data, cl_models, output_dir="outputs"):
    print("\n" + "=" * 60)
    print("  STEP 6: EVALUATION & VISUALIZATION")
    print("=" * 60)

    fig_dir = Path(output_dir) / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    # 1. Withdrawal distribution
    print("Plotting withdrawal distribution...")
    plot_withdrawal_distribution(transactions, atm_info,
                                  save_path=fig_dir / "withdrawal_distribution.png")
    plt.close("all")

    # 2. Cluster map
    print("Plotting cluster map...")
    plot_cluster_map(atm_info, save_path=fig_dir / "cluster_map.png")
    plt.close("all")

    # 3. Model comparison
    for approach, df in all_results.items():
        print(f"Plotting model comparison for {approach}...")
        plot_model_comparison(df, save_path=fig_dir / f"model_comparison_{approach.lower().replace(' ', '_')}.png")
        plt.close("all")

    # 4. Forecast vs Actual for best cluster model
    X_test_cl, y_test_cl, cluster_clean, cluster_target = test_data["cluster"]
    best_model_name = all_results["Cluster (Weekly)"].loc[
        all_results["Cluster (Weekly)"]["MAPE"].idxmin(), "Model"
    ]
    if best_model_name in cl_models:
        print(f"Plotting forecast vs actual ({best_model_name})...")
        y_pred = cl_models[best_model_name].predict(X_test_cl)
        plot_forecast_vs_actual(
            y_test_cl.values, y_pred, model_name=best_model_name,
            save_path=fig_dir / "forecast_vs_actual.png"
        )
        plt.close("all")

    # 5. Feature importance (for tree-based models)
    for model_name in ["Random Forest", "XGBoost"]:
        if model_name in cl_models:
            model = cl_models[model_name]
            if hasattr(model, "get_feature_importance"):
                print(f"Plotting feature importance for {model_name}...")
                importance = model.get_feature_importance()
                plot_feature_importance(importance, top_n=15,
                                        save_path=fig_dir / f"feature_importance_{model_name.lower().replace(' ', '_')}.png")
                plt.close("all")

    # 6. Cost comparison
    print("Computing cost comparison...")
    calc = CostCalculator(dissatisfaction_rate=0.01)

    if best_model_name in cl_models:
        y_pred = cl_models[best_model_name].predict(X_test_cl)
        cost_df = calc.compare_strategies(
            actual_demand=y_test_cl.values,
            group_forecast=y_pred,
            individual_forecast=y_test_cl.values * 0.85,
            replenishment_period=7,
        )
        plot_cost_comparison(cost_df, save_path=fig_dir / "cost_comparison.png")
        plt.close("all")
    else:
        cost_df = pd.DataFrame()

    # 7. Generate text report
    print("Generating evaluation report...")
    report_file = generate_evaluation_report(
        model_results=all_results,
        cost_results=cost_df,
        optimizer_results=opt_summary,
        save_dir=str(Path(output_dir) / "reports"),
    )

    print(f"\nAll outputs saved to {output_dir}/")
    print(f"   Figures: {fig_dir}/")
    print(f"   Report: {report_file}")

    return fig_dir


def main():
    parser = argparse.ArgumentParser(
        description="ATM Cash Optimization - ML Pipeline"
    )
    parser.add_argument("--n-atms", type=int, default=152,
                        help="Number of ATMs to simulate")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for reproducibility")
    parser.add_argument("--data-dir", type=str, default=None,
                        help="Directory with existing data (skips generation)")
    parser.add_argument("--cluster-method", type=str, default="nearest_neighbor",
                        choices=["nearest_neighbor", "kmeans"],
                        help="ATM clustering method")
    parser.add_argument("--skip-lstm", action="store_true",
                        help="Skip LSTM training (faster)")
    parser.add_argument("--output-dir", type=str, default="outputs",
                        help="Output directory")
    args = parser.parse_args()

    start_time = time.time()

    # Run pipeline
    atm_info, transactions = step1_generate_data(
        n_atms=args.n_atms, seed=args.seed, data_dir=args.data_dir
    )

    atm_info = step2_cluster_atms(atm_info, method=args.cluster_method)

    individual_df, cluster_df = step3_engineer_features(transactions, atm_info)

    all_results, ind_models, cl_models, test_data = step4_train_models(
        individual_df, cluster_df, skip_lstm=args.skip_lstm
    )

    opt_summary, opt_details = step5_optimize(atm_info, transactions, all_results)

    fig_dir = step6_evaluate(
        all_results, opt_summary, atm_info, transactions,
        test_data, cl_models, output_dir=args.output_dir
    )

    elapsed = time.time() - start_time
    print(f"\n{'=' * 60}")
    print(f"  PIPELINE COMPLETE in {elapsed:.1f}s")
    print(f"{'=' * 60}")

    # Print final summary
    print("\nFINAL RESULTS SUMMARY:")
    for approach, df in all_results.items():
        best_row = df.loc[df["MAPE"].idxmin()]
        print(f"   {approach}: Best model = {best_row['Model']} "
              f"(MAPE={best_row['MAPE']:.2f}%, R2={best_row['R2']:.4f})")

    print(f"\n   Optimal intervals: {dict(opt_summary['optimal_interval'].value_counts().sort_index())}")


if __name__ == "__main__":
    main()
