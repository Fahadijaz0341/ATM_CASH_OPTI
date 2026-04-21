"""
Unit tests for the ATM Cash Optimization pipeline.
"""

import pytest
import pandas as pd
import numpy as np
import sys
from pathlib import Path

# Add both project root and src dir to path
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_SRC_DIR = _PROJECT_ROOT / "src"
for p in [str(_PROJECT_ROOT), str(_SRC_DIR)]:
    if p not in sys.path:
        sys.path.insert(0, p)

from data_simulation import generate_dataset, generate_atm_locations
from clustering import cluster_kmeans, cluster_dbscan, cluster_nearest_neighbor, haversine_matrix
from feature_engineering import (
    create_time_features, create_holiday_features,
    create_location_features, create_lag_features,
    get_feature_columns,
)
from forecasting import LinearRegressionForecaster, RandomForestForecaster, mape
from optimization import ReplenishmentOptimizer, CostCalculator


class TestDataSimulation:
    def test_generate_atm_locations(self):
        atm_info = generate_atm_locations(n_atms=20, seed=42)
        assert len(atm_info) == 20
        assert "atm_id" in atm_info.columns
        assert "latitude" in atm_info.columns
        assert "longitude" in atm_info.columns
        assert "district" in atm_info.columns

    def test_generate_dataset(self):
        atm_info, txns = generate_dataset(
            n_atms=10, start_date="2022-01-01", end_date="2022-03-31", seed=42
        )
        assert len(atm_info) == 10
        assert len(txns) > 0
        assert "withdrawal" in txns.columns
        assert txns["withdrawal"].min() >= 0

    def test_withdrawal_realistic_range(self):
        atm_info, txns = generate_dataset(n_atms=5, seed=42)
        # Withdrawals should be in a reasonable range (1K - 200K TRY)
        assert txns["withdrawal"].mean() > 1000
        assert txns["withdrawal"].mean() < 200000


class TestClustering:
    def test_kmeans_clustering(self):
        atm_info = generate_atm_locations(n_atms=30, seed=42)
        result = cluster_kmeans(atm_info, n_clusters=5)
        assert "cluster_id" in result.columns
        assert result["cluster_id"].nunique() == 5

    def test_dbscan_clustering(self):
        atm_info = generate_atm_locations(n_atms=30, seed=42)
        result = cluster_dbscan(atm_info, eps_km=5.0, min_samples=2)
        assert "cluster_id" in result.columns

    def test_nearest_neighbor_clustering(self):
        atm_info = generate_atm_locations(n_atms=30, seed=42)
        result = cluster_nearest_neighbor(atm_info, max_distance_km=5.0)
        assert "cluster_id" in result.columns
        assert result["cluster_id"].nunique() > 0

    def test_haversine_matrix(self):
        atm_info = generate_atm_locations(n_atms=5, seed=42)
        dist = haversine_matrix(atm_info)
        assert dist.shape == (5, 5)
        assert np.allclose(np.diag(dist), 0)  # Diagonal should be 0
        assert np.all(dist >= 0)  # All distances non-negative


class TestFeatureEngineering:
    def test_time_features(self):
        df = pd.DataFrame({"date": ["2022-01-03", "2022-06-15", "2022-12-31"]})
        result = create_time_features(df)
        assert "day_of_week" in result.columns
        assert "month" in result.columns
        assert "week_sin" in result.columns
        assert "week_cos" in result.columns

    def test_holiday_features(self):
        df = pd.DataFrame({
            "is_holiday": [1, 0, 0],
            "is_before_holiday": [0, 1, 0],
            "is_special_day": [0, 0, 1],
            "is_salary_day": [1, 0, 0],
            "atm_type": ["commercial", "residential", "touristic"],
        })
        result = create_holiday_features(df)
        assert "holiday_x_commercial" in result.columns

    def test_lag_features(self):
        df = pd.DataFrame({
            "atm_id": ["A"] * 30,
            "date": pd.date_range("2022-01-01", periods=30),
            "withdrawal": np.random.randn(30) * 1000 + 10000,
        })
        result = create_lag_features(df, group_col="atm_id", target_col="withdrawal")
        assert "withdrawal_lag_7" in result.columns
        assert "withdrawal_rolling_mean_7" in result.columns


class TestForecasting:
    def test_linear_regression(self):
        np.random.seed(42)
        n = 100
        X = pd.DataFrame({
            "feature1": np.random.randn(n),
            "feature2": np.random.randn(n),
            "feature3": np.random.randn(n),
        })
        y = pd.Series(X["feature1"] * 2 + X["feature2"] * 3 + np.random.randn(n) * 0.1)

        model = LinearRegressionForecaster()
        model.fit(X, y)
        predictions = model.predict(X)
        metrics = model.evaluate(y.values, predictions)

        assert "MAPE" in metrics
        assert "R2" in metrics
        assert metrics["R2"] > 0.9  # Should be very high with this simple data

    def test_random_forest(self):
        np.random.seed(42)
        n = 100
        X = pd.DataFrame({
            "feature1": np.random.randn(n),
            "feature2": np.random.randn(n),
        })
        y = pd.Series(X["feature1"] ** 2 + np.random.randn(n) * 0.1)

        model = RandomForestForecaster(n_estimators=10, max_depth=5)
        model.fit(X, y)
        predictions = model.predict(X)
        metrics = model.evaluate(y.values, predictions)

        assert "MAPE" in metrics
        assert "R2" in metrics

    def test_mape_function(self):
        y_true = np.array([100, 200, 300])
        y_pred = np.array([110, 190, 310])
        result = mape(y_true, y_pred)
        assert 0 < result < 10  # Should be a small percentage


class TestOptimization:
    def test_optimal_interval(self):
        np.random.seed(42)
        demand = pd.Series(np.random.randn(100) * 5000 + 30000)

        opt = ReplenishmentOptimizer()
        result = opt.find_optimal_interval(demand)

        assert "optimal_interval" in result
        assert 1 <= result["optimal_interval"] <= 7
        assert "all_intervals" in result
        assert len(result["all_intervals"]) == 7

    def test_cost_calculator(self):
        calc = CostCalculator()
        actual = np.array([10000, 20000, 30000, 40000])
        forecast = np.array([11000, 19000, 31000, 39000])

        cost = calc.calculate_total_cost(actual, forecast)
        assert "total_cost" in cost
        assert cost["total_cost"] > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
