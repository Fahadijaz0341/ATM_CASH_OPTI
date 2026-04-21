"""
Replenishment Optimization Module
==================================
Uses Linear Programming to find the optimal cash replenishment schedule
that minimizes total cost (interest cost + replenishment cost + dissatisfaction cost).

This implements the optimization model from the paper (Step 3):
    Minimize: (daily_interest_rate/365) × x_i × (replenished_amount/100)
              + cash_uploading_cost × number_of_replenishments

    Subject to: Σ x_i = 7,  x_i ∈ {0, 1}  for i = 1..7

Where x_i is a binary decision variable indicating whether the ATM group
is replenished every i days.

Extended model with dissatisfaction cost:
    Total Cost = Interest Cost + Replenishment Cost + Dissatisfaction Cost

    Dissatisfaction Cost = Lacking Amount × dissatisfaction_penalty_rate
"""

import numpy as np
import pandas as pd
from scipy.optimize import linprog, milp, LinearConstraint, Bounds


class ReplenishmentOptimizer:
    """
    Optimizes cash replenishment schedule for an ATM cluster.

    The optimizer finds the best replenishment interval (1-7 days)
    that minimizes the total cost.
    """

    def __init__(self,
                 daily_interest_rate: float = 0.09,
                 cash_uploading_cost: float = 80.0,
                 dissatisfaction_rate: float = 0.01):
        """
        Args:
            daily_interest_rate: Annual interest rate (e.g., 0.09 = 9%)
            cash_uploading_cost: Fixed cost per replenishment visit (TRY)
            dissatisfaction_rate: Penalty rate for lacking cash (1-3%)
        """
        self.daily_interest_rate = daily_interest_rate
        self.cash_uploading_cost = cash_uploading_cost
        self.dissatisfaction_rate = dissatisfaction_rate

    def find_optimal_interval(self, historical_demand: pd.Series) -> dict:
        """
        Find the optimal replenishment interval for a single ATM group
        using the paper's binary optimization model.

        Args:
            historical_demand: Daily withdrawal amounts for the group

        Returns:
            dict with optimal interval, costs, and schedule
        """
        avg_daily_demand = historical_demand.mean()
        n_days = len(historical_demand)

        best_interval = 1
        best_cost = float("inf")
        results = []

        for interval in range(1, 8):  # 1 to 7 days
            n_replenishments = n_days / interval

            # Amount loaded per replenishment
            replenished_amount = avg_daily_demand * interval

            # Interest cost: opportunity cost of holding cash
            interest_cost = (self.daily_interest_rate / 365) * interval * (replenished_amount / 100)

            # Replenishment cost: fixed cost per visit
            replenishment_cost = self.cash_uploading_cost * n_replenishments

            # Dissatisfaction cost: estimate from demand variability
            # Higher interval = higher chance of running out
            demand_std = historical_demand.rolling(interval, min_periods=1).std().mean()
            shortage_probability = self._estimate_shortage_probability(
                historical_demand, interval
            )
            avg_shortage = shortage_probability * avg_daily_demand * interval * 0.3
            dissatisfaction_cost = avg_shortage * self.dissatisfaction_rate * n_replenishments

            total_cost = interest_cost + replenishment_cost + dissatisfaction_cost

            results.append({
                "interval_days": interval,
                "interest_cost": round(interest_cost, 2),
                "replenishment_cost": round(replenishment_cost, 2),
                "dissatisfaction_cost": round(dissatisfaction_cost, 2),
                "total_cost": round(total_cost, 2),
                "n_replenishments": round(n_replenishments, 1),
                "replenished_amount": round(replenished_amount, 2),
                "shortage_probability": round(shortage_probability, 4),
            })

            if total_cost < best_cost:
                best_cost = total_cost
                best_interval = interval

        results_df = pd.DataFrame(results)
        return {
            "optimal_interval": best_interval,
            "optimal_cost": best_cost,
            "all_intervals": results_df,
        }

    def _estimate_shortage_probability(self, demand: pd.Series,
                                        interval: int) -> float:
        """
        Estimate probability of running out of cash during the interval.
        Uses the historical data to count how often demand exceeds supply.
        """
        avg = demand.mean()
        std = demand.std()

        if std == 0:
            return 0.0

        # For each interval-length window, check if total demand > 1.2 × loaded amount
        # (loading 120% of average as safety buffer)
        loaded_amount = avg * interval * 1.2

        # Rolling sum of demand over interval
        rolling_demand = demand.rolling(interval, min_periods=interval).sum()
        valid_windows = rolling_demand.dropna()

        if len(valid_windows) == 0:
            return 0.0

        shortage_days = (valid_windows > loaded_amount).sum()
        return shortage_days / len(valid_windows)

    def optimize_all_clusters(self, cluster_demand: dict) -> pd.DataFrame:
        """
        Find optimal replenishment interval for each cluster.

        Args:
            cluster_demand: dict {cluster_id: Series of daily demands}

        Returns:
            DataFrame with optimal intervals and costs per cluster
        """
        all_results = []

        for cluster_id, demand in cluster_demand.items():
            result = self.find_optimal_interval(demand)
            result["cluster_id"] = cluster_id
            all_results.append(result)

        summary = pd.DataFrame([
            {
                "cluster_id": r["cluster_id"],
                "optimal_interval": r["optimal_interval"],
                "optimal_cost": r["optimal_cost"],
            }
            for r in all_results
        ])

        return summary, all_results


class CostCalculator:
    """Calculate and compare replenishment costs across different strategies."""

    def __init__(self,
                 daily_interest_rate: float = 0.09,
                 cash_uploading_cost: float = 80.0,
                 dissatisfaction_rate: float = 0.01):
        self.daily_interest_rate = daily_interest_rate
        self.cash_uploading_cost = cash_uploading_cost
        self.dissatisfaction_rate = dissatisfaction_rate

    def calculate_total_cost(self,
                             actual_demand: np.ndarray,
                             forecasted_amount: np.ndarray,
                             replenishment_period: int = 7) -> dict:
        """
        Calculate total cost for a given replenishment plan.

        Args:
            actual_demand: Actual withdrawal amounts per period
            forecasted_amount: Amount loaded to ATM per period
            replenishment_period: Days between replenishments

        Returns:
            dict with cost breakdown
        """
        n_periods = len(actual_demand)

        # Interest cost: cost of holding the loaded cash
        interest_cost = sum(
            (self.daily_interest_rate / 365) * replenishment_period * (amt / 100)
            for amt in forecasted_amount
        )

        # Replenishment cost: fixed cost per visit
        replenishment_cost = self.cash_uploading_cost * n_periods

        # Lacking amount: when actual demand > forecasted amount
        lacking = np.maximum(0, actual_demand - forecasted_amount)
        dissatisfaction_cost = np.sum(lacking) * self.dissatisfaction_rate

        total_cost = interest_cost + replenishment_cost + dissatisfaction_cost

        return {
            "interest_cost": round(interest_cost, 2),
            "replenishment_cost": round(replenishment_cost, 2),
            "dissatisfaction_cost": round(dissatisfaction_cost, 2),
            "total_cost": round(total_cost, 2),
            "total_lacking": round(np.sum(lacking), 2),
            "n_periods": n_periods,
        }

    def compare_strategies(self,
                           actual_demand: np.ndarray,
                           group_forecast: np.ndarray,
                           individual_forecast: np.ndarray,
                           replenishment_period: int = 7) -> pd.DataFrame:
        """
        Compare costs across three strategies:
        1. Group forecast (proposed method)
        2. Actual demand (ideal/benchmark)
        3. Individual forecast (traditional method)
        """
        strategies = {
            "Group Forecast (Proposed)": group_forecast,
            "Actual Demand (Ideal)": actual_demand,
            "Individual Forecast": individual_forecast,
        }

        results = []
        for name, forecast in strategies.items():
            cost = self.calculate_total_cost(
                actual_demand, forecast, replenishment_period
            )
            cost["Strategy"] = name
            results.append(cost)

        return pd.DataFrame(results)
