"""
Feature Engineering Module
==========================
Creates time-based and location-based features for the forecasting models.

Feature categories:
1. Time features: week_number, day_of_week, month, is_weekend, quarter
2. Holiday features: is_holiday, is_before_holiday, is_special_day, is_salary_day
3. Location features: atm_type_encoded, poi_count, population, uni_graduates, district_encoded
4. Lag features: withdrawal_lag_7, withdrawal_lag_14, withdrawal_rolling_7, etc.
5. Interaction features: holiday_x_commercial, weekend_x_residential, etc.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder


def create_time_features(df: pd.DataFrame, date_col: str = "date") -> pd.DataFrame:
    """Extract time-based features from the date column."""
    df = df.copy()
    df[date_col] = pd.to_datetime(df[date_col])

    df["day_of_week"] = df[date_col].dt.dayofweek
    df["day_of_month"] = df[date_col].dt.day
    df["week_number"] = df[date_col].dt.isocalendar().week.astype(int)
    df["month"] = df[date_col].dt.month
    df["quarter"] = df[date_col].dt.quarter
    df["year"] = df[date_col].dt.year
    df["day_of_year"] = df[date_col].dt.dayofyear
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)

    # Cyclical encoding for periodic features
    df["week_sin"] = np.sin(2 * np.pi * df["week_number"] / 52)
    df["week_cos"] = np.cos(2 * np.pi * df["week_number"] / 52)
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)
    df["dow_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7)
    df["dow_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7)

    return df


def create_holiday_features(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure all holiday-related features are present and create interactions."""
    df = df.copy()

    # Ensure binary features exist
    for col in ["is_holiday", "is_before_holiday", "is_special_day", "is_salary_day", "is_weekend"]:
        if col not in df.columns:
            df[col] = 0

    # Interaction features: holiday effects differ by ATM type
    if "atm_type" in df.columns:
        for atm_type in ["commercial", "residential", "touristic", "mixed"]:
            type_col = f"is_{atm_type}"
            if type_col not in df.columns:
                df[type_col] = (df["atm_type"] == atm_type).astype(int)
            df[f"holiday_x_{atm_type}"] = df["is_holiday"] * df[type_col]
            df[f"weekend_x_{atm_type}"] = df["is_weekend"] * df[type_col]
            df[f"salary_x_{atm_type}"] = df["is_salary_day"] * df[type_col]

    return df


def create_location_features(df: pd.DataFrame) -> pd.DataFrame:
    """Encode location-based features."""
    df = df.copy()

    # One-hot encode ATM type
    if "atm_type" in df.columns:
        atm_dummies = pd.get_dummies(df["atm_type"], prefix="atm_type", drop_first=False)
        df = pd.concat([df, atm_dummies], axis=1)

    # Label encode district (for tree-based models)
    if "district" in df.columns:
        le = LabelEncoder()
        df["district_encoded"] = le.fit_transform(df["district"])

    # Log-transform skewed count features
    for col in ["poi_count_500m", "other_atms_1km", "population", "uni_graduates"]:
        if col in df.columns:
            df[f"{col}_log"] = np.log1p(df[col])

    # Normalize numeric location features
    for col in ["poi_count_500m", "other_atms_1km", "population", "uni_graduates"]:
        if col in df.columns:
            mean_val = df[col].mean()
            std_val = df[col].std()
            if std_val > 0:
                df[f"{col}_scaled"] = (df[col] - mean_val) / std_val

    return df


def create_lag_features(df: pd.DataFrame,
                        group_col: str = "atm_id",
                        target_col: str = "withdrawal",
                        lags: list = [1, 7, 14, 28],
                        rolling_windows: list = [7, 14, 28]) -> pd.DataFrame:
    """
    Create lag and rolling features for time-series forecasting.
    Important: This must be done AFTER sorting by date within each group.
    """
    df = df.copy()
    df = df.sort_values([group_col, "date"])

    for lag in lags:
        df[f"{target_col}_lag_{lag}"] = df.groupby(group_col)[target_col].shift(lag)

    for window in rolling_windows:
        grp = df.groupby(group_col)[target_col]
        df[f"{target_col}_rolling_mean_{window}"] = grp.transform(
            lambda x: x.shift(1).rolling(window, min_periods=1).mean()
        )
        df[f"{target_col}_rolling_std_{window}"] = grp.transform(
            lambda x: x.shift(1).rolling(window, min_periods=1).std()
        )
        df[f"{target_col}_rolling_min_{window}"] = grp.transform(
            lambda x: x.shift(1).rolling(window, min_periods=1).min()
        )
        df[f"{target_col}_rolling_max_{window}"] = grp.transform(
            lambda x: x.shift(1).rolling(window, min_periods=1).max()
        )

    return df


def create_cluster_lag_features(df: pd.DataFrame,
                                group_col: str = "cluster_id",
                                target_col: str = "cluster_avg_withdrawal",
                                lags: list = [1, 7, 14],
                                rolling_windows: list = [7, 14]) -> pd.DataFrame:
    """Create lag features at the cluster level (aggregated time series)."""
    return create_lag_features(df, group_col=group_col,
                               target_col=target_col,
                               lags=lags, rolling_windows=rolling_windows)


def prepare_individual_features(transactions: pd.DataFrame,
                                atm_info: pd.DataFrame) -> pd.DataFrame:
    """
    Full feature pipeline for individual ATM forecasting.
    Merges transaction data with ATM info, creates all feature types.
    """
    df = transactions.merge(atm_info, on="atm_id", how="left")
    df = create_time_features(df)
    df = create_holiday_features(df)
    df = create_location_features(df)
    df = create_lag_features(df, group_col="atm_id", target_col="withdrawal")
    return df


def prepare_cluster_features(transactions: pd.DataFrame,
                             atm_info: pd.DataFrame,
                             aggregation: str = "weekly") -> pd.DataFrame:
    """
    Full feature pipeline for cluster-level forecasting.
    Aggregates withdrawals by cluster, then creates features.
    """
    # Merge cluster info
    df = transactions.merge(
        atm_info[["atm_id", "cluster_id", "atm_type", "district",
                   "poi_count_500m", "other_atms_1km", "population", "uni_graduates"]],
        on="atm_id", how="left"
    )
    df["date"] = pd.to_datetime(df["date"])

    if aggregation == "weekly":
        df["year"] = df["date"].dt.year
        df["week"] = df["date"].dt.isocalendar().week.astype(int)

        # Aggregate by cluster-week
        cluster_df = df.groupby(["cluster_id", "year", "week"]).agg(
            cluster_avg_withdrawal=("withdrawal", "mean"),
            cluster_total_withdrawal=("withdrawal", "sum"),
            n_atms=("atm_id", "nunique"),
            avg_poi=("poi_count_500m", "mean"),
            avg_population=("population", "mean"),
            avg_uni_graduates=("uni_graduates", "mean"),
            # Take max of holiday flags (if any ATM-day in cluster has it)
            is_holiday=("is_holiday", "max"),
            is_before_holiday=("is_before_holiday", "max"),
            is_special_day=("is_special_day", "max"),
            is_salary_day=("is_salary_day", "max"),
        ).reset_index()

        # Create a proxy date for time features
        cluster_df["date"] = pd.to_datetime(
            cluster_df["year"].astype(str) + "-" +
            cluster_df["week"].astype(str) + "-1",
            format="%Y-%W-%w"
        )

    elif aggregation == "daily":
        cluster_df = df.groupby(["cluster_id", "date"]).agg(
            cluster_avg_withdrawal=("withdrawal", "mean"),
            cluster_total_withdrawal=("withdrawal", "sum"),
            n_atms=("atm_id", "nunique"),
            avg_poi=("poi_count_500m", "mean"),
            avg_population=("population", "mean"),
            avg_uni_graduates=("uni_graduates", "mean"),
            is_holiday=("is_holiday", "max"),
            is_before_holiday=("is_before_holiday", "max"),
            is_special_day=("is_special_day", "max"),
            is_salary_day=("is_salary_day", "max"),
            is_weekend=("is_weekend", "max"),
        ).reset_index()

    else:
        raise ValueError(f"Unknown aggregation: {aggregation}. Use 'daily' or 'weekly'.")

    # Apply feature engineering
    cluster_df = create_time_features(cluster_df)
    cluster_df = create_holiday_features(cluster_df)
    cluster_df = create_cluster_lag_features(
        cluster_df, group_col="cluster_id",
        target_col="cluster_avg_withdrawal"
    )

    return cluster_df


def get_feature_columns(df: pd.DataFrame, target_col: str = "withdrawal") -> list:
    """Return list of feature columns (excluding target, IDs, and raw text columns)."""
    exclude_cols = {
        target_col, "atm_id", "date", "district", "atm_type",
        "cluster_avg_withdrawal", "cluster_total_withdrawal",
        "year_week", "year", "week",
    }
    feature_cols = [c for c in df.columns
                    if c not in exclude_cols and df[c].dtype in [np.float64, np.int64, np.int32, np.float32, np.bool_]]
    return feature_cols
