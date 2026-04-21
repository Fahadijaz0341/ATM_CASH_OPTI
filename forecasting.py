"""
Forecasting Models Module
=========================
Implements multiple ML models for cash demand forecasting:

1. Linear Regression — paper's baseline
2. Random Forest — robust tree-based ensemble
3. XGBoost — gradient boosting (typically best performance)
4. LSTM — deep learning sequence model for time-series

Each model follows the same interface:
    model = ModelClass(params)
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    metrics = model.evaluate(y_test, predictions)
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit
import warnings
warnings.filterwarnings("ignore")


def mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean Absolute Percentage Error."""
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    mask = y_true != 0
    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100


def smape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Symmetric Mean Absolute Percentage Error."""
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    return np.mean(2 * np.abs(y_pred - y_true) / (np.abs(y_true) + np.abs(y_pred) + 1e-8)) * 100


# ══════════════════════════════════════════════════════════════════════════════
# Model 1: Linear Regression (Paper's Baseline)
# ══════════════════════════════════════════════════════════════════════════════

class LinearRegressionForecaster:
    """Linear Regression with optional Ridge/Lasso regularization."""

    def __init__(self, variant: str = "ridge", alpha: float = 1.0):
        self.variant = variant
        if variant == "ridge":
            self.model = Ridge(alpha=alpha)
        elif variant == "lasso":
            self.model = Lasso(alpha=alpha, max_iter=5000)
        else:
            self.model = LinearRegression()
        self.feature_names = None

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series):
        self.feature_names = X_train.columns.tolist()
        self.model.fit(X_train, y_train)
        return self

    def predict(self, X_test: pd.DataFrame) -> np.ndarray:
        return self.model.predict(X_test)

    def evaluate(self, y_true: np.ndarray, y_pred: np.ndarray) -> dict:
        return {
            "MAPE": round(mape(y_true, y_pred), 2),
            "SMAPE": round(smape(y_true, y_pred), 2),
            "MAE": round(mean_absolute_error(y_true, y_pred), 2),
            "RMSE": round(np.sqrt(mean_squared_error(y_true, y_pred)), 2),
            "R2": round(r2_score(y_true, y_pred), 4),
        }

    def get_coefficients(self) -> pd.DataFrame:
        """Return feature importance (coefficients) for interpretation."""
        return pd.DataFrame({
            "feature": self.feature_names,
            "coefficient": self.model.coef_,
            "abs_coefficient": np.abs(self.model.coef_),
        }).sort_values("abs_coefficient", ascending=False)


# ══════════════════════════════════════════════════════════════════════════════
# Model 2: Random Forest
# ══════════════════════════════════════════════════════════════════════════════

class RandomForestForecaster:
    """Random Forest regressor with time-series-aware defaults."""

    def __init__(self, n_estimators: int = 200, max_depth: int = 15,
                 min_samples_leaf: int = 5, random_state: int = 42):
        self.model = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            random_state=random_state,
            n_jobs=-1,
        )
        self.feature_names = None

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series):
        self.feature_names = X_train.columns.tolist()
        self.model.fit(X_train, y_train)
        return self

    def predict(self, X_test: pd.DataFrame) -> np.ndarray:
        return self.model.predict(X_test)

    def evaluate(self, y_true: np.ndarray, y_pred: np.ndarray) -> dict:
        return {
            "MAPE": round(mape(y_true, y_pred), 2),
            "SMAPE": round(smape(y_true, y_pred), 2),
            "MAE": round(mean_absolute_error(y_true, y_pred), 2),
            "RMSE": round(np.sqrt(mean_squared_error(y_true, y_pred)), 2),
            "R2": round(r2_score(y_true, y_pred), 4),
        }

    def get_feature_importance(self) -> pd.DataFrame:
        return pd.DataFrame({
            "feature": self.feature_names,
            "importance": self.model.feature_importances_,
        }).sort_values("importance", ascending=False)


# ══════════════════════════════════════════════════════════════════════════════
# Model 3: XGBoost
# ══════════════════════════════════════════════════════════════════════════════

class XGBoostForecaster:
    """XGBoost regressor with tuned hyperparameters for time-series."""

    def __init__(self, n_estimators: int = 300, max_depth: int = 6,
                 learning_rate: float = 0.05, subsample: float = 0.8,
                 colsample_bytree: float = 0.8, reg_alpha: float = 0.1,
                 reg_lambda: float = 1.0, random_state: int = 42):
        try:
            from xgboost import XGBRegressor
        except ImportError:
            raise ImportError("xgboost not installed. Run: pip install xgboost")

        self.model = XGBRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            subsample=subsample,
            colsample_bytree=colsample_bytree,
            reg_alpha=reg_alpha,
            reg_lambda=reg_lambda,
            random_state=random_state,
            n_jobs=-1,
            verbosity=0,
        )
        self.feature_names = None

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series):
        self.feature_names = X_train.columns.tolist()
        self.model.fit(X_train, y_train, verbose=False)
        return self

    def predict(self, X_test: pd.DataFrame) -> np.ndarray:
        return self.model.predict(X_test)

    def evaluate(self, y_true: np.ndarray, y_pred: np.ndarray) -> dict:
        return {
            "MAPE": round(mape(y_true, y_pred), 2),
            "SMAPE": round(smape(y_true, y_pred), 2),
            "MAE": round(mean_absolute_error(y_true, y_pred), 2),
            "RMSE": round(np.sqrt(mean_squared_error(y_true, y_pred)), 2),
            "R2": round(r2_score(y_true, y_pred), 4),
        }

    def get_feature_importance(self) -> pd.DataFrame:
        return pd.DataFrame({
            "feature": self.feature_names,
            "importance": self.model.feature_importances_,
        }).sort_values("importance", ascending=False)


# ══════════════════════════════════════════════════════════════════════════════
# Model 4: LSTM (Deep Learning)
# ══════════════════════════════════════════════════════════════════════════════

class LSTMForecaster:
    """
    LSTM neural network for time-series forecasting.
    Uses a sliding window approach to create sequences.
    """

    def __init__(self, sequence_length: int = 14, hidden_size: int = 64,
                 num_layers: int = 2, dropout: float = 0.2,
                 learning_rate: float = 0.001, epochs: int = 50,
                 batch_size: int = 32, random_state: int = 42):
        self.sequence_length = sequence_length
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.dropout = dropout
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.batch_size = batch_size
        self.random_state = random_state
        self.model = None
        self.scaler_X = None
        self.scaler_y = None
        self.feature_names = None

    def _build_model(self, input_size: int):
        """Build LSTM model using PyTorch."""
        try:
            import torch
            import torch.nn as nn
        except ImportError:
            raise ImportError("PyTorch not installed. Run: pip install torch")

        torch.manual_seed(self.random_state)

        class LSTMModel(nn.Module):
            def __init__(self, input_size, hidden_size, num_layers, dropout):
                super().__init__()
                self.lstm = nn.LSTM(input_size, hidden_size, num_layers,
                                    batch_first=True, dropout=dropout)
                self.fc1 = nn.Linear(hidden_size, 32)
                self.relu = nn.ReLU()
                self.dropout = nn.Dropout(dropout)
                self.fc2 = nn.Linear(32, 1)

            def forward(self, x):
                out, _ = self.lstm(x)
                out = out[:, -1, :]  # Take last timestep
                out = self.relu(self.fc1(out))
                out = self.dropout(out)
                out = self.fc2(out)
                return out.squeeze()

        self._torch = torch
        self.model = LSTMModel(input_size, self.hidden_size,
                               self.num_layers, self.dropout)

    def _create_sequences(self, X: np.ndarray, y: np.ndarray):
        """Create sliding window sequences for LSTM input."""
        X_seq, y_seq = [], []
        for i in range(self.sequence_length, len(X)):
            X_seq.append(X[i - self.sequence_length:i])
            y_seq.append(y[i])
        return np.array(X_seq), np.array(y_seq)

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series):
        from sklearn.preprocessing import StandardScaler

        self.feature_names = X_train.columns.tolist()
        self.scaler_X = StandardScaler()
        self.scaler_y = StandardScaler()

        X_scaled = self.scaler_X.fit_transform(X_train.values)
        y_scaled = self.scaler_y.fit_transform(y_train.values.reshape(-1, 1)).flatten()

        X_seq, y_seq = self._create_sequences(X_scaled, y_scaled)

        if len(X_seq) == 0:
            raise ValueError(f"Not enough data for sequence_length={self.sequence_length}. "
                             f"Need at least {self.sequence_length + 1} samples.")

        self._build_model(input_size=X_seq.shape[2])

        # Convert to tensors
        X_tensor = self._torch.FloatTensor(X_seq)
        y_tensor = self._torch.FloatTensor(y_seq)

        # Training
        criterion = self._torch.nn.MSELoss()
        optimizer = self._torch.optim.Adam(self.model.parameters(), lr=self.learning_rate)

        self.model.train()
        for epoch in range(self.epochs):
            # Mini-batch training
            indices = self._torch.randperm(len(X_tensor))
            epoch_loss = 0.0
            n_batches = 0
            for start in range(0, len(X_tensor), self.batch_size):
                batch_idx = indices[start:start + self.batch_size]
                X_batch = X_tensor[batch_idx]
                y_batch = y_tensor[batch_idx]

                optimizer.zero_grad()
                output = self.model(X_batch)
                loss = criterion(output, y_batch)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()
                n_batches += 1

            if (epoch + 1) % 10 == 0:
                print(f"  LSTM Epoch {epoch+1}/{self.epochs}, Loss: {epoch_loss/n_batches:.4f}")

        return self

    def predict(self, X_test: pd.DataFrame) -> np.ndarray:
        X_scaled = self.scaler_X.transform(X_test.values)
        # For prediction, we need to create sequences
        # Use a simple approach: pad the beginning with zeros
        pad = np.zeros((self.sequence_length, X_scaled.shape[1]))
        X_padded = np.vstack([pad, X_scaled])
        X_seq, _ = self._create_sequences(X_padded, np.zeros(len(X_padded)))

        self.model.eval()
        with self._torch.no_grad():
            X_tensor = self._torch.FloatTensor(X_seq)
            y_pred_scaled = self.model(X_tensor).numpy()

        y_pred = self.scaler_y.inverse_transform(y_pred_scaled.reshape(-1, 1)).flatten()
        return y_pred

    def evaluate(self, y_true: np.ndarray, y_pred: np.ndarray) -> dict:
        return {
            "MAPE": round(mape(y_true, y_pred), 2),
            "SMAPE": round(smape(y_true, y_pred), 2),
            "MAE": round(mean_absolute_error(y_true, y_pred), 2),
            "RMSE": round(np.sqrt(mean_squared_error(y_true, y_pred)), 2),
            "R2": round(r2_score(y_true, y_pred), 4),
        }


# ══════════════════════════════════════════════════════════════════════════════
# Model Comparison & Training Pipeline
# ══════════════════════════════════════════════════════════════════════════════

def train_individual_models(X_train: pd.DataFrame, y_train: pd.Series,
                            X_test: pd.DataFrame, y_test: pd.Series,
                            models: list = None) -> pd.DataFrame:
    """
    Train multiple individual-ATM forecasting models and compare results.
    """
    if models is None:
        models = [
            ("Linear Regression", LinearRegressionForecaster(variant="ridge")),
            ("Random Forest", RandomForestForecaster()),
            ("XGBoost", XGBoostForecaster()),
        ]

    results = []
    trained_models = {}

    for name, model in models:
        print(f"\n🔧 Training {name}...")
        try:
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            metrics = model.evaluate(y_test.values, y_pred)
            metrics["Model"] = name
            results.append(metrics)
            trained_models[name] = model
            print(f"   MAPE: {metrics['MAPE']:.2f}%  |  R2: {metrics['R2']:.4f}")
        except Exception as e:
            print(f"   ❌ Error training {name}: {e}")

    return pd.DataFrame(results), trained_models


def train_cluster_models(cluster_df: pd.DataFrame,
                         target_col: str = "cluster_avg_withdrawal",
                         test_weeks: int = 4) -> tuple:
    """
    Train forecasting models on cluster-aggregated data.
    Uses the last `test_weeks` weeks as test set.
    """
    from src.feature_engineering import get_feature_columns

    feature_cols = get_feature_columns(cluster_df, target_col=target_col)

    # Drop rows with NaN (from lag features)
    cluster_df_clean = cluster_df.dropna(subset=feature_cols + [target_col])

    # Time-based split
    max_year = cluster_df_clean["year"].max()
    max_week = cluster_df_clean.loc[cluster_df_clean["year"] == max_year, "week"].max() if "week" in cluster_df_clean.columns else 52
    split_week = max_week - test_weeks

    train_mask = (cluster_df_clean["year"] < max_year) | (
        (cluster_df_clean["year"] == max_year) & (cluster_df_clean["week"] <= split_week)
    ) if "week" in cluster_df_clean.columns else cluster_df_clean["year"] < max_year

    X_train = cluster_df_clean.loc[train_mask, feature_cols]
    y_train = cluster_df_clean.loc[train_mask, target_col]
    X_test = cluster_df_clean.loc[~train_mask, feature_cols]
    y_test = cluster_df_clean.loc[~train_mask, target_col]

    print(f"📊 Cluster-level data: Train={len(X_train)}, Test={len(X_test)}")

    return train_individual_models(X_train, y_train, X_test, y_test)


def disaggregate_forecast(cluster_forecast: np.ndarray,
                          atm_info: pd.DataFrame,
                          cluster_id: int,
                          proportion_df: pd.DataFrame = None) -> dict:
    """
    Convert cluster-level forecast to individual ATM forecasts
    using historical withdrawal proportions (Step 5 in the paper).

    Returns dict: {atm_id: forecasted_amount}
    """
    cluster_atms = atm_info[atm_info["cluster_id"] == cluster_id]

    if proportion_df is not None and cluster_id in proportion_df["cluster_id"].values:
        props = proportion_df[proportion_df["cluster_id"] == cluster_id]
        atm_props = dict(zip(props["atm_id"], props["proportion"]))
    else:
        # Equal distribution as fallback
        n_atms = len(cluster_atms)
        atm_props = {atm: 1.0 / n_atms for atm in cluster_atms["atm_id"]}

    total = cluster_forecast * len(cluster_atms)  # cluster_forecast is average
    individual = {atm: total * prop for atm, prop in atm_props.items()}
    return individual


def get_all_models() -> dict:
    """Return all available model classes."""
    return {
        "linear_regression": LinearRegressionForecaster,
        "random_forest": RandomForestForecaster,
        "xgboost": XGBoostForecaster,
        "lstm": LSTMForecaster,
    }
