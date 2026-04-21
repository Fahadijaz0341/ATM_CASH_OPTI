"""
ATM Cash Optimization — ML models that forecast cash demand at each branch and ATM.

This package implements an integrated forecasting + optimization pipeline:
1. Simulate / load ATM withdrawal data
2. Cluster nearby ATMs using GIS distances
3. Engineer time + location features
4. Train forecasting models (Linear Regression, Random Forest, XGBoost, LSTM)
5. Optimize replenishment schedules via Linear Programming
6. Evaluate & visualize results
"""

__version__ = "1.0.0"
