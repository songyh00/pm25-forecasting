"""Regression metrics in the original target units."""

import numpy as np
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error


def regression_metrics(actual, predicted):
    actual = np.asarray(actual)
    predicted = np.asarray(predicted)
    if actual.ndim != 1 or actual.shape != predicted.shape or len(actual) < 2:
        raise ValueError("Metrics require at least two aligned target and prediction values")
    return {
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": root_mean_squared_error(actual, predicted),
        "R2": r2_score(actual, predicted),
    }
