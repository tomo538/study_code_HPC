import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from scipy.interpolate import RBFInterpolator


# ============================================================
# RBF補間をscikit-learn形式で使用するためのクラス
# ============================================================

class RBFInterpolatorRegressor(BaseEstimator, RegressorMixin):

    def __init__(
        self,
        kernel="thin_plate_spline",
        smoothing=1.0,
    ):
        self.kernel = kernel
        self.smoothing = smoothing

    def fit(self, X, y):
        X = np.asarray(X)
        y = np.asarray(y)

        self.n_features_in_ = X.shape[1]

        self.model_ = RBFInterpolator(
            X,
            y,
            kernel=self.kernel,
            smoothing=self.smoothing,
        )
        return self

    def predict(self, X):
        return self.model_(np.asarray(X))