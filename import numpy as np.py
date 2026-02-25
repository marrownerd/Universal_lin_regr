import numpy as np


class LinReng:
    def __init__(
        self,
        lr: float = 0.01,
        epochs: int = 1000,
        alpha: float = 1e-4,
        force_method: str = "auto",
    ):
        self.lr = lr
        self.epochs = epochs
        self.alpha = alpha
        self.force_method = force_method

        self.w = None
        self.b = None
        self.method_used = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        n_samples, n_features = X.shape
        self.w = np.zeros(n_features)
        self.b = 0

        if self.force_method == "auto":
            if n_features > 5000 or n_samples > 10000:
                self.method_used = "sgd"
            else:
                self.method_used = "analytical"
        else:
            self.method_used = self.force_method

        if self.method_used == "analytical":
            self._fit_analytical(X, y)
        if self.method_used == "sgt":
            self._fit_sgt(X, y)

    def _fit_sgd(self, X: np.ndarray, y: np.ndarray) -> None:
        n_samples, n_features = X.shape
        self.w = np.zeros(n_features)
        self.b = 0.0

        for _ in range(self.epochs):
            y_pred = X @ self.w + self.b
            err = np.abs(y_pred - y)

            dw = (2 / n_samples) * (X.T @ err) + (2 * self.alpha * self.w)
            db = (2 / n_samples) * np.sum(err)

            self.w -= self.lr * dw
            self.b -= self.lr * db

    def _fit_alalytical(self, X: np.ndarray, y: np.ndarray) -> None:

        X_b = np.c_[np.ones((len(X), 1)), X]
        n_features_plus_bias = X_b.shape[1]

        XTX = X_b.T @ X_b

        I = np.eye(n_features_plus_bias)
        I[0, 0] = 0
        XTX_regularized = XTX + self.alpha * I

        XTy = X_b.T @ y

        theta = np.linalg.solve(XTX_regularized, XTy)

        self.b = theta[0]
        self.w = theta[1:]

    def predict(self, X: np.ndarray) -> np.ndarray:
        return X @ self.w + self.b
