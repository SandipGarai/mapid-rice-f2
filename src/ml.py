"""Machine-learning models, nested repeated cross-validation and corrected tests."""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, RepeatedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR


def model_zoo(seed: int):
    """Six learners spanning linear, kernel and tree-ensemble families, each
    with a deliberately small grid (inner CV) so the whole run stays short."""
    return {
        "Ridge": (make_pipeline(StandardScaler(), Ridge()),
                  {"ridge__alpha": [0.1, 1, 10, 100]}),
        "Elastic net": (make_pipeline(StandardScaler(), ElasticNet(max_iter=20000, random_state=seed)),
                        {"elasticnet__alpha": [0.01, 0.1, 1.0], "elasticnet__l1_ratio": [0.2, 0.8]}),
        "SVR": (make_pipeline(StandardScaler(), SVR(epsilon=0.5)),
                {"svr__C": [3, 10, 30], "svr__gamma": ["scale", 0.03]}),
        "Random forest": (RandomForestRegressor(n_estimators=200, random_state=seed, n_jobs=1),
                          {"max_features": [0.5, 1.0], "min_samples_leaf": [1, 5]}),
        "Extra trees": (ExtraTreesRegressor(n_estimators=200, random_state=seed, n_jobs=1),
                        {"max_features": [0.5, 1.0], "min_samples_leaf": [1, 5]}),
        "Gradient boosting": (GradientBoostingRegressor(n_estimators=200, subsample=0.8, random_state=seed),
                              {"learning_rate": [0.03, 0.1], "max_depth": [2, 3]}),
    }


def nested_cv(X: pd.DataFrame, y: np.ndarray, name: str, est, grid, outer_splits, outer_repeats,
              inner_splits, seed, n_jobs):
    """Repeated K-fold outer loop; GridSearchCV inner loop. Returns fold metrics
    and out-of-fold predictions (one per plant per repeat)."""
    outer = RepeatedKFold(n_splits=outer_splits, n_repeats=outer_repeats, random_state=seed)
    rows, oof = [], np.full((outer_repeats, len(y)), np.nan)
    for k, (tr, te) in enumerate(outer.split(X)):
        gs = GridSearchCV(est, grid, cv=KFold(inner_splits, shuffle=True, random_state=seed + k),
                          scoring="neg_root_mean_squared_error", n_jobs=n_jobs)
        gs.fit(X.iloc[tr], y[tr])
        pred = gs.predict(X.iloc[te])
        oof[k // outer_splits, te] = pred
        rows.append({"model": name, "fold": k, "R2": r2_score(y[te], pred),
                     "RMSE": np.sqrt(mean_squared_error(y[te], pred)),
                     "MAE": mean_absolute_error(y[te], pred), "best_params": str(gs.best_params_)})
    return pd.DataFrame(rows), oof


def corrected_ttest(a: np.ndarray, b: np.ndarray, n_train: int, n_test: int):
    """Nadeau-Bengio corrected resampled t-test for paired CV scores."""
    d = np.asarray(a) - np.asarray(b)
    k = d.size
    var = d.var(ddof=1)
    t = d.mean() / np.sqrt((1 / k + n_test / n_train) * var) if var > 0 else np.inf
    p = 2 * stats.t.sf(abs(t), k - 1)
    return t, p
