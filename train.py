"""Tahmin karsilastirmasi: Zamansal ayrim (train<=2017, test 2018-2021) ve GroupKFold."""
import warnings
import numpy as np
import pandas as pd
from linearmodels.panel import PanelOLS, PooledOLS, RandomEffects
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold

from config import FEATURES, RANDOM_STATE, ROOT, TARGET
from preprocessing import load_panel, temporal_split

warnings.filterwarnings("ignore")


def make_gb():
    return GradientBoostingRegressor(n_estimators=400, learning_rate=0.05, max_depth=3,
                                     subsample=0.8, random_state=RANDOM_STATE)


def _ent(df):
    return df.index.get_level_values(0)


def pred_naive(tr, te):
    return tr[TARGET].groupby(level=0).last().reindex(_ent(te)).values


def pred_pooled(tr, te):
    m = PooledOLS(tr[TARGET], tr[FEATURES].assign(const=1.0)).fit()
    return te[FEATURES].values @ m.params[FEATURES].values + m.params["const"]


def pred_fe(tr, te):
    b = PanelOLS(tr[TARGET], tr[FEATURES], entity_effects=True).fit().params[FEATURES]
    alpha = (tr[TARGET] - tr[FEATURES] @ b).groupby(level=0).mean()
    return te[FEATURES].values @ b.values + alpha.reindex(_ent(te)).values


def pred_re(tr, te):
    m = RandomEffects(tr[TARGET], tr[FEATURES].assign(const=1.0)).fit()
    b, c = m.params[FEATURES], m.params["const"]
    su, se = m.variance_decomposition["Effects"], m.variance_decomposition["Residual"]
    T = tr.index.get_level_values(1).nunique()
    u = (tr[TARGET] - c - tr[FEATURES] @ b).groupby(level=0).mean() * (T * su / (se + T * su))
    return c + te[FEATURES].values @ b.values + u.reindex(_ent(te)).values


def pred_gb(tr, te):
    return make_gb().fit(tr[FEATURES], tr[TARGET]).predict(te[FEATURES])


def score(te, p):
    y = te[TARGET].values
    pc = pd.Series((y - p) ** 2).groupby(_ent(te).values).mean() ** 0.5
    return {"RMSE": float(np.sqrt(mean_squared_error(y, p))), "MAE": mean_absolute_error(y, p),
            "R2": r2_score(y, p), "median_country_RMSE": float(pc.median()),
            "MAPE_%": float(np.mean(np.abs(te["co2"].values - np.exp(p)) / te["co2"].values) * 100)}


def main():
    d = load_panel()
    tr, te = temporal_split(d)
    rows = []
    for name, fn in [("Naif (son deger)", pred_naive), ("Pooled OLS", pred_pooled),
                     ("Fixed Effects", pred_fe), ("Random Effects", pred_re), ("Gradient Boosting", pred_gb)]:
        rows.append({"model": name, **score(te, fn(tr, te))})
    res = pd.DataFrame(rows)
    res.to_csv(ROOT / "reports" / "model_comparison.csv", index=False)
    print("\nProtokol 1: zamansal ayrim\n", res.round(3).to_string(index=False))

    X, y, g = d[FEATURES].values, d[TARGET].values, _ent(d).values
    out = {"Pooled OLS": [], "Gradient Boosting": []}
    for tri, vai in GroupKFold(n_splits=5).split(X, y, g):
        out["Pooled OLS"].append(np.sqrt(mean_squared_error(y[vai], LinearRegression().fit(X[tri], y[tri]).predict(X[vai]))))
        out["Gradient Boosting"].append(np.sqrt(mean_squared_error(y[vai], make_gb().fit(X[tri], y[tri]).predict(X[vai]))))
    cv = pd.DataFrame({k: {"RMSE_ort": np.mean(v), "RMSE_std": np.std(v)} for k, v in out.items()}).T
    cv.to_csv(ROOT / "reports" / "groupkfold_unseen_countries.csv")
    print("\nProtokol 2: GroupKFold (gorulmemis ulkeler), log RMSE\n", cv.round(3).to_string())


if __name__ == "__main__":
    main()
