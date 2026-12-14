"""Ekonometrik panel modelleri: Pooled OLS, Fixed Effects, Random Effects + Hausman testi."""
import numpy as np
import pandas as pd
from linearmodels.panel import PanelOLS, PooledOLS, RandomEffects
from scipy.stats import chi2

from config import FEATURES, ROOT, TARGET
from preprocessing import load_panel


def info_criteria(resid, n, k):
    resid = np.asarray(resid, dtype=float).ravel()
    rss = float((resid ** 2).sum())
    return n * np.log(rss / n) + 2 * k, n * np.log(rss / n) + k * np.log(n)


def hausman(fe, re):
    b = fe.params[FEATURES] - re.params[FEATURES]
    V = fe.cov.loc[FEATURES, FEATURES] - re.cov.loc[FEATURES, FEATURES]
    min_eig = float(np.linalg.eigvalsh(V.values).min())
    H = float(b.values @ np.linalg.inv(V.values) @ b.values)
    return H, len(FEATURES), float(chi2.sf(H, len(FEATURES))), min_eig


def main():
    d = load_panel()
    y, X = d[TARGET], d[FEATURES]
    Xc = X.assign(const=1.0)
    n, N, p = len(d), d.index.get_level_values(0).nunique(), len(FEATURES)

    pooled = PooledOLS(y, Xc).fit(cov_type="clustered", cluster_entity=True)
    fe = PanelOLS(y, X, entity_effects=True).fit()
    re = RandomEffects(y, Xc).fit()
    fe_cl = PanelOLS(y, X, entity_effects=True).fit(cov_type="clustered", cluster_entity=True)

    rows = []
    for name, res, resid, k in [("Pooled OLS", pooled, pooled.resids, p + 1),
                                ("Fixed Effects", fe, fe.idiosyncratic, p + N),
                                ("Random Effects", re, re.idiosyncratic, p + 3)]:
        aic, bic = info_criteria(resid, n, k)
        rows.append({"model": name, "R2_within": res.rsquared_within, "R2_between": res.rsquared_between,
                     "R2_overall": res.rsquared_overall, "AIC": aic, "BIC": bic,
                     "RMSE": float(np.sqrt((np.asarray(resid, dtype=float) ** 2).mean()))})
    summary = pd.DataFrame(rows)
    H, df_, pval, min_eig = hausman(fe, re)
    coef = pd.DataFrame({"Pooled": pooled.params[FEATURES], "FE": fe_cl.params[FEATURES],
                         "FE_se(cluster)": fe_cl.std_errors[FEATURES], "FE_p": fe_cl.pvalues[FEATURES],
                         "RE": re.params[FEATURES]})
    out = ROOT / "reports"
    out.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out / "panel_model_summary.csv", index=False)
    coef.to_csv(out / "panel_coefficients.csv")
    pd.DataFrame([{"chi2": H, "df": df_, "p_value": pval, "min_eig(V_FE-V_RE)": min_eig}]).to_csv(
        out / "hausman.csv", index=False)

    print(f"Panel: {N} ulke x {n // N} yil = {n} gozlem\n")
    print(summary.round(3).to_string(index=False))
    print("\nKatsayilar:\n", coef.round(3).to_string())
    print(f"\nHausman: chi2({df_}) = {H:.2f}, p = {pval:.4g} | min ozdeger(V_FE-V_RE) = {min_eig:.2e}")


if __name__ == "__main__":
    main()
