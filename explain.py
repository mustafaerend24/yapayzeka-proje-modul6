"""Ozellik onemi: Gradient Boosting icin SHAP + Permutation Importance (zamansal TEST seti)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import shap
from sklearn.inspection import permutation_importance

from config import FEATURES, FIG_DIR, RANDOM_STATE, ROOT, TARGET
from preprocessing import load_panel, temporal_split
from train import make_gb


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    tr, te = temporal_split(load_panel())
    gb = make_gb().fit(tr[FEATURES], tr[TARGET])
    pi = permutation_importance(gb, te[FEATURES], te[TARGET], scoring="neg_root_mean_squared_error",
                                n_repeats=20, random_state=RANDOM_STATE)
    pi_df = pd.DataFrame({"feature": FEATURES, "mean": pi.importances_mean,
                          "std": pi.importances_std}).sort_values("mean", ascending=False)
    pi_df.to_csv(ROOT / "reports" / "permutation_importance.csv", index=False)
    top = pi_df.iloc[::-1]
    plt.figure(figsize=(7, 4)); plt.barh(top["feature"], top["mean"], xerr=top["std"], color="#3b6ea5")
    plt.xlabel("RMSE artisi (log CO2), permutasyon sonrasi"); plt.title("Permutation Importance (test 2018-2021)")
    plt.tight_layout(); plt.savefig(FIG_DIR / "permutation_importance.png", dpi=200); plt.close()

    sv = shap.TreeExplainer(gb).shap_values(te[FEATURES])
    plt.figure(); shap.summary_plot(sv, te[FEATURES], show=False)
    plt.title("SHAP Summary Plot (Gradient Boosting, test)"); plt.tight_layout()
    plt.savefig(FIG_DIR / "shap_summary.png", dpi=200); plt.close()
    ma = pd.Series(abs(sv).mean(0), index=FEATURES).sort_values(ascending=False)
    ma.to_csv(ROOT / "reports" / "shap_mean_abs.csv", header=["mean_abs_shap"])
    print("Permutation Importance:\n", pi_df.round(3).to_string(index=False))
    print("\nSHAP ort |deger|:\n", ma.round(3).to_string())


if __name__ == "__main__":
    main()
