"""WDI CSV -> dengeli panel (ulke x yil). Eksik veri: sadece TUM yillari tam olan ulkeler tutulur.

Donusumler: log(CO2) hedef; log(GSYH) ve karesi (Cevresel Kuznets Egrisi icin).
"""
import numpy as np
import pandas as pd

from config import AGGREGATES, FEATURES, FIRST_YEAR, LAST_YEAR, RAW_PATH, SERIES, TRAIN_END


def load_panel() -> pd.DataFrame:
    df = pd.read_csv(RAW_PATH, na_values=["..", ""])
    df = df[df["Series Code"].notna() & ~df["Country Code"].isin(AGGREGATES)]
    years = [c for c in df.columns if "[YR" in c and FIRST_YEAR <= int(c[:4]) <= LAST_YEAR]
    long = df.melt(id_vars=["Country Code", "Series Code"], value_vars=years, var_name="year", value_name="v")
    long["year"] = long["year"].str[:4].astype(int)
    p = (long.pivot_table(index=["Country Code", "year"], columns="Series Code", values="v")
         .rename(columns=SERIES).rename_axis(index=["country", "year"], columns=None))
    p = p[list(SERIES.values())].dropna()
    n_years = LAST_YEAR - FIRST_YEAR + 1
    keep = p.groupby(level=0).size()
    p = p[p.index.get_level_values(0).isin(keep[keep == n_years].index)]
    p["log_co2"] = np.log(p["co2"])
    p["log_gdp"] = np.log(p["gdp"])
    p["log_gdp_sq"] = p["log_gdp"] ** 2
    return p.sort_index()


def temporal_split(p: pd.DataFrame):
    """Egitim: <=TRAIN_END, test: sonraki yillar (ayni ulkeler). Zaman sizintisi yok."""
    yr = p.index.get_level_values("year")
    return p[yr <= TRAIN_END], p[yr > TRAIN_END]
