"""Plain statistics used by the planner (not AI algorithms)."""
import numpy as np
import pandas as pd

ACRE_TO_HA = 0.40468564224
SEASONS = ("Kharif", "Rabi")


def to_hectares(value: float, unit: str) -> float:
    return value * ACRE_TO_HA if unit.lower().startswith("acre") else value


def valid_rows(table, district=None, crops=None, start=None, end=None):
    m = table["Valid"] & ~table["Is_Aggregate"]
    if district is not None:
        m &= table["District"] == district
    if crops is not None:
        m &= table["Crop"].isin(crops)
    if start is not None:
        m &= table["Year_Start"] >= start
    if end is not None:
        m &= table["Year_Start"] <= end
    return table[m]


def candidate_crops(table, district, season, start, end, min_years=3) -> pd.DataFrame:
    """Crops of the chosen season (plus Annual ones, e.g. sugarcane) with enough valid history."""
    sub = valid_rows(table, district, None, start, end)
    sub = sub[sub["Season"].isin([season, "Annual"])]
    if sub.empty:
        return pd.DataFrame(columns=["Crop", "n_years", "ref_yield", "mean_area_ha"])
    g = sub.groupby("Crop").agg(n_years=("Year_Start", "nunique"), ref_yield=("Yield_t_ha", "median"),
                                mean_area_ha=("Area_Harvested_ha", "mean"))
    return g[g["n_years"] >= min_years].sort_values("mean_area_ha", ascending=False).reset_index()


def reference_yields(table, district, crops, start, end, min_years=3):
    """Median valid district yield per crop over the period. Returns (df, missing_crops)."""
    sub = valid_rows(table, district, crops, start, end)
    g = sub.groupby("Crop").agg(ref_yield=("Yield_t_ha", "median"), n_years=("Year_Start", "nunique"))
    ok = g[g["n_years"] >= min_years]
    missing = [c for c in crops if c not in ok.index]
    return ok, missing


def punjab_reference_yields(table, crops, start, end) -> pd.Series:
    """Median valid yield across all Punjab districts/years: the yardstick for the performance index."""
    sub = valid_rows(table, None, crops, start, end)
    return sub.groupby("Crop")["Yield_t_ha"].median()


def historical_area_shares(table, district, crops, start, end) -> pd.Series:
    """Mean yearly share of each crop's harvested area among the selected crops (historical practice)."""
    sub = valid_rows(table, district, crops, start, end)
    if sub.empty:
        return pd.Series(1.0 / len(crops), index=crops)
    piv = sub.pivot_table(index="Year_Start", columns="Crop", values="Area_Harvested_ha", aggfunc="sum").reindex(columns=crops).fillna(0)
    tot = piv.sum(axis=1).replace(0, np.nan)
    shares = piv.div(tot, axis=0).mean().fillna(0)
    return shares / shares.sum() if shares.sum() > 0 else pd.Series(1.0 / len(crops), index=crops)


def yield_stability_scores(table, district, crops, start, end, min_years=3):
    """Return historical yield CV and a relative stability score for each crop.

    CV = sample standard deviation / mean across valid district-year yields.
    The score is 1/(1+CV), scaled to [0, 1] across the selected crops. This is
    historical yield consistency, NOT a forecast or a measure of climate risk.
    """
    sub = valid_rows(table, district, crops, start, end)
    rows = {}
    for crop in crops:
        values = pd.to_numeric(sub.loc[sub["Crop"] == crop, "Yield_t_ha"], errors="coerce").dropna()
        if len(values) >= min_years and values.mean() > 0:
            cv = float(values.std(ddof=1) / values.mean())
            rows[crop] = {"yield_cv": cv, "stability_raw": 1.0 / (1.0 + max(cv, 0.0)),
                          "stability_years": int(len(values))}
        else:
            rows[crop] = {"yield_cv": float("nan"), "stability_raw": 0.5,
                          "stability_years": int(len(values))}
    max_raw = max((v["stability_raw"] for v in rows.values()), default=1.0) or 1.0
    for v in rows.values():
        v["stability_score"] = v["stability_raw"] / max_raw
    return rows


def make_fitness(yields, index, step_ha, land_ha, alpha, stability_scores=None,
                 stability_weight=0.0, profit_margins=None, profit_weight=0.0):
    """Build a transparent weighted multi-objective fitness in [0, 1].

    The legacy production/performance balance is retained. Optional objectives
    reward lower historical yield variability and higher farmer-entered net
    margin. All objectives are converted to comparable dimensionless scores.
    """
    y, idx = list(yields), list(index)
    stability = list(stability_scores) if stability_scores is not None else [0.5] * len(y)
    margins = list(profit_margins) if profit_margins is not None else None
    if len(stability) != len(y) or (margins is not None and len(margins) != len(y)):
        raise ValueError("Every selected crop must have one stability score and, when supplied, one profit margin.")
    if not 0 <= stability_weight <= 1 or not 0 <= profit_weight <= 1 or stability_weight + profit_weight > 1:
        raise ValueError("Stability and profit weights must be non-negative and add up to no more than 1.")
    if profit_weight > 0 and margins is None:
        raise ValueError("Profit optimisation requires a price and cost estimate for every selected crop.")

    p_max = land_ha * max(y) if y and max(y) > 0 else 1.0
    i_max = max(idx) if idx and max(idx) > 0 else 1.0
    remaining_weight = 1.0 - stability_weight - profit_weight
    production_weight = alpha * remaining_weight
    performance_weight = (1.0 - alpha) * remaining_weight
    if margins is not None:
        lo_margin, hi_margin = min(margins), max(margins)
        span = hi_margin - lo_margin
        profit_scores = [(m - lo_margin) / span if span > 1e-12 else 0.5 for m in margins]
    else:
        profit_scores = [0.5] * len(y)

    def estimate(x):
        areas = [xi * step_ha for xi in x]
        prod = sum(a * yi for a, yi in zip(areas, y))
        perf = sum((a / land_ha) * ii for a, ii in zip(areas, idx))
        stability_index = sum((a / land_ha) * si for a, si in zip(areas, stability))
        net_margin_total = sum(a * m for a, m in zip(areas, margins)) if margins is not None else float("nan")
        profit_index = sum((a / land_ha) * score for a, score in zip(areas, profit_scores))
        score = (production_weight * prod / p_max + performance_weight * perf / i_max
                 + stability_weight * stability_index + profit_weight * profit_index)
        return {"production_t": prod, "performance_index": perf,
                "stability_index": stability_index, "profit_index": profit_index,
                "net_margin_total": net_margin_total, "fitness": score}

    def fitness(x):
        return estimate(x)["fitness"]
    fitness.estimate = estimate
    fitness.weights = {"production": production_weight, "performance": performance_weight,
                       "stability": stability_weight, "profit": profit_weight}
    return fitness
