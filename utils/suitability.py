"""Data-driven crop suitability and risk assessment. NO agronomic thresholds are invented here.

Suitability asks: "does this district's environment look like the environments of Punjab districts that actually grow this crop?"
  - numeric factors (soil pH, rainfall, temperature): is the district MORE EXTREME than every OTHER district that grows the crop (leave-one-out min-max range)?
    (A percentile band such as 10th-90th was rejected: it flags ~20% of districts per factor by construction, even where the crop is grown.)
  - categorical factors (soil class, water class): do enough OTHER growing districts share the district's class?
  Supported = no flags, Conditional = one flag, Needs review = two or more flags, Insufficient data = too little evidence.
This is evidence of historical similarity, NOT proof of agronomic suitability. Crop-specific tolerance ranges from PARC/FAO/Punjab Agriculture
Department could replace these ranges once verified (see docs/source_register.md).

Risk uses four evidence sources, each rated Low / Moderate / High / Insufficient data:
  data coverage (valid years / period length), yield variability (coefficient of variation vs other districts), environment flags,
  and knowledge-base rules fired by environmental facts (e.g. low water + a crop with a water-use entry), plus rotation advice in the KB.
"""
import numpy as np
import pandas as pd
from utils import calculations as calc

PENALTY = {"Supported": 0.0, "Conditional": 0.5, "Needs review": 1.0, "Insufficient data": 0.5}   # soft-constraint penalties (documented design choice)
LEVEL = {"Low": 0, "Moderate": 1, "High": 2}
MIN_GROWING = 5          # at least 5 districts must grow the crop for the comparison to mean anything
MIN_SHARE = 0.10         # a soil/water class shared by < 10% of growing districts is flagged as uncommon
NUM_VARS = (("Soil_pH", "soil pH", "{:.2f}"), ("Rainfall", "rainfall", "{:.0f} mm"), ("Temperature", "temperature", "{:.1f}"))


def district_env(soil, start, end):
    """District-level mean of the numeric factors and mode of the categorical ones over the period."""
    s = soil[soil["Year"].between(start, end)]
    if s.empty:
        s = soil
    g = s.groupby("District")
    out = g[["Soil_pH", "Rainfall", "Temperature"]].mean()
    out["Soil_Type"] = g["Soil_Type"].agg(lambda x: x.mode().iat[0])
    out["Water_Availability"] = g["Water_Availability"].agg(lambda x: x.mode().iat[0])
    return out


def growing_districts(table, crop, start, end, min_years=3):
    sub = calc.valid_rows(table, None, [crop], start, end)
    n = sub.groupby("District")["Year_Start"].nunique()
    return list(n[n >= min_years].index)


def yield_cv(table, crop, start, end):
    """Coefficient of variation of the yearly district yield for every district growing the crop."""
    sub = calc.valid_rows(table, None, [crop], start, end)
    g = sub.groupby("District")["Yield_t_ha"].agg(["mean", "std", "count"])
    g = g[g["count"] >= 5]
    return (g["std"] / g["mean"]).dropna()


def assess(table, soil, district, crops, start, end, ctx, rule_base=None, env_facts=None, farmer_low_water=False,
           previous_crops=(), season=None, min_years=3):
    """Return a DataFrame (Crop, Suitability, Risk, Reasons, Penalty) and a dict of component ratings per crop."""
    denv = district_env(soil, start, end)
    period = max(end - start + 1, 1)
    rows, comps = [], {}
    for c in crops:
        reasons, flags, comp = [], [], {}
        grow = growing_districts(table, c, start, end, min_years)
        env_c = denv.loc[[d for d in grow if d in denv.index and d != district]]      # leave the target district out
        vals = {"Soil_pH": ctx.get("soil_ph"), "Rainfall": ctx.get("rainfall_mm"), "Temperature": ctx.get("temperature")}
        known_ctx = [v for v in vals.values() if v is not None and not pd.isna(v)]
        if len(env_c) < MIN_GROWING or not known_ctx:
            status = "Insufficient data"
            reasons.append(f"Only {len(env_c)} districts with enough history, or no environmental record: similarity cannot be judged.")
        else:
            for col, label, fmt in NUM_VARS:
                v = vals[col]
                if v is None or pd.isna(v):
                    continue
                lo, hi = float(env_c[col].min()), float(env_c[col].max())
                if not (lo <= v <= hi):
                    flags.append(f"{label} {fmt.format(v)} is outside {fmt.format(lo)} to {fmt.format(hi)} seen in the {len(env_c)} other districts that grow {c}")
            for col, label, key in (("Soil_Type", "soil class", "soil_type"), ("Water_Availability", "water class", "water")):
                v = ctx.get(key)
                if v:
                    share = float((env_c[col] == v).mean())
                    if share < MIN_SHARE:
                        flags.append(f"{label} '{v}' is shared by only {share*100:.0f}% of the {len(env_c)} other districts that grow {c}")
            status = "Supported" if not flags else ("Conditional" if len(flags) == 1 else "Needs review")
            reasons += flags or [f"Environment is within the range of the {len(env_c)} other Punjab districts that grow {c} (pH, rainfall, temperature, soil and water class)."]
        comp["environment"] = {"Supported": "Low", "Conditional": "Moderate", "Needs review": "High"}.get(status, "Insufficient data")
        n_valid = calc.valid_rows(table, district, [c], start, end)["Year_Start"].nunique()
        cov = n_valid / period
        comp["data coverage"] = "High" if cov < 0.5 else ("Moderate" if cov < 0.8 else "Low")
        if comp["data coverage"] != "Low":
            reasons.append(f"Only {n_valid} of {period} seasons have valid yield records for {district}.")
        cvs = yield_cv(table, c, start, end)
        sub = calc.valid_rows(table, district, [c], start, end)["Yield_t_ha"]
        if len(sub) >= 5 and len(cvs) >= MIN_GROWING and sub.mean() > 0:
            cv = sub.std() / sub.mean()
            pct = float((cvs < cv).mean())
            comp["yield variability"] = "High" if pct >= 0.75 else ("Moderate" if pct >= 0.5 else "Low")
            if comp["yield variability"] != "Low":
                reasons.append(f"Yield varies more year to year (CV {cv:.2f}) than in {pct*100:.0f}% of districts growing {c}.")
        else:
            comp["yield variability"] = "Insufficient data"
        if rule_base is not None and env_facts is not None:
            hits = rule_base.env_conclusions(c, env_facts)
            hits = [h for h in hits if h["crop"] in (c, "All crops")]
            comp["knowledge-base environment rules"] = ("High" if (farmer_low_water and any(h["crop"] == c for h in hits)) else "Moderate") if hits else "Low"
            for h in hits:
                reasons.append(f"KB entry {h['kb_id']} ({h['cause']}) is triggered by the environment facts: {h['action']}")
        if c in set(previous_crops):
            comp["rotation"] = "Moderate"
            reasons.append("Same crop as the previous season on this land; check rotation guidance in the knowledge base for its diseases and pests.")
        known = [LEVEL[v] for v in comp.values() if v in LEVEL]
        risk = [k for k, v in LEVEL.items() if v == max(known)][0] if known else "Insufficient data"
        rows.append({"Crop": c, "Suitability": status, "Risk": risk, "Reasons": reasons, "Penalty": PENALTY[status]})
        comps[c] = comp
    return pd.DataFrame(rows), comps
