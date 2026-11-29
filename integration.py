"""One integrated pipeline: data + knowledge base -> Propositional Logic -> CSP -> GA -> independent validation -> explained plan.

  1. File 1 (history): reference yields, yield-performance index, historical area shares (baseline), valid-year counts.
  2. File 2 (soil/climate): district environment (with observation counts and variation) + optional farmer overrides
     -> environmental FACTS (ENV:LOW_WATER, ENV:SANDY_SOIL, ENV:HIGH_PH).
  3. Propositional Logic: the facts are forward-chained with the KB rules (e.g. low water + a crop with a water-use entry) -> risks & warnings.
  4. Suitability/risk assessment (utils.suitability): data-driven, no invented thresholds -> soft penalties.
  5. CSP: hard constraints (land, utilisation, per-crop min/max, rotation, crop-season, optional "exclude Needs review") + seeds/repair/validation.
  6. GA: maximises  alpha*P + (1-alpha)*I - lambda*S  inside the feasible region (S = soft suitability penalty).
  7. Independent validation (CSP re-check), baselines, explanations generated from the actual numbers.
"""
import math
import random
import pandas as pd
from algorithms.csp import AllocationProblem, AllocationCSP, InfeasibleError
from algorithms.genetic_algorithm import GeneticAlgorithm
from utils import calculations as calc
from utils import suitability as suit
from utils.validation import validate_planner_inputs
from evaluation import baseline as bl
from evaluation.metrics import improvement_pct

LOW_WATER = ("Low", "Very Low")


def district_context(data, district, start, end, overrides=None):
    """District environment from File 2 with observation counts, variation and data-quality notes; farmer-reported values override."""
    s, det = data["soil"], data.get("soil_detail")
    sub = s[(s["District"] == district) & (s["Year"].between(start, end))]
    notes, fallback = [], False
    if sub.empty:
        sub, fallback = s[s["District"] == district], True
    if sub.empty:
        ctx = {}
    else:
        ctx = {"soil_type": sub["Soil_Type"].mode().iat[0], "soil_ph": float(sub["Soil_pH"].mean()), "water": sub["Water_Availability"].mode().iat[0],
               "irrigation": sub["Irrigation_Availability"].mode().iat[0], "rainfall_mm": float(sub["Rainfall"].mean()),
               "rainfall_sd": float(sub["Rainfall"].std() or 0.0), "temperature": float(sub["Temperature"].mean()), "n_years": int(sub["Year"].nunique()),
               "latest_year": int(sub["Year"].max()), "missing_cells": int(sub.isna().sum().sum()),
               "soil_type_share": float((sub["Soil_Type"] == sub["Soil_Type"].mode().iat[0]).mean()), "n_soil_types": int(sub["Soil_Type"].nunique()),
               "water_share": float((sub["Water_Availability"] == sub["Water_Availability"].mode().iat[0]).mean())}
        if det is not None:
            d = det[(det["District"] == district) & (det["Year"].between(sub["Year"].min(), sub["Year"].max()))]
            if not d.empty:
                ctx.update(n_tehsils=int(d["Tehsil"].nunique()), ph_min=float(d["Soil_pH"].min()), ph_max=float(d["Soil_pH"].max()), n_soil_types=int(d["Soil_Type"].nunique()))
        if fallback:
            notes.append(f"No environmental record inside {start}-{end}; all available years were used instead.")
        if ctx.get("ph_max") is not None and ctx["ph_max"] - ctx["ph_min"] > 0.5:
            notes.append(f"Soil pH ranges from {ctx['ph_min']:.2f} to {ctx['ph_max']:.2f} between tehsils: the district average may not describe your field.")
        if ctx["n_soil_types"] > 1:
            notes.append(f"{ctx['n_soil_types']} soil classes occur in this district; '{ctx['soil_type']}' is the most common ({ctx['soil_type_share']*100:.0f}% of records).")
        if ctx["latest_year"] < int(data["table"]["Year_Start"].max()) - 1:
            notes.append(f"Latest environmental record is from {ctx['latest_year']}.")
        notes.append("Soil values in the source are a static layer (identical every year); soil P and K are estimates and are not used.")
        ctx["source"] = {k: "File 2 (district average)" for k in ("soil_type", "soil_ph", "water", "irrigation")}
    for k, v in (overrides or {}).items():
        if v not in (None, "", "Unknown"):
            ctx[{"soil_ph": "soil_ph", "soil_type": "soil_type", "water": "water", "irrigation": "irrigation"}.get(k, k)] = v
            ctx.setdefault("source", {})[k] = "farmer-reported"
    ctx["notes"] = notes
    return ctx


def env_facts(ctx, farmer_water=None):
    """Environmental propositions derived from the district context (used by the logic engine)."""
    if not ctx:
        return {}
    return {"HIGH_PH": bool(ctx.get("soil_ph") is not None and ctx["soil_ph"] > 8.5), "SANDY_SOIL": "sand" in str(ctx.get("soil_type", "")).lower(),
            "LOW_WATER": ctx.get("water") in LOW_WATER or farmer_water in LOW_WATER}


def build_problem(crops, mins_ha, maxs_ha, land_ha, utilisation, blocked=(), max_crops=None, resolution=100):
    step = land_ha / resolution
    lower = {c: int(math.ceil(mins_ha.get(c, 0) / step - 1e-9)) for c in crops}
    upper = {c: int(math.floor(min(maxs_ha.get(c, land_ha), land_ha) / step + 1e-9)) for c in crops}
    return AllocationProblem(list(crops), lower, upper, resolution, int(math.ceil(utilisation * resolution - 1e-9)), set(blocked), max_crops, step)


def crop_season(table, district, crop):
    s = table[(table["District"] == district) & (table["Crop"] == crop)]["Season"]
    return s.mode().iat[0] if len(s) else None


def plan_crops(data, rule_base, district, season, land_ha, crops, mins_ha=None, maxs_ha=None, start_year=2015, end_year=2024,
               rotation_blocked=(), utilisation=0.95, alpha=0.5, max_crops=None, water_level=None, resolution=100, seed=0,
               ga_params=None, min_years=3, soil_overrides=None, previous_crops=(), exclude_review=False, penalty_weight=0.1):
    mins_ha, maxs_ha = dict(mins_ha or {}), dict(maxs_ha or {})
    crops = list(crops)
    errors, warnings = validate_planner_inputs(district, season, land_ha, crops, mins_ha, maxs_ha, data["districts"], start_year, end_year, utilisation, alpha, max_crops)
    if errors:
        return {"ok": False, "errors": errors, "warnings": warnings}
    table, land_ha, limits = data["table"], float(land_ha), []

    # hard constraint: crop-season compatibility
    for c in list(crops):
        cs = crop_season(table, district, c)
        if cs is not None and cs not in (season, "Annual"):
            warnings.append(f"{c} is recorded as a {cs} crop in {district}; excluded because it is not compatible with {season} (hard constraint).")
            crops.remove(c)
    # historical reference (crops without enough valid history are dropped, never guessed)
    ref, missing = calc.reference_yields(table, district, crops, start_year, end_year, min_years)
    for c in missing:
        warnings.append(f"{c}: fewer than {min_years} valid historical yield records for {district} ({start_year}-{end_year}); excluded from planning.")
    crops = [c for c in crops if c in ref.index]
    if not crops:
        return {"ok": False, "errors": ["None of the selected crops is compatible with the season and has enough historical yield data for this district and period."], "warnings": warnings}
    pun = calc.punjab_reference_yields(table, crops, start_year, end_year)
    yields = [float(ref.loc[c, "ref_yield"]) for c in crops]
    index = [float(ref.loc[c, "ref_yield"] / pun[c]) if pun.get(c, 0) > 0 else 1.0 for c in crops]
    shares = calc.historical_area_shares(table, district, crops, start_year, end_year)
    if len(yields) > 1 and max(yields) > 5 * sorted(yields)[len(yields) // 2]:
        warnings.append("Some selected crops have much higher tonnage per hectare than others (e.g. sugarcane, vegetables). Estimated production in tonnes favours "
                        "them; lower the 'production weight' to rely more on the yield-performance index, and remember tonnes of different crops differ in value.")

    # environment -> facts -> logic -> suitability / risk
    ctx = district_context(data, district, start_year, end_year, soil_overrides)
    farmer_low = water_level in LOW_WATER
    facts = env_facts(ctx, water_level)
    assessment, comps = suit.assess(table, data["soil"], district, crops, start_year, end_year, ctx, rule_base, facts, farmer_low, previous_crops, season, min_years)
    if not ctx:
        warnings.append("No environmental record exists for this district: suitability and environmental risks cannot be assessed.")
    for n in ctx.get("notes", [])[:3]:
        if "static" not in n:
            warnings.append(n)
    seen_all = set()
    for c in crops:
        for h in rule_base.env_conclusions(c, facts):
            if h["crop"] == "All crops" and h["kb_id"] in seen_all:
                continue
            seen_all.add(h["kb_id"]) if h["crop"] == "All crops" else None
            warnings.append(f"Environment rule fired (KB entry {h['kb_id']}{'' if h['crop'] == 'All crops' else ', ' + c}): {h['cause']} - {h['action']}")
    kb_notes = [f"KB lists main growing districts for {c}: {', '.join(sorted(data['belts'][c]))}. {district} is not listed, but this is information only, not a restriction."
                for c in crops if data["belts"].get(c) and district not in data["belts"][c]]

    # CSP: hard constraints
    blocked = set(rotation_blocked) & set(crops)
    if exclude_review:
        blocked |= set(assessment.loc[assessment["Suitability"] == "Needs review", "Crop"])
    problem = build_problem(crops, mins_ha, maxs_ha, land_ha, utilisation, blocked, max_crops, resolution)
    csp = AllocationCSP(problem)
    if not csp.is_feasible():
        return {"ok": False, "errors": ["No allocation satisfies all hard constraints: " + " ".join(csp.diagnose())], "warnings": warnings}

    # GA: optimise with soft suitability penalties
    pen = [float(assessment.set_index("Crop").loc[c, "Penalty"]) for c in crops]
    fit = calc.make_fitness(yields, index, problem.step_ha, land_ha, alpha, pen, penalty_weight)
    gp = dict(ga_params or {})
    gp.setdefault("seed", seed)
    try:
        ga = GeneticAlgorithm(problem, fit, **gp).run()
    except InfeasibleError as e:
        return {"ok": False, "errors": [str(e)], "warnings": warnings}
    best = ga.best
    if not csp.satisfies(best):
        best = [csp.solve(rng=random.Random(seed))[c] for c in problem.crops]
    validation = csp.check(best)

    eq_raw, hs_raw = bl.equal_allocation_raw(problem), bl.historical_share_raw(problem, shares)
    eq, hs = bl.equal_allocation(problem, seed), bl.historical_share_allocation(problem, shares, seed)
    comp = []
    for name, x in {"Equal split": eq, "Historical-share": hs, "GA (optimised)": best}.items():
        e = fit.estimate(x)
        comp.append({"Method": name, "Land used (ha)": sum(x) * problem.step_ha, "Est. production (t)": e["production_t"], "Performance index": e["performance_index"],
                     "Suitability penalty": e["penalty"], "Fitness": e["fitness"]})
    comp = pd.DataFrame(comp)
    comp["Production vs equal split (%)"] = [improvement_pct(v, comp.loc[0, "Est. production (t)"]) for v in comp["Est. production (t)"]]

    ha = problem.to_hectares(best)
    a_idx = assessment.set_index("Crop")
    result = pd.DataFrame({
        "Crop": crops, "Allocation (ha)": [ha[c] for c in crops], "Share of land (%)": [100 * ha[c] / land_ha for c in crops],
        "Reference yield (t/ha)": yields, "Performance index": index, "Years of data": [int(ref.loc[c, "n_years"]) for c in crops],
        "Est. production (t)": [ha[c] * y for c, y in zip(crops, yields)], "Suitability": [a_idx.loc[c, "Suitability"] for c in crops],
        "Risk": [a_idx.loc[c, "Risk"] for c in crops], "Equal split (ha)": [v * problem.step_ha for v in eq], "Historical-share (ha)": [v * problem.step_ha for v in hs]})
    explanations = {}
    for c, y, ix, e_ha in zip(crops, yields, index, [v * problem.step_ha for v in eq]):
        r = a_idx.loc[c]
        if ha[c] <= 1e-9:
            why = (f"{c} received 0 ha: " + ("it was blocked by a hard constraint (rotation or exclusion). " if c in blocked else "its minimum was 0 and the optimiser preferred higher-scoring crops. ") +
                   f"Suitability: {r['Suitability']}; risk: {r['Risk']}.")
        else:
            why = (f"{c} gets {ha[c]:.1f} ha ({100*ha[c]/land_ha:.0f}% of the land). Its reference yield is {y:.2f} t/ha from {int(ref.loc[c, 'n_years'])} valid seasons, "
                   f"{abs(ix-1)*100:.0f}% {'above' if ix >= 1 else 'below'} the Punjab median for this crop. Suitability: {r['Suitability']}; risk: {r['Risk']}. "
                   f"Compared with an equal split it receives {ha[c]-e_ha:+.1f} ha. All hard constraints were re-checked by the CSP.")
        explanations[c] = why
    limits = list(ctx.get("notes", [])) if ctx else []
    if "Cotton" in crops:
        limits.append("Cotton yield units (lint vs seed cotton) are not verified in the source data.")
    limits += ["Historical yields are reference values, not forecasts; tehsil-level records in the source are estimated from district totals.",
               "Economic return and crop water consumption are not in the datasets, so they are not part of the objective."]
    est = fit.estimate(best)
    advisories = {c: rule_base.answer(crop=c, categories=["Disease", "Pest"], top_k=3)["matches"] for c in crops if ha[c] > 0}
    return {"ok": True, "errors": [], "warnings": warnings, "kb_notes": kb_notes, "table": result, "comparison": comp, "assessment": assessment, "components": comps,
            "validation": validation, "total_allocated_ha": sum(best) * problem.step_ha, "remaining_ha": land_ha - sum(best) * problem.step_ha, "land_ha": land_ha,
            "estimate": est, "ga": ga, "csp_stats": dict(csp.stats), "problem": problem, "context": ctx, "advisories": advisories, "explanations": explanations,
            "data_limitations": limits, "raw_baseline_satisfaction": {"Equal split": csp.satisfies(eq_raw), "Historical-share": csp.satisfies(hs_raw)},
            "settings": {"district": district, "season": season, "years": f"{start_year}-{end_year}", "alpha": alpha, "penalty_weight": penalty_weight,
                         "resolution": resolution, "seed": seed, "env_facts": facts}}
