"""One integrated pipeline: Historical data + KB  ->  Propositional Logic  ->  CSP  ->  GA  ->  validated plan.

Data flow (see docs/architecture.md):
  1. File 1 gives reference yields / historical area shares per district and crop.
  2. File 3 (KB) is compiled into propositional rules. Planning-relevant outputs of the rule base:
       a. crop-belt facts (e.g. "Cotton belt: ...") -> CSP unary constraint when 'strict belt' is on,
          otherwise a visible warning;
       b. the rice water-use entry fires when the farmer reports low water -> planner warning;
       c. after planning, the rule base returns disease/pest guidance for the chosen crops.
  3. File 2 gives district soil / water context (informational).
  4. CSP builds the feasible region (also seeds the GA and validates the final answer).
  5. GA searches inside that region for the allocation with the best fitness.
"""
import math
import random
import pandas as pd
from algorithms.csp import AllocationProblem, AllocationCSP, InfeasibleError
from algorithms.genetic_algorithm import GeneticAlgorithm
from utils import calculations as calc
from utils.validation import validate_planner_inputs
from evaluation import baseline as bl
from evaluation.metrics import improvement_pct


def district_context(data, district, start, end, tehsil=None):
    """Summarise district/tehsil observations without implying a field measurement."""
    s = data.get("soil_tehsil", data["soil"]) if tehsil else data["soil"]
    base = s[s["District"] == district].copy()
    if tehsil:
        if "Tehsil" not in base.columns:
            return {}
        base = base[base["Tehsil"] == tehsil].copy()
    sub = base[base["Year"].between(start, end)].copy()
    used_fallback = False
    if sub.empty:
        sub = base.copy()
        used_fallback = not sub.empty
    if sub.empty:
        return {}

    def mode_or_unknown(series):
        values = series.dropna().mode()
        return str(values.iat[0]) if not values.empty else "Unknown"

    ph = pd.to_numeric(sub["Soil_pH"], errors="coerce")
    rain = pd.to_numeric(sub["Rainfall"], errors="coerce")
    years = pd.to_numeric(sub["Year"], errors="coerce").dropna()
    return {
        "soil_type": mode_or_unknown(sub["Soil_Type"]),
        "tehsil": tehsil or "District average",
        "soil_ph": float(ph.mean()) if ph.notna().any() else float("nan"),
        "soil_ph_min": float(ph.min()) if ph.notna().any() else float("nan"),
        "soil_ph_max": float(ph.max()) if ph.notna().any() else float("nan"),
        "water": mode_or_unknown(sub["Water_Availability"]),
        "irrigation": mode_or_unknown(sub["Irrigation_Availability"]),
        "rainfall_mm": float(rain.mean()) if rain.notna().any() else float("nan"),
        "rainfall_min_mm": float(rain.min()) if rain.notna().any() else float("nan"),
        "rainfall_max_mm": float(rain.max()) if rain.notna().any() else float("nan"),
        "observation_count": int(len(sub)),
        "ph_observation_count": int(ph.notna().sum()),
        "rainfall_observation_count": int(rain.notna().sum()),
        "year_min": int(years.min()) if not years.empty else None,
        "year_max": int(years.max()) if not years.empty else None,
        "used_fallback_period": used_fallback,
    }


def build_problem(crops, mins_ha, maxs_ha, land_ha, utilisation, blocked=(), max_crops=None, resolution=100):
    step = land_ha / resolution
    lower = {c: int(math.ceil(mins_ha.get(c, 0) / step - 1e-9)) for c in crops}
    upper = {c: int(math.floor(min(maxs_ha.get(c, land_ha), land_ha) / step + 1e-9)) for c in crops}
    return AllocationProblem(list(crops), lower, upper, resolution, int(math.ceil(utilisation * resolution - 1e-9)),
                             set(blocked), max_crops, step)


def build_risk_assessment(crops, ref, stability, performance_index, context, water_level=None,
                          field_soil_ph=None, irrigation_level=None, season_evidence=None):
    """Create transparent risk/data-quality labels from available evidence only.

    These are screening flags, not crop suitability diagnoses. CV risk is relative
    to the selected crop set; environmental values are district summaries.
    """
    rows = []
    cvs = [stability[c]["yield_cv"] for c in crops if math.isfinite(stability[c]["yield_cv"])]
    cv_cut = float(pd.Series(cvs).quantile(0.75)) if cvs else None
    water = water_level if water_level not in (None, "Unknown") else (context or {}).get("water", "Unknown")
    low_water_signal = water in ("Low", "Very Low") or irrigation_level in ("Low", "Very Low")
    for crop, perf in zip(crops, performance_index):
        reasons = []
        n_years = int(ref.loc[crop, "n_years"])
        cv = stability[crop]["yield_cv"]
        high_variability = cv_cut is not None and math.isfinite(cv) and cv >= cv_cut and len(cvs) > 1
        observed_ph = field_soil_ph if field_soil_ph is not None else ((context or {}).get("soil_ph"))
        high_ph = bool(observed_ph is not None and pd.notna(observed_ph) and observed_ph > 8.5)
        rice_water_flag = crop.lower() == "rice" and low_water_signal
        missing_water_crop_data = low_water_signal and crop.lower() != "rice"
        incomplete_environment = (not context or (field_soil_ph is None and pd.isna(context.get("soil_ph"))) or pd.isna(context.get("rainfall_mm")))
        fallback = bool(context and context.get("used_fallback_period"))

        if rice_water_flag:
            reasons.append("Low water or irrigation availability is flagged for Rice by the existing agricultural knowledge-base rule.")
        if high_ph:
            ph_scope = "Farmer-entered field soil pH" if field_soil_ph is not None else "District mean soil pH"
            reasons.append(f"{ph_scope} is above 8.5; the knowledge base flags pH > 8.5 in its soil-sodicity entry. A field soil/water test is needed.")
        if high_variability:
            reasons.append("Historical yield variability is in the highest quartile among the selected crops; this is a relative historical signal, not a future forecast.")
        if n_years < 5:
            reasons.append(f"Only {n_years} valid district-year yield observations are available; the historical evidence is limited.")
        season_status = (season_evidence or {}).get(crop, "Season evidence unavailable")
        if season_status != "Historical records found in selected season":
            reasons.append("No valid district history was found for the selected season; seasonal compatibility is unknown, not automatically unsuitable.")
        if fallback:
            reasons.append("Environmental context uses fallback years outside the selected reference period.")
        if incomplete_environment:
            reasons.append("Soil pH or rainfall context is missing; environmental risk cannot be fully assessed.")
        if missing_water_crop_data:
            reasons.append("Water availability is low, but this project has no verified water-demand value for this crop; water suitability is unknown.")
        if not reasons:
            reasons.append("No risk flag was triggered by the available district-level and historical-yield indicators; this does not guarantee low field-level risk.")

        if rice_water_flag or (high_ph and high_variability):
            level = "High"
        elif incomplete_environment or missing_water_crop_data or season_status != "Historical records found in selected season":
            level = "Insufficient data to assess"
        elif high_ph or high_variability or n_years < 5 or fallback:
            level = "Moderate"
        else:
            level = "Low"
        history_label = "Above Punjab median" if perf >= 1 else "Below Punjab median"
        rows.append({
            "Crop": crop,
            "Risk level": level,
            "Historical performance": history_label,
            "Season evidence": season_status,
            "Yield variability (CV %)": 100 * cv if math.isfinite(cv) else float("nan"),
            "Valid yield years": n_years,
            "Suitability status": "Not assessed — verified crop-specific tolerance data unavailable",
            "Risk explanation": " ".join(reasons),
        })
    return pd.DataFrame(rows)


def plan_crops(data, rule_base, district, season, land_ha, crops, mins_ha=None, maxs_ha=None,
               start_year=2015, end_year=2024, rotation_blocked=(), utilisation=0.95, alpha=0.5,
               stability_weight=0.15, profit_weight=0.0, crop_prices=None, crop_costs=None,
               tehsil=None, field_soil_ph=None, field_soil_type=None, irrigation_level=None,
               max_crops=None, strict_belt=False, water_level=None, resolution=100, seed=0,
               ga_params=None, min_years=3):
    mins_ha, maxs_ha = dict(mins_ha or {}), dict(maxs_ha or {})
    crops = list(crops)
    errors, warnings = validate_planner_inputs(district, season, land_ha, crops, mins_ha, maxs_ha, data["districts"],
                                               start_year, end_year, utilisation, alpha, max_crops)
    if errors:
        return {"ok": False, "errors": errors, "warnings": warnings}
    if not 0 <= stability_weight <= 1 or not 0 <= profit_weight <= 1 or stability_weight + profit_weight > 1:
        return {"ok": False, "errors": ["Yield-stability and profit weights must be non-negative and add up to no more than 100% together."], "warnings": warnings}
    if field_soil_ph is not None:
        try:
            field_soil_ph = float(field_soil_ph)
        except (TypeError, ValueError):
            return {"ok": False, "errors": ["Field soil pH must be a number between 0 and 14, or left unknown."], "warnings": warnings}
        if not math.isfinite(field_soil_ph) or not 0 <= field_soil_ph <= 14:
            return {"ok": False, "errors": ["Field soil pH must be between 0 and 14, or left unknown."], "warnings": warnings}
    soil_tehsil = data.get("soil_tehsil", data["soil"])
    if tehsil and ("Tehsil" not in soil_tehsil.columns or tehsil not in set(soil_tehsil.loc[soil_tehsil["District"] == district, "Tehsil"].dropna().astype(str))):
        return {"ok": False, "errors": [f"Tehsil '{tehsil}' is not listed under {district} in the environmental dataset."], "warnings": warnings}
    table = data["table"]
    land_ha = float(land_ha)

    # 1. historical reference yields (crops without enough valid history are dropped, never guessed)
    ref, missing = calc.reference_yields(table, district, crops, start_year, end_year, min_years)
    for c in missing:
        warnings.append(f"{c}: fewer than {min_years} valid historical yield records for {district} "
                        f"({start_year}-{end_year}); excluded from planning.")
    crops = [c for c in crops if c in ref.index]
    if not crops:
        return {"ok": False, "errors": ["None of the selected crops has enough historical yield data for this district and period."], "warnings": warnings}
    pun = calc.punjab_reference_yields(table, crops, start_year, end_year)
    yields = [float(ref.loc[c, "ref_yield"]) for c in crops]
    index = [float(ref.loc[c, "ref_yield"] / pun[c]) if pun.get(c, 0) > 0 else 1.0 for c in crops]
    shares = calc.historical_area_shares(table, district, crops, start_year, end_year)
    if len(yields) > 1 and max(yields) > 5 * sorted(yields)[len(yields) // 2]:
        warnings.append("Some selected crops have much higher tonnage per hectare than others (e.g. sugarcane, vegetables). "
                        "Estimated production in tonnes favours them; lower the 'production weight' to rely more on the "
                        "yield-performance index, and treat tonnes of different crops as non-comparable in value.")

    # 2. knowledge-base derived planning information (propositional logic output -> planner)
    blocked, kb_notes = set(rotation_blocked) & set(crops), []
    for c in crops:
        belt = data["belts"].get(c)
        if belt and district not in belt:
            msg = f"KB crop-belt rule: {c} is listed for {', '.join(sorted(belt))}; {district} is not in that list."
            if strict_belt:
                blocked.add(c)
                msg += " Excluded because strict belt mode was explicitly enabled; absence from a main growing-region list is not proof of unsuitability."
            else:
                msg += " This is a regional-information warning, not evidence that the crop is unsuitable."
            warnings.append(msg)
            kb_notes.append(msg)
    ctx = district_context(data, district, start_year, end_year, tehsil=tehsil)
    if water_level in ("Low", "Very Low") or irrigation_level in ("Low", "Very Low"):
        effective_water = "Low" if "Low" in (water_level, irrigation_level) else "Very Low"
    else:
        effective_water = water_level if water_level not in (None, "Unknown") else (ctx or {}).get("water")
    if ctx and ctx["water"] in ("Low", "Very Low") and water_level not in ("Low", "Very Low"):
        warnings.append(f"District environmental data lists water availability in {district} as '{ctx['water']}'.")
    # Feed observed environmental context into the existing Propositional Logic rules.
    # These are evidence flags for KB inference, not crop-specific suitability thresholds.
    env_facts = {}
    context_ph = field_soil_ph if field_soil_ph is not None else ((ctx or {}).get("soil_ph"))
    context_soil_type = field_soil_type if field_soil_type not in (None, "", "Unknown") else ((ctx or {}).get("soil_type", ""))
    if context_ph is not None and pd.notna(context_ph):
        env_facts["HIGH_PH"] = bool(float(context_ph) > 8.5)
    env_facts["SANDY_SOIL"] = "sand" in str(context_soil_type).lower()
    env_facts["LOW_WATER"] = effective_water in ("Low", "Very Low") or irrigation_level in ("Low", "Very Low")
    env_result = rule_base.answer(question="district/field soil and environmental conditions",
                                  categories=["Soil Problem"], env=env_facts, top_k=0)
    for item in env_result.get("env_notes", []):
        prefix = "Water warning" if item.get("crop") == "Rice" else "Environmental knowledge-base rule"
        note_text = (f"{prefix} (KB rule {item['kb_id']}) fired: "
                     f"{item['cause']} — {item['action']} (Source: {item['source']}).")
        warnings.append(note_text)
        kb_notes.append(note_text)
    if ctx:
        warnings.append(
            f"Environmental context is based on {ctx['observation_count']} observation(s) for {ctx.get('tehsil', 'District average')} "
            f"from {ctx['year_min']} to {ctx['year_max']}. District averages may not represent an individual field."
        )
        if ctx["used_fallback_period"]:
            warnings.append("No soil/environment observations were found in the selected reference period; the available district history is shown instead.")

    # 3. CSP: define the feasible region
    problem = build_problem(crops, mins_ha, maxs_ha, land_ha, utilisation, blocked, max_crops, resolution)
    csp = AllocationCSP(problem)
    if not csp.is_feasible():
        return {"ok": False, "errors": ["No allocation satisfies all constraints: " + " ".join(csp.diagnose())], "warnings": warnings}

    # 4. Evidence-based optional objectives: historical yield stability and farmer-entered economics.
    stability = calc.yield_stability_scores(table, district, crops, start_year, end_year, min_years)
    stability_scores = [stability[c]["stability_score"] for c in crops]
    if any(stability[c]["stability_years"] < min_years for c in crops):
        warnings.append("At least one crop has limited yield-history observations; its stability score uses a neutral fallback. Review the years-of-data column.")
    prices, costs = dict(crop_prices or {}), dict(crop_costs or {})
    profit_margins = None
    if profit_weight > 0:
        missing_economics = [c for c in crops if c not in prices or c not in costs]
        def valid_money(value):
            try:
                number = float(value)
                return math.isfinite(number) and number >= 0
            except (TypeError, ValueError):
                return False
        invalid_economics = [c for c in crops if c in prices and c in costs and
                             (not valid_money(prices[c]) or not valid_money(costs[c]))]
        if missing_economics:
            return {"ok": False, "errors": ["Profit optimisation is enabled, but price and cost are missing for: " + ", ".join(missing_economics) + ". Enter both values for every selected crop or set profit weight to 0."], "warnings": warnings}
        if invalid_economics:
            return {"ok": False, "errors": ["Crop prices and costs must be finite, non-negative numbers for: " + ", ".join(invalid_economics)], "warnings": warnings}
        profit_margins = [y * float(prices[c]) - float(costs[c]) for c, y in zip(crops, yields)]
        warnings.append("Economic objective uses farmer-entered price and cost assumptions. It is an estimated net margin, not a verified market quote or guaranteed profit.")
    fit = calc.make_fitness(yields, index, problem.step_ha, land_ha, alpha,
                            stability_scores=stability_scores, stability_weight=stability_weight,
                            profit_margins=profit_margins, profit_weight=profit_weight)
    gp = dict(ga_params or {})
    gp.setdefault("seed", seed)
    try:
        ga = GeneticAlgorithm(problem, fit, **gp).run()
    except InfeasibleError as e:
        return {"ok": False, "errors": [str(e)], "warnings": warnings}
    best = ga.best
    if not csp.satisfies(best):                       # safety net: never return an invalid plan
        best = [csp.solve(rng=random.Random(seed))[c] for c in problem.crops]
    validation = csp.check(best)

    # 5. baselines (repaired so that they are feasible too; raw satisfaction also reported)
    eq_raw, hs_raw = bl.equal_allocation_raw(problem), bl.historical_share_raw(problem, shares)
    eq, hs = bl.equal_allocation(problem, seed), bl.historical_share_allocation(problem, shares, seed)
    methods = {"Equal split": eq, "Historical-share": hs, "GA (optimised)": best}
    comp = []
    for name, x in methods.items():
        e = fit.estimate(x)
        comp.append({"Method": name, "Land used (ha)": sum(x) * problem.step_ha, "Est. production (t)": e["production_t"],
                     "Performance index": e["performance_index"], "Yield stability index": e["stability_index"],
                     "Est. net margin (PKR)": e["net_margin_total"], "Fitness": e["fitness"]})
    comp = pd.DataFrame(comp)
    comp["Production vs equal split (%)"] = [improvement_pct(v, comp.loc[0, "Est. production (t)"]) for v in comp["Est. production (t)"]]

    ha = problem.to_hectares(best)
    result = pd.DataFrame({
        "Crop": crops, "Allocation (ha)": [ha[c] for c in crops],
        "Share of land (%)": [100 * ha[c] / land_ha for c in crops],
        "Reference yield (t/ha)": yields, "Performance index": index,
        "Yield variability (CV %)": [100 * stability[c]["yield_cv"] if math.isfinite(stability[c]["yield_cv"]) else float("nan") for c in crops],
        "Yield stability score": stability_scores,
        "Estimated net margin (PKR/ha)": profit_margins if profit_margins is not None else [float("nan")] * len(crops),
        "Years of data": [int(ref.loc[c, "n_years"]) for c in crops],
        "Est. production (t)": [ha[c] * y for c, y in zip(crops, yields)],
        "Equal split (ha)": [v * problem.step_ha for v in eq], "Historical-share (ha)": [v * problem.step_ha for v in hs],
    })
    est = fit.estimate(best)
    season_rows = calc.valid_rows(table, district, crops, start_year, end_year)
    season_rows = season_rows[season_rows["Season"].isin([season, "Annual"])]
    season_crops = set(season_rows["Crop"].unique())
    season_evidence = {c: ("Historical records found in selected season" if c in season_crops
                           else "No selected-season history; compatibility unknown") for c in crops}
    risk_assessment = build_risk_assessment(crops, ref, stability, index, ctx, water_level=effective_water,
                                            field_soil_ph=field_soil_ph, irrigation_level=irrigation_level,
                                            season_evidence=season_evidence)
    advisories = {}
    for c in crops:
        if ha[c] > 0:
            a = rule_base.answer(crop=c, categories=["Disease", "Pest"], top_k=3)
            advisories[c] = a["matches"]
    return {
        "ok": True, "errors": [], "warnings": warnings, "kb_notes": kb_notes, "table": result, "comparison": comp,
        "validation": validation, "total_allocated_ha": sum(best) * problem.step_ha,
        "remaining_ha": land_ha - sum(best) * problem.step_ha, "land_ha": land_ha, "estimate": est,
        "ga": ga, "csp_stats": dict(csp.stats), "problem": problem, "context": ctx,
        "risk_assessment": risk_assessment, "advisories": advisories,
        "raw_baseline_satisfaction": {"Equal split": csp.satisfies(eq_raw), "Historical-share": csp.satisfies(hs_raw)},
        "settings": {"district": district, "tehsil": tehsil or "District average", "season": season,
                     "field_soil_ph": field_soil_ph, "field_soil_type": field_soil_type,
                     "water_level": effective_water, "irrigation_level": irrigation_level,
                     "years": f"{start_year}-{end_year}", "alpha": alpha,
                     "stability_weight": stability_weight, "profit_weight": profit_weight,
                     "fitness_weights": fit.weights, "resolution": resolution, "seed": seed},
    }
