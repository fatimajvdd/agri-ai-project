"""Unit tests: run with `python -m unittest discover -s tests -v` (or pytest)."""
import math
import os
import random
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pandas as pd

from utils import preprocessing as pp, calculations as calc
from utils.data_loader import load_all, match_report
from utils.validation import validate_planner_inputs
from algorithms.csp import AllocationProblem, AllocationCSP, InfeasibleError
from algorithms.genetic_algorithm import GeneticAlgorithm
from algorithms.propositional_logic import KnowledgeRuleBase, stem, tokens
from evaluation import baseline as bl, metrics
from evaluation.advisory_eval import evaluate_advisor
from integration import plan_crops, build_problem, build_risk_assessment

DATA = load_all()
RB = KnowledgeRuleBase(DATA["kb"], DATA["table"].Crop.unique())


def problem(lo=(5, 5, 0), hi=(60, 60, 50), total=100, util=95, **kw):
    crops = ["A", "B", "C"][:len(lo)]
    return AllocationProblem(crops, dict(zip(crops, lo)), dict(zip(crops, hi)), total, util, step_ha=0.5, **kw)


class TestDataLayer(unittest.TestCase):
    def test_punjab_only_and_districts(self):
        self.assertEqual(len(DATA["districts"]), 36)
        self.assertEqual(DATA["quality"]["non_punjab_rows"], 0)

    def test_crop_name_standardisation(self):
        self.assertEqual(pp.standardise_crop("potato"), pp.standardise_crop("POTATO"))
        self.assertEqual(pp.standardise_crop(" Water  melon "), "Water Melon")
        self.assertNotIn("potato", set(DATA["table"]["Crop"]))

    def test_placeholders_removed_and_outliers_flagged(self):
        t = DATA["table"]
        self.assertFalse(t["Crop"].str.lower().str.startswith("unnamed").any())
        self.assertTrue(t["Outlier"].any())
        self.assertTrue(t.loc[t["Valid"], "Yield_t_ha"].gt(0).all())

    def test_district_year_unique(self):
        t = DATA["table"]
        self.assertFalse(t.duplicated(["District", "Year", "Crop"]).any())

    def test_datasets_connect(self):
        m = match_report(DATA)
        self.assertEqual(m["district_year_keys_hist"], m["matched_in_soil"])
        self.assertEqual(m["districts_hist_only"], [])

    def test_tehsil_environmental_context_is_preserved(self):
        self.assertIn("Tehsil", DATA["soil_tehsil"].columns)
        self.assertGreater(DATA["soil_tehsil"]["Tehsil"].nunique(), 1)

    def test_missing_file_raises_clear_error(self):
        with self.assertRaises(FileNotFoundError):
            load_all("/nonexistent_dir")

    def test_missing_values_do_not_create_yield(self):
        raw = pd.DataFrame({"Province": ["Punjab"] * 2, "District": ["X"] * 2, "Tehsil": ["T"] * 2, "Year": ["2020-21"] * 2,
                            "Season": ["Rabi"] * 2, "Crop": ["wheat", "wheat"], "Area_Sown": [np.nan, np.nan],
                            "Area_Harvested": [np.nan, np.nan], "Production": [np.nan, np.nan]})
        t = pp.district_crop_year(pp.clean_historical(raw))
        self.assertTrue(t["Yield_t_ha"].isna().all())
        self.assertFalse(t["Valid"].any())

    def test_non_punjab_rows_filtered(self):
        raw = pd.DataFrame({"Province": ["Sindh", "Punjab"], "District": ["A", "B"], "Tehsil": ["a", "b"], "Year": ["2020-21"] * 2,
                            "Season": ["Rabi"] * 2, "Crop": ["Wheat"] * 2, "Area_Sown": [1, 1], "Area_Harvested": [1, 1], "Production": [1, 1]})
        self.assertEqual(list(pp.clean_historical(raw)["District"]), ["B"])


class TestSelectionAndValidation(unittest.TestCase):
    def test_candidates_for_district_season(self):
        c = calc.candidate_crops(DATA["table"], "Lahore", "Kharif", 2015, 2024)
        self.assertIn("Rice", set(c["Crop"]))

    def test_unknown_district(self):
        e, _ = validate_planner_inputs("Narnia", "Kharif", 10, ["Rice"], {}, {}, DATA["districts"])
        self.assertTrue(any("Unknown district" in m for m in e))

    def test_no_crops_zero_land_invalid_limits(self):
        D = DATA["districts"]
        self.assertTrue(validate_planner_inputs("Lahore", "Kharif", 10, [], {}, {}, D)[0])
        self.assertTrue(validate_planner_inputs("Lahore", "Kharif", 0, ["Rice"], {}, {}, D)[0])
        self.assertTrue(validate_planner_inputs("Lahore", "Kharif", 10, ["Rice"], {"Rice": 5}, {"Rice": 2}, D)[0])
        self.assertTrue(validate_planner_inputs("Lahore", "Kharif", float("nan"), ["Rice"], {}, {}, D)[0])
        self.assertTrue(validate_planner_inputs("Lahore", "Kharif", 10, ["Rice", "Maize"], {"Rice": 8, "Maize": 8}, {}, D)[0])

    def test_valid_request_has_no_errors(self):
        self.assertEqual(validate_planner_inputs("Lahore", "Kharif", 10, ["Rice"], {"Rice": 1}, {"Rice": 10}, DATA["districts"])[0], [])


class TestCSP(unittest.TestCase):
    def test_solution_is_feasible_and_checked(self):
        p = problem(); csp = AllocationCSP(p)
        for seed in range(20):
            s = csp.solve(rng=random.Random(seed))
            self.assertIsNotNone(s)
            self.assertTrue(csp.satisfies([s[c] for c in p.crops]))

    def test_random_feasible_generator_validates_every_candidate(self):
        p = problem(); csp = AllocationCSP(p)
        for seed in range(30):
            solution = csp.random_feasible(rng=random.Random(seed))
            self.assertIsNotNone(solution)
            self.assertTrue(csp.satisfies([solution[c] for c in p.crops]))

    def test_infeasible_min_exceeds_land(self):
        p = problem(lo=(80, 80), hi=(90, 90), util=0)
        csp = AllocationCSP(p)
        self.assertIsNone(csp.solve()); self.assertTrue(csp.diagnose())

    def test_infeasible_max_below_utilisation(self):
        self.assertIsNone(AllocationCSP(problem(lo=(0, 0), hi=(10, 10), util=95)).solve())

    def test_blocked_crop_is_zero_and_conflict_detected(self):
        p = problem(lo=(0, 0, 0), blocked={"A"}); s = AllocationCSP(p).solve(rng=random.Random(2))
        self.assertEqual(s["A"], 0)
        p2 = problem(lo=(5, 0, 0), blocked={"A"})
        self.assertIsNone(AllocationCSP(p2).solve())

    def test_max_crops_constraint(self):
        p = problem(lo=(0, 0, 0), hi=(60, 60, 60), util=100, max_crops=2)
        csp = AllocationCSP(p)
        for seed in range(10):
            s = csp.solve(rng=random.Random(seed))
            self.assertLessEqual(sum(v > 0 for v in s.values()), 2)

    def test_check_detects_violations(self):
        p = problem(); csp = AllocationCSP(p)
        self.assertFalse(csp.satisfies([70, 5, 30]))      # A above max
        self.assertFalse(csp.satisfies([50, 50, 50]))     # over land
        self.assertFalse(csp.satisfies([5, 5, 5]))        # under-utilised
        self.assertTrue(csp.satisfies([40, 30, 30]))

    def test_forward_checking_uses_few_nodes(self):
        csp = AllocationCSP(problem()); csp.solve(rng=random.Random(0))
        self.assertLess(csp.stats["nodes"], 50)

    def test_repair_always_feasible(self):
        p = problem(); csp = AllocationCSP(p); rng = random.Random(0)
        for _ in range(200):
            x = [rng.randint(-20, 200) for _ in range(3)]
            self.assertTrue(csp.satisfies(p.repair(x, rng)))


class TestGA(unittest.TestCase):
    def test_finds_known_optimum_and_stays_feasible(self):
        p = problem(); csp = AllocationCSP(p)
        res = GeneticAlgorithm(p, lambda x: 2 * x[0] + x[1] + 3 * x[2], seed=1).run()
        self.assertTrue(csp.satisfies(res.best))
        self.assertEqual(res.best, [45, 5, 50])             # optimum of this linear problem

    def test_reproducible_with_seed(self):
        p = problem(); f = lambda x: x[0] - x[1] + 2 * x[2]
        a = GeneticAlgorithm(p, f, seed=7).run(); b = GeneticAlgorithm(p, f, seed=7).run()
        self.assertEqual(a.best, b.best)

    def test_best_fitness_never_decreases(self):
        h = GeneticAlgorithm(problem(), lambda x: x[0] + 2 * x[2], seed=3).run().history["best"].to_numpy()
        self.assertTrue((np.diff(h) >= -1e-9).all())       # elitism

    def test_infeasible_problem_raises(self):
        with self.assertRaises(InfeasibleError):
            GeneticAlgorithm(problem(lo=(80, 80), hi=(90, 90), util=0), lambda x: 0).run()


class TestFitnessBaselinesMetrics(unittest.TestCase):
    def test_fitness_bounds_and_production(self):
        f = calc.make_fitness([2.0, 4.0], [1.0, 1.5], 0.5, 10.0, 0.5)
        e = f.estimate([10, 10])                 # 5 ha + 5 ha
        self.assertAlmostEqual(e["production_t"], 5 * 2 + 5 * 4)
        self.assertTrue(0 <= e["fitness"] <= 1.0)

    def test_baselines_feasible_after_repair(self):
        p = problem(); csp = AllocationCSP(p)
        shares = pd.Series({"A": 0.9, "B": 0.05, "C": 0.05})
        self.assertTrue(csp.satisfies(bl.equal_allocation(p)))
        self.assertTrue(csp.satisfies(bl.historical_share_allocation(p, shares)))

    def test_raw_baseline_can_violate(self):
        p = problem(); shares = pd.Series({"A": 0.9, "B": 0.05, "C": 0.05})
        self.assertFalse(AllocationCSP(p).satisfies(bl.historical_share_raw(p, shares)))

    def test_metrics(self):
        self.assertAlmostEqual(metrics.improvement_pct(110, 100), 10.0)
        self.assertTrue(math.isnan(metrics.improvement_pct(1, 0)))
        p = problem(); csp = AllocationCSP(p)
        self.assertEqual(metrics.constraint_satisfaction_rate(csp, [[40, 30, 30], [90, 5, 5]]), 50.0)
        self.assertAlmostEqual(metrics.land_utilisation_pct(p, [40, 30, 30]), 100.0)
        self.assertAlmostEqual(metrics.realised_production(p, [10, 20, 0], {"A": 2, "B": 1, "C": 9}), (10 * 2 + 20 * 1) * 0.5)

    def test_missing_historical_yield_is_excluded(self):
        ref, missing = calc.reference_yields(DATA["table"], "Lahore", ["Rice", "NoSuchCrop"], 2015, 2024)
        self.assertEqual(missing, ["NoSuchCrop"]); self.assertIn("Rice", ref.index)

    def test_historical_yield_stability_scores_are_bounded(self):
        sample = pd.DataFrame({
            "District": ["X"] * 6, "Crop": ["Stable"] * 3 + ["Variable"] * 3,
            "Year_Start": [2020, 2021, 2022] * 2,
            "Yield_t_ha": [10.0, 10.2, 9.8, 5.0, 15.0, 10.0],
            "Valid": [True] * 6, "Is_Aggregate": [False] * 6,
        })
        scores = calc.yield_stability_scores(sample, "X", ["Stable", "Variable"], 2020, 2022)
        self.assertLess(scores["Stable"]["yield_cv"], scores["Variable"]["yield_cv"])
        self.assertGreaterEqual(scores["Stable"]["stability_score"], scores["Variable"]["stability_score"])
        self.assertTrue(all(0 <= x["stability_score"] <= 1 for x in scores.values()))

    def test_multi_objective_fitness_includes_stability_and_profit(self):
        f = calc.make_fitness([2.0, 4.0], [1.0, 1.5], 0.5, 10.0, 0.5,
                              stability_scores=[1.0, 0.5], stability_weight=0.2,
                              profit_margins=[100.0, 300.0], profit_weight=0.2)
        e = f.estimate([10, 10])
        self.assertAlmostEqual(e["net_margin_total"], 5 * 100 + 5 * 300)
        self.assertAlmostEqual(f.weights["stability"], 0.2)
        self.assertAlmostEqual(f.weights["profit"], 0.2)
        self.assertAlmostEqual(sum(f.weights.values()), 1.0)
        self.assertTrue(0 <= e["fitness"] <= 1.0)


class TestPropositionalLogic(unittest.TestCase):
    def test_stemming_and_tokens(self):
        self.assertEqual(stem("leaves"), "leaf"); self.assertEqual(stem("pustules"), "pustule"); self.assertEqual(stem("yellowing"), "yellow")
        self.assertNotIn("the", tokens("the wheat"))

    def test_rule_fires_for_known_symptoms(self):
        a = RB.answer(question="orange powdery stripes on leaves", crop="Wheat")
        self.assertTrue(a["supported"]); self.assertEqual(a["matches"][0]["kb_id"], 0)
        self.assertTrue(any("CROP_OK:0" in line for line in a["matches"][0]["trace"]))

    def test_multiple_conditions_combine(self):
        a = RB.answer(question="yellow leaves", crop="Wheat", categories=["Nutrient Deficiency"])
        self.assertTrue(all(m["category"] == "Nutrient Deficiency" for m in a["matches"]))

    def test_crop_filter_blocks_other_crops(self):
        a = RB.answer(question="pink larvae inside bolls", crop="Wheat")
        self.assertNotIn(30, [m["kb_id"] for m in a["matches"]])

    def test_browse_returns_category_entries(self):
        ids = {m["kb_id"] for m in RB.answer(crop="Rice", categories=["Disease"])["matches"]}
        self.assertTrue({17, 18, 19, 20} <= ids)

    def test_unsupported_questions_rejected(self):
        for q in ("how much urea per acre for rice", "tell me a joke", "What is the price of wheat?", ""):
            a = RB.answer(question=q)
            self.assertFalse(a["supported"]); self.assertTrue(a["message"])

    def test_crop_missing_from_kb_says_so(self):
        a = RB.answer(question="brown spots on leaves", crop="Apple")
        self.assertFalse(a["supported"]); self.assertIn("does not contain enough information", a["message"])

    def test_forward_chaining_derives_outputs(self):
        facts, _ = RB.build_facts(question="orange powdery stripes", crop="Wheat")
        known, fired = RB.forward_chain(facts)
        self.assertTrue({"CAUSE:0", "ACTION:0", "PREVENT:0", "SOURCE:0"} <= known)

    def test_district_region_note(self):
        a = RB.answer(question="leaf curl whitefly sticky sooty mould", crop="Cotton", district="Lahore")
        self.assertTrue(a["supported"])

    def test_environment_rule(self):
        a = RB.answer(crop="Wheat", categories=["Disease"], env={"SANDY_SOIL": True})
        self.assertTrue(a["env_notes"])

    def test_low_water_fact_fires_rice_management_rules(self):
        a = RB.answer(question="district water conditions", categories=["Management"], env={"LOW_WATER": True})
        rice_notes = [n for n in a["env_notes"] if n["crop"] == "Rice"]
        self.assertTrue(rice_notes)
        self.assertTrue(any("alternate wetting" in n["action"].lower() for n in rice_notes))

    def test_evaluation_runs(self):
        s, rows, _ = evaluate_advisor(RB)
        self.assertGreaterEqual(s["unsupported_rejection_pct"], 80); self.assertGreaterEqual(s["top3_accuracy_pct"], 80)


class TestIntegration(unittest.TestCase):
    def kw(self, **o):
        base = dict(data=DATA, rule_base=RB, district="Faisalabad", season="Kharif", land_ha=20,
                    crops=["Rice", "Cotton", "Maize"], mins_ha={"Rice": 2, "Cotton": 2, "Maize": 2}, maxs_ha={"Rice": 15, "Cotton": 15, "Maize": 15})
        base.update(o); return base

    def test_end_to_end_plan_is_valid(self):
        r = plan_crops(**self.kw())
        self.assertTrue(r["ok"], r.get("errors"))
        self.assertTrue(all(v["passed"] for v in r["validation"]))
        self.assertLessEqual(r["total_allocated_ha"], 20 + 1e-6); self.assertGreaterEqual(r["total_allocated_ha"], 0.95 * 20 - 1e-6)
        self.assertAlmostEqual(r["total_allocated_ha"] + r["remaining_ha"], 20)
        ga = r["comparison"].set_index("Method")
        self.assertGreaterEqual(ga.loc["GA (optimised)", "Fitness"], ga.loc["Equal split", "Fitness"] - 1e-9)

    def test_infeasible_request_returns_message_not_crash(self):
        r = plan_crops(**self.kw(mins_ha={"Rice": 9, "Cotton": 9, "Maize": 9}))
        self.assertFalse(r["ok"]); self.assertTrue(r["errors"])

    def test_bad_inputs_do_not_crash(self):
        for kw in (dict(district="Narnia"), dict(land_ha=0), dict(crops=[]), dict(land_ha="abc"), dict(crops=["NoSuchCrop"])):
            r = plan_crops(**self.kw(**kw)); self.assertFalse(r["ok"]); self.assertTrue(r["errors"])

    def test_plan_reports_historical_stability(self):
        r = plan_crops(**self.kw())
        self.assertTrue(r["ok"], r.get("errors"))
        self.assertIn("Yield variability (CV %)", r["table"].columns)
        self.assertIn("Yield stability score", r["table"].columns)
        self.assertAlmostEqual(sum(r["settings"]["fitness_weights"].values()), 1.0)

    def test_profit_objective_uses_farmer_entered_assumptions(self):
        r = plan_crops(**self.kw(profit_weight=0.2, stability_weight=0.2,
                                 crop_prices={"Rice": 80000, "Cotton": 180000, "Maize": 70000},
                                 crop_costs={"Rice": 150000, "Cotton": 120000, "Maize": 90000}))
        self.assertTrue(r["ok"], r.get("errors"))
        self.assertTrue(r["table"]["Estimated net margin (PKR/ha)"].notna().all())
        self.assertAlmostEqual(r["settings"]["fitness_weights"]["profit"], 0.2)
        self.assertTrue(any("farmer-entered" in w for w in r["warnings"]))

    def test_profit_objective_rejects_missing_or_invalid_assumptions(self):
        missing = plan_crops(**self.kw(profit_weight=0.2, crop_prices={"Rice": 1}, crop_costs={"Rice": 1}))
        self.assertFalse(missing["ok"])
        invalid = plan_crops(**self.kw(profit_weight=0.2,
                                       crop_prices={"Rice": "bad", "Cotton": 1, "Maize": 1},
                                       crop_costs={"Rice": 1, "Cotton": 1, "Maize": 1}))
        self.assertFalse(invalid["ok"])
        self.assertTrue(invalid["errors"])

    def test_risk_assessment_distinguishes_known_and_unknown_risks(self):
        ref = pd.DataFrame({"n_years": [6, 6]}, index=["Rice", "Cotton"])
        stability = {
            "Rice": {"yield_cv": 0.1, "stability_score": 1.0, "stability_years": 6},
            "Cotton": {"yield_cv": 0.2, "stability_score": 0.9, "stability_years": 6},
        }
        context = {"soil_ph": 7.5, "rainfall_mm": 600, "water": "Low", "used_fallback_period": False}
        risk = build_risk_assessment(["Rice", "Cotton"], ref, stability, [1.1, 0.9], context)
        levels = risk.set_index("Crop")["Risk level"].to_dict()
        self.assertEqual(levels["Rice"], "High")
        self.assertEqual(levels["Cotton"], "Insufficient data to assess")
        self.assertTrue(risk["Suitability status"].str.startswith("Not assessed").all())

    def test_risk_assessment_marks_missing_environment_as_insufficient(self):
        ref = pd.DataFrame({"n_years": [3]}, index=["Wheat"])
        stability = {"Wheat": {"yield_cv": 0.1, "stability_score": 1.0, "stability_years": 3}}
        risk = build_risk_assessment(["Wheat"], ref, stability, [1.0], {}, None)
        self.assertEqual(risk.iloc[0]["Risk level"], "Insufficient data to assess")
        self.assertIn("missing", risk.iloc[0]["Risk explanation"].lower())

    def test_tehsil_and_farmer_field_inputs_reach_planner(self):
        tehsil = DATA["soil_tehsil"].loc[DATA["soil_tehsil"]["District"] == "Faisalabad", "Tehsil"].dropna().iloc[0]
        r = plan_crops(**self.kw(tehsil=tehsil, field_soil_ph=8.8, field_soil_type="Sand", water_level="Low"))
        self.assertTrue(r["ok"], r.get("errors"))
        self.assertEqual(r["context"]["tehsil"], tehsil)
        self.assertTrue(any("soil-sodicity" in w.lower() or "pH" in w for w in r["warnings"]))
        self.assertTrue(r["risk_assessment"]["Risk explanation"].str.contains("pH", case=False).any())

    def test_invalid_farmer_field_ph_returns_validation_error(self):
        r = plan_crops(**self.kw(field_soil_ph=15))
        self.assertFalse(r["ok"])
        self.assertIn("pH", r["errors"][0])

    def test_rotation_block_gives_zero(self):
        r = plan_crops(**self.kw(rotation_blocked=["Rice"], mins_ha={"Rice": 0, "Cotton": 2, "Maize": 2}))
        self.assertTrue(r["ok"]); self.assertEqual(float(r["table"].set_index("Crop").loc["Rice", "Allocation (ha)"]), 0.0)

    def test_strict_belt_blocks_crop_outside_belt(self):
        r = plan_crops(**self.kw(strict_belt=True, mins_ha={"Rice": 0, "Cotton": 0, "Maize": 2}, maxs_ha={"Rice": 15, "Cotton": 15, "Maize": 20}))
        self.assertTrue(r["ok"]); t = r["table"].set_index("Crop")
        self.assertEqual(float(t.loc["Cotton", "Allocation (ha)"]), 0.0)     # Faisalabad not in KB cotton belt

    def test_strict_belt_infeasible_is_explained(self):
        r = plan_crops(**self.kw(strict_belt=True))      # Rice+Cotton blocked, Maize max 15 ha < 95% of 20 ha
        self.assertFalse(r["ok"]); self.assertIn("No allocation satisfies", r["errors"][0])

    def test_low_water_triggers_kb_rule(self):
        r = plan_crops(**self.kw(water_level="Low"))
        self.assertTrue(any("Water warning" in w for w in r["warnings"]))

    def test_zero_land_after_rounding_and_one_crop(self):
        r = plan_crops(**self.kw(crops=["Rice"], mins_ha={"Rice": 0}, maxs_ha={"Rice": 20}))
        self.assertTrue(r["ok"]); self.assertAlmostEqual(r["total_allocated_ha"], 20, places=6)

    def test_ga_sensitivity_runs_multiple_seeds_and_weights(self):
        from evaluation.experiments import run_weight_sensitivity, sensitivity_summary
        runs = run_weight_sensitivity(DATA, max_scenarios=1, seeds=(3, 7),
                                      stability_weights=(0.0, 0.15), pop_size=10, generations=5)
        self.assertEqual(len(runs), 4)
        summary = sensitivity_summary(runs)
        self.assertIn("0.0", summary)
        self.assertIn("0.15", summary)
        self.assertEqual(summary["0.15"]["runs"], 2)



if __name__ == "__main__":
    unittest.main(verbosity=2)

class TestCombinedImprovementRegressions(unittest.TestCase):
    def test_wheat_areas_parser_accepts_descriptive_text_before_colon(self):
        kind, districts, crop = pp.parse_region(
            "Wheat areas, mainly northern & central Punjab: Lahore, Faisalabad",
            ["Lahore", "Faisalabad", "Multan"],
        )
        self.assertEqual(kind, "belt")
        self.assertEqual(crop, "Wheat")
        self.assertEqual(districts, {"Lahore", "Faisalabad"})

    def test_advisor_retrieves_prevention_and_general_crop_queries(self):
        prevention = RB.answer(question="How can I prevent wheat rust?", crop="Wheat")
        browsing = RB.answer(question="Tell me about rice diseases", crop="Rice")
        self.assertTrue(prevention["supported"])
        self.assertEqual(prevention["matches"][0]["kb_id"], 0)
        self.assertTrue(browsing["supported"])
        self.assertTrue(all(x["crop"] == "Rice" for x in browsing["matches"]))

    def test_experiment_scenario_selection_does_not_require_test_year_yields(self):
        from evaluation.experiments import scenarios
        rows = []
        crops = ["A", "B", "C", "D"]
        # Nine training years for every crop; in 2022 only crop A has a test yield.
        for year in range(2013, 2022):
            for crop in crops:
                rows.append({"District": "TestDistrict", "Year_Start": year, "Season": "Rabi",
                             "Crop": crop, "Valid": True, "Is_Aggregate": False,
                             "Yield_t_ha": 2.0, "Area_Harvested_ha": 10.0})
        rows.append({"District": "TestDistrict", "Year_Start": 2022, "Season": "Rabi",
                     "Crop": "A", "Valid": True, "Is_Aggregate": False,
                     "Yield_t_ha": 3.0, "Area_Harvested_ha": 10.0})
        # Provide a later year so all configured test years are traversed.
        for year in (2023, 2024):
            rows.append({"District": "TestDistrict", "Year_Start": year, "Season": "Rabi",
                         "Crop": "A", "Valid": True, "Is_Aggregate": False,
                         "Yield_t_ha": 3.0, "Area_Harvested_ha": 10.0})
        result = list(scenarios({"table": pd.DataFrame(rows), "districts": ["TestDistrict"]}))
        case = next(x for x in result if x["test_year"] == 2022 and x["season"] == "Rabi")
        self.assertFalse(case["skip"])
        self.assertEqual(set(case["crops"]), set(crops))
        self.assertFalse(case["heldout_complete"])
        self.assertEqual(set(case["actual"]), {"A"})
