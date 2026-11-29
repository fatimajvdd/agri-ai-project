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
from integration import plan_crops, build_problem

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
        for q in ("tell me a joke", "What is the price of wheat?", ""):
            a = RB.answer(question=q)
            self.assertFalse(a["supported"]); self.assertTrue(a["message"])
        a = RB.answer(question="how much urea per acre for rice")        # dose questions: general guidance + explicit limitation, never an invented dose
        self.assertTrue(any("dose" in l for l in a["limitations"]))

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

    def test_wheat_belt_is_parsed_and_belts_are_information_only(self):
        self.assertIn("Wheat", DATA["belts"]); self.assertIn("Sialkot", DATA["belts"]["Wheat"])

    def test_intents_synonyms_spelling(self):
        self.assertIn("prevention", RB.answer(question="How can I prevent rust in wheat?")["intents"])
        self.assertIn(78, [m["kb_id"] for m in RB.answer(question="my tomatoes have rotten bottoms")["matches"]])
        self.assertIn(45, [m["kb_id"] for m in RB.answer(question="worms eating my maize leaves")["matches"]])
        self.assertIn(0, [m["kb_id"] for m in RB.answer(question="yelow stripes on wheat leafs")["matches"]])

    def test_questions_without_keywords_still_get_retrieval(self):
        self.assertIn(16, [m["kb_id"] for m in RB.answer(question="What precautions should farmers take during wheat cultivation?")["matches"]])
        self.assertIn(63, [m["kb_id"] for m in RB.answer(question="What is the treatment for powdery mildew in mango?")["matches"]])

    def test_ambiguous_questions_ask_for_details(self):
        for q in ("my crop is not doing well", "leaves are yellow", "what disease is this"):
            a = RB.answer(question=q)
            self.assertTrue(a["follow_ups"]); self.assertNotEqual(a["confidence"], "Strong")

    def test_structured_response_fields(self):
        a = RB.answer(question="How can I prevent rust in wheat?")
        for k in ("direct_answer", "limitations", "follow_ups", "context_used", "confidence", "matches"):
            self.assertIn(k, a)
        self.assertTrue(a["direct_answer"].startswith("Prevention"))

    def test_environment_conclusions_for_planner(self):
        hits = RB.env_conclusions("Rice", {"LOW_WATER": True})
        self.assertIn(27, [h["kb_id"] for h in hits])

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

    def test_rotation_block_gives_zero(self):
        r = plan_crops(**self.kw(rotation_blocked=["Rice"], mins_ha={"Rice": 0, "Cotton": 2, "Maize": 2}))
        self.assertTrue(r["ok"]); self.assertEqual(float(r["table"].set_index("Crop").loc["Rice", "Allocation (ha)"]), 0.0)

    def test_crop_outside_kb_main_districts_is_not_excluded(self):
        # the KB list of main growing districts is information only: it must never remove a crop that is grown in the data
        r = plan_crops(**self.kw(mins_ha={"Rice": 2, "Cotton": 2, "Maize": 2}))
        self.assertTrue(r["ok"]); self.assertTrue((r["table"]["Allocation (ha)"] > 0).all())
        self.assertTrue(any("information only" in n for n in r["kb_notes"]))

    def test_exclude_review_is_a_hard_option_and_infeasibility_is_explained(self):
        r = plan_crops(**self.kw(rotation_blocked=["Rice", "Cotton"], mins_ha={"Rice": 0, "Cotton": 0, "Maize": 2}, maxs_ha={"Rice": 15, "Cotton": 15, "Maize": 15}))
        self.assertFalse(r["ok"]); self.assertIn("No allocation satisfies", r["errors"][0])

    def test_season_incompatible_crop_is_excluded(self):
        r = plan_crops(**self.kw(crops=["Rice", "Wheat"], mins_ha={"Rice": 0, "Wheat": 0}, maxs_ha={"Rice": 20, "Wheat": 20}))
        self.assertTrue(r["ok"]); self.assertEqual(list(r["table"]["Crop"]), ["Rice"]); self.assertTrue(any("not compatible" in w for w in r["warnings"]))

    def test_suitability_and_risk_are_reported_for_every_crop(self):
        r = plan_crops(**self.kw())
        self.assertEqual(set(r["assessment"]["Suitability"]) <= {"Supported", "Conditional", "Needs review", "Insufficient data"}, True)
        self.assertEqual(set(r["assessment"]["Risk"]) <= {"Low", "Moderate", "High", "Insufficient data"}, True)
        self.assertEqual(set(r["explanations"]), set(r["table"]["Crop"])); self.assertTrue(r["data_limitations"])

    def test_environment_facts_reach_the_logic_and_the_plan(self):
        r = plan_crops(**self.kw(water_level="Low"))
        self.assertTrue(r["settings"]["env_facts"]["LOW_WATER"])
        self.assertTrue(any("Environment rule fired" in w for w in r["warnings"]))

    def test_farmer_overrides_and_missing_environment(self):
        r = plan_crops(**self.kw(soil_overrides={"soil_ph": 9.0, "soil_type": "Loam"}))
        self.assertEqual(r["context"]["source"]["soil_ph"], "farmer-reported"); self.assertTrue(r["settings"]["env_facts"]["HIGH_PH"])

    def test_soft_penalty_changes_fitness_not_feasibility(self):
        a = plan_crops(**self.kw(penalty_weight=0.0)); b = plan_crops(**self.kw(penalty_weight=0.4))
        self.assertTrue(a["ok"] and b["ok"]); self.assertTrue(all(v["passed"] for v in b["validation"]))

    def test_low_water_triggers_kb_rule(self):
        r = plan_crops(**self.kw(water_level="Low"))
        self.assertTrue(any("KB entry 27, Rice" in w for w in r["warnings"]))

    def test_zero_land_after_rounding_and_one_crop(self):
        r = plan_crops(**self.kw(crops=["Rice"], mins_ha={"Rice": 0}, maxs_ha={"Rice": 20}))
        self.assertTrue(r["ok"]); self.assertAlmostEqual(r["total_allocated_ha"], 20, places=6)


if __name__ == "__main__":
    unittest.main(verbosity=2)
