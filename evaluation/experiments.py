"""Runs every experiment of the project and writes tables, charts and docs/results.md.     python -m evaluation.experiments

PLANNER DESIGN (v2). 36 districts x 2 seasons x 3 test years = 216 scenarios. For each scenario:
  * crops are chosen EX ANTE from the 9 training seasons only (4 largest crops with >= 5 valid training years) - never from test-year availability;
  * reference yields, performance index and suitability use the training window only;
  * the plan is scored with the ACTUAL yields of the test year (held-out). If a selected crop has no valid actual yield, the training reference
    yield is used for that crop (imputed, counted and reported); a complete-case table (no imputation) is reported alongside;
  * CSP-only baseline = BEST of N random feasible CSP solutions, N = the GA's number of fitness evaluations (equal search budget).
"""
import json
import random
import time
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

from utils.data_loader import load_all
from utils import calculations as calc, suitability as suit
from algorithms.csp import AllocationCSP
from algorithms.genetic_algorithm import GeneticAlgorithm
from algorithms.propositional_logic import KnowledgeRuleBase
from integration import build_problem, district_context, env_facts
from evaluation import baseline as bl
from evaluation.metrics import realised_production
from evaluation.advisory_eval import evaluate_advisor
from evaluation.advisory_eval_v2 import evaluate_v2
from evaluation.advisory_testset_v3 import CASES as V3

ROOT = Path(__file__).resolve().parent.parent
OUT, CH, DOCS = ROOT / "results" / "evaluation_results", ROOT / "results" / "charts", ROOT / "docs"
LAND, MIN_FRAC, MAX_FRAC, UTIL, N_CROPS, LAM = 50.0, 0.05, 0.60, 0.95, 4, 0.1
TEST_YEARS, WINDOW = (2022, 2023, 2024), 9
GREEN, GOLD, GREY, BROWN, SKY = "#2e7d32", "#f9a825", "#90a4ae", "#8d6e63", "#0288d1"
ORDER = ["Equal split", "Historical-share", "CSP best-of-N", "GA (alpha=0.5)", "GA (alpha=0.5, soft penalty)", "GA (production only, alpha=1)", "GA (index only, alpha=0)"]


def scenarios(data, rb):
    t = data["table"]
    for district in data["districts"]:
        for season in calc.SEASONS:
            for ty in TEST_YEARS:
                s0, s1 = ty - WINDOW, ty - 1
                cand = calc.candidate_crops(t, district, season, s0, s1, min_years=5).head(N_CROPS)       # ex-ante: training information only
                if len(cand) < N_CROPS:
                    yield {"skip": True}
                    continue
                crops = list(cand["Crop"])
                act = t[(t.District == district) & (t.Year_Start == ty) & t.Valid & ~t.Is_Aggregate & t.Crop.isin(crops)].set_index("Crop")["Yield_t_ha"].to_dict()
                yield {"skip": False, "district": district, "season": season, "test_year": ty, "crops": crops, "start": s0, "end": s1, "actual": act}


def prepare(data, rb, sc):
    t = data["table"]
    crops = sc["crops"]
    ref, _ = calc.reference_yields(t, sc["district"], crops, sc["start"], sc["end"], 3)
    if len(ref) < len(crops):
        return None
    pun = calc.punjab_reference_yields(t, crops, sc["start"], sc["end"])
    y = [float(ref.loc[c, "ref_yield"]) for c in crops]
    idx = [float(ref.loc[c, "ref_yield"] / pun[c]) for c in crops]
    shares = calc.historical_area_shares(t, sc["district"], crops, sc["start"], sc["end"])
    ctx = district_context(data, sc["district"], sc["start"], sc["end"])
    ass, _ = suit.assess(t, data["soil"], sc["district"], crops, sc["start"], sc["end"], ctx, rb, env_facts(ctx))
    pen = [float(ass.set_index("Crop").loc[c, "Penalty"]) for c in crops]
    prob = build_problem(crops, {c: MIN_FRAC * LAND for c in crops}, {c: MAX_FRAC * LAND for c in crops}, LAND, UTIL)
    actual = {c: sc["actual"].get(c, y[i]) for i, c in enumerate(crops)}
    n_imp = sum(c not in sc["actual"] for c in crops)
    return dict(crops=crops, y=y, idx=idx, shares=shares, pen=pen, prob=prob, actual=actual, n_imputed=n_imp, ass=ass)


def run_ga(prob, y, idx, alpha, seed, pen=None, lam=0.0, **kw):
    f = calc.make_fitness(y, idx, prob.step_ha, LAND, alpha, pen, lam)
    return GeneticAlgorithm(prob, f, seed=seed, **kw).run()


def run_planner(data, rb):
    rows, curves, divs, csp_ok, skipped = [], [], [], [], 0
    for k, sc in enumerate(scenarios(data, rb)):
        if sc["skip"]:
            skipped += 1
            continue
        P = prepare(data, rb, sc)
        if P is None:
            skipped += 1
            continue
        prob, crops, y, idx, pen = P["prob"], P["crops"], P["y"], P["idx"], P["pen"]
        csp = AllocationCSP(prob)
        if not csp.is_feasible():
            skipped += 1
            continue
        seed = 1000 + k
        fit_eval = calc.make_fitness(y, idx, prob.step_ha, LAND, 0.5)
        csp_ok.append({"Equal split (raw)": csp.satisfies(bl.equal_allocation_raw(prob)), "Historical-share (raw)": csp.satisfies(bl.historical_share_raw(prob, P["shares"]))})
        methods, runtime, gens = {"Equal split": bl.equal_allocation(prob, seed), "Historical-share": bl.historical_share_allocation(prob, P["shares"], seed)}, {}, {}
        ga5 = run_ga(prob, y, idx, 0.5, seed)
        rng = random.Random(seed)
        best, bf = None, -1e9                                   # CSP best-of-N: same number of evaluations as the GA
        t0 = time.perf_counter()
        for _ in range(ga5.evaluations):
            x = [v for v in csp.solve(rng=rng).values()] if False else None
            sol = csp.solve(rng=rng)
            xv = [sol[c] for c in crops]
            fv = fit_eval(xv)
            if fv > bf:
                best, bf = xv, fv
        methods["CSP best-of-N"], runtime["CSP best-of-N"] = best, time.perf_counter() - t0
        methods["GA (alpha=0.5)"], runtime["GA (alpha=0.5)"], gens["GA (alpha=0.5)"] = ga5.best, ga5.runtime_s, ga5.generations_run
        for name, a, lam in (("GA (alpha=0.5, soft penalty)", 0.5, LAM), ("GA (production only, alpha=1)", 1.0, 0.0), ("GA (index only, alpha=0)", 0.0, 0.0)):
            r = run_ga(prob, y, idx, a, seed, pen, lam)
            methods[name], runtime[name], gens[name] = r.best, r.runtime_s, r.generations_run
        curves.append(ga5.history["best"].to_numpy()); divs.append(ga5.history["diversity"].to_numpy())
        for name, x in methods.items():
            e = fit_eval.estimate(x)
            share_review = sum(xi * prob.step_ha / LAND for xi, p in zip(x, pen) if p > 0)
            rows.append({"district": sc["district"], "season": sc["season"], "test_year": sc["test_year"], "method": name, "crops": "|".join(crops),
                         "est_production_t": e["production_t"], "performance_index": e["performance_index"], "fitness_a05": e["fitness"],
                         "heldout_production_t": realised_production(prob, x, P["actual"]), "n_imputed": P["n_imputed"], "land_used_pct": 100 * sum(x) / prob.total_units,
                         "feasible": csp.satisfies(x), "share_nonsupported_pct": 100 * share_review, "runtime_s": runtime.get(name, np.nan),
                         "generations": gens.get(name, np.nan), "alloc_ha": json.dumps({c: round(v * prob.step_ha, 2) for c, v in zip(crops, x)})})
    return pd.DataFrame(rows), curves, divs, pd.DataFrame(csp_ok), skipped


def summarise(df, csp_ok, label):
    key = ["district", "season", "test_year"]
    piv = lambda col: df.pivot_table(index=key, columns="method", values=col)
    est, held, perf, fit, shr = piv("est_production_t"), piv("heldout_production_t"), piv("performance_index"), piv("fitness_a05"), piv("share_nonsupported_pct")
    ms = [m for m in ORDER if m in est.columns]
    summ = pd.DataFrame({"mean_est_production_t": est[ms].mean(), "mean_heldout_production_t": held[ms].mean(), "mean_performance_index": perf[ms].mean(),
                         "mean_fitness_a05": fit[ms].mean(), "land_in_nonsupported_crops_pct": shr[ms].mean(),
                         "heldout_vs_equal_pct": [100 * (held[m] / held["Equal split"] - 1).mean() for m in ms],
                         "heldout_vs_histshare_pct": [100 * (held[m] / held["Historical-share"] - 1).mean() for m in ms],
                         "heldout_vs_cspbest_pct": [100 * (held[m] / held["CSP best-of-N"] - 1).mean() for m in ms],
                         "feasible_pct": [100 * df[df.method == m]["feasible"].mean() for m in ms]}, index=ms)
    tests = {}
    for m in ("GA (alpha=0.5)", "GA (production only, alpha=1)"):
        for b in ("Equal split", "Historical-share", "CSP best-of-N"):
            d = (held[m] - held[b]).dropna()
            w = stats.wilcoxon(d) if (d != 0).any() else None
            tests[f"{m} vs {b}"] = {"n": int(len(d)), "mean_diff_t": float(d.mean()), "wins_pct": float(100 * (d > 0).mean()), "ties_pct": float(100 * (d == 0).mean()),
                                    "wilcoxon_p": float(w.pvalue) if w else None}
    by_year = {}
    for ty in TEST_YEARS:
        h = held[held.index.get_level_values("test_year") == ty]
        by_year[str(ty)] = {b: float(100 * (h["GA (alpha=0.5)"] / h[b] - 1).mean()) for b in ("Equal split", "Historical-share", "CSP best-of-N")}
    return summ, tests, by_year, held


def sensitivity_and_stability(data, rb):
    out = {"alpha": [], "lambda": [], "stability": {}}
    scs = [sc for sc in scenarios(data, rb) if not sc["skip"]]
    sub = scs[::3]
    for a in (0.0, 0.25, 0.5, 0.75, 1.0):
        hp, pi = [], []
        for k, sc in enumerate(sub):
            P = prepare(data, rb, sc)
            if P is None:
                continue
            r = run_ga(P["prob"], P["y"], P["idx"], a, 7 + k)
            hp.append(realised_production(P["prob"], r.best, P["actual"])); pi.append(calc.make_fitness(P["y"], P["idx"], P["prob"].step_ha, LAND, 0.5).estimate(r.best)["performance_index"])
        out["alpha"].append({"alpha": a, "mean_heldout_production_t": float(np.mean(hp)), "mean_performance_index": float(np.mean(pi)), "n": len(hp)})
    for lam in (0.0, 0.1, 0.2, 0.4):
        hp, sh = [], []
        for k, sc in enumerate(sub):
            P = prepare(data, rb, sc)
            if P is None:
                continue
            r = run_ga(P["prob"], P["y"], P["idx"], 0.5, 7 + k, P["pen"], lam)
            hp.append(realised_production(P["prob"], r.best, P["actual"])); sh.append(100 * sum(x * P["prob"].step_ha / LAND for x, p in zip(r.best, P["pen"]) if p > 0))
        out["lambda"].append({"lambda": lam, "mean_heldout_production_t": float(np.mean(hp)), "land_in_nonsupported_crops_pct": float(np.mean(sh)), "n": len(hp)})
    cvs, sds, same = [], [], []
    for sc in scs[::9][:24]:
        P = prepare(data, rb, sc)
        if P is None:
            continue
        fits, allocs = [], []
        for seed in range(10):
            r = run_ga(P["prob"], P["y"], P["idx"], 0.5, seed)
            fits.append(r.best_fitness); allocs.append(r.best)
        A = np.array(allocs) * P["prob"].step_ha
        cvs.append(np.std(fits) / np.mean(fits)); sds.append(A.std(axis=0).max()); same.append(len({tuple(a) for a in allocs}) == 1)
    out["stability"] = {"n_scenarios": len(cvs), "seeds": 10, "mean_fitness_cv": float(np.mean(cvs)), "mean_max_allocation_sd_ha": float(np.mean(sds)), "identical_solution_all_seeds_pct": float(100 * np.mean(same))}
    return out


def charts(summ, held, curves, divs, df, adv, sens):
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
    show = ["Equal split", "Historical-share", "CSP best-of-N", "GA (alpha=0.5)", "GA (alpha=0.5, soft penalty)", "GA (production only, alpha=1)"]
    lab = ["Equal", "Hist.\nshare", "CSP\nbest-of-N", "GA\nα=0.5", "GA +\npenalty", "GA\nα=1"]
    cols = [GREY, BROWN, "#bcaaa4", GREEN, SKY, GOLD]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for a, col, title in ((ax[0], "mean_est_production_t", "Estimated production (reference yields)"), (ax[1], "mean_heldout_production_t", "Held-out production (actual yield of test year)")):
        a.bar(range(len(show)), summ.loc[show, col], color=cols); a.set_xticks(range(len(show))); a.set_xticklabels(lab); a.set_title(title); a.set_ylabel("tonnes per 50 ha plan")
    fig.tight_layout(); fig.savefig(CH / "01_production_by_method.png", dpi=150); plt.close(fig)
    L = max(len(c) for c in curves)
    pad = lambda arr: np.array([np.pad(c, (0, L - len(c)), mode="edge") for c in arr])
    M, D = pad(curves), pad(divs)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    ax[0].plot(range(1, L + 1), M.mean(0), color=GREEN, lw=2); ax[0].fill_between(range(1, L + 1), np.percentile(M, 10, 0), np.percentile(M, 90, 0), color=GREEN, alpha=.2)
    ax[0].set_title("Best fitness (mean, 10-90th pct)"); ax[0].set_xlabel("generation")
    ax[1].plot(range(1, L + 1), D.mean(0), color=SKY, lw=2); ax[1].set_title("Population diversity"); ax[1].set_xlabel("generation")
    fig.tight_layout(); fig.savefig(CH / "02_ga_convergence.png", dpi=150); plt.close(fig)
    fig, ax = plt.subplots(figsize=(7.5, 4))
    ms = ["GA (alpha=0.5)", "GA (alpha=0.5, soft penalty)", "CSP best-of-N", "Equal split"]
    ax.boxplot([100 * (held[m] / held["Historical-share"] - 1).dropna() for m in ms], tick_labels=["GA α=0.5", "GA + penalty", "CSP best-of-N", "Equal"], showfliers=False, patch_artist=True, boxprops=dict(facecolor="#c8e6c9"), medianprops=dict(color="black"))
    ax.axhline(0, color="k", lw=.8); ax.set_ylabel("held-out production vs historical-share (%)"); fig.tight_layout(); fig.savefig(CH / "03_heldout_vs_baseline.png", dpi=150); plt.close(fig)
    g = df[df.method == "GA (alpha=0.5)"]
    fig, ax = plt.subplots(figsize=(6, 3.8)); ax.hist(g["runtime_s"] * 1000, bins=25, color=GREEN); ax.set_xlabel("GA runtime per plan (ms)"); ax.set_ylabel("scenarios"); fig.tight_layout(); fig.savefig(CH / "04_runtime.png", dpi=150); plt.close(fig)
    names = ["Top-1", "Top-3", "Behaviour\n(clarify/refuse)"]
    sets = [("v2 old engine", adv["v2_old"], GREY), ("v2 new engine*", adv["v2_new"], SKY), ("v3 held-out (once)", adv["v3"], GREEN)]
    fig, ax = plt.subplots(figsize=(8.5, 4)); w = 0.26
    for i, (n, s, c) in enumerate(sets):
        vals = [s["top1_pct"], s["top3_pct"], s["behaviour_pct"]]
        ax.bar([k + i * w for k in range(3)], vals, width=w, color=c, label=n)
        for k, v in enumerate(vals): ax.text(k + i * w, v + 1, f"{v:.0f}", ha="center", fontsize=8)
    ax.set_xticks([k + w for k in range(3)]); ax.set_xticklabels(names); ax.set_ylim(0, 112); ax.set_ylabel("%"); ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.set_title("Advisor evaluation (*v2 was used during design: optimistic)"); fig.tight_layout(); fig.savefig(CH / "05_advisory_metrics.png", dpi=150); plt.close(fig)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    ax[0].plot([r["alpha"] for r in sens["alpha"]], [r["mean_heldout_production_t"] for r in sens["alpha"]], "o-", color=GREEN); ax[0].set_xlabel("production weight α"); ax[0].set_ylabel("held-out production (t)"); ax[0].set_title("Sensitivity to α")
    ax[1].plot([r["lambda"] for r in sens["lambda"]], [r["land_in_nonsupported_crops_pct"] for r in sens["lambda"]], "o-", color=SKY); ax[1].set_xlabel("penalty weight λ"); ax[1].set_ylabel("% land in non-'Supported' crops"); ax[1].set_title("Sensitivity to λ")
    fig.tight_layout(); fig.savefig(CH / "06_sensitivity.png", dpi=150); plt.close(fig)


def write_results_md(summ, summ_cc, tests, by_year, extra, adv, sens, n_all, n_cc):
    f = lambda x, n=1: f"{x:,.{n}f}"
    def table(s):
        return "\n".join(f"| {m} | {f(r.mean_est_production_t, 0)} | {f(r.mean_heldout_production_t, 0)} | {r.mean_performance_index:.3f} | {r.land_in_nonsupported_crops_pct:.1f} | {f(r.heldout_vs_equal_pct)} | {f(r.heldout_vs_cspbest_pct)} | {f(r.feasible_pct, 0)} |" for m, r in s.iterrows())
    hdr = "| Method | Est. prod. (t) | Held-out prod. (t) | Perf. index | % land in non-Supported crops | Held-out vs equal (%) | Held-out vs CSP best-of-N (%) | Feasible (%) |\n|---|---|---|---|---|---|---|---|"
    tt = "\n".join(f"| {k} | {v['n']} | {f(v['mean_diff_t'], 0)} | {f(v['wins_pct'])} | {v['wilcoxon_p']:.1e} |" for k, v in tests.items())
    a, b, c = adv["v2_old"], adv["v2_new"], adv["v3"]
    md = f"""# Experimental results (generated by `python -m evaluation.experiments`)

## 1. Crop planner (v2 design)
{n_all} scenarios (36 districts x 2 seasons x 3 test years). Crops are chosen from the 9 training seasons only (ex ante). Plans are scored with the actual yields of the test year;
where a selected crop has no valid actual yield the training reference yield is used (imputed): {extra['scenarios_with_imputation']} scenarios contain at least one imputed crop
({extra['crop_slots_imputed']} of {extra['crop_slots_total']} crop slots). {n_cc} scenarios are complete cases (no imputation). The CSP baseline is the best of N random feasible
CSP solutions with N equal to the GA's evaluation count.

### All scenarios (imputed where needed)
{hdr}
{table(summ)}

### Complete cases only (n = {n_cc}, no imputation)
{hdr}
{table(summ_cc)}

### Paired tests on held-out production (all scenarios)
| Comparison | n | Mean difference (t) | Better in (%) | Wilcoxon p |
|---|---|---|---|---|
{tt}

By test year, GA (alpha=0.5) vs equal / historical-share / CSP best-of-N (mean % difference): {json.dumps({k: {b2: round(v2, 1) for b2, v2 in v.items()} for k, v in by_year.items()})}

### Stability and sensitivity
* Stability ({sens['stability']['n_scenarios']} scenarios x {sens['stability']['seeds']} seeds): mean CV of best fitness {sens['stability']['mean_fitness_cv']:.4f}; mean max allocation SD {sens['stability']['mean_max_allocation_sd_ha']:.2f} ha; identical best allocation for all seeds in {sens['stability']['identical_solution_all_seeds_pct']:.0f}% of scenarios.
* alpha sweep: {json.dumps([{k: round(v, 3) for k, v in r.items()} for r in sens['alpha']])}
* lambda sweep: {json.dumps([{k: round(v, 3) for k, v in r.items()} for r in sens['lambda']])}
* GA runtime: mean {extra['ga_mean_runtime_s']*1000:.0f} ms (max {extra['ga_max_runtime_s']*1000:.0f} ms), mean {extra['ga_mean_generations']:.0f} generations.
* Raw (unrepaired) baseline constraint satisfaction: {json.dumps({k: round(v, 1) for k, v in extra['raw_baseline_constraint_satisfaction_pct'].items()})}

## 2. Advisor
| Test set | n answer cases | Top-1 | Top-3 | Behaviour (clarify / refuse / limit) |
|---|---|---|---|---|
| v2, OLD engine (recorded before the rebuild) | {a['n_answer']} | {a['top1_pct']:.1f}% | {a['top3_pct']:.1f}% | {a['behaviour_pct']:.1f}% |
| v2, NEW engine (used during design: optimistic) | {b['n_answer']} | {b['top1_pct']:.1f}% | {b['top3_pct']:.1f}% | {b['behaviour_pct']:.1f}% |
| **v3, NEW engine, evaluated once (held-out)** | {c['n_answer']} | **{c['top1_pct']:.1f}%** | **{c['top3_pct']:.1f}%** | **{c['behaviour_pct']:.1f}%** |

v1 regression set (original 28 + 4 + 10 + 10 questions): top-1 {adv['v1']['top1_accuracy_pct']:.0f}%, top-3 {adv['v1']['top3_accuracy_pct']:.0f}%, farmer-style top-3 {adv['v1']['hard_top3_pct']:.0f}%, unsupported handled {adv['v1']['unsupported_rejection_pct']:.0f}%.
Test sets were written by the authors from the knowledge base (small; no external annotators); ground truth = the KB entries a reader would use.
"""
    (DOCS / "results.md").write_text(md)


def main():
    OUT.mkdir(parents=True, exist_ok=True); CH.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    data = load_all()
    rb = KnowledgeRuleBase(data["kb"], data["table"].Crop.unique())
    s1, _, _ = evaluate_advisor(rb)
    s2, rows2 = evaluate_v2(rb)
    s3, rows3 = evaluate_v2(rb, V3)
    adv = {"v1": s1, "v2_old": json.load(open(OUT / "advisory_v2_old_engine.json")), "v2_new": s2, "v3": s3}
    (OUT / "advisory_summary.json").write_text(json.dumps(adv, indent=2))
    pd.DataFrame(rows2 + rows3).to_csv(OUT / "advisory_v2_v3_cases.csv", index=False)
    df, curves, divs, csp_ok, skipped = run_planner(data, rb)
    df.to_csv(OUT / "planner_scenarios.csv", index=False)
    summ, tests, by_year, held = summarise(df, csp_ok, "all")
    cc = df[df.n_imputed == 0]
    summ_cc, tests_cc, _, _ = summarise(cc, csp_ok, "cc")
    summ.round(4).to_csv(OUT / "planner_summary.csv"); summ_cc.round(4).to_csv(OUT / "planner_complete_case.csv")
    g = df[df.method == "GA (alpha=0.5)"]
    n_all = int(len(g)); n_cc = int((g.n_imputed == 0).sum())
    extra = {"n_scenarios": n_all, "scenarios_skipped": skipped, "scenarios_with_imputation": n_all - n_cc, "crop_slots_imputed": int(g.n_imputed.sum()), "crop_slots_total": n_all * N_CROPS,
             "ga_mean_runtime_s": float(g.runtime_s.mean()), "ga_max_runtime_s": float(g.runtime_s.max()), "ga_mean_generations": float(g.generations.mean()),
             "raw_baseline_constraint_satisfaction_pct": {c: float(100 * csp_ok[c].mean()) for c in csp_ok.columns}}
    sens = sensitivity_and_stability(data, rb)
    (OUT / "planner_tests.json").write_text(json.dumps({"tests_all": tests, "tests_complete_case": tests_cc, "by_year": by_year, "extra": extra, "sensitivity": sens}, indent=2))
    charts(summ, held, curves, divs, df, adv, sens)
    write_results_md(summ, summ_cc, tests, by_year, extra, adv, sens, n_all, n_cc)
    print(summ.round(2).to_string()); print(json.dumps(tests, indent=1)); print(json.dumps(by_year)); print(json.dumps(extra, indent=1)); print(json.dumps(sens, indent=1))
    print("v3:", {k: round(v, 1) for k, v in s3.items() if k not in ('by_type',)}); print(f"done in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
