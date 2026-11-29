# Algorithms in simple language (v2)

## 1. Propositional Logic - advisor (`algorithms/propositional_logic.py`)
1. **Understand** the question: detect the intent (cause, prevention, treatment, general practice, environment, dose), the crop (with spelling repair for long crop names) and the terms;
   everyday words are mapped to KB terms through an alias table (worm = larva, rotten bottom = blossom end rot). Aliases are language only, not agronomic facts.
2. **Facts**: CROP:Wheat, SYM:stripe, CAT:Disease, STAGE:..., DIST:..., ENV:LOW_WATER (from the soil/climate file).
3. **Rules** (about 6,100 Horn clauses from the 124 KB entries): CROP_OK AND SYM:k => HIT (one clause per term of EVERY field: symptoms, cause, conditions, action, prevention, stage);
   HIT AND CAT_OK AND STAGE_OK => CAUSE => ACTION, PREVENT, SOURCE; ENV facts AND CROP_OK => ENVHIT.
4. **Inference**: forward chaining to a fixpoint; the fired rules are shown to the user.
5. **Ranking**: each derived entry is scored by IDF-weighted term matches, weighted by field and intent (a prevention question weights the Prevention field most).
   Confidence: Strong (>= 2 distinct matched terms with enough information, or one very specific term), Partial, General (category browsing) or Low.
6. **Answer**: a direct answer copied from the best entry, supporting entries with sources, limitations ("possible, not confirmed"; "no dose rates in the KB"),
   follow-up questions when the crop or detail is missing, and what context was used or missing.
Unsupported: prices, weather, finance, equipment, and crops absent from the KB (the system says so).

## 2. CSP - hard constraints (`algorithms/csp.py`)
Variables: land units per crop. Domains: min..max. Hard constraints: total <= land, >= required utilisation, per-crop limits, rotation / exclusion (x = 0), optional <= K crops,
crop-season compatibility (checked before the CSP). Backtracking + minimum-remaining-values + forward checking. Role: feasibility, GA seeding, repair, independent validation.

## 3. Genetic Algorithm - optimisation (`algorithms/genetic_algorithm.py`)
Chromosome: land units per crop; population of 80 CSP solutions; tournament selection; uniform/arithmetic crossover; transfer mutation; repair; 2 elites; stop at 150 generations or 30 without gain.
Fitness: F = a*P/Pmax + (1-a)*I/Imax - lam*S, where P = production (t), I = yield-performance index, S = land-weighted soft suitability penalty (0 Supported, 0.5 Conditional or Insufficient data, 1 Needs review).
Hard constraints can never be violated; soft penalties only change the ranking. The history records best, mean, worst fitness and population diversity.

## 4. Suitability and risk (`utils/suitability.py`) - supporting statistics, not an AI algorithm
Suitability = is the district more extreme than every OTHER district that grows the crop (pH, rainfall, temperature), and do enough other growing districts share its soil / water class?
Risk = worst of: data coverage, yield variability (CV vs other districts), environment flags, KB rules fired by environment facts, rotation advice. No agronomic tolerance thresholds are invented.

## Baselines and metrics
Equal split; historical share; CSP best-of-N (same evaluation budget as the GA); GA variants (alpha 0, 0.5, 1; with soft penalty). Metrics: estimated and held-out production, performance index,
fitness, % land in non-Supported crops, constraint satisfaction, utilisation, runtime, diversity, seed stability, alpha / lambda sensitivity, Wilcoxon signed-rank test.
Advisor: top-1 / top-3 accuracy, completeness, clarify / refuse / limit behaviour on three author-written test sets (v1 regression, v2 design, v3 held-out).
