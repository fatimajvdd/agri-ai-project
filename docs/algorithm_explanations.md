# Algorithms in simple language

All three come from the permitted course list. Pandas/NumPy statistics are supporting tools, not AI algorithms.

## 1. Propositional Logic (Constraint & Reasoning category) - `algorithms/propositional_logic.py`
* **Atomic propositions:** `CROP:Wheat`, `SYM:stripe` (stemmed word the user wrote), `CAT:Disease`, `STAGE:tiller`, `DIST:Attock`, `ENV:SANDY_SOIL`.
* **Rules (Horn clauses) compiled from every KB row `i`:**
  `CROP_OK:i AND SYM:k => HIT:i` (one per keyword k of the row), `CROP_OK:i AND CAT:c AND MODE:BROWSE => HIT:i`,
  `HIT:i AND CAT_OK:i AND STAGE_OK:i => CAUSE:i`, `CAUSE:i => ACTION:i, PREVENT:i, SOURCE:i`, `DIST:d => REGION_MATCH:i`.
  Environmental clauses also connect `ENV:HIGH_PH` / `ENV:SANDY_SOIL` to all-crop soil-problem entries and `ENV:LOW_WATER` to Rice management entries whose stored conditions mention canal shortage or declining groundwater. 7,496 clauses in the current dataset (the exact count is shown by the running app).
* **Inference:** forward chaining (repeated modus ponens) until no new proposition is derived. The rules that fired are shown to the user.
* **Evidence rule:** a symptom-based conclusion is accepted if the matched keywords carry enough information (IDF weight: total >= 2.0 with >= 2 words, or one word >= 3.0).
  Thresholds were set before testing. Category browsing needs no symptom words.
* **Refusals:** dose/price/weather/finance questions, or too little evidence, return "the knowledge base does not contain enough information".
  Everything shown is copied from KB rows; nothing is generated.

## 2. CSP (Constraint & Reasoning category) - `algorithms/csp.py`
* **Variables:** land units per selected crop (1 unit = land / 100). **Domains:** `{min_c..max_c}` (`{0}` if blocked).
* **Constraints:** total <= land; total >= required utilisation; per-crop min/max; optional <= K crops; blocked crops = 0; non-negative.
* **Search:** backtracking, *minimum-remaining-values* variable ordering, **forward checking** (after each assignment, remove values from the other
  domains that can no longer satisfy the sum/count constraints). Empty domain -> backtrack. `diagnose()` explains infeasible requests.
* **Roles:** (i) is the request feasible? (ii) random candidates are projected through CSP repair and explicitly validated to seed the GA; backtracking is the fallback if repair sampling fails, (iii) repair operator for offspring, (iv) final validation.

## 3. Genetic Algorithm (Optimisation category) - `algorithms/genetic_algorithm.py`
* **Chromosome:** `[x_1..x_n]` land units per crop. **Initial population:** 80 CSP solutions.
* **Multi-objective fitness** (in [0,1]): the remaining objective share is split between normalised production and yield-performance using `a` (default 0.5). Two optional objectives are added: (i) historical yield stability, scored from `CV = sample SD / mean` across valid district-year yields and transformed to `1/(1+CV)`; (ii) estimated net margin per hectare, calculated as `historical reference yield × farmer-entered price per tonne − farmer-entered variable cost per hectare`. The default planner gives stability weight 0.15 and profit weight 0. Profit weight is enabled only when the farmer supplies both price and cost for every crop. All objective weights sum to 1. Stability is historical consistency, not a climate-risk forecast; profit is an estimate based on user assumptions, not a market quote or guarantee.
* **Selection:** tournament (k=3). **Crossover:** uniform or arithmetic blend (p=0.9). **Mutation:** transfer land between two crops (keeps the total) or reset a gene.
  **Repair:** clamp to bounds, then fix the total. **Elitism:** 2. **Stop:** 150 generations or 30 without improvement.

## Baselines and metrics
Equal split; historical-share (mean past area share of the selected crops); CSP-only (best of 80 random feasible plans); GA variants (alpha = 0, 0.5, 1) at a fixed stability weight of 0.15. A separate sensitivity run varies the stability weight across 0, 0.15 and 0.30 over three random seeds.
Metrics: estimated production, held-out production (actual yield of the test year), performance index, historical yield-stability index, fitness, % improvement,
constraint-satisfaction rate (CSP check), land utilisation, runtime, convergence; Wilcoxon signed-rank test for paired comparisons.
Advisory: top-1/top-3 accuracy, rule-activation accuracy, coverage, browse recall, unsupported-question rejection rate.
