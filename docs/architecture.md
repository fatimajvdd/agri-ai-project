# Architecture

![architecture](architecture.png)

**Pipeline (`integration.plan_crops`)**

1. `utils/data_loader.py` loads the three CSV files; `utils/preprocessing.py` filters Punjab, standardises names, removes placeholder crops,
   collapses estimated tehsil rows to **district** level and flags implausible yields.
2. `algorithms/propositional_logic.py` compiles the knowledge base into Horn clauses. Its outputs reach the planner in three ways:
   (a) **crop-belt facts** (`Cotton belt: ...`) become a CSP *blocked-crop* constraint in strict-belt mode, or a visible warning otherwise;
   (b) the **rice water-use rules** fire when the farmer reports low water/irrigation or the selected environmental context reports low water, and add planner warnings citing the KB entries;
   (c) after planning, the same rule base returns disease/pest guidance for the crops that received land.
3. Historical data gives reference yields, the yield-performance index, historical area shares (baseline), and yield-stability scores from district-year coefficient of variation.
4. `algorithms/csp.py` builds the feasible region (variables, domains, constraints), supplies randomised feasible solutions to seed the GA's
   initial population, repairs offspring, and **validates the final answer**.
5. `algorithms/genetic_algorithm.py` searches inside the feasible region.
6. The integration layer creates a per-crop risk screen from supported signals: low-water Rice KB warning, pH > 8.5 knowledge-base signal, relative yield variability, yield-history coverage and missing/fallback environmental context. It labels crop suitability as not assessed when verified crop tolerance data is absent.
7. `views/` displays allocations, objective weights, risk/suitability status, evidence-based explanations, comparisons and constraint validation.

**Why pest/disease rules do not restrict land allocation.** The KB's disease and pest entries describe symptoms and treatments, not conditions
under which a crop may not be planted, so using them as planning constraints would be invented. Only region (belt) and water-use entries are
legitimate planning inputs, and those are the ones wired in.

**Granularity.** Crop-yield analytics and land planning are at **district** level because the tehsil rows in the historical crop file are estimated splits of district totals. Environmental context can optionally be narrowed to a tehsil using the separate soil/environment file, but this is still not a field-level measurement.


## Updated integration and evidence-handling notes

- The Agricultural Advisor indexes symptoms, causes, relevant conditions, recommended actions, prevention, growth stage, region and category. Query synonyms expand retrieval but do not create new agricultural facts. Optional farmer context (tehsil, field pH/texture, water and irrigation) is converted into explicit environmental propositions for forward chaining.
- Crop-belt entries are regional evidence, not proof of unsuitability outside listed districts. Strict exclusion remains an explicit user-selected option.
- District/tehsil soil/environment summaries expose observation counts, ranges and period fallback information. Farmer-entered field pH/texture can take precedence for logic flags; environmental summaries are not field-level measurements.
- Crop suitability thresholds and water-demand constraints must only be enabled after crop-specific values and sources are verified. No agronomic thresholds are invented by the code.
- The planner's risk labels are screening flags, not confirmed agronomic diagnoses. Low means no configured flag was detected in the available data, not guaranteed low risk.
- The GA uses historical yield variability (CV) as a stability objective. An optional net-margin objective is available only with farmer-entered price and variable-cost assumptions; it is not benchmarked as verified profit.
- Planner experiment crop sets are selected from training years only. Held-out production is reported only for scenarios where actual test-year yields exist for every selected crop; incomplete coverage is recorded rather than selecting crops based on test outcomes.
- The CSP baseline uses the best of 80 random feasible allocations, matching the GA's default initial population size. This is a best-of-N baseline, not a claim of equal total computational effort across all GA generations.
- A separate sensitivity experiment evaluates three stability weights (0, 0.15, 0.30) over 12 spaced scenarios and three random seeds per weight. It is a targeted robustness check, not an exhaustive hyperparameter search.
