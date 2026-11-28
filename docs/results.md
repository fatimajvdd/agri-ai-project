# Experimental results (current code)

Reproduce with `python -m evaluation.experiments`. The generated CSV/JSON files are in
`results/evaluation_results/`; charts are in `results/charts/`.

## 1. Crop planner

**Setup.** 36 Punjab districts × 2 seasons (Kharif, Rabi) × 3 test years (2022, 2023, 2024)
= **216 scenarios; none skipped**. Each plan uses only the nine years before the test year to
calculate reference yields. Crop candidates are selected using training-period data only; test-year
yield availability is not used for crop selection. Four crops are selected per district/season,
with 50 ha total land, 5–60% per-crop limits and at least 95% land utilisation.

The default experiment fitness uses a 0.15 historical-yield-stability weight. The remaining 0.85
is split between normalised production and the district-vs-Punjab yield-performance index. Profit
is excluded from the benchmark because the dataset has no verified crop price/cost series. The
interactive planner can optionally include farmer-entered prices and variable costs.

| Method | Mean estimated production (t) | Mean held-out production (t) | Mean performance index | Mean stability index | Mean fitness | Held-out vs equal (%) | Held-out vs historical-share (%) | Feasible (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Equal split | 822 | 1,111 | 0.982 | 0.922 | 0.637 | 0.0 | 90.0 | 100 |
| Historical-share | 553 | 667 | 0.944 | 0.908 | 0.584 | -35.1 | 0.0 | 100 |
| CSP only (best of 80 random feasible) | 1,563 | 1,982 | 1.025 | 0.939 | 0.780 | 78.7 | 244.0 | 100 |
| GA (balanced + stability) | 1,643 | 2,086 | 1.025 | 0.940 | 0.794 | 88.4 | 262.4 | 100 |
| GA (production + stability) | 1,654 | 2,106 | 1.008 | 0.941 | 0.791 | 89.9 | 265.9 | 100 |
| GA (performance + stability) | 809 | 1,032 | 1.118 | 0.937 | 0.687 | -7.7 | 75.5 | 100 |

**Held-out coverage matters.** Although 216 scenarios were planned, only **127** had valid actual
yields for all four selected crops. Held-out production means and paired statistical tests use
those 127 complete scenarios; incomplete scenarios are retained in the scenario file with their
coverage percentage and no held-out total. This avoids selecting crops based on test outcomes.

Paired comparison on held-out production (Wilcoxon signed-rank; n = 127 complete scenarios):

| Comparison | Mean difference (t) | GA better in (%) | p-value |
|---|---:|---:|---:|
| GA balanced + stability vs equal split | 975 | 100.0 | 1.39e-22 |
| GA balanced + stability vs historical-share | 1,418 | 99.2 | 1.42e-22 |
| GA balanced + stability vs CSP best-of-80 | 103 | 80.3 | 8.02e-17 |
| GA production + stability vs equal split | 995 | 100.0 | 1.39e-22 |
| GA production + stability vs historical-share | 1,439 | 100.0 | 1.39e-22 |
| GA production + stability vs CSP best-of-80 | 123 | 84.3 | 8.92e-18 |

* **Constraint satisfaction:** all final methods were feasible (100%). Before repair, equal split
  satisfied constraints in 100% of scenarios, while historical-share satisfied them in 15.3%.
* **CSP baseline:** best of 80 randomly generated, repaired and validated feasible candidates. This
  matches the GA's initial population size, but is not equal to the GA's total computation over all
  generations.
* **GA execution:** balanced + stability variant averaged 0.029 seconds and 34.7 generations
  before early stopping in this environment.
* **Interpretation:** the large production differences are still strongly affected by high-tonnage
  crops. Tonnes across different crops are not comparable in economic value. A high fitness score
  is not proof of agronomic suitability or profitability.
* **Stability:** the stability index measures historical yield consistency (coefficient of
  variation) among the selected crops. It is not a forecast of climate risk or future yield.

### GA stability-weight sensitivity

A targeted sensitivity run used 12 evenly spaced eligible scenarios, three random seeds per
scenario and stability weights of 0.00, 0.15 and 0.30 (36 runs per weight; 108 runs total).
Population size was 40 and the generation cap was 60 for this diagnostic experiment.

| Stability weight | Mean held-out production (t) | Mean yield-stability index | Unique allocations across 36 runs |
|---:|---:|---:|---:|
| 0.00 | 1,852.5 | 0.9373 | 12 |
| 0.15 | 1,852.5 | 0.9430 | 12 |
| 0.30 | 1,853.4 | 0.9463 | 12 |

Increasing the stability weight raised the average historical stability index in this sample,
while mean held-out production changed very little. The same 12 allocations were found across
three seeds for each weight, suggesting convergence consistency on these selected scenarios.
This is a targeted robustness check, not an exhaustive search over all weights, seeds or
agricultural conditions.

## 2. Agricultural Advisor

The evaluation uses the hand-written KB-derived test set and the separate farmer-style stress set.

| Metric | Result |
|---|---:|
| Supported cases top-1 accuracy (n=28) | 100.0% |
| Supported cases top-3 accuracy | 100.0% |
| Rule-activation accuracy | 100.0% |
| Supported-question coverage | 100.0% |
| Category-browse recall (n=4) | 100.0% |
| Unsupported questions correctly rejected (n=10) | 80.0% |
| Farmer-style stress set expected entry in top 3 (n=10) | 70.0% |

The KB-derived set is small and authored with knowledge of the KB, so its high accuracy is
optimistic. The farmer-style stress set remains more challenging. These results measure retrieval
against the project's own labels, not independent expert validation of the agricultural advice.

## 3. Suitability and risk limitations

The planner now reports transparent risk flags for low-water Rice conditions (from KB rules), high-pH field/district
signals, relative historical yield variability, limited yield-history coverage, missing/fallback
environmental data and absence of historical records for the selected season. The risk levels are screening indicators, not confirmed diagnoses. District
summaries are not field-level tests.

Crop-specific suitability remains explicitly **not assessed** until a verified crop-by-crop
reference table is added for soil texture, pH, rainfall, temperature, water demand, irrigation and
seasonal tolerances. The optional profit objective uses prices and costs entered by the farmer;
those inputs are assumptions, not live market data or verified returns. Crop rotation remains a
farmer-selected crop block because the project has no reliable field-level rotation history.
