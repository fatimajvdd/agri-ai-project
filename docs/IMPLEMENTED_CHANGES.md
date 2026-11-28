# Agri AI – Combined code changes in this revision

This document describes the changes applied to the uploaded project. The source ZIP supplied by the user was preserved as the starting point; unrelated project structure and datasets were not intentionally changed.

## Files updated

1. `utils/preprocessing.py`
   - Fixed crop-belt parsing so labels such as `Wheat areas, mainly northern & central Punjab: ...` are recognized even when descriptive text appears before the colon.

2. `evaluation/experiments.py`
   - Crop candidates are selected using training-period data only.
   - Test-year yield availability no longer determines which crops enter a scenario.
   - Held-out production is recorded only when every selected crop has a valid test-year yield; incomplete test coverage is reported separately.
   - CSP-only baseline now chooses the best of 80 random feasible allocations, matching the default GA initial population size. This is a best-of-N comparison, not equal total compute across all GA generations.
   - Added a three-seed, three-weight GA stability sensitivity run across 12 spaced scenarios and regenerated planner/advisor metrics and charts.

3. `integration.py` and `utils/data_loader.py`
   - Preserved cleaned tehsil-level environmental observations alongside district-year aggregates, so the planner can optionally narrow environmental context to a selected tehsil while keeping crop-yield planning at district level.
   - District/tehsil context reports means, ranges, missing-value-aware summaries, record counts and fallback-period information.
   - Added per-crop risk screening for low-water Rice conditions, high-pH signals, relative historical yield variability, limited history and missing/fallback environmental data. Crop suitability remains explicitly unassessed without verified tolerance ranges.
   - Farmer-entered field pH/soil texture and low water/irrigation flags are passed through the Propositional Logic knowledge-base inference rules during planning.
   - Crop-belt absence remains a warning by default. Strict exclusion is still available only when explicitly selected, and the warning clarifies that absence from a main-region list is not proof of unsuitability.
   - No new crop-specific pH, water, rainfall or temperature thresholds were invented.

4. `algorithms/propositional_logic.py`
   - Added a LOW_WATER environmental rule that retrieves relevant Rice management KB entries about canal-water shortage and declining groundwater.
   - Advisor retrieval now indexes symptoms, possible causes, relevant conditions, recommended actions, prevention, growth stage, region and category.
   - Added conservative farmer-language synonym expansion.
   - Added general crop browsing when a crop is selected without a symptom/category filter.
   - Relaxed rigid evidence thresholds and excluded generic intent words (such as “prevent”) from overpowering specific crop-problem terms.
   - Narrowed unsupported-intent detection so phrases like “per acre” alone do not automatically reject a potentially answerable question.
   - Unsupported questions still do not receive invented agricultural facts.

5. `views/planner.py`
   - Shows environmental ranges and district-year record counts.
   - Clarifies that district summaries are not field-level measurements and that suitability is not scored without verified crop-specific thresholds.

6. `views/advisor.py`
   - Improves user guidance with everyday-language examples.
   - Adds optional tehsil, field pH/texture, water and irrigation context to Advisor queries.
   - Displays environmental record coverage and fallback-period notes.

7. `algorithms/csp.py` and `algorithms/genetic_algorithm.py`
   - Added a random feasible-solution generator that samples within CSP domains, applies the CSP repair operator, validates the result, and falls back to backtracking when necessary. GA initialisation and the CSP-only experiment baseline use this validated path.

8. `utils/calculations.py`
   - Added historical yield coefficient-of-variation (CV) calculation and a relative stability score for selected crops.
   - Extended the fitness function with optional stability and farmer-entered net-margin objectives while preserving backward compatibility when their weights are zero.

9. `integration.py`
   - Added stability-aware planning and optional economic optimisation.
   - Profit optimisation requires a non-negative price and variable cost for every selected crop; incomplete or invalid assumptions return clear errors.
   - Returns per-crop CV, stability score and estimated net margin, plus the actual objective weights.

10. `views/planner.py`
   - Added a farmer-entered price/cost table and optional profit weight.
   - Shows yield variability and stability in the plan and explains all active objective weights.

11. `evaluation/experiments.py`
   - Updated the held-out experiments to use the default planner's 0.15 historical-stability objective.
   - Reports the stability index and compares balanced, production-focused and performance-focused GA variants while keeping the same stability weight.

12. `tests/test_algorithms.py`
   - Added tests for stability scoring, weighted multi-objective fitness, profit assumptions and invalid/missing economic inputs.

13. `README.md`, `docs/algorithm_explanations.md`, `docs/viva_questions.md`, `docs/architecture.md`, `docs/results.md`, `docs/data_source_register.md`, `results/RESULTS_STATUS.txt`
   - Updated the algorithm explanation, limitations, data-source register and evaluation notes. The experiment outputs and charts included in this ZIP were regenerated for this revision.

## Validation

The full existing test suite plus new regression tests passed in the prepared environment:

`73 passed`

Run from the project root:

```bash
pytest -q
```

The experiment outputs and charts included in this revision were regenerated with:

```bash
python -m evaluation.experiments
```

## Work deliberately not fabricated

The uploaded datasets do not provide a verified crop-by-crop reference table for soil pH tolerance, water demand, rainfall/temperature tolerance or irrigation requirements. Therefore this revision does not invent these thresholds or add unsupported hard CSP constraints. District environmental summaries remain contextual.

The new stability objective is calculated from valid historical district yields; it is not a future climate-risk estimate. The optional economic objective uses explicit farmer-entered price and variable-cost assumptions, not an external market feed. Crop rotation history is not available at individual-field level; the existing user-entered crop-blocking constraint remains available.
