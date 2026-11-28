# Likely viva questions (short, accurate answers)

**Why these three algorithms?** Different course categories: Propositional Logic (reasoning) for advice, CSP (constraint reasoning) for feasibility,
GA (optimisation) for the best allocation. The CSP seeds, repairs and validates the GA; the rule base feeds belt/water facts into the planner.

**Why not just use IF statements?** The advisor derives conclusions by forward chaining over 7,496 compiled clauses and can print the rules that fired;
the CSP uses variables/domains/constraints with backtracking and forward checking, not hard-coded branches.

**What is the CSP exactly?** Variables = land units per crop; domains = integer ranges; constraints = total <= land, >= utilisation, min/max per crop,
optional max crops, blocked crops = 0. Solved by backtracking + MRV + forward checking.

**What does forward checking do?** After assigning one crop, it deletes values of the other crops that could no longer fit the land/utilisation/crop-count limits, so dead ends are found early.

**Explain the fitness function.** It is a weighted multi-objective score. The core share balances normalised production and district-vs-Punjab yield performance. The default planner also gives 0.15 weight to historical yield stability, measured using the coefficient of variation (CV) of valid district yields. An optional profit objective uses farmer-entered price and variable cost assumptions. All weights sum to 1.

**Why include stability?** Two crops can have similar median yields but different year-to-year variability. The stability term rewards more consistent historical yields. It is not a forecast of future climate or risk.

**How is profit estimated?** `net margin per ha = reference yield (t/ha) × farmer-entered price (PKR/t) − farmer-entered variable cost (PKR/ha)`. It is only an estimate based on user inputs, not a live market price or guaranteed profit.

**How do you keep GA solutions valid?** Every offspring is repaired (clamp to bounds, fix total); the final plan is re-checked by the CSP.

**Is the production a prediction?** No. It is area x historical median yield. The held-out test only checks how it would have compared using the next year's actual yields.

**What did the updated benchmark show?** On 127 scenarios with complete held-out yields, the balanced GA with stability beat equal split by 88.4% on average held-out production. The result is mainly a tonnage comparison, not proof of agronomic suitability or profit. It beat the CSP best-of-80 baseline in 80.3% of those scenarios.

**Which baseline and metrics?** Equal split, historical share and best-of-80 CSP-only; metrics: estimated and held-out production, yield-performance and stability indices, fitness, constraint satisfaction, utilisation, runtime and Wilcoxon tests. Sensitivity checks use three random seeds and stability weights 0, 0.15 and 0.30.

**How was advisory ground truth made?** By hand from KB rows; 28 supported, 4 browse, 10 unsupported and a 10-case farmer-style set (70% top-3). Limits: small, written by us.

**What are the limitations?** Crop yields are district-level (tehsil crop records are estimated splits); tehsil environmental context is available but is not a field test; the Advisor is keyword/rule based; water is categorical; cotton unit unconfirmed; no verified field-level rotation history or crop-specific pH/water/climate tolerance table. Profit estimates depend on farmer-entered assumptions; KB covers 40 of 86 crops.

**Ethics?** Advice is advisory only, sourced, refuses doses/prices; plans are historical optimisations, not guarantees; farmer inputs are not stored; no external LLM.
