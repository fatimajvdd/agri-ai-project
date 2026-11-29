# Likely viva questions (short, accurate answers)

**Why these three algorithms?** Different course categories: Propositional Logic (reasoning) for advice, CSP (constraint reasoning) for feasibility,
GA (optimisation) for the best allocation. The CSP seeds, repairs and validates the GA; the rule base feeds belt/water facts into the planner.

**Why not just use IF statements?** The advisor derives conclusions by forward chaining over about 6,100 compiled clauses and can print the rules that fired;
the CSP uses variables/domains/constraints with backtracking and forward checking, not hard-coded branches.

**What is the CSP exactly?** Variables = land units per crop; domains = integer ranges; constraints = total <= land, >= utilisation, min/max per crop,
optional max crops, blocked crops = 0. Solved by backtracking + MRV + forward checking.

**What does forward checking do?** After assigning one crop, it deletes values of the other crops that could no longer fit the land/utilisation/crop-count limits, so dead ends are found early.

**Explain the fitness function.** `F = a*P/Pmax + (1-a)*I/Imax`. P = estimated tonnes (area x reference yield), I = land-weighted ratio of district yield to Punjab median yield. Both are scaled to [0,1].

**Why two terms?** Tonnes alone favour high-tonnage crops such as sugarcane; the index rewards crops where the district performs relatively well.

**How do you keep GA solutions valid?** Every offspring is repaired (clamp to bounds, fix total); the final plan is re-checked by the CSP.

**Is the production a prediction?** No. It is area x historical median yield. The held-out test only checks how it would have compared using the next year's actual yields.

**Why is the GA about 93% better than equal split but only about 2% better than the best of N random feasible plans?** Both baselines (equal split, historical share) ignore yield; any search that favours high-yield crops beats them. The fair comparison is the best of N random feasible plans with the same evaluation budget: the GA adds about 2% (better in ~76% of scenarios). The objective is linear, so the GA lands on the same vertex every run.

**Which baseline and metrics?** Equal split, historical share, CSP-only; metrics: estimated and held-out production, index, fitness, constraint satisfaction, utilisation, runtime, Wilcoxon test. Advisory: top-1/top-3 accuracy, rule activation, coverage, rejection rate.

**How was advisory ground truth made?** By hand from KB rows; 28 supported, 4 browse, 10 unsupported and a 10-case farmer-style set (70% top-3). Limits: small, written by us.

**What are the limitations?** District-level only (tehsil data are estimates); keyword matching misses synonyms; water is categorical; cotton unit unconfirmed; no economics; KB covers 40 of 86 crops.

**Ethics?** Advice is advisory only, sourced, refuses doses/prices; plans are historical optimisations, not guarantees; farmer inputs are not stored; no external LLM.

**How does the environment affect the plan?** Soil/climate facts are forward-chained with KB rules (warnings, risks citing KB entries), and a data-driven suitability rating becomes a soft penalty in the fitness; hard constraints stay in the CSP. At the tested penalty weights the effect on plans is small.

**What is the difference between hard and soft constraints here?** Hard: land, utilisation, per-crop limits, rotation, season. Soft: suitability penalty. The GA can trade soft penalties for fitness but never violates a hard constraint.

**What can the advisor not do?** Answer prices, weather or finance; give per-acre doses; recognise crops absent from the KB (it may return weak partial matches); understand synonyms that are not in the alias table.
