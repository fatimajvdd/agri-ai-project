# Architecture

![architecture](architecture.png)

**Pipeline (`integration.plan_crops`)**

1. `utils/data_loader.py` loads the three CSV files; `utils/preprocessing.py` filters Punjab, standardises names, removes placeholder crops,
   collapses estimated tehsil rows to **district** level and flags implausible yields.
2. `algorithms/propositional_logic.py` compiles the knowledge base into Horn clauses. Its outputs reach the planner in three ways:
   (a) **environment facts** from the soil/climate file (low water, sandy soil, high pH) are forward-chained with the KB rules, producing warnings and risk ratings that cite KB entries;
   (b) KB lists of main growing districts are shown as **information only** (never an exclusion);
   (c) after planning, the same rule base returns disease/pest guidance for the crops that received land.
3. Historical data gives reference yields, the yield-performance index and the historical area shares (baseline).
4. `algorithms/csp.py` builds the feasible region (variables, domains, constraints), supplies randomised feasible solutions to seed the GA's
   initial population, repairs offspring, and **validates the final answer**.
5. `algorithms/genetic_algorithm.py` searches inside the feasible region.
6. `views/` displays tables, charts, constraint validation and the explanation.

**Why pest/disease rules do not restrict land allocation.** The KB's disease and pest entries describe symptoms and treatments, not conditions
under which a crop may not be planted, so using them as planning constraints would be invented. Only region (belt) and water-use entries are
legitimate planning inputs, and those are the ones wired in.

**Granularity.** All analytics and planning are at **district** level because the tehsil rows are district totals split by a share percentage.

**v2 additions.** `utils/suitability.py` rates each crop (Supported / Conditional / Needs review / Insufficient data) and its risk from the data; the rating becomes a soft penalty in the GA fitness. The CSP keeps only hard constraints.
