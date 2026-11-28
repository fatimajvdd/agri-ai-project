# AI-Based Agricultural Advisory and Smart Crop Planning System — Punjab, Pakistan

Streamlit website with three course algorithms in one pipeline: **Propositional Logic** (advisory), **CSP** (feasibility/validation),
**Genetic Algorithm** (land-allocation optimisation). Scope: Punjab only. No external LLM or API.

## Run
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py                                   # website
python -m unittest discover -s tests -v                # 73 tests (pytest also works)
python -m evaluation.experiments                       # planner, advisor and GA sensitivity experiments (~35 s)
python docs/make_architecture_diagram.py               # redraw the diagram
```
The three CSV files must be in `data/` (included). Pages: Dashboard, Agricultural Advisor, Smart Crop Planner, Crop Insights.


## Run in VS Code (Windows / macOS / Linux)
1. Install Python 3.10+ and VS Code (with the "Python" extension). Open this folder: **File > Open Folder**.
2. Terminal > New Terminal, then:
   - Windows: `py -m venv .venv` then `.venv\Scripts\activate`
   - macOS/Linux: `python3 -m venv .venv` then `source .venv/bin/activate`
3. `pip install -r requirements.txt`
4. If VS Code asks which interpreter to use, choose the one inside `.venv`
   (Ctrl+Shift+P > "Python: Select Interpreter").
5. `streamlit run app.py` - the browser opens at http://localhost:8501 (or press F5 and pick "Streamlit: run app.py").

## Structure
```
app.py  integration.py            entry point / the integrated pipeline
algorithms/  propositional_logic.py  csp.py  genetic_algorithm.py
utils/       data_loader.py preprocessing.py validation.py calculations.py ui.py plots.py
views/       dashboard.py advisor.py planner.py insights.py
evaluation/  baseline.py metrics.py experiments.py advisory_testset.py advisory_eval.py
tests/       test_algorithms.py (64 tests)  test_ui_smoke.py (9 page tests with a fake Streamlit)
results/     charts/ evaluation_results/        docs/  architecture, algorithms, audit, results, source register, viva questions
```

## Design decisions (made after the data audit)
1. **Crop-yield planning is district-level** — tehsil rows in the historical crop file are estimated splits of district totals. Environmental context can optionally be narrowed to a tehsil, but it is not a field-level measurement.
2. **Integration** — KB crop-belt entries -> CSP blocked-crop constraint (optional strict mode) or warning; soil/pH and low-water facts -> Propositional Logic environmental rules; the rule base -> guidance for planned crops. Pest/disease rules do **not** restrict land (that would be invented).
3. **Water** is categorical in the data, so it is context/warning, not a numeric constraint.
4. **Cotton yield** is shown as reported; the unit (lint vs seed cotton) is unconfirmed — please check with the data source.
5. **Season** — the farmer plans one season (Kharif or Rabi); sugarcane (Annual) competes in both. The UI can narrow environmental context to a selected tehsil, while yield planning remains district-level. Farmers can optionally enter field pH, soil texture, water and irrigation availability. Rotation restriction = crops that must not be planted this season.
6. **Fitness** is a weighted multi-objective score: normalised production, district-vs-Punjab yield performance, historical yield stability, and (optionally) farmer-entered estimated net margin. The stability term is based on historical yield CV, not a future risk forecast. Profit is only enabled when the farmer enters price and cost assumptions for every selected crop.

## Honest results summary (details: `docs/results.md`)
The current planner benchmark includes 216 scenarios, of which 127 have complete held-out yields for all four selected crops. On those 127, the balanced GA with stability beats equal split / historical-share / CSP best-of-80 in 100.0% / 99.2% / 80.3% of scenarios. The result remains a historical tonnage comparison, not proof of suitability or profit. Advisory: 100% top-3 on the small KB-derived set, 70% on the harder farmer-style set, and 80% unsupported-question rejection. UI pages were smoke-tested with a fake Streamlit; run `streamlit run app.py` to check the real rendering.

## Ethics and limitations
Advice is limited to the knowledge base and carries its source; no doses, prices or diagnoses are generated. Plans are optimisations of historical yields, not forecasts or economic advice.
Limitations: keyword matching remains rule/keyword based; KB covers 40 of 86 crops; soil P/K are estimates; market prices and costs are user-entered rather than verified live data; field-level crop rotation histories and verified crop-specific soil/water/climate tolerance ranges are not included.
Farmer inputs live only in the session.

## Data sources and citations
Historical crop data: Crop Reporting Service Punjab (as supplied). Soil: ISRIC SoilGrids 2.0. Climate: NASA POWER. Knowledge base sources are listed per row in the `Source` column. See `docs/data_source_register.md` for official reference URLs, units, coverage and provenance gaps.

## AI-assistance disclosure
This code base was developed with the help of an AI coding assistant (Claude, Anthropic) from the team's master prompt and datasets. The team must read, run and be able to explain
all code; state this disclosure in the report as the course requires. Individual contribution statements are to be written by each team member.


### Evaluation and evidence caveats

The planner experiment selects scenario crops using training-period records only. Test-year yield availability is not used to select crops. Held-out production is left unavailable for a scenario when one or more selected crops lack a valid test-year yield; crop coverage is recorded separately. The CSP-only comparator is the best of 80 random feasible allocations (the default GA initial-population size), not a single random draw. GA initial populations and CSP baselines use CSP repair plus explicit feasibility validation, with backtracking as a fallback. Results and sensitivity runs were regenerated for this revision; rerun `python -m evaluation.experiments` after future code or data changes.

The Agricultural Advisor uses broader knowledge-base retrieval and synonym expansion. These mechanisms improve retrieval only; answers remain grounded in knowledge-base entries. The planner adds transparent risk flags and historical-yield stability, but crop-specific suitability remains unassessed until verified tolerance data is added. District environmental summaries are contextual and must not be treated as individual-field measurements.
