# AI-Based Agricultural Advisory and Smart Crop Planning System — Punjab, Pakistan

Streamlit website with three course algorithms in one pipeline: **Propositional Logic** (advisory), **CSP** (feasibility/validation),
**Genetic Algorithm** (land-allocation optimisation). Scope: Punjab only. No external LLM or API.

## Run
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py                                   # website
python -m unittest discover -s tests -v                # 68 tests (pytest also works)
python -m evaluation.experiments                       # real experiments -> results/ (about 5 minutes)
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
tests/       test_algorithms.py (48 tests)  test_ui_smoke.py (7 page tests with a fake Streamlit)
results/     charts/ evaluation_results/        docs/  architecture, algorithms, audit, results, viva questions
```

## Design decisions (made after the data audit; revised after the review in Agri_AI.docx)
1. **District level only** - tehsil rows in the historical file are estimated splits of district totals.
2. **KB crop-belt / main-district lists are information only.** A crop is never excluded because a district is missing from such a list (the wheat entry is now parsed too).
3. **Environment is integrated**: soil/climate facts (ENV:LOW_WATER, ENV:SANDY_SOIL, ENV:HIGH_PH) are forward-chained with the KB rules, and a data-driven suitability and risk
   assessment (utils/suitability.py, no invented thresholds) feeds a **soft penalty** in the GA fitness. Hard constraints: land, utilisation, per-crop min/max, rotation, crop-season.
4. **Advisor v2**: intent detection, synonym and spelling repair, retrieval over all KB fields, relevance ranking, graded confidence, limitations and follow-up questions.
   Prices/weather/finance are refused; per-acre dose questions get general KB guidance plus an explicit "no dose rates in the KB" limitation.
5. **Evaluation v2**: crops chosen from training data only; missing test-year yields are imputed and counted (complete-case table reported too);
   the CSP baseline is the best of N random feasible solutions with the GA's evaluation budget; stability, alpha and lambda sensitivity are reported.
6. **Not verifiable from the supplied data** (see docs/source_register.md): cotton yield unit, crop-specific tolerance thresholds, economic returns, crop water use.

## Honest results summary (details: `docs/results.md`)
216 scenarios scored with next-year actual yields. The GA beats equal split and historical-share by large margins, but against the FAIR baseline (best of N random feasible CSP
plans with the same evaluation budget) the GA gains only about 2% held-out production (better in ~76% of scenarios). The earlier "+89% vs CSP-only" compared against one random plan
and overstated the benefit. The soft suitability penalty changes plans very little at the tested weights. The objective is linear, so the GA finds the same vertex solution for every seed.
Advisor: 73% -> 94.6% top-1 on the v2 set (used during design, optimistic); on the held-out v3 set (evaluated once) 94.4% top-1, 100% top-3, and 83% on clarify/refuse behaviour
(failure: an unknown crop such as dragon fruit returns weak partial matches). UI pages are smoke-tested with a fake Streamlit; run `streamlit run app.py` to check real rendering.

## Ethics and limitations
Advice is limited to the knowledge base and carries its source; no doses, prices or diagnoses are generated. Plans are optimisations of historical yields, not forecasts or economic advice.
Limitations: keyword matching misses synonyms; KB covers 40 of 86 crops; soil P/K are estimates; no market prices or crop-rotation agronomy beyond user restrictions.
Farmer inputs live only in the session.

## Data sources and citations
Historical crop data: Crop Reporting Service Punjab (as supplied). Soil: ISRIC SoilGrids 2.0. Climate: NASA POWER. Knowledge base sources are listed per row in the `Source`
column (CABI Plantwise, AARI Faisalabad, Soil Fertility Research Institute Lahore, CCRI Multan, Punjab Agriculture Dept., ...). Please add the course textbook and any extra references in the report.

## AI-assistance disclosure
This code base was developed with the help of an AI coding assistant (Claude, Anthropic) from the team's master prompt and datasets. The team must read, run and be able to explain
all code; state this disclosure in the report as the course requires. Individual contribution statements are to be written by each team member.
