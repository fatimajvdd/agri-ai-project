# Data audit (Phase 1)

| File | Rows x columns | Notes |
|---|---|---|
| Historical crop data | 123,243 x 17 | 36 districts, 143 tehsils, 44 seasons (1981-82..2024-25), 87 raw crop labels |
| Soil & environment | 6,292 x 29 | 36 districts, 143 tehsils, 1981-2024, no missing cells, no duplicates |
| Knowledge base | 124 x 11 | 41 crop labels incl. "All crops"; empty trailing column dropped; no "Last Updated" column |

Findings and how they were handled
* Tehsil rows in the historical file are **estimates** (district total split by `Tehsil_Share_Pct`) -> district-level analysis only.
* Missing: Area_Sown/Area_Harvested 749 rows, Production 548, Yield 1,297 -> yield recomputed as production / harvested area; incomplete rows excluded, never filled.
* 68 rows with yield > 100 t/ha and 471 rows with production but zero harvested area -> flagged / excluded. District yields > 5x the Punjab median of the crop are flagged as outliers.
* `potato`/`Potato` merged; mixed-case labels standardised; "Unnamed crop (portal id ...)" placeholder rows (1,817) removed; group labels (e.g. "Fodders Total") are never planned.
* Single `Unit` string "ha | tonnes | t/ha" -> area and production units are consistent; cotton yield (~2.6 t/ha) looks like seed cotton: **unit not confirmed**.
* Soil: pH, texture, N, P, K are constant per tehsil across years (static SoilGrids layer); P and K are flagged as estimates. Water/irrigation are categorical.
* Joins: all 1,517 district-year keys of the historical file match the soil file (same 36 spellings). Knowledge-base crops all exist in the historical file;
  only 40 of 86 historical crops have KB entries.
* All rows are Punjab. No fourth (farmer) dataset: farmer inputs are collected at runtime and validated (`utils/validation.py`).


## Source provenance follow-up

The source names recorded in the CSVs are not a complete reproducibility record. See [`data_source_register.md`](data_source_register.md) for official publisher references, documented spatial/temporal resolution, known unit issues and the missing extraction metadata that should be recovered before adding agronomic hard constraints.
