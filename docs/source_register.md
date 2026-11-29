# Source register (what is verified and what is not)

| Item | What the supplied files say | Status | What is needed to verify |
|---|---|---|---|
| Historical crop data | Source column says Crop Reporting Service Punjab; one Unit string "ha / tonnes / t/ha"; tehsil rows are "Estimated (district total split)" | Provenance as supplied, NOT independently verified | Original CRS publication tables |
| Cotton yield unit | ~2.6 t/ha district yield, unit not stated per crop | **NOT VERIFIED** (lint vs seed cotton) | CRS crop notes / data owner |
| Soil data | Soil_Source and Climate_Source columns (SoilGrids, NASA POWER); P and K flagged as estimates | As supplied; P and K not used | SoilGrids / NASA POWER documentation and dates |
| Knowledge base | Per-entry Source column (for example IRRI Rice Knowledge Bank, PARC, CABI Plantwise) | Entry texts NOT cross-checked against the cited sources | Read each cited source for each entry |
| Crop tolerance ranges (pH, rainfall, temperature) | not in the data | **Not used.** Suitability compares districts with each other instead | Verified ranges from PARC / FAO / Punjab Agriculture Department |
| Economic return, water use per crop | not in the data | **Not in the objective** | Verified price / cost / water-requirement tables |
