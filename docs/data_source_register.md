# Agri AI — Data source register

**Register checked:** 29 November 2026. This register distinguishes source institutions from
verification of the exact CSV files supplied with the project. The project files do not include
complete extraction scripts, source URLs for every row, or a versioned data manifest; therefore
not every supplied value can be independently reproduced from the source descriptions alone.

| Project data | Stated source / publisher | Coverage and units in project | Known limitations and verification status | Official reference |
|---|---|---|---|---|
| `data/historical_crop_data.csv` | Crop Reporting Service (CRS), Agriculture Department, Government of Punjab (as identified in project documentation) | 123,243 rows; 36 Punjab districts; 1981–82 to 2024–25. Project `Unit` field states ha, tonnes and t/ha. | CRS publishes official crop estimates and historical crop data. The exact supplied CSV export, extraction date and transformation history are not recorded in the project. Tehsil rows are estimated splits of district totals and are not treated as independent field observations. Cotton yield basis (lint vs seed cotton) remains unconfirmed. | https://agripunjab.gov.pk/crs-services ; https://agripunjab.gov.pk/crs-crop-estimates ; https://www.agripunjab.gov.pk/crs-history |
| `data/soil_environmental_data.csv` — soil fields | ISRIC SoilGrids 2.0 (as recorded in `Soil_Source`) | 6,292 rows; soil pH, texture fractions, organic carbon, CEC and nitrogen; project contains 36 districts and 143 tehsils. | SoilGrids is a global gridded soil prediction product at 250 m resolution with six standard depth intervals and prediction uncertainty. The supplied project file does not identify exact pixel IDs, depth selection, extraction date, or the aggregation script. Soil fields are constant by tehsil across years in this file; do not interpret repeated yearly rows as new soil measurements. | https://docs.isric.org/globaldata/soilgrids/ |
| `data/soil_environmental_data.csv` — climate fields | NASA POWER (as recorded in `Climate_Source`) | Project provides annual/district-tehsil summaries including rainfall, temperature and humidity for 1981–2024. | NASA POWER provides meteorological and agroclimatology data at its documented native resolution; the exact parameter codes, temporal aggregation and point-to-tehsil mapping used for this CSV are not supplied. The project values are contextual district/tehsil summaries, not field sensors. The application now preserves the tehsil rows for optional tehsil-level environmental context while continuing to use district-level crop yields for planning. | https://power.larc.nasa.gov/ ; https://power.larc.nasa.gov/docs/tutorials/service-data-request/api/ |
| `data/agricultural_knowledge_base.csv` | Source text is stored row-by-row; examples include AARI, PARC, CCRI, Rice Research Institute and Punjab Agriculture Department | 124 rows, 11 columns; crop, category, growth stage, symptoms, causes, conditions, actions, prevention, regions and source strings. | The CSV has no publication-date or source-URL column and includes no independent validation status. Individual actions and regions have not all been rechecked against current extension guidance. Advice remains attributed to its row-level source and should be reviewed by an agronomist before operational use. | Source URLs/publication versions need to be added per KB row before claiming full independent verification. |

## Reference notes used to avoid unsupported assumptions

- **Crop water requirements:** FAO describes crop evapotranspiration as dependent on reference evapotranspiration and crop/stage coefficients (`ETc = Kc × ETo`). A defensible irrigation constraint therefore needs crop, growth-stage and local climate information; a generic fixed water number should not be invented. FAO reference: https://www.fao.org/land-water/land/land-governance-and-planning/land-resources-planning-toolbox/detail/crop-evapotranspiration-%28crop-et0%29/en
- **SoilGrids uncertainty:** SoilGrids provides gridded predictions and uncertainty information; a tehsil/district mean is not a measured value for an individual farm. See the official documentation above.
- **CRS data provenance:** CRS is the Punjab Agriculture Department's crop statistics service. Its official pages list annual crop estimates and historical crop data. This confirms the institution and subject area, but does not by itself prove the exact provenance of every row in the supplied CSV.

## Required follow-up before agronomic hard constraints

1. Add the original downloadable source file or URL, access date, release/year, and transformation script for each CSV.
2. Verify the cotton yield basis and every unit conversion.
3. Add source URL, publication date/version, crop applicability and reviewer status to each knowledge-base recommendation.
4. Build a crop suitability reference table only from verified extension/research sources, recording ranges, units, crop stage, region and source for every value.
5. Add crop water requirements using an accepted ETc/Kc approach and local crop calendars, rather than a single unqualified litres-per-crop constant.
