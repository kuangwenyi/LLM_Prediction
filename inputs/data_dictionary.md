# MLWA Data Dictionary

Schema for the strict-information-parity feature set used in the manuscript ("Cost-Sensitive Architecture Auditing for LLM-Based Tabular Prediction: Evidence from Freight Cancellation Management"). Every direct learner used in the D1 same-information incremental ranking test is trained on the EXACT information the LLM G1 prompt serializes. The G1 prompt serializes ten raw categorical fields, five numerics and eight empirical-Bayes (EB) priors (the 23-field audit universe); the classical comparators consume the same information under a learner-specific encoding that drops `shipment_mode` (constant in the scoring period) and collapses `origin_region` and `dest_region` into `region_pair`, giving the eight categoricals tabulated below.

Source: the partner firm's proprietary shipment panel (354,565 rows, tab-separated; not released).

Realized splits (seed = 42), as recorded in `inputs/fold_manifest.json`: train = 266,915 shipments; prompt-tuning = 1,000; calibration = 3,914 (5,000 drawn, 1,086 removed because they also belong to the evaluation fold or the out-of-time window); evaluation (within-time holdout) = 15,000; out-of-time (OOT) = 67,938 (70,919 in the scoring window, 2,981 removed because they are also evaluation-fold shipments). The four analyzed folds plus the 798 prompt-tuning shipments that belong to no other fold sum to the 354,565-row panel exactly. EB priors are estimated on the 266,915-row training fold only and applied as look-ups to the other folds; that fold contains no shipment from the out-of-time window.

## Outcome

| Field | Type | Description |
|---|---|---|
| `canceled` | binary {0,1} | 1 if the shipment was canceled before tender acceptance; 0 otherwise. Base rate 37.67% on the within-time evaluation fold; 37.66% on the panel. |

## Categorical fields (8) — LLM-visible

| Field | Cardinality | Description |
|---|---|---|
| `scac` | ~600 | Standard Carrier Alpha Code identifying the contracted carrier. |
| `origin` | ~3,400 | Origin facility / city code. |
| `final_destination` | ~3,300 | Final destination facility / city code. |
| `region_pair` | ~110 | Concatenation of origin region and destination region (e.g. "NE_SE"). The LLM sees this combined field; the original tree pipeline's disaggregated `origin_region` / `dest_region` features are excluded for parity. |
| `movement_type` | ~12 | Movement classification (e.g. linehaul, drayage, intermodal). |
| `program_code` | ~40 | Internal program / lane bucket. |
| `origin_type` | 6 | Origin facility class (e.g. FC, SC, XDOCK). |
| `destination_type` | 6 | Destination facility class. |

The two categorical fields the original 10-feature tree pipeline used and that are EXCLUDED from the strict-parity comparators: `shipment_mode` (constant in the evaluation period) and the disaggregated `origin_region` / `dest_region` (subsumed by `region_pair`).

## Numeric fields (5) — LLM-visible

| Field | Units | Description |
|---|---|---|
| `miles_num` | miles | Planned route distance. Right-skewed; log-1p transform used in LR. |
| `planned_transit_hrs` | hours | Planned transit duration. |
| `depart_hour` | 0-23 | Hour-of-day of scheduled departure. |
| `depart_dow` | 0-6 | Day-of-week of scheduled departure (Mon=0). |
| `depart_month` | 1-12 | Month of scheduled departure. |

## Empirical-Bayes prior features (8) — estimated on training fold

Each prior is the EB-shrunk cancellation rate for the corresponding stratum, computed only on the 266,915-row training fold, then joined to cal/holdout/OOT by key lookup. Shrinkage is the equation stated in Section 3.1 of the manuscript, `p̂ = (n × p + k × p₀) / (n + k)`, computed as `(sum + k × p₀) / (count + k)`, where `n` is the training-fold support count at the level, `p` the observed rate there and `p₀` the global training-fold rate (0.3766). The shrinkage parameter `k` = 50 was chosen by cross-validation on the training fold; that search ran locally against the proprietary panel and is not shipped with this package. A level that does not appear in the training fold has no support to shrink and enters as `0.0` rather than `p₀`.

| Field | Stratum | Description |
|---|---|---|
| `carrier_lane_cancel_rate` | (scac, region_pair) | EB-shrunk cancellation rate for the carrier × lane cell. Strongest single signal. |
| `carrier_cancel_rate` | scac | EB-shrunk carrier-level cancellation rate. |
| `lane_cancel_rate` | region_pair | EB-shrunk lane-level cancellation rate. |
| `region_cancel_rate` | origin region | EB-shrunk origin-region cancellation rate (derived from region_pair prefix). |
| `program_cancel_rate` | program_code | EB-shrunk program-level cancellation rate. |
| `origin_type_cancel_rate` | origin_type | EB-shrunk origin-facility-class rate. |
| `dest_type_cancel_rate` | destination_type | EB-shrunk destination-facility-class rate. |
| `movement_cancel_rate` | movement_type | EB-shrunk movement-class rate. |

## Fields used downstream of the strict-parity contract

| Field | Used in | Description |
|---|---|---|
| `depart_date` | OOT quartile audit | Scheduled departure date (used to bin the OOT fold into temporal quartiles for Table 8). |
| `shipment_id` | bookkeeping only | Row identifier; not a feature. |

## Notes on the LLM prompt serialization (G1, canonical)

The G1 prompt presents the 8 categoricals and 5 numerics as a named key:value listing under a "Shipment context" header, followed by a "Historical priors" block listing the 8 EB priors as four-decimal probabilities. No raw historical rows, no per-shipment outcomes, and no information from the calibration or holdout folds are included in the prompt. The prompt elicits `{"cancel_probability": <float between 0.0 and 1.0>}` as strict JSON. The tree and logistic comparators are isotonic-calibrated on the 3,914-shipment calibration fold; the LLM's isotonic, Platt and Beta maps are 5-fold cross-fitted on the evaluation fold, because the frozen model was never queried on the calibration fold (`code/04b_calibrate_llm.py`).

## Provenance

EB-prior estimation, train/cal/holdout/OOT splits, and feature serialization are implemented in the fold-construction and model-training stages, which require the proprietary panel and are therefore not part of this no-API package; every reported number regenerates from the released prediction arrays. Realized fold sizes and boundary dates are in `inputs/fold_manifest.json`; `code/13_verify.py` asserts them against the manuscript.
