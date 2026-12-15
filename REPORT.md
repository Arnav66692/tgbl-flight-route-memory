# Route Memory for daily airport destination ranking

Arnav Singh (Independent) · 15 December 2026 · Technical report

## Five-run results

Route Memory reached **0.916478 test MRR** and **0.918597 validation MRR** in a local evaluation with py-tgb 2.3.0. The test split covered 10,026,943 events across 149 complete days. All 4,744,992 unique source, destination and timestamp queries had 20 supplied negatives. The code used only the five selected models, with no test-time model selection.

| Seed | Validation MRR | Test MRR |
|---|---:|---:|
| 0 | 0.9184963189 | 0.9164063307 |
| 1 | 0.9186306802 | 0.9164507134 |
| 2 | 0.9186758862 | 0.9166272615 |
| 3 | 0.9186490489 | 0.9164794889 |
| 4 | 0.9185354609 | 0.9164256524 |
| **Mean** | **0.9185974790** | **0.9164778894** |
| Sample SD | 0.0000774420 | 0.0000878955 |

[Validation selection and model digests](evidence/frozen.json) · [Test result](evidence/final.json) · [Reproduction instructions](README.md)

The five models used the same chronological memory in a single replay. Each seed produced its own scores and MRR, with no averaging of predictions. Before the test replay, the driver verified all five model digests, the source and dependency hashes, and byte equality of the aggregated training and validation history. The frozen manifest SHA-256 was `b6b4dfcb5d67d3fedbae232e121540997453cd12b8a0406e7d0267851d6cb98e`.

The run used an Apple M5 Max CPU, macOS 27.2.1 arm64, Python 3.12.13 and LightGBM 4.6.0 with six threads and single-threaded BLAS. There was no GPU. The selected five-model fit and validation took 586 seconds after preparing validation data. Preparing and evaluating the final split took 620 seconds with peak RSS of 7.70 GB, measured with macOS time. These are single-machine wall times.

## Research question

Given a source airport and a day, how well can a model rank a destination using only earlier days of aggregate airport-pair history? The setting is [tgbl-flight v2](https://tgb.complexdatalab.com/docs/linkprop/#tgbl-flight) from [Huang et al.](https://arxiv.org/abs/2307.01026). The rank is conditional on a supplied set of alternatives. It does not measure accuracy over all possible airports.

## Method

Route Memory is a gradient-boosted tree classifier over 58 historical features. Its output is a scalar score for a single directed pair on a day. Every candidate, including the positive, goes through the same scoring function. The input contains no candidate position, aircraft identity, flight number, external features or observations from the prediction day. There is no pretrained component.

Let c(s,d,t) count events for a directed pair on day t. Let b(s,d,t) be one when the count is positive and zero otherwise. For each half-life h in 2, 14 and 90 days, maintain the discounted sum of counts over days u < t with weight 2^((u−t)/h). Maintain a second sum of service indicators b using the same weights. These sums update lazily at the last observation of each pair. For each weekday separately, maintain a service-day count, last active day and discounted indicator sum with a 28-day half-life. Calendar gaps advance the decay and the 64-day service mask even if whole dates are missing.

The remaining features in [routes.py](routes.py) describe the following observations.

* Forward history includes service age, age since first event, interval before the last service, last volume, cumulative volume, service days, events per service day and active days in the last 7, 28 and 64 days. The model sees service flags for lags 1 through 8 and weekly multiples from 14 through 56, plus matched-weekday counts and shares.
* Reverse history describes days since service in the opposite direction, volume, active days, previous count, recent and matched-weekday frequency, and service seven days earlier.
* Endpoint history includes recency and volume of incoming service at the destination, origin departures and departures from the destination. A self-loop indicator is explicit. An unseen route has zero activity and capped age 4,096.
* A binary indicator records whether this pair was seen before the training block began. During evaluation the boundary is the end of training. This captures different prior frequencies for old and newly introduced pairs without inspecting candidate sets for features.

The direct pair index uses 32-bit slots. Only previously encountered routes receive 140-byte records. Each origin and destination has separate activity summaries. During inference candidates are deduplicated for computation and mapped back to their original rows before scoring. Every day's predictions precede a single memory update. The fitted trees stay fixed throughout validation and final evaluation.

## Fitting

The first 350 observed training days initialize memory. Divide the remaining training days into consecutive blocks of up to 140 observed days. Freeze a snapshot of historical neighbors at each block start, while continuing to advance all temporal features. For each eligible day draw 220 positive events with replacement, equivalent to sampling aggregated pairs in proportion to multiplicity. Omit draws involving endpoints outside the block's initial node set. This restriction applies only to fitting.

For each retained event draw up to ten distinct historical destinations of the same origin, then fill the remaining slots up to 20 from the complement of that history. Exclude all current positives from both pools. This approximates the [TGB historical/random sampler](https://github.com/shenyangHuang/TGB/blob/main/tgb/linkproppred/negative_generator.py) for training. Use only the official supplied negatives for evaluation. The training target is binary log loss. Rank by the raw LightGBM margin.

Training uses 140 rounds of up to 31 leaves, learning rate 0.08, minimum 60 examples per leaf, feature fraction 0.84, row fraction 0.85 sampled every round, L2 regularization 1 and at most 127 bins. Deterministic column-wise learning is enabled. The run index seeds both NumPy sampling and LightGBM. Each selected model contains 4,340 fitted leaf values and 4,200 internal split thresholds across 140 trees, for 8,540 scalar values excluding feature indices, topology and streaming state. The five seeds produced distinct model files. Training panels contained 3,256,071, 3,255,756, 3,255,672, 3,256,365 and 3,255,399 labeled candidate rows, respectively. [learning.py](learning.py) provides the precise implementation.

## Evaluation and selection

The compressed archive is pinned in [fetch.py](fetch.py). The reader follows TGB's source-then-destination ID assignment on the v2 Unix timestamp CSV. It accepts a single timestamp per UTC day, in increasing order. The last training and validation days are the days containing the lower order statistics of the 70th and 85th percentile timestamps respectively. For a sorted sequence, linear interpolation cannot add an intervening event between two adjacent order statistics. Thus the end-of-day inclusions match the [official masks](https://github.com/shenyangHuang/TGB/blob/main/tgb/linkproppred/dataset.py). Tests check this equivalence against py-tgb on synthetic streams with ties.

Each query uses the original source ID, destination ID and timestamp for the TGB negative lookup. The scorer receives only the source, day and individual candidate endpoint. In each group of equal candidate width the [TGB evaluator](https://github.com/shenyangHuang/TGB/blob/main/tgb/linkproppred/evaluate.py) receives one positive score and a vector of negative scores per event. Repeated events receive repeated weight. Rank is 1 plus the number of strictly greater negatives plus half the tied negatives. MRR is the mean of reciprocal ranks over events, aggregated by weighting each batch by its actual event count. We independently recompute midranks in double precision and require agreement within 5 × 10⁻⁷ on every batch.

| Validation comparison | MRR |
|---|---:|
| Recency plus global destination popularity | 0.838359 |
| Above plus matching weekday service | 0.883841 |
| Local recency with local volume tie-break | 0.885573 |
| Fixed calendar formula | 0.903269 |
| Route Memory pilot, seed 0 | 0.918205 |
| Route Memory with 20 training negatives, seed 0 | 0.918496 |

These are full validation results on 10,099,015 events across 179 days. Training had 47,043,612 events across 1,057 days. Both learned variants used exactly the same validation queries. In the [pilot](evidence/pilot.json) we used 240 positive draws per day, 10 training negatives and 100 rounds. The [second configuration](evidence/matched.json) changed these jointly to 220, 20 and 140, respectively. We selected it by its higher validation MRR. The 0.000291 gain cannot be attributed to any one change. No gradient updates used validation. Synthetic screening included a ranking objective, which was never evaluated on real validation data.

The local comparator follows the order in [Cornell et al.](https://proceedings.mlr.press/v296/cornell25a.html). Their [helper](https://github.com/king/graph-heuristics/blob/main/simple_run_scripts/helpers.py) gives unseen positives no credit. Applying that reporting convention gives 0.884104 here. The table uses TGB's tied ranks for every event. The global baseline uses 2^(−age/3) plus 0.12 times log(1 + cumulative destination volume). The weekday variant adds 0.65 times log(1 + matching service days). The fixed formula combines 14-day and 2-day discounted volume, 28-day weekday evidence, reverse activity, previous-week activity and discounted destination volume. Exact coefficients are in [baselines](routes.py).

A separate retraining of the second configuration at seed 0 gave a byte-identical model. Independently aggregated float64 ranks agreed with the pilot evaluator output within 8 × 10⁻⁹ across all five methods. The [pilot diagnostics](evidence/pilot.json) show both an improvement and a limitation. On routes last observed 8–28 days earlier, learned scores reached 0.78344 versus 0.67208 for local recency. On gaps of exactly seven days, the fixed formula scored 0.92481 versus 0.89279 for the pilot. Unseen routes remained difficult with pilot MRR 0.38199 on 234,389 events. These are validation subgroups of a development run.

## Scope and disclosure

This is an offline experiment with historical civil airport routes. It neither identifies individual aircraft nor predicts operations in real time. Evaluation measures ranking against sampled alternatives. Seasonal and network changes may affect future generalization. The five runs share a fixed chronology and negatives, so their dispersion describes training randomness. It does not measure uncertainty from time periods or from different negative samples. Scores are self-evaluated using the official software. Only the [organizer leaderboard](https://tgb.complexdatalab.com/docs/leader_linkprop/#tgbl-flight-v2) can establish listing and rank.

Code, testing, analysis and report drafting used AI assistance. No external data or generative model enters the ranker. Reproduction instructions and the dependency lock are in [README.md](README.md). The implementation is original to this submission, with the local heuristic as a reimplemented control.

## Data attribution

Matthias Schäfer, Martin Strohmeier, Vincent Lenders, Ivan Martinovic and Matthias Wilhelm. [Bringing up OpenSky: A large-scale ADS-B sensor network for research](https://doi.org/10.1109/IPSN.2014.6846743). ACM/IEEE International Conference on Information Processing in Sensor Networks, April 2014.

Martin Strohmeier, Xavier Olive, Jannis Lübbe, Matthias Schäfer and Vincent Lenders. [Crowdsourced air traffic data from the OpenSky Network 2019–2020](https://doi.org/10.5194/essd-13-357-2021). Earth System Science Data 13, 357–366, 2021. [Dataset license](https://zenodo.org/records/7323875/files/LICENSE.txt). The publication distributes no flight records, evaluation candidates or trained models.
