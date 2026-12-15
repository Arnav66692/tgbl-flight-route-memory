# Route memory for tgbl-flight v2

**Test MRR 0.916478 ± 0.000088** · Validation MRR 0.918597 ± 0.000077. These are local five-run means and sample standard deviations using the official py-tgb 2.3.0 evaluator and supplied negatives. [Technical report](REPORT.md) · [Frozen validation evidence](evidence/frozen.json) · [Test evidence](evidence/final.json).

Offline research on daily civil airport pairs. Inputs to the model are directed endpoints, Unix timestamps, and the number of repeated events. It does not use aircraft identifiers, flight numbers, or external data. No operational or tracking use.

## Access and privacy

Review the [TGB flight page](https://tgb.complexdatalab.com/docs/linkprop/#tgbl-flight), [dataset license](https://zenodo.org/records/7323875/files/LICENSE.txt) and [OpenSky terms](https://opensky-network.org/about/terms-of-use). Each researcher must have their own applicable authorization. No data, candidate files, or trained weights are distributed. Keep all intermediate files private. Delete received data and derived local data when required by the license. Publications using the data require citation and notification to OpenSky. The loader requests the archived benchmark from the URL in py-tgb. It does not require live API access.

## Local setup

Use Python 3.12, a CPU with OpenMP support for LightGBM, and a clean project-specific environment. The measured environment uses Apple Silicon with libomp installed. Install the pinned packages and run the checks from this directory.

```sh
export UV_CACHE_DIR="$PWD/.uv-cache" OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
umask 077
uv venv --python 3.12 .venv
uv pip install -r requirements.lock
.venv/bin/python -m unittest -v
.venv/bin/python screen.py
```

The unit tests and synthetic screen need no flight data. The screen uses eight generated negatives per example. It is a development check, and its scores are unrelated to leaderboard placement.

## Benchmark protocol

Only if already authorized, run the following. The flag is an assertion of existing permission. It does not obtain a license.

```sh
.venv/bin/python fetch.py --authorized
.venv/bin/python prepare.py
.venv/bin/python experiment.py pilot --baselines
```

The download is pinned to the official TGB archive size and object ETag. The script also computes SHA-256. Do not substitute third-party pickle files. Preparation reads the v2 CSV in encounter order and assigns endpoint IDs before aggregating same-day pairs. Validation preparation stops at the validation boundary and opens only the supplied validation negatives. Training and validation stay separate. The pilot fits one seed and compares fixed controls on the same validation queries. Its output is in a private experiment directory. An experiment identifier may be used only once per working directory.

## Method and evaluation

* Whole days are the unit of prediction. Before observing a day, every candidate receives a score from the same memory of earlier days. Afterward, memory incorporates that day's events. Duplicates contribute individually to both volume and MRR. Service indicators count distinct days.
* The local control orders by most recent service date, using historical route volume for ties, following [Cornell et al.](https://proceedings.mlr.press/v296/cornell25a.html). It assigns tied ranks to unseen routes using the evaluator. The published [evaluation helper](https://github.com/king/graph-heuristics/blob/main/simple_run_scripts/helpers.py) assigns zero credit to positives missing from the tracker. These are separate conventions.
* The fixed calendar formula combines exponentially discounted route volume, weekly service, reverse-direction frequency and destination activity. The fitted model uses 58 candidate-level features including route and endpoint counts, time since last service, prior gaps, matching weekdays, lag indicators and reverse-direction service. See [routes.py](routes.py) and [learning.py](learning.py) for the exact definitions. Candidate order, current-day activity and other labels from the day are unavailable to the scorer.
* Training samples daily positives in proportion to event multiplicity. At the start of each training block, freeze the list of previously observed routes. Sample up to half the negatives from previously used destinations of the same source, and the rest from outside that history. Remove all positives of that day from the sampling pools. The history flag remains fixed for the block. At evaluation the flag uses the training cutoff, while memory continues to advance.
* Evaluate with [TGB](https://tgb.complexdatalab.com/docs/leader_rules/) v2 official negative sets and py-tgb's NegativeEdgeSampler and Evaluator. Align candidates by source ID, destination ID and original timestamp. Do not regenerate negatives. Compute an event-weighted average over day and candidate-width batches. Check every evaluator batch against an independent midrank calculation.
* Choose hyperparameters on validation only. Freeze the exact five fitted models, then use them for final evaluation with no refitting, early stopping, or post-test selection. Only the organizer's displayed leaderboard can establish rank.

## References

Huang et al., [Temporal Graph Benchmark for Machine Learning on Temporal Graphs](https://arxiv.org/abs/2307.01026), NeurIPS 2023.

Schäfer, Strohmeier, Lenders, Martinovic and Wilhelm, [Bringing Up OpenSky: A Large-scale ADS-B Sensor Network for Research](https://doi.org/10.1109/IPSN.2014.6846743), ACM/IEEE IPSN 2014.

Strohmeier, Olive, Lübbe, Schäfer and Lenders, [Crowdsourced air traffic data from the OpenSky Network 2019–2020](https://doi.org/10.5194/essd-13-357-2021), Earth System Science Data, 2021.

Cornell, Smirnov, Zarzar Gandler and Cao, [On the Power of Heuristics in Temporal Graphs](https://proceedings.mlr.press/v296/cornell25a.html), 2025.

AI assistance was used for implementation, testing, analysis and writing. No pretrained model is used to score routes.

### Selected configuration and final evaluation

The pilot first used ten training negatives, 240 positive draws per eligible training day and 100 boosting rounds. The second configuration used 20 training negatives, 220 positive draws per day and 140 rounds. The chosen configuration uses the second setting for seeds 0 through 4. To reproduce the validation comparison and final model set after the pilot, run

```sh
.venv/bin/python experiment.py matched --width 20 --per-day 220 --rounds 140 --leaves 31
.venv/bin/python experiment.py selected --width 20 --per-day 220 --rounds 140 --leaves 31 --seeds 5
.venv/bin/python finalize.py --freeze selected
.venv/bin/python audit.py --folder .private
```

Review the recorded source versions, five scores and frozen digest. The digest varies with run timing and environment metadata. Use the digest printed for your own run. Only for a final evaluation on an authorized installation, with model selection complete, run

```sh
.venv/bin/python finalize.py --final "$(shasum -a 256 .private/frozen.json | cut -d' ' -f1)"
.venv/bin/python audit.py --folder .private --final
```

The final driver checks code, environment and model digests. It verifies the original training and validation prefix in the complete stream, then scores all five frozen models together in one day-by-day replay. No outcome is used to change a model. A start marker protects against accidental reruns. The public evidence can be checked offline without any benchmark data or packages using `python3 audit.py --final`. This verifies aggregate arithmetic, seed coverage and source hashes. Independent reproduction requires running the benchmark.

The technical details, validation comparisons and limitations are in [REPORT.md](REPORT.md). The archive, model files and intermediate data in `.private/` must stay out of version control.
