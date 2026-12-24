# DNSPrism (proof of concept)

Real-time, explainable detection of DNS-based data exfiltration with a lightweight deep-learning model.

> **Status: early proof of concept (work in progress).**
> The pipeline runs end to end and its tests pass on a synthetic stand-in dataset. It has **not yet been evaluated on CIC-Bell-DNS-EXF-2021**, so this repository reports **no detection or latency results yet**. Numbers will be added only when they come from real, reproducible runs.

Final Year Project (6SENG010C), Informatics Institute of Technology / University of Westminster.
Author: Lalindu Malaka Palliyaguruge. Supervisor: Pasindu Madhuranga Hewawasam.

---

## What this project asks

Existing work reports DNS exfiltration detectors and, separately, explanations for them. What is rarely measured is **what an explanation costs in a real-time setting, and whether that cost and its reliability change between light and heavy exfiltration**. DNSPrism is a controlled, reproducible benchmark for exactly that:

1. How fast is detection on its own (latency, one core, batch size 1)?
2. How much does each explainer add, and does a fast explainer stay faithful to a slow reference?
3. Are explanations stable, and does that differ for light vs heavy exfiltration?

The contribution is an **evaluation protocol and reusable harness**, not a new model. A negative or null result is a valid outcome.

## What is in this repo

| Stage | File | What it does |
|---|---|---|
| Data | `src/data.py` | Loads a CSV, binarises labels, splits **by session**, and raises an error if any session leaks across train/val/test |
| Models | `src/models.py` | Random Forest baseline, MLP baseline, small 1D-CNN, validation-based model selection |
| Explainers | `src/explain.py` | KernelSHAP (slow reference, not ground truth), GradientSHAP (fast candidate), TreeSHAP for the RF |
| Evaluation | `src/evaluate.py` | Deletion-curve fidelity vs random ranking, fidelity retention, top-k Jaccard and rank-correlation stability |
| Timing | `src/timing.py` | Per-stage timing harness (see definitions below) |
| Pipeline | `run_poc.py` | Runs everything and writes `results/poc_results.json` |
| Tests | `tests/test_poc.py` | Split-leakage audit, metric sanity checks, explainer shape checks |

## Quick start

```bash
git clone https://github.com/lalindumalaka/DnsPrism_POC.git
cd DnsPrism_POC
python -m venv .venv
# Windows: .venv\Scripts\activate     Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

pytest -q                       # 5 tests
python run_poc.py --synthetic   # smoke test only, NOT a result
```

### Running on a real dataset

```bash
python run_poc.py --csv path/to/file.csv \
    --label-col <label column> --session-col <session/flow id column> \
    [--category-col <light/heavy column>] --n-explain 200
```

- Non-numeric columns are dropped; any value in the label column other than `benign`, `0` or `Benign` is treated as an attack.
- Do not commit dataset files. The `.gitignore` excludes `*.csv` and `data/`.
- The column mapping has **not** been verified against the real dataset files yet.

## Measurement protocol

Timestamps for each query:

| Stamp | Meaning |
|---|---|
| t0 | sample received |
| t1 | preprocessing done |
| t2 | label returned |
| t3 | attribution returned |

Reported latencies: preprocessing = t1-t0, detection = t2-t1, explanation = t3-t2 (**flagged queries only**), end-to-end verdict = t2-t0.

Controls: CPU only, one thread, batch size 1, first 100 queries discarded as warm-up, `time.perf_counter_ns`, p50/p95/p99 reported. Slow explainers run on a fixed stratified sample, not the full test set.

Fidelity: mean prediction drop when features are masked most-important-first, compared with random order. Retention = fast explainer's drop / KernelSHAP's drop.
Stability: top-5 Jaccard and Spearman correlation between explanations of a sample and of slightly perturbed copies whose predicted class is unchanged.

## Known limitations

- **No real-data results yet.** Any number from `--synthetic` only shows that the code runs.
- **Model input.** The 1D-CNN currently convolves over an ordered tabular feature vector. Feature order is arbitrary, so the RF and MLP baselines exist to test whether convolution helps. A character-level model on query strings may be a better primary model if the data supports it.
- **KernelSHAP is a reference, not ground truth.** Agreement with it is evidence of similarity, not of correctness.
- **Timing scope.** t0 to t1 covers scaling of precomputed features, not live packet capture or feature extraction. Alert timing (t4) is not implemented.
- **Light vs heavy** follows the dataset's own exfiltration file-size grouping, not query rate.

## Roadmap

- [ ] Load and audit CIC-Bell-DNS-EXF-2021 (stateful and stateless variants)
- [ ] Choose input representation (tabular features vs query characters) using a pilot run
- [ ] Fix latency and fidelity targets after the pilot, then freeze them
- [ ] Statistical testing (Wilcoxon with Holm correction, effect sizes, bootstrap CIs)
- [ ] LIME and a perturbation-strength sweep
- [ ] FastSHAP as a stretch goal, with a go/no-go checkpoint
- [ ] t4 alerting and an end-to-end demo

## Ethics and data

Uses only publicly released research datasets. No live networks, personal data or human participants are involved. Dataset licences and terms remain with their owners; this repository does not redistribute data.

## Licence

No licence has been chosen yet, so all rights are reserved by default. A licence will be added deliberately before any public release.
