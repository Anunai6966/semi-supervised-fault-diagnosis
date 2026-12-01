# Semi-Supervised Fault Diagnosis for Electrical Machines

Self-training, label spreading and co-training compared against a supervised
baseline for detecting machine faults from sensor data (temperature,
vibration, current) when labels are scarce.

**Context:** B.Tech major project (group project), Sri Indu Institute of
Engineering and Technology, 2025–26. This repository contains only the
machine-learning code (not the web dashboard).

## What is implemented
- Preprocessing (`StandardScaler`, fit on training rows only) and simple statistical features
- **Supervised baseline** – random forest on the labelled rows only
- **Self-training** – `SelfTrainingClassifier` with a random-forest base, confidence threshold 0.9
- **Label spreading** – graph-based (kNN kernel) via scikit-learn
- **Co-training** – my own minimal two-view implementation (`src/common.py`)
- Evaluation: accuracy and macro-F1, 10 random seeds × 6 label fractions, paired comparison vs. baseline
- `src/train_model.py`: end-to-end training script that saves a model with joblib

## Data
Synthetic data from `make_synthetic()` — **not real measurements.** 3,000 rows,
25 % faults. A hidden "load" variable shifts all three sensors, so classes
overlap (a loaded healthy machine can look like a lightly loaded faulty one).
To use real data, pass a CSV: `--data data/sensors.csv --label-col fault`
(columns: `temperature, vibration, current, fault`).

## Results (my own run, synthetic data, 10 seeds)
Macro-F1 on a held-out test set, mean ± std:

| labelled | supervised | self-training | label-spreading | co-training |
|---|---|---|---|---|
| 1 %  | 0.757 ± 0.048 | **0.775 ± 0.036** | 0.729 ± 0.071 | 0.675 ± 0.104 |
| 2 %  | 0.795 ± 0.024 | **0.804 ± 0.030** | 0.772 ± 0.024 | 0.776 ± 0.023 |
| 5 %  | 0.812 ± 0.022 | **0.818 ± 0.017** | 0.789 ± 0.021 | 0.794 ± 0.015 |
| 10 % | 0.817 ± 0.017 | **0.827 ± 0.013** | 0.797 ± 0.018 | 0.797 ± 0.016 |
| 20 % | 0.822 ± 0.017 | **0.831 ± 0.019** | 0.813 ± 0.012 | 0.803 ± 0.012 |
| 50 % | 0.825 ± 0.011 | 0.827 ± 0.014 | 0.824 ± 0.013 | 0.798 ± 0.010 |

![label efficiency](results/label_efficiency.png)

**Reading the numbers honestly**
- Self-training beat the baseline on average at every fraction, but the gain is
  small (≈ +0.01 F1) and not always consistent: it won in 7/10 seeds at 1–2 %
  labels, 9–10/10 at 10–20 %, and only 5/10 at 50 % (see
  `results/paired_gain_vs_supervised.csv`).
- Label spreading and my co-training did **not** beat the baseline here.
  Co-training is weak because my two feature views are not independent
  (all features derive from the same three sensors), which its theory assumes.
- Results come from synthetic data; they say nothing yet about real machines.

## Limitations
- Synthetic data, binary fault/normal only, no time-series/frequency features
- No real-time deployment or dashboard in this repo
- Hyper-parameters (threshold 0.9, 100 trees) were not tuned

## Run it
```bash
pip install -r requirements.txt
python src/train_model.py        # trains + saves saved_models/fault_model.joblib
python src/experiment.py         # ~2–3 min; writes results/
python src/experiment.py --quick # fast smoke test
pytest -q                        # unit tests
```

## Licence
MIT
