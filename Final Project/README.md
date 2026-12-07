# CSDS 440 Project — TracIn Bearing Fault Diagnosis

The report is [Grace_Anyalisa_Waneloba_Project_Report.md](Grace_Anyalisa_Waneloba_Project_Report.md). Run commands from the `Project` folder. Python 3.10 or later is recommended. CPU execution is supported; CUDA is not required.

## 1. Install dependencies

```bash
python -m venv .venv
```

Activate on Windows PowerShell: `.venv\Scripts\Activate.ps1`.
On macOS/Linux: `source .venv/bin/activate`.

```bash
python -m pip install -r requirements.txt
```

## 2. Set up data

Download MATLAB drive-end files from the [CWRU Bearing Data Center](https://engineering.case.edu/bearingdatacenter/). Create a `cwru` folder under `Project` and name files as below (e.g. `97.mat`).

| Class | 0 HP | 1 HP | 2 HP | 3 HP |
|---|---:|---:|---:|---:|
| Normal | 97 | 98 | 99 | 100 |
| Ball | 118 | 119 | 120 | 121 |
| Inner race | 105 | 106 | 107 | 108 |
| Outer race | 130 | 131 | 132 | 133 |

Fault diameter: 0.007 inch; outer race at 6 o'clock. The script assumes normal recordings are 48 kHz and fault recordings 12 kHz. Verify metadata before execution. Data are not bundled.

## 3. Run experiments

```bash
python code/CWRU_TracIn_Results.py --data cwru --out results --epochs 20 --validate 12 --noise 0.05
```

This runs centralized CNN training, final-layer TracIn, removal validation, checkpoint ablation and label corruption analysis. Retraining can take substantial time. For a synthetic smoke test only:

```bash
python code/CWRU_TracIn_Results.py --demo --epochs 1 --validate 4 --noise 0 --out demo_results
```

Never use synthetic outputs as CWRU results.

## 4. Expected outputs

| Output | Purpose |
|---|---|
| `training_history.csv`, `accuracy.png`, `loss.png` | Learning curves |
| `prediction_summary.csv`, `classification.csv`, `confusion.png` | Held-out performance |
| `class_influence.csv`, `class_influence.png`, `influence_distribution.png` | Influence patterns |
| `proponents_opponents.csv` | Query-specific ranking |
| `removal_validation.csv`, `per_query_metrics.csv`, `validation_TracInCP.png` | Removal validation |
| `checkpoint_summary.csv`, `checkpoint_ablation.png` | Main extension |
| `debugging_metrics.csv`, `label_debugging.png` | Label corruption experiment |
| `source.txt` | Data provenance |

The report preserves original figures whose exact run configuration is not verified. The script does not reproduce the original ROC or waveform comparison and does not implement classical influence functions. Replace or supplement original figures with actual generated results after running. No real-data execution is claimed for this package.
