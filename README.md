# HF-IDS: Meta-Learning Based Federated Hierarchical IDS for VANETs

HF-IDS is an intrusion detection system for vehicular ad-hoc networks (VANETs). It is trained with **hierarchical federated learning**: vehicles are the clients, roadside units (RSUs) and RSU clusters do intermediate aggregation, and a cloud server does global aggregation. Detection runs as a **three-stage cascade**, and the last stage is **prototypical (meta-learning)**, so it can assign attacks it never saw in training to the right family from a handful of examples.

![Architecture diagram](Architecture%20Diagram.jpg)

## How it works

### Detection cascade

| Stage | Question | Model |
|---|---|---|
| 1 | Is this window **benign or abnormal**? | Transformer encoder |
| 2 | If abnormal, is it a **malfunction or an attack**? | BiLSTM |
| 3 | If it's an attack, **which family** is it? Low-confidence windows are rejected. | Prototypical network encoder |

The split between malfunction and attack follows the VeReMi Extension paper (section IV-C). Faulty sensors are not treated as attackers:

- **Malfunction:** A1–A8 (position and speed faults), A12 (delayed messages)
- **Attack families (Stage 3):**
  - Freeze/Replay: A9, A10, A11
  - DoS: A13, A14, A15
  - Sybil: A16–A19

### Federated hierarchy

- **Clients:** each vehicle's receiver log is one client (24,663 in total).
- **RSU tier:** vehicles are assigned to a 3×3 geographic grid of 9 RSUs using their own GPS. The RSUs are grouped into 3 clusters.
- **Training schedule:** 100 rounds with 200 clients per round. Clients train locally with FedProx (μ = 0.01), with a separate penalty for each stage's model. RSUs aggregate every round, clusters every 5 rounds and the cloud every 10. Models are combined with weighted FedAvg. Stage-3 prototypes are combined as summed vectors and counts.
- **Input features:** 20 features per message, in sliding windows of 10 messages with stride 1.

### Few-shot evaluation

Three attacks, one from each Stage-3 family, are **withheld entirely**: A11 DataReplay, A13 DoS and A18 DoSRandomSybil. Their senders are kept out of training, meta-training and prototype building. At test time, the model has to place their windows in the correct family from only K labelled examples.

## Results

These numbers come from a full run on `MixAll_0024` (CUDA GPU, seed 42, 52 minutes). The test set has 300,000 windows, and its senders do not appear in training. The full output is in [`new/run_log.txt`](new/run_log.txt) and the figures are in [`new/figures/`](new/figures/).

| Evaluation | Accuracy | Macro F1 |
|---|---|---|
| Stage 1 alone: benign vs abnormal | 0.9655 | 0.9636 |
| Stage 2 alone: malfunction vs attack | 0.9550 | 0.9508 |
| Stage 3 alone: attack family | 0.8232 | 0.8051 |
| Stage 3 alone, with rejection | 0.8053 | 0.8266 |
| **Full cascade, end to end** | **0.9046** | **0.7883** |

**Few-shot accuracy on the withheld attacks.** Each value is the share of that attack's windows placed in its correct family. Every K was tested over 200 episodes.

| K | A11 | A13 | A18 | Mean |
|---|---|---|---|---|
| 1 | 0.989 | 0.575 | 0.999 | 0.854 |
| 5 | 1.000 | 0.754 | 1.000 | 0.918 |
| 10 | 0.999 | 0.772 | 1.000 | 0.924 |

**Known weakness:** Freeze/Replay is the hardest family (end-to-end F1 0.44). Almost all of the cascade's family-level loss (98%) comes from it. Its windows are often passed as benign by Stage 1 or classed as malfunctions by Stage 2.

<p>
  <img src="new/figures/09_stage1_roc.png" width="32%" alt="Stage 1 ROC curve">
  <img src="new/figures/18_stage3_confusion_matrix.png" width="32%" alt="Stage 3 confusion matrix">
  <img src="new/figures/20_fewshot.png" width="32%" alt="Few-shot accuracy">
</p>

## Repository contents

| Path | What it is |
|---|---|
| [`Krun.py`](Krun.py) | **Main pipeline (current version).** One run does parsing, the RSU grid, federated training of all three stages, evaluation, figures and an implementation audit. |
| [`Krun_stage1.py`](Krun_stage1.py) | Stage-1 sweep. Trains several Stage-1 variants on the same data and federation, and compares them by AUC and at equal false-alarm rates. It imports `Krun.py`. |
| [`hfids.py`](hfids.py) | Earlier two-stage version: 14 features and 5 attack families. |
| [`new/`](new/) | Output of the full `Krun.py` run: the log and 20 figures. |
| [`hfids_stage1/`](hfids_stage1/) | Output of the Stage-1 sweep. |
| [`VeReMi_Measurement_Report.md`](VeReMi_Measurement_Report.md) | Measurements of the dataset's structure, all taken directly from the files. |
| `*.drawio`, `*.jpg` | Architecture and system diagrams. The `.drawio` files open in [diagrams.net](https://app.diagrams.net). |

## Dataset

The data is **not included in this repository** because of its size (`MixAll_0024` alone is about 12 GB). The model trains on the **`MixAll_0024`** subset of the **VeReMi Extension** dataset (Kamel et al., 2020). It contains 24 hourly chunks and 24,663 vehicle receiver logs (`traceJSON-*.json`).

Download the VeReMi Extension and keep its folder structure:

```
VeReMi-Dataset/
└── MixAll_0024/
    ├── VeReMi_21600_25200_.../
    ├── VeReMi_25200_28800_.../
    └── ...
```

Do not flatten the hourly sub-folders into one. The same vehicle filename appears in more than one hour, so flattening overwrites files.

## Running it

**Requirements:** Python 3, `numpy`, `torch`, `matplotlib` and `scikit-learn`. `orjson` is optional and makes parsing faster. A CUDA GPU is strongly recommended.

```bash
pip install numpy torch matplotlib scikit-learn orjson
python Krun.py --root path/to/VeReMi-Dataset/MixAll_0024 --out results
```

| Option | Default | Meaning |
|---|---|---|
| `--root` | found automatically | Dataset folder |
| `--out` | `./hfids_out` | Where the log and figures are written |
| `--workers` | CPU count − 1 | Parallel parse workers. More workers use more memory. |

**Google Colab:** set `DRIVE_FOLDER` near the top of `Krun.py` to the VeReMi folder in your Google Drive. The script mounts Drive, copies the files to local disk once, and writes results back to Drive.

**Kaggle:** attach the data as a Kaggle Dataset (it is found under `/kaggle/input`), or set `DRIVE_ZIP_ID` to a publicly shared ZIP on Google Drive and turn Internet on.

## References

- J. Kamel, M. Wolf, R. W. van der Heijden, A. Kaiser, P. Urien, F. Kargl. *VeReMi Extension: A Dataset for Comparable Evaluation of Misbehavior Detection in VANETs.* IEEE ICC, 2020.
- Youness et al. *VeMisNet.* Journal of Sensor and Actuator Networks 14(5):100, 2025. This is the source of the attack grouping and the base feature set.
