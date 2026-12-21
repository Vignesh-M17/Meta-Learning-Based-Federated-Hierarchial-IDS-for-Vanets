# MetaFH-IDS: Meta-Learning Based Federated Hierarchical IDS for VANETs

MetaFH-IDS is an intrusion detection system for vehicular ad-hoc networks (VANETs). It is trained with **hierarchical federated learning**: vehicles are the clients, roadside units (RSUs) and RSU clusters do intermediate aggregation, and a cloud server does global aggregation. Detection runs in **two stages**. The second stage is **prototypical (meta-learning)**, so it can assign attacks it never saw in training to the right family from a handful of examples.

![Architecture diagram](Architecture%20Diagram.jpg)

## How it works

### Detection stages

| Stage | Question | Model |
|---|---|---|
| 1. Misbehaviour detection | Is this window **benign or misbehaving**? | Transformer encoder (2 layers, 4 heads) |
| 1L. Honesty score | Re-decides Stage 1 using each **sender's history** of verdicts over time | Per-sender decayed score, with its decay and delay calibrated on validation data |
| 2. Family identification | **Which family** does the misbehaviour belong to? | 3-layer BiLSTM encoder with a prototypical-network classifier |

The 19 VeReMi Extension attacks are grouped into five families, following VeMisNet:

| Family | Attack codes |
|---|---|
| Position | A1–A4 |
| Speed | A5–A8 |
| Freeze/Replay | A9–A12 |
| DoS | A13–A15 |
| Sybil | A16–A19 |

### Federated hierarchy

- **Clients:** each vehicle's receiver log is one client.
- **RSU tier:** vehicles are assigned to a 3×3 geographic grid of 9 RSUs using their own GPS. The RSUs are grouped into 3 clusters.
- **Training schedule:** 100 rounds with 200 clients per round. Clients train locally with FedProx (μ = 0.01). RSUs aggregate every round, clusters every 5 rounds and the cloud every 10. Models are combined with weighted FedAvg. Family prototypes are combined as summed vectors and counts.
- **Input:** 28 features per message, in sliding windows of 10 messages with stride 1. The features cover kinematics, local density, consistency between position and speed, nearest other sender, pseudonym behaviour, send/receive delay, road support and stillness.

### Few-shot evaluation

Three attacks are **withheld entirely**: A11 DataReplay, A13 DoS and A18 DoSRandomSybil. Their senders are kept out of training, meta-training and prototype building. At test time, the model has to place their windows in the correct family from K = 1, 5, 10 or 20 labelled examples, over 200 episodes.

### What a run reports

1. Misbehaviour detection, binary
2. Misbehaviour detection after the honesty score
3. Family identification
4. The complete system, end to end
5. Few-shot family assignment of the withheld attacks

Each comes with precision, recall, F1, FPR and FNR, plus figures.

## Results

Results for `MetaFH_IDS.py` will be added after a full run.

`new/` and `hfids_stage1/` hold outputs from an **earlier three-stage version** of the pipeline. That version is not in this repository. Its numbers do not describe `MetaFH_IDS.py`.

## Repository contents

| Path | What it is |
|---|---|
| [`MetaFH_IDS.py`](MetaFH_IDS.py) | **The full pipeline.** One run does parsing, the RSU grid, federated training, evaluation, figures and an implementation audit. |
| [`new/`](new/), [`hfids_stage1/`](hfids_stage1/) | Logs and figures from the earlier three-stage version (see Results). |
| [`VeReMi_Measurement_Report.md`](VeReMi_Measurement_Report.md) | Measurements of the dataset's structure, all taken directly from the files. |
| `Architecture Diagram.jpg`, `System Diagram.jpg` | Architecture and system diagrams. |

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
python MetaFH_IDS.py --root path/to/VeReMi-Dataset/MixAll_0024 --out results
```

| Option | Default | Meaning |
|---|---|---|
| `--root` | found automatically | Dataset folder |
| `--out` | `./hfids_out` | Where the log and figures are written |
| `--workers` | CPU count − 1 | Parallel parse workers. More workers use more memory. |

**Google Colab:** set `DRIVE_FOLDER` near the top of `MetaFH_IDS.py` to the VeReMi folder in your Google Drive. The script mounts Drive, copies the files to local disk once, and writes results back to Drive.

**Kaggle:** attach the data as a Kaggle Dataset (it is found under `/kaggle/input`), or set `DRIVE_ZIP_ID` to a publicly shared ZIP on Google Drive and turn Internet on.

## References

- J. Kamel, M. Wolf, R. W. van der Heijden, A. Kaiser, P. Urien, F. Kargl. *VeReMi Extension: A Dataset for Comparable Evaluation of Misbehavior Detection in VANETs.* IEEE ICC, 2020.
- Youness et al. *VeMisNet.* Journal of Sensor and Actuator Networks 14(5):100, 2025. This is the source of the attack-family grouping and the base feature set.
