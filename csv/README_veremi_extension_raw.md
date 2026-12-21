# VeReMi Extension — flat parquet export

**File:** `veremi_extension_raw.parquet`
**Rows:** 130,565,387 **Columns:** 36 **Size:** 9.62 GB
**Source:** VeReMi Extension (Kamel et al., IEEE ICC 2020), 65.5 GB of raw
JSON-Lines traces, 133,701 files across 39 scenario folders.

A faithful flattening of the raw dataset. Every JSON key became a column,
every value a cell, arrays split by index. **No feature engineering, no
filtering, no aggregation, no numeric encoding.** 130,565,387 rows in the
source, 130,565,387 rows here.

---

## 1. How to open it

It is ~9.6 GB compressed and expands to roughly **35–40 GB** as a pandas
DataFrame. A plain `pd.read_parquet()` will exhaust most machines.

```python
import pandas as pd
import pyarrow.parquet as pq

# a few columns over all 130M rows - fast, a few hundred MB
d = pd.read_parquet('veremi_extension_raw.parquet',
                    columns=['record_source', 'type', 'attacker_name'])

# the rows you probably want: messages actually received
tbl = pq.read_table('veremi_extension_raw.parquet',
                    filters=[('record_source', '==', 'traceJSON'),
                             ('type', '==', 3)])
df = tbl.to_pandas()
```

Column selection and row filters are pushed down to the file, so you only pay
for what you read. Requires `pyarrow`.

---

## 2. Columns

### Provenance (added — not in the JSON)
| Column | Meaning |
|---|---|
| `record_source` | `traceJSON` or `traceGroundTruthJSON` |
| `scenario` | scenario folder, e.g. `ConstPos_0709` |
| `chunk_dir` | simulation chunk directory |
| `source_file` | original filename, verbatim |

### Label (derived from the filename — see §4)
| Column | Meaning |
|---|---|
| `attacker_code` | literal code from the filename, e.g. `A1`. Blank if unknown. |
| `attacker_name` | its documented meaning, e.g. `ConstPos`. Blank if unknown. |

### Straight from the JSON
| Column | Present on |
|---|---|
| `type` | all rows (2, 3 or 4) |
| `rcvTime` | types 2, 3 |
| `sendTime` | types 3, 4 |
| `sender`, `senderPseudo`, `messageID` | types 3, 4 |
| `pos_0/1/2`, `pos_noise_0/1/2` | all rows |
| `spd_0/1/2`, `spd_noise_0/1/2` | all rows |
| `acl_0/1/2`, `acl_noise_0/1/2` | all rows |
| `hed_0/1/2`, `hed_noise_0/1/2` | all rows |

`pos`/`spd`/`acl`/`hed` are position, speed, acceleration, heading; the
`_noise` variants are the sensor-error model. The `_2` (z) component is
always 0 — this is a 2D scenario — and was kept because it is in the source.

**Blank cells are meaningful.** A type 2 record has no `sender` because it is
the vehicle's own state, not a message from anyone. That is faithful to the
source, not a parsing failure.

---

## 3. THREE THINGS THAT WILL BITE YOU

### 3.1 Type 4 describes the SAME events as type 3
`traceGroundTruthJSON` logs every message **as transmitted**; `traceJSON`
logs what each vehicle **received**. They are two views of one event stream,
which is exactly what makes the dataset useful — you can compare a claim
against the truth. But any aggregate over the whole table double-counts.

**Always filter first:**
```python
observed = df[df.record_source == 'traceJSON']            # what was seen
truth    = df[df.record_source == 'traceGroundTruthJSON'] # what was sent
```

### 3.2 A vehicle is NOT identified by `sender` alone
OMNeT++/VEINS renumbers vehicles from scratch in every simulation run, so
`sender = 9993` in one chunk is a different car from `sender = 9993` in
another. The true key is:

```python
df.groupby(['scenario', 'chunk_dir', 'sender'])
```

Grouping on `sender` alone silently merges unrelated vehicles. It also
invalidates any train/test split built on vehicle identity.

### 3.3 About 3–5% of rows have a blank label
The attacker type exists only in filenames. When a message's sender has its
own log in an adjacent time chunk, there is no filename here to read, and the
label is genuinely unknowable. Not a parser bug — the information is not in
the data.

```python
labelled = df[df.attacker_code != '']
```

---

## 4. Where the label comes from

No JSON record contains the attack type. It appears only in the filename:

```
traceJSON-<vehicleID>-<x>-A<code>-<pseudo>-<chunk>.json
                            ^^^^^^
```

The parser builds a `{vehicleID → code}` map from **every** filename in a
chunk, then labels each row by its `sender` (or, for type 2, the file's own
vehicle). Verified: 96.47% of `sender` values resolve against a field-1 map,
0.00% against field-2 — so field 1 is unambiguously the vehicle ID that
appears as `sender` in other vehicles' logs.

### Attack codes
```
A0  Benign          A5  ConstSpeed         A10 Disruptive       A15 DoSDisruptive
A1  ConstPos        A6  ConstSpeedOffset   A11 DataReplay       A16 GridSybil
A2  ConstPosOffset  A7  RandomSpeed        A12 DelayedMessages  A17 DataReplaySybil
A3  RandomPos       A8  RandomSpeedOffset  A13 DoS              A18 DoSRandomSybil
A4  RandomPosOffset A9  EventualStop       A14 DoSRandom        A19 DoSDisruptiveSybil
```

### Independent validation
Group ConstPos senders by true identity and count distinct positions:

```python
g = (df[(df.attacker_name == 'ConstPos') & (df.type == 3)]
       .groupby(['scenario', 'chunk_dir', 'sender'])['pos_0'].nunique())
```
Result: **median 1, minimum 1** — ConstPos attackers are frozen, exactly as
the attack name implies. Random or misaligned labels would show hundreds of
distinct positions, since real vehicles move. This is the end-to-end check
that the label join is correct.

---

## 5. Two properties of the dataset worth knowing

**`rcvTime == sendTime` on every single row.** The simulation does not model
propagation delay. Measured across 320,855 MixAll rows and all 14,910
attacker rows in `DelayedMessages_1416`: zero non-zero differences. The
DelayedMessages attack therefore cannot be detected from timing in this
dataset — only from content.

**Benign traffic is heavily redundant across folders.** The 38 per-attack
folders each re-simulate the same road network with one attack plus their own
benign background, so benign rows repeat with only simulation noise between
them. Harmless for analysis; it will skew a model trained directly on this
file. `MixAll_0024` is the exception — one simulation containing all 19
attacks at a 30% penetration rate, and the authors' intended test bench.

---

## 6. Caveat on completeness

The parser skips unparseable JSON lines silently and did not count them. On
machine-generated data that count is expected to be zero, but it was not
instrumented, so 130,565,387 cannot be formally asserted to equal the source
line count. Say so if it matters, and the export can be re-run with a
counter.

---

*Generated by `json_to_csv.py`. Source: https://github.com/josephkamel/f2md*
