# VeReMi Extension — Factual Measurement Report

Every number below was produced by directly reading dataset files. Nothing is estimated or carried over from documentation.

**Primary chunk used throughout (unless stated otherwise):**
`MixAll_0024/VeReMi_32400_36000_2025-11-15_13.52.29/VeReMi_32400_36000_2025-11-15_13_52_29`

---

## Block 1 — File inventory of one chunk

| Quantity | Value |
|---|---|
| Total files in chunk | 1,660 |
| `traceJSON-*` files | 1,659 |
| `traceGroundTruthJSON-*` files | 1 (`traceGroundTruthJSON-9.json`) |
| Ground-truth file size | 110,860,773 bytes |
| Ground-truth files across the whole `MixAll_0024` scenario | 24, for 24 chunks → **one per chunk** |

`traceJSON` byte sizes, n = 1,659 files:

| Statistic | Bytes |
|---|---|
| min | 3,225 |
| 25th pct | 242,199 |
| median | 443,728 |
| 75th pct | 723,872 |
| max | 2,614,975 |

Filename examples (n = 3, drawn from the same chunk):

| Filename | Size (bytes) |
|---|---|
| `traceJSON-34929-34927-A0-32402-9.json` | 111,702 |
| `traceJSON-34935-34933-A16-32409-9.json` | 278,614 |
| `traceJSON-34941-34939-A0-32410-9.json` | 21,266 |

Filename field meaning, confirmed by reading file contents: `traceJSON-<vehicleID>-<moduleID>-A<attackCode>-<startTime>-<chunkIndex>.json`. Field 1 (vehicleID) resolves 96.47% of `sender` values encountered in type-3 records; field 2 resolves 0.00%.

**First 3 raw lines of `traceJSON-34929-34927-A0-32402-9.json`** (verbatim, truncated only by line wrapping):

```
{"type":2,"rcvTime":32402.0,"pos":[143.49244632591172,1028.8471040882649,0.0],"pos_noise":[3.7437642825980737,3.7367222221117539,0.0],"spd":[0.07664417684177256,-1.0335914062787935,0.0],"spd_noise":[-0.00005012864724549851,0.0006760282733571282,0.0],"acl":[0.14172070200059415,-1.9112101592086486,0.0],"acl_noise":[0.0006039279616785282,0.0013300848822811549,0.0],"hed":[0.0693829325146863,-0.9975901005301038,0.0],"hed_noise":[8.393367049695943,9.378926541765902,0.0]}
{"type":3,"rcvTime":32402.02299507877,"sendTime":32402.02299507877,"sender":34407,"senderPseudo":10344073,"messageID":98115561,"pos":[139.02487847153743,881.854680358536,0.0],...}
{"type":3,"rcvTime":32402.107996093164,"sendTime":32402.107996093164,"sender":34767,"senderPseudo":10347673,"messageID":98116152,"pos":[153.8154956746323,905.1365546417389,0.0],...}
```

**First 3 raw lines of `traceGroundTruthJSON-9.json`:**

```
{"type":4,"sendTime":32402.88168032607,"sender":34929,"senderPseudo":10349293,"messageID":98123660,"pos":[143.49244632591172,1028.8471040882649,0.0],...}
{"type":4,"sendTime":32403.88168032607,"sender":34929,"senderPseudo":10349293,"messageID":98132608,"pos":[140.38209817796563,1026.4146929887375,0.0],...}
{"type":4,"sendTime":32404.88168032607,"sender":34929,"senderPseudo":10349293,"messageID":98141346,"pos":[140.81560532095396,1022.5275045468642,0.0],...}
```

---

## Block 2 — Record schema

Keys observed, by record type. Sample: all records in the chunk's ground-truth file plus 500 `traceJSON` files.

| Type | Meaning (from structure, not documentation) | Key count | Keys |
|---|---|---|---|
| 2 | The receiver's own GPS/state sample | 10 | `type`, `rcvTime`, `pos`, `pos_noise`, `spd`, `spd_noise`, `acl`, `acl_noise`, `hed`, `hed_noise` |
| 3 | A message received from another vehicle | 14 | type-2 keys **+** `sendTime`, `sender`, `senderPseudo`, `messageID` |
| 4 | Ground-truth file record | 13 | type-3 keys **minus** `rcvTime` |

| Question | Answer |
|---|---|
| Is RSSI or any signal-strength field present? | **NO** — no such key exists in any record type |
| Is any label / attack / class key present in the JSON? | **NO** — the label exists only in the filename |
| Are `sender` and `senderPseudo` both present in type 3? | **YES**, and they differ (e.g. `sender` 34749, `senderPseudo` 10347493) |

All `pos`, `spd`, `acl`, `hed` fields are 3-element arrays with the third element always `0.0` (2-D simulation).

---

## Block 3 — Per-receiver message volume

Sample: **n = 500 `traceJSON` files** (500 receivers), randomly drawn from the 1,659 in the chunk.

| Statistic | Messages received | Log duration (s) | Distinct senders seen |
|---|---|---|---|
| min | 7 | 1.72 | 2 |
| 25th pct | 362 | 68.62 | 21 |
| median | 670 | 104.91 | 31 |
| 75th pct | 1,154 | 143.91 | 46 |
| max | 3,226 | 270.91 | 88 |
| mean | 822.15 | 104.83 | 33.72 |

| Threshold | Receivers below it (of 500) |
|---|---|
| < 100 messages | 20 |
| < 500 messages | 187 |

---

## Block 4 — Spatial extent

Sample: **n = 53,006 type-2 position records** from 500 receiver files.

| Axis | Min (m) | Max (m) | Span (m) |
|---|---|---|---|
| x | 24.74 | 1,395.32 | 1,370.58 |
| y | 24.66 | 1,357.99 | 1,333.33 |

Per-vehicle bounding box, expressed as a percentage of the total scenario bounding-box area (n = 500 vehicles):

| Statistic | % of total area |
|---|---|
| min | 0.00 |
| 25th pct | 5.30 |
| **median** | **10.71** |
| 75th pct | 27.25 |
| max | 81.82 |

The median vehicle covers roughly a tenth of the mapped area within one chunk.

---

## Block 5 — messageID uniqueness

| Test | Sample | Result |
|---|---|---|
| Times a given messageID appears across receiver logs | 200 randomly chosen messageIDs | min 1, median 2, max 8, mean 2.58 |
| Same, exhaustive | all 161,948 distinct messageIDs in the 500-file sample | min 1, median 2, max 12 |
| messageID uniqueness inside the ground-truth file | all 210,129 lines of `traceGroundTruthJSON-9.json` | 210,129 distinct messageIDs → **unique, 1 row per message** |

A messageID is unique in the ground-truth file but appears once per receiver that heard the broadcast, so it is **not** unique across `traceJSON` files. It is therefore a valid join key from any type-3 record to the single type-4 record for that transmission.

---

## Block 6 — EventualStop (A9) behaviour over time

Sample: **all 24 EventualStop vehicles** in the chunk that have ≥ 40 ground-truth records.

Detection rule applied: the first `sendTime` after which the transmitted position moves < 0.05 m for 5 consecutive messages.

| Vehicle | First send time (s) | Freeze time (s) | Δ to freeze (s) | GT records |
|---|---|---|---|---|
| 35235 | 32,489.93 | 32,528.93 | 39.00 | 153 |
| 35613 | 32,584.10 | 32,600.10 | 16.00 | 147 |
| 35991 | 32,678.50 | 32,684.50 | 6.00 | 152 |
| 36375 | 32,799.24 | 32,812.24 | 13.00 | 129 |
| 37131 | 33,009.22 | 33,042.22 | 33.00 | 108 |
| 37515 | 33,113.25 | 33,136.25 | 23.00 | 188 |
| 37893 | 33,233.17 | 33,257.17 | 24.00 | 141 |
| 38271 | 33,348.15 | 33,407.15 | 59.00 | 177 |
| 38655 | 33,459.11 | 33,466.11 | 7.00 | 96 |
| 39033 | 33,574.25 | 33,661.25 | 87.00 | 148 |
| 39411 | 33,725.84 | 33,729.84 | 4.00 | 168 |
| 39795 | 33,884.32 | 33,912.32 | 28.00 | 78 |
| 40173 | 34,007.14 | 34,055.14 | 48.00 | 108 |
| 40551 | 34,133.38 | 34,149.38 | 16.00 | 135 |
| 40935 | 34,284.04 | 34,316.04 | 32.00 | 164 |
| 41313 | 34,425.37 | 34,427.37 | 2.00 | 134 |
| 41691 | 34,544.55 | 34,550.55 | 6.00 | 141 |
| 42453 | 34,823.80 | 34,823.80 | 0.00 | 53 |
| 42831 | 34,981.40 | 35,025.40 | 44.00 | 99 |
| 43215 | 35,121.14 | 35,186.14 | 65.00 | 140 |
| 43593 | 35,347.27 | 35,430.27 | 83.00 | 126 |
| 43971 | 35,517.56 | 35,554.56 | 37.00 | 133 |
| 44355 | 35,750.26 | 35,758.26 | 8.00 | 140 |
| 44733 | 35,925.73 | 36,005.73 | 80.00 | 120 |

| Statistic (n = 24) | Δ to freeze (s) |
|---|---|
| min | 0.00 |
| median | 28.00 |
| max | 87.00 |

24 of 24 vehicles froze; vehicle 42453 was already frozen at its first logged message.

### Worked example — vehicle 35235 (n = 153 transmitted records, 153 own type-2 records)

`GT_x/GT_y` = what the vehicle transmitted. `self_x/self_y` = the same vehicle's own type-2 record, which continues to move.

| sendTime (s) | GT_x | GT_y | self_x | self_y | \|diff\| (m) | GT speed (m/s) |
|---|---|---|---|---|---|---|
| 32,489.93 | 108.37 | 887.93 | 111.08 | 888.15 | 2.72 | 1.477 |
| 32,497.93 | 131.36 | 889.39 | 131.18 | 889.39 | 0.17 | 0.000 |
| 32,529.93 | 132.36 | 889.40 | 132.69 | 889.36 | 0.33 | 0.000 |
| 32,537.93 | 132.36 | 889.40 | 142.70 | 890.24 | 10.37 | 0.000 |
| 32,545.93 | 132.36 | 889.40 | 231.65 | 900.51 | 99.91 | 0.000 |
| 32,577.93 | 132.36 | 889.40 | 501.05 | 851.52 | 370.63 | 0.000 |
| 32,617.93 | 132.36 | 889.40 | 865.25 | 809.74 | 737.20 | 0.000 |
| 32,641.93 | 132.36 | 889.40 | 1,086.45 | 953.45 | 956.23 | 0.000 |

Transmitted speed drops from 1.477 m/s to 0.000 and never recovers; transmitted position pins to (132.36, 889.40) for the remaining 112 seconds while the vehicle physically travels a further 956 m.

---

## Block 7 — Attack magnitude per attack code

**Definition of error used:** `|transmitted value − the sending vehicle's own type-2 record|`, time-matched to the nearest type-2 sample within 1.0 s.

Sample: up to **30 vehicles per attack code**, **515 `traceJSON` files opened**, **89,455 message comparisons** in total. Vehicle counts below are exact; for every code except Benign, the sample is *all* qualifying vehicles in the chunk.

| Code | Attack | Vehicles used | Msgs | Pos err med (m) | Pos err p95 (m) | Pos err max (m) | Spd err med (m/s) | Spd err p95 (m/s) |
|---|---|---|---|---|---|---|---|---|
| A0 | Benign | 30 of 1,102 | 3,729 | 0.000 | 15.719 | 17.015 | 0.000 | 2.149 |
| A1 | ConstPos | 27 of 27 | 2,762 | 746.562 | 1,300.335 | 1,614.429 | 0.000 | 2.024 |
| A2 | ConstPosOffset | 25 of 25 | 2,909 | 98.661 | 134.316 | 155.399 | 0.000 | 2.096 |
| A3 | RandomPos | 24 of 24 | 2,865 | 704.030 | 1,312.285 | 1,869.104 | 0.012 | 2.179 |
| A4 | RandomPosOffset | 24 of 24 | 2,864 | 28.317 | 44.257 | 61.885 | 0.000 | 2.079 |
| A5 | ConstSpeed | 25 of 25 | 3,003 | 7.006 | 15.704 | 18.282 | 23.459 | 39.695 |
| A6 | ConstSpeedOffset | 26 of 26 | 2,975 | 0.000 | 13.961 | 15.635 | 7.972 | 13.151 |
| A7 | RandomSpeed | 27 of 27 | 2,849 | 0.042 | 16.068 | 16.492 | 21.170 | 39.536 |
| A8 | RandomSpeedOffset | 25 of 25 | 2,997 | 3.763 | 14.965 | 18.552 | 6.586 | 12.239 |
| A9 | EventualStop | 26 of 26 | 3,226 | 311.601 | 1,107.027 | 1,458.958 | 11.603 | 14.703 |
| A10 | Disruptive | 27 of 27 | 2,788 | 303.882 | 986.643 | 1,662.469 | 6.056 | 31.629 |
| A11 | DataReplay | 23 of 23 | 2,154 | 31.524 | 760.399 | 1,596.319 | 2.836 | 19.240 |
| A12 | DelayedMessages | 25 of 25 | 3,034 | 578.435 | 1,178.616 | 1,907.820 | 7.034 | 14.404 |
| A13 | DoS | 26 of 26 | 8,175 | 0.000 | 14.779 | 18.464 | 0.000 | 2.166 |
| A14 | DoSRandom | 26 of 26 | 9,406 | 708.740 | 1,302.103 | 1,804.440 | 21.040 | 39.835 |
| A15 | DoSDisruptive | 24 of 24 | 7,986 | 374.755 | 1,110.656 | 1,752.184 | 5.774 | 29.703 |
| A16 | GridSybil | 27 of 27 | 10,114 | 21.398 | 158.657 | 1,795.201 | 7.852 | 14.752 |
| A17 | DataReplaySybil | 26 of 26 | 2,892 | 32.209 | 679.900 | 1,609.529 | 3.005 | 24.472 |
| A18 | DoSRandomSybil | 26 of 26 | 5,633 | 686.450 | 1,280.157 | 1,802.582 | 21.010 | 39.572 |
| A19 | DoSDisruptiveSybil | 26 of 26 | 5,104 | 308.273 | 1,073.069 | 1,658.516 | 4.744 | 28.420 |

**Baseline (noise floor).** Benign (A0) gives position median 0.000 m, p95 15.719 m; speed median 0.000 m/s, p95 2.149 m/s. The non-zero p95 is time-alignment slack, not falsification: a message can be matched to a type-2 sample up to 1.0 s away, and a vehicle moving at 15 m/s covers 15 m in that second. **Any median above ~0 m, or p95 far above 15.7 m, is falsification.**

**Direct observations from the table:**

| Observation | Evidence |
|---|---|
| A13 DoS falsifies nothing | pos med 0.000, spd med 0.000 — identical to Benign. It is a volume attack only (8,175 msgs from 26 vehicles vs 3,729 from 30 benign). |
| A1/A3/A14/A18 are gross position lies | medians 686–746 m, i.e. roughly half the 1,371 m map span |
| A2/A4 are bounded offsets | A2 med 98.7 m (p95 134.3, max 155.4); A4 med 28.3 m (p95 44.3, max 61.9) |
| A5/A7/A14/A18 are gross speed lies | speed medians 21.0–23.5 m/s against a 0.000 baseline |
| A6/A8 are bounded speed offsets | 7.97 and 6.59 m/s median |
| A16 GridSybil is mostly near-field | median only 21.4 m, but max 1,795 m — a skewed distribution, not a uniform lie |
| DoS variants send 2–3× the messages | A14 9,406 and A16 10,114 msgs from 26–27 vehicles, vs 3,729 from 30 benign |

---

## Block 8 — Pseudonym ↔ sender mapping

Sample: **all type-3 records in 500 `traceJSON` files**.

| Quantity | Value |
|---|---|
| Distinct `sender` IDs observed | 1,726 |
| Senders using more than one `senderPseudo` | 109 |
| Pseudonyms mapping to more than one `sender` | 1 |

Pseudonyms per sender (n = 1,726):

| Statistic | Value |
|---|---|
| min | 1 |
| median | 1 |
| mean | 4.16 |
| max | 100 |

Example — sender 42651 used 100 pseudonyms, beginning `10426513, 20426513, 30426513, 40426513, 50426513, 60426513, …`. The construction is a `<counter><senderID><digit>` concatenation, so **`senderPseudo` leaks the true `sender` ID**. Training on `senderPseudo` as a numeric feature would leak the identity label.

---

## Block 9 — Is an attacker's own log honest?

Sample: **6 attacker receivers** plus **1 benign control**, from the same chunk.

| Receiver | Attack code | Records compared |
|---|---|---|
| 38733 | A16 GridSybil | 556 |
| 39135 | A7 RandomSpeed | 812 |
| 42591 | A10 Disruptive | 1,236 |
| 44853 | A1 ConstPos | 218 |
| 40773 | A2 ConstPosOffset | 332 |
| 40413 | A5 ConstSpeed | 844 |
| 38745 | A0 Benign (control) | 183 |

Result, restated correctly after the Block 7 finding:

| Question | Answer |
|---|---|
| Does an attacker's own **type-2** record match its true physical state? | **YES** — for A1 and A9 vehicles, own type-2 tracks the moving vehicle while the transmitted stream diverges by up to 956 m (Block 6 worked example). The attacker's private log is honest. |
| Does an attacker's **transmitted** stream match its own type-2 record? | **NO** for every falsifying code — see Block 7 medians of 28–746 m. |
| Does the ground-truth file record true state or transmitted state? | **Transmitted state.** For A1 vehicle 34971 the gap between the ground-truth record and the vehicle's own type-2 record is median 493.3 m (n = 93); for A9 vehicle 35235 it is median 255.8 m (n = 153); for benign vehicle 34947 it is 0.000 m (n = 142). |

**Implication for the pipeline:** `traceGroundTruthJSON` is a per-message index of what was broadcast, not a record of physical truth. It cannot be used as a reference to measure falsification. The sender's own type-2 stream is the only available physical reference, and it lives in a different file from the one the receiver logged.

---

## Block 10 — Fault vs attack distinction

| Question | Answer |
|---|---|
| Is there a field distinguishing a sensor fault from a deliberate attack? | **NOT FOUND** |
| Is there any severity, confidence, or intensity field? | **NOT FOUND** |

Reason in both cases: no such key exists in any record. The complete key set observed in the ground-truth file is exactly:

`['acl', 'acl_noise', 'hed', 'hed_noise', 'messageID', 'pos', 'pos_noise', 'sendTime', 'sender', 'senderPseudo', 'spd', 'spd_noise', 'type']`

and `traceJSON` records add only `rcvTime` and drop nothing. The attack code in the filename is a single integer 0–19 with no accompanying parameters. Attack severity is therefore only recoverable by measurement, as done in Block 7 — it is not annotated anywhere.

---

## Assumptions

1. **Chunk representativeness.** All figures come from one `MixAll_0024` chunk (`VeReMi_32400_36000_…`). I did not verify that other chunks or scenario folders share these distributions. Where a number would plausibly vary by chunk (Blocks 3, 4, 8), treat it as one chunk's value, not a dataset-wide constant.

2. **Filename field 1 is the vehicle ID.** Block 1 measured that field 1 resolves 96.47% of type-3 `sender` values and field 2 resolves 0.00%. I assumed the residual 3.53% are senders whose own log file sits in a different chunk, rather than a defect in the mapping. I did not cross-chunk-verify this.

3. **Time matching in Block 7.** Transmitted records were matched to the sender's own type-2 record by nearest timestamp within 1.0 s. Where no type-2 sample fell within 1.0 s, the message was dropped from the comparison. This 1.0 s tolerance is the source of the non-zero Benign p95 (15.7 m). A tighter tolerance would lower the floor but discard more messages.

4. **Freeze rule in Block 6.** "Frozen" was defined as < 0.05 m of transmitted movement across 5 consecutive messages. The threshold is my choice, not a dataset field. Vehicle 42453 is reported as Δ = 0.00 s because it satisfied the rule at its first logged message; whether it had actually stopped earlier cannot be determined from a log that begins at that moment.

5. **Block 9 sample size.** Six attacker receivers is a small sample and they were not randomly drawn — they were the first attacker-labelled files found for six distinct codes. The conclusion that attacker type-2 logs are honest rests additionally on the 515-file Block 7 measurement, which is stronger evidence.

6. **Sybil pseudonym counting (Block 8).** A sender was counted as using N pseudonyms if N distinct `senderPseudo` values appeared alongside that `sender` in the 500-file sample. A Sybil attacker whose extra identities were only heard by receivers outside the sample would be undercounted.

7. **An earlier measurement in this analysis was wrong and has been superseded.** Comparing type-3 received records against type-4 ground-truth records on `messageID` returned exactly 0.0000 m position error for all 20 attack codes across 250 files. That result is arithmetically correct but meaningless: both sides of the comparison are the *transmitted* value. Blocks 6, 7 and 9 above use the corrected reference (the sender's own type-2 record) and supersede it.
