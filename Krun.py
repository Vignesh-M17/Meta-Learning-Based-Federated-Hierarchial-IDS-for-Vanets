"""
============================================================================
HF-IDS
A Meta-Learning Based Federated Hierarchical Intrusion Detection System
for Vehicular Ad-hoc Networks
============================================================================

    python hfids.py --root <VeReMi root> --out <output dir>

One file, one run, nothing reused from a previous run and nothing written
to disk between stages.

    1  parse raw traceJSON  ->  20 features per message, stride-1 windows
    2  geographic 3x3 RSU grid from each receiver's own GPS
    3  federated training: ALL THREE stages inside every round
    4  evaluation: five classifications, full metric set on each
    5  figures
    6  implementation audit

Requires: numpy, torch, matplotlib, scikit-learn, orjson (optional).
============================================================================
"""

import argparse
import bisect
import hashlib
import math
import os
import re
import sys
import time
from collections import Counter, defaultdict, deque
from concurrent.futures import (ProcessPoolExecutor, ThreadPoolExecutor,
                                as_completed)
from pathlib import Path

import shutil
import subprocess
import threading
import zipfile

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import confusion_matrix, roc_curve, roc_auc_score

try:
    import orjson as _json
except ImportError:
    import json as _json


def loads(b):
    return _json.loads(b)


# ============================================================================
# CONFIG
# ============================================================================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# --- data -------------------------------------------------------------------
# ============================================================================
# WHERE THE DATASET COMES FROM  —  Colab (Drive) or Kaggle
# ============================================================================
# COLAB  — your Drive is mounted and the folder is read directly. Set
#          DRIVE_FOLDER to the path of the VeReMi folder inside your Drive,
#          as it appears after mounting. Nothing is downloaded or re-uploaded.
#
# KAGGLE — Google Drive cannot be mounted; that is a Colab feature. Attach the
#          data as a Kaggle Dataset (found under /kaggle/input automatically),
#          or set DRIVE_ZIP_ID to the file ID of a ZIP on Drive shared as
#          "Anyone with the link", with Internet switched ON.
#
# Leave the one you are not using empty.

DRIVE_FOLDER = "/content/drive/MyDrive/VANETS - IDS"     # <-- Colab: your path
DRIVE_ZIP_ID = ""                                        # <-- Kaggle: zip ID

# Reading 24,663 small files straight through the Drive mount is slow, because
# every file is a separate request to Google. They are copied to the local disk
# once and parsed from there. Set this to False to read through the mount
# anyway, if local disk is short.
COPY_TO_LOCAL = True

# Colab wipes /content when the session ends, so results are written back to
# Drive and survive. Change this if you want them somewhere else in your Drive.
COLAB_OUT = "/content/drive/MyDrive/hfids_out"


KAGGLE_INPUT = Path("/kaggle/input")
KAGGLE_WORK = Path("/kaggle/working")


def _on_kaggle():
    return KAGGLE_WORK.exists() or bool(
        os.environ.get("KAGGLE_KERNEL_RUN_TYPE"))


def _on_colab():
    """Kaggle's own image ships the google.colab package, so importing it is
    not a test for Colab -- that test put a Kaggle run down the Drive-mount
    branch, which fails with NotImplementedError. Kaggle is checked first, and
    Colab is then identified by the same marker file that Colab's own
    drive.mount() looks for."""
    if _on_kaggle():
        return False
    return (Path("/var/colab/hostname").exists()
            or bool(os.environ.get("COLAB_RELEASE_TAG")))


ON_KAGGLE = _on_kaggle()
ON_COLAB = _on_colab()
if ON_COLAB:
    LOCAL_DIR = Path("/content/veremi_local")
elif ON_KAGGLE:
    LOCAL_DIR = KAGGLE_WORK / "veremi"
else:
    LOCAL_DIR = Path("./veremi")


def _has_traces(folder, max_dirs=20000):
    """True if this folder holds at least one matching trace file.

    The walk is bounded: an attached Kaggle Dataset can hold hundreds of
    thousands of unrelated files, and this is only a probe.
    """
    folder = Path(folder)
    if not folder.exists():
        return False
    seen = 0
    for dirpath, _d, filenames in os.walk(folder):
        seen += 1
        if seen > max_dirs:
            return False
        for fn in filenames:
            if "traceJSON" in fn and fn.endswith(".json"):
                if not SUBSET or SUBSET in str(Path(dirpath) / fn):
                    return True
    return False


def _trace_files(folder):
    out = []
    for dirpath, _d, filenames in os.walk(folder):
        for fn in filenames:
            if "traceJSON" in fn and fn.endswith(".json"):
                p = Path(dirpath) / fn
                if not SUBSET or SUBSET in str(p):
                    out.append(p)
    return out


def _copy_local(src, threads=48):
    """Copy the trace files from the Drive mount to local disk, in parallel.

    Every file read through the Drive mount is a separate round trip to
    Google, so a serial copy of 24,663 small files spends nearly all its time
    waiting. The wait is network latency, not work, so threads overlap it --
    this is the one place in the pipeline where threads beat processes.
    Interrupted copies resume: files already present are skipped.
    """
    src = Path(src)
    # A marker, not "are there files here": an interrupted copy leaves plenty
    # of files behind and would otherwise look finished.
    marker = LOCAL_DIR / ".copy_complete"
    if marker.exists():
        print(f"  already copied to local disk this session "
              f"({marker.read_text().strip()} files)")
        return LOCAL_DIR
    print("  listing files on the Drive mount (one slow pass) ...")
    t0 = time.time()
    files = _trace_files(src)
    if not files:
        raise SystemExit(f"no traceJSON files matching '{SUBSET}' under {src}")
    print(f"  found {len(files):,} files in {time.time()-t0:.0f}s")

    # Keep the folder structure. MixAll_0024 holds one sub-folder per hour of
    # the simulated day, and the SAME vehicle appears in several of them under
    # the SAME filename. Flattening into one directory silently overwrites
    # those duplicates and loses files.
    pairs = []
    for f in files:
        try:
            rel = f.relative_to(src)
        except ValueError:
            rel = Path(f.name)
        pairs.append((f, LOCAL_DIR / rel))
    for d in {q.parent for _f, q in pairs}:
        d.mkdir(parents=True, exist_ok=True)
    todo = [(f, q) for f, q in pairs if not q.exists()]
    if not todo:
        print("  everything was already copied")
        marker.write_text(str(len(files)))
        return LOCAL_DIR
    if len(todo) < len(files):
        print(f"  resuming: {len(files)-len(todo):,} of {len(files):,} already "
              f"on local disk")

    print(f"  copying {len(todo):,} files with {threads} threads ...")
    t0 = time.time()
    done = 0
    lock = threading.Lock()

    def one(pair):
        nonlocal done
        shutil.copyfile(pair[0], pair[1])
        with lock:
            done += 1
            if done % 2000 == 0 or done == len(todo):
                el = time.time() - t0
                print(f"    {done:>7,}/{len(todo):,}  {el:6.0f}s  "
                      f"({done/max(el,1e-9):5.0f} files/s, "
                      f"eta {el/done*(len(todo)-done):5.0f}s)", flush=True)

    with ThreadPoolExecutor(max_workers=threads) as ex:
        list(ex.map(one, todo))
    marker.write_text(str(len(files)))
    print(f"  copied in {(time.time()-t0)/60:.1f} min")
    return LOCAL_DIR


def resolve_root(explicit=None):
    """Find the dataset, cheapest source first."""
    if explicit and _has_traces(explicit):
        print(f"  dataset source      : path given on the command line")
        return Path(explicit)

    if (LOCAL_DIR / ".copy_complete").exists() or (
            not ON_COLAB and _has_traces(LOCAL_DIR)):
        print(f"  dataset source      : local copy from earlier in this session")
        return LOCAL_DIR

    # ---- Colab: mount the Drive and read the folder ------------------------
    if ON_COLAB:
        mount = Path("/content/drive")
        mydrive = mount / "MyDrive"
        mounted = mydrive.is_dir() and any(mydrive.iterdir())
        if not mounted:
            from google.colab import drive
            if mount.exists() and not mount.is_mount():
                # Ordinary local folders on the mountpoint stop Colab mounting
                # with "Mountpoint must not already contain files".
                print(f"  clearing stale local folders at {mount} ...")
                shutil.rmtree(mount, ignore_errors=True)
            print("  mounting Google Drive ...")
            drive.mount(str(mount))
        folder = Path(DRIVE_FOLDER)
        if not folder.exists():
            raise SystemExit(
                f"DRIVE_FOLDER does not exist: {folder}\n"
                f"  Open the file browser on the left of the Colab window,\n"
                f"  find the VeReMi folder under drive/MyDrive, right-click it\n"
                f"  and choose 'Copy path', then paste that into DRIVE_FOLDER\n"
                f"  near the top of this file.")
        print(f"  dataset source      : Google Drive, mounted ({folder})")
        return _copy_local(folder) if COPY_TO_LOCAL else folder

    # ---- Kaggle: an attached Dataset, else a zip from Drive ----------------
    if KAGGLE_INPUT.exists():
        for cand in sorted(KAGGLE_INPUT.iterdir()):
            if _has_traces(cand):
                print(f"  dataset source      : attached Kaggle Dataset "
                      f"({cand.name})")
                return cand

    if not DRIVE_ZIP_ID:
        raise SystemExit(
            "No dataset found.\n"
            "  On Kaggle, Google Drive cannot be mounted -- that is a Colab\n"
            "  feature. Either attach the data as a Kaggle Dataset, or put a\n"
            "  ZIP of it on Drive, share it as 'Anyone with the link', and set\n"
            "  DRIVE_ZIP_ID near the top of this file, with Internet ON.\n"
            "  To read the folder directly from Drive, run this on Colab\n"
            "  instead and set DRIVE_FOLDER.")

    try:
        import gdown
    except ImportError:
        print("  installing gdown ...")
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "gdown"],
                       check=True)
        import gdown

    LOCAL_DIR.mkdir(parents=True, exist_ok=True)
    zip_path = LOCAL_DIR / "veremi.zip"
    if not zip_path.exists():
        print(f"  downloading the dataset zip from Google Drive ...")
        gdown.download(id=DRIVE_ZIP_ID, output=str(zip_path), quiet=False)
    if not zip_path.exists():
        raise SystemExit(
            "The Drive download produced no file. Check the ID, that the file "
            "is shared as 'Anyone with the link', and that Internet is ON.")
    print(f"  extracting {zip_path.stat().st_size/1e9:.2f} GB ...")
    t0 = time.time()
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(LOCAL_DIR)
    zip_path.unlink()
    print(f"  extracted in {time.time()-t0:.0f}s")
    if not _has_traces(LOCAL_DIR):
        raise SystemExit(
            f"The zip extracted but no traceJSON files matching '{SUBSET}' "
            f"were found under {LOCAL_DIR}.")
    print(f"  dataset source      : zip downloaded from Google Drive")
    return LOCAL_DIR


SUBSET = "MixAll_0024"
WINDOW = 10                       # messages per window
STRIDE = 1                        # overlapping windows
DSRC_RANGES = (100.0, 200.0, 300.0)
DENSITY_W = 1.0                   # s, neighbourhood temporal window (project default)
RATE_W = 10.0                     # s, transmission-rate window (project default)
SEP_CAP = 1000.0                  # m, value used for "nothing else nearby"
                                  # so the nearest-other-sender feature stays
                                  # bounded when a sender is alone
MOVE_EPS = 0.5                    # m, below this the direction of travel is
                                  # noise and the heading check is skipped

# ============================================================================
# TAXONOMY — benign / malfunction / attack, and the attack families, all
# assigned AT PARSE TIME
# ============================================================================
# The family is the label. It is assigned while the window is being built, not
# after classification, so every stage downstream sees the family code and
# never the individual attack. The raw attack code is kept only to print the
# per-attack window counts and to drive the withheld-class rule below.
#
# SOURCE — Youness et al., VeMisNet, J. Sens. Actuator Netw. 14(5):100, 2025.
# Position A1-A4, Speed A5-A8, Freeze/Replay A9-A12, DoS A13-A15, Sybil A16-A19.
# ---- THE THREE-WAY TAXONOMY, from the dataset paper -----------------------
# VeReMi Extension, section IV-C: "We make the distinction between
# malfunctions and attacks. The former constitutes non-malicious behaviors
# that results from a malfunctioning OBU or vehicle sensors while the latter
# is malicious behavior of vehicles intentionally sending wrong information."
#
#   malfunctions (C.1) : A1-A4 position, A5-A8 speed, A12 delayed messages
#   attacks      (C.2) : A9 EventualStop, A10 Disruptive, A11 DataReplay,
#                        A13-A15 DoS, A16-A19 Sybil
#
# This is the authors' own split, not a grouping chosen here, and it is the
# reason A12 DelayedMessages sits with the malfunctions rather than with
# Freeze/Replay as it used to. Its old family mixed two attacks with one
# malfunction, which gave that family the worst precision in the matrix.
MALFUNCTION_CODES = (1, 2, 3, 4, 5, 6, 7, 8, 12)

# Stage 1 decides benign vs abnormal, Stage 2 decides malfunction vs attack,
# and only attacks reach Stage 3. FAMILIES is therefore the ATTACK families
# alone -- the malfunction side terminates at Stage 2 and is never subdivided.
FAMILIES = {
    1: ("Freeze/Replay", [9, 10, 11]),
    2: ("DoS",           [13, 14, 15]),
    3: ("Sybil",         [16, 17, 18, 19]),
}
BASE_CLASSES = sorted(FAMILIES)                       # [1, 2, 3]
FAMILY_NAME = {f: nm for f, (nm, _) in FAMILIES.items()}
FAMILY_OF = {a: f for f, (_, atks) in FAMILIES.items() for a in atks}

# --- withheld for the few-shot evaluation ----------------------------------
# ONE attack from each Stage-3 family, so every few-shot class reaches the
# prototypical stage and all three face the same 3-way choice. The previous
# set (A3, A8, A11) withheld two MALFUNCTIONS, which under this architecture
# would never reach Stage 3 at all and so could not be few-shot tested.
#
# Every sender of these three is routed to its own split and is absent from
# training, meta-training and prototype construction. Each still belongs to a
# family the model has seen, so the test measures adaptation to an unseen
# ATTACK inside a known family -- family level, never attack level.
HELD_OUT = (11, 13, 18)           # A11 DataReplay       (Freeze/Replay)
                                  # A13 DoS              (DoS)
                                  # A18 DoSRandomSybil   (Sybil)


def stage_label(code):
    """Raw attack code -> 0 benign | 1 malfunction | 2 attack.

    Works on the RAW code, never on the family: the family of a malfunction is
    0 (it has none, because Stage 3 only sees attacks), so the family label
    cannot tell benign and malfunction apart."""
    c = np.asarray(code)
    out = np.full(c.shape, 2, dtype=np.int64)
    out[c == 0] = 0
    out[np.isin(c, MALFUNCTION_CODES)] = 1
    return out


STAGE_NAMES = ["benign", "malfunction", "attack"]


SPLIT_TRAIN, SPLIT_VAL = 70, 80   # blake2b(sender) % 100 cut points
MIN_WINDOWS = 20                  # a client needs this many training windows

# --- RSU tier ---------------------------------------------------------------
GRID = 3                          # 3 x 3 geographic grid
N_RSU = GRID * GRID               # 9 roadside units
N_CLUSTER = 3                     # 3 clusters, 3 RSUs each

# --- federation -------------------------------------------------------------
ROUNDS = 100
CLIENTS_PER_ROUND = 200
LOCAL_EPOCHS = 2
CLUSTER_EVERY = 5                 # was 2; at 2 an RSU held its own model for
                                  # only one round before being overwritten
CLOUD_EVERY = 10
MU = 0.01                         # FedProx proximal coefficient, client side
LR = 1e-3
BATCH_SIZE = 256
GRAD_CLIP = 5.0
DROPOUT = 0.2
GN_GROUPS = 8                     # GroupNorm groups over the 64-unit dense layer

# Stage-1 transformer. Sized to land within a few per cent of the BiLSTM it
# replaced (155,906 against 152,098) so the sweep compared architectures
# rather than model sizes.
TF_DMODEL, TF_LAYERS, TF_HEADS, TF_FF = 96, 2, 4, 192
MAX_LOCAL = 4000                  # cap on a client's windows used per round

# --- stage 2 ----------------------------------------------------------------
EMB_DIM = 64
K_SUPPORT = 5                     # K' local support samples
PROTO_MIN = 2 * K_SUPPORT + 1     # min local windows for a local prototype
FEWSHOT_K = (1, 5, 10, 20)
FEWSHOT_EPISODES = 200
FEWSHOT_QUERIES = 5
# --- multi-criteria prototype score -----------------------------------------
# The score a query gets for a family is no longer the distance alone. It is
# the distance measured against how WIDE that family is, plus a penalty for
# width so a loose family cannot win everything by being loose:
#
#     score = - d / (2 * spread)  -  BETA * log(spread)
#
# For unit-length embeddings a family's spread is exactly 1 - |mean|^2, so it
# costs no extra statistic: the same sums and counts already aggregated for the
# prototypes carry it. The code previously discarded |mean| when it normalised.
#
# BETA is NOT the textbook Gaussian value (which would be EMB_DIM/2 = 32). At
# that weight the width penalty swamps the distance term and hands every query
# back to the tightest family, which is the failure the score exists to fix.
# Measured on a synthetic pair of families (one tight, one wide) by counting
# how many boundary queries the score moves off the distance's answer:
#     BETA   0.0   0.1   0.25   0.5   0.72   1.0   2.0   32.0
#     moved   14    12     10     6      3     0     0      0   (of 41)
# So the term is already inert by 1.0. 0.25 keeps a real width penalty while
# leaving the normalisation able to act.
BETA = 0.25                       # weight on the width penalty — UNTUNED
N0 = 1000.0                       # shrinkage: a family with this many windows
                                  # is trusted half on its own spread, half on
                                  # the pooled one. At our class sizes this is
                                  # near-inert; it guards the early rounds.
SPREAD_FLOOR = 1e-3               # a perfectly tight family would divide by 0

# --- multi-objective Stage-2 loss -------------------------------------------
#   1  prototypical cross-entropy  — land nearest the right prototype
#   2  compactness                 — sit CLOSE to your own prototype
#   3  supervised contrastive      — stay far from other families' windows
# 1 is relative, 2 is absolute, so they are genuinely different objectives: a
# window 3.0 from its own prototype and 3.5 from the next satisfies 1 and
# fails 2. 3 is inactive on a client holding one family — there are no
# negative pairs to push against — and contributes zero on those rounds.
LAMBDA_COMPACT = 0.1              # UNTUNED
LAMBDA_CONTRAST = 0.01            # UNTUNED. Was 0.1 in the 2026-10-08 run,
                                  # where the contrastive term held about
                                  # two thirds of the loss VALUE while falling
                                  # only 6% over 100 rounds -- large but almost
                                  # flat. Set to 0.01 to put it on comparable
                                  # footing with the prototypical term. The
                                  # next step of the sweep is 0.0, which asks
                                  # whether the term earns its place at all.
CONTRAST_T = 0.1                  # temperature for the contrastive term

FS_BLEND = 0.5                    # weight on the K labelled windows when they
                                  # are folded into their family's prototype.
                                  # A count-weighted update would be swamped
                                  # (20 new windows against hundreds of
                                  # thousands), so the blend is fixed and
                                  # stated rather than derived.

# --- evaluation -------------------------------------------------------------
MAX_FPR = 0.01                    # Stage-1 threshold: maximise recall subject
                                  # to this false-alarm budget. Recall stays
                                  # the priority, but not at any price.
# Stage 2's budget is a DIFFERENT quantity and deliberately looser. Here a
# "false positive" is a malfunction called an attack -- a faulty vehicle
# accused -- while a false negative is an attacker written off as a broken
# sensor. The second is the dangerous one, so Stage 2 buys attack recall with
# a larger share of malfunction false alarms than Stage 1 would allow on
# benign traffic. UNTUNED: 0.05 is a stated policy, not a fitted value.
MAX_FPR_S2 = 0.05
RETAIN = 0.95                     # Stage-3 tau keeps this share of val attacks
VAL_SAMPLE = 30_000
TEST_SAMPLE = 300_000

# --- misc -------------------------------------------------------------------
SEED = 42
LOG_EVERY = 50
POS_SUBSAMPLE = 5
POS_CAP = 400

FEATURE_NAMES = [
    # VeMisNet basic kinematic (8)
    "pos_x", "pos_y", "spd_x", "spd_y", "acl_x", "acl_y", "hed_x", "hed_y",
    # VeMisNet newly engineered (5)
    # temporal_difference is NOT here. In this parse rcvTime == sendTime for
    # every record, so the column was constant -- it carried no information at
    # all and occupied a feature slot. Measured, not assumed: the run log has
    # shown it flat since the first parse.
    "spatial_distance",
    "density_100m", "density_200m", "density_300m", "tx_rate",
    # position-speed consistency residual (1)
    "pos_speed_residual",
    # nearest other sender's claimed position, from this sender's (1)
    "nearest_other_sender",
    # implied acceleration between consecutive beacons (1)
    "accel_implied",
    # disagreement between the direction moved and the heading claimed (1)
    "heading_error",
    # ---- the identity axis (3) ------------------------------------------
    "pseudo_density_200m",
    "pseudo_churn",
    "pseudo_crowding",
]
N_FEATS = len(FEATURE_NAMES)      # 20

# Radius for pseudo_crowding, in metres. Two real vehicles cannot be this
# close; a cluster of pseudonyms this tight is one transmitter wearing several
# identities. 5 m is about one vehicle length, so it is a physical bound
# rather than a tuned value.
CROWD_R = 5.0

# ---- WHY THE IDENTITY FEATURES EXIST --------------------------------------
# The VeReMi Extension paper applies Sybil as a MODE on top of other
# behaviours: "be executed in Sybil mode with the attacker changing its
# identity on every send message to avoid detection". So A17 is DataReplay in
# Sybil mode, A18 is DoSRandom in Sybil mode, A19 is DoSDisruptive in Sybil
# mode. The thing that makes them Sybil is identity multiplication.
#
# Every other feature here is computed per SENDER -- the ground-truth vehicle
# id, which a real receiver never sees. Grouping by it silently resolves the
# pseudonyms for free and deletes exactly the signal that defines the attack:
# a transmitter wearing fifty identities arrives as one well-behaved sender,
# and counts as ONE neighbour in the density features. That is why Sybil and
# DoS were confused so heavily -- with the identity multiplication removed,
# A18 really is just DoS, and the classifier was right.
#
# These three features are computed over senderPseudo, which is what a
# receiver actually observes, so they restore the signal without using ground
# truth anywhere:
#
# 18 pseudo_density_200m   distinct pseudonyms within 200 m of the RECEIVER in
#                          the same DENSITY_W window. Compare with
#                          density_200m, which counts distinct senders: a
#                          receiver beside a Sybil attacker sees the pseudonym
#                          count inflate while the vehicle count stays flat.
#
# 19 pseudo_churn          first-ever appearances of a pseudonym per second in
#                          the receiver's neighbourhood. Honest vehicles rotate
#                          pseudonyms rarely; an attacker in Sybil mode rotates
#                          on every message.
#
# 20 pseudo_crowding       distinct pseudonyms whose CLAIMED positions fall
#                          within CROWD_R of this sender's claimed position.
#                          nearest_other_sender asks the same question of
#                          distinct senders and therefore cannot see a
#                          fabricated cluster at all.

# Three features beyond VeMisNet's fourteen.
#
# 15 pos_speed_residual    the gap between how far a sender claims to have
#                          moved since its previous beacon and how far its own
#                          reported speed implies it should have. Zero for an
#                          honest sender, large when a fabricated position
#                          contradicts the reported speed.
#
# 16 nearest_other_sender  the distance from this sender's claimed position to
#                          the nearest OTHER distinct sender heard in the same
#                          short window. Real vehicles cannot occupy the same
#                          space, so a fabricated cluster of identities around
#                          one transmitter shows up as an implausibly small
#                          separation. Capped, and large when nothing else is
#                          nearby.
#
# Features 15 and 16 say THAT something is inconsistent. They do not say WHICH
# side is the lie, so every attack that makes position and speed disagree --
# a fabricated position, a fabricated speed, a delayed message -- produces the
# same signature and lands in the same region of the embedding. Features 17
# and 18 discriminate: one fires only when the speed is implausible, the other
# only when the direction of travel is.
#
# 17 accel_implied        |speed now - speed before| / interval, the implied
#                         acceleration. A randomised or offset speed implies an
#                         acceleration no vehicle could produce. A fabricated
#                         position with an honest speed does not.
#
# 18 heading_error        the angle between the direction the sender actually
#                         moved and the heading it advertised. A fabricated
#                         position moves in a direction the vehicle never
#                         claimed. A fabricated speed does not change the
#                         direction at all. Reported in radians, 0 to pi, and 0
#                         when the vehicle has not moved far enough for a
#                         direction to be meaningful.


ATTACKS = {
    0: "Legitimate", 1: "ConstPos", 2: "ConstPosOffset", 3: "RandomPos",
    4: "RandomPosOffset", 5: "ConstSpeed", 6: "ConstSpeedOffset",
    7: "RandomSpeed", 8: "RandomSpeedOffset", 9: "EventualStop",
    10: "Disruptive", 11: "DataReplay", 12: "DelayedMessages", 13: "DoS",
    14: "DoSRandom", 15: "DoSDisruptive", 16: "GridSybil",
    17: "DataReplaySybil", 18: "DoSRandomSybil", 19: "DoSDisruptiveSybil",
}

TRACE_RE = re.compile(r"traceJSON-(\d+)-(\d+)-A(\d+)", re.IGNORECASE)
_VEHICLE_CODE = {}

BLUE, ORANGE, GREEN, VERM = "#0072B2", "#E69F00", "#009E73", "#D55E00"
PURPLE, GREY = "#CC79A7", "#555555"


# ============================================================================
# PARSING
# ============================================================================
def sender_split(sender, label):
    """Sender-disjoint. Every window of one sender lands in one split."""
    if label in HELD_OUT:
        return 3
    h = hashlib.blake2b(f"hfids:{sender}".encode(), digest_size=8).digest()
    r = int.from_bytes(h, "big") % 100
    if r < SPLIT_TRAIN:
        return 0
    if r < SPLIT_VAL:
        return 1
    return 2


def _init_worker(mapping):
    global _VEHICLE_CODE
    _VEHICLE_CODE = mapping


def message_features(recv_t, recv_xy, msgs):
    """The 20 features per received message, receiver-side: VeMisNet's 13
    usable ones (temporal_difference is constant in this parse and dropped),
    the four consistency checks, and the three identity-axis features.

    Computed in receive-time order because neighbourhood density needs a
    time-ordered sweep over everything the receiver heard.
    """
    n = len(msgs)
    t_arr = [float(m.get("rcvTime", 0.0)) for m in msgs]
    pos_arr = [(float(m["pos"][0]), float(m["pos"][1])) for m in msgs]
    snd_arr = [int(m.get("sender", -1)) for m in msgs]
    # What a real receiver actually sees. Falls back to the sender id only if
    # the field is absent, which the parse-time guard in parse_dataset reports
    # rather than letting it pass silently.
    pse_arr = [int(m.get("senderPseudo", m.get("sender", -1))) for m in msgs]

    # receiver's own position at the time each message arrived
    rx = []
    for t in t_arr:
        if not recv_t:
            rx.append(None)
            continue
        i = bisect.bisect_left(recv_t, t)
        best, best_d = None, None
        for j in (i - 1, i):
            if 0 <= j < len(recv_t):
                d = abs(recv_t[j] - t)
                if best_d is None or d < best_d:
                    best, best_d = recv_xy[j], d
        rx.append(best)

    out = np.zeros((n, N_FEATS), dtype=np.float32)
    prev_send = {}
    prev_pos = {}                 # sender -> last claimed (x, y)
    prev_spdmag = {}              # sender -> last claimed speed magnitude
    rate_q = defaultdict(deque)
    # pseudo_churn: the receive times at which a pseudonym was seen for the
    # FIRST time anywhere in this receiver's log, trimmed to the same
    # DENSITY_W window the density features use.
    seen_pseudo = set()
    new_q = deque()
    lo = 0
    for k in range(n):
        t = t_arr[k]
        px, py = pos_arr[k]
        s = snd_arr[k]
        ps = pse_arr[k]
        m = msgs[k]

        # pseudo_churn bookkeeping, before the neighbourhood sweep so this
        # message's own pseudonym counts if it is new.
        if ps not in seen_pseudo:
            seen_pseudo.add(ps)
            new_q.append(t)
        while new_q and new_q[0] < t - DENSITY_W:
            new_q.popleft()

        spd = m.get("spd", (0.0, 0.0, 0.0))
        acl = m.get("acl", (0.0, 0.0, 0.0))
        hed = m.get("hed", (0.0, 0.0, 0.0))

        # 9. spatial distance (VeMisNet Eq. 1)
        r = rx[k]
        dist = math.hypot(px - r[0], py - r[1]) if r is not None else 0.0

        # 10. inter-message time for this sender (VeMisNet Eq. 2 / 3.3.3)
        st = float(m.get("sendTime", t))
        dt = st - prev_send[s] if s in prev_send else 0.0
        prev_send[s] = st

        # 11-13. neighbourhood density at 100 / 200 / 300 m (VeMisNet Eq. 3)
        while t_arr[lo] < t - DENSITY_W:
            lo += 1
        dens = [0, 0, 0]
        near = SEP_CAP                  # nearest OTHER claimed position
        seen = set()
        # The identity axis, gathered in the SAME sweep so this costs two sets
        # and no extra pass. ps_near counts distinct PSEUDONYMS within 200 m of
        # the receiver; ps_crowd counts distinct pseudonyms sitting within
        # CROWD_R of this sender's own claimed position.
        ps_seen = set()
        ps_crowd_set = set()
        for j in range(lo, k + 1):
            sj = snd_arr[j]
            pj = pse_arr[j]
            # measured from the SENDER's claimed position, not the receiver's
            dj = math.hypot(pos_arr[j][0] - px, pos_arr[j][1] - py)
            d = (math.hypot(pos_arr[j][0] - r[0], pos_arr[j][1] - r[1])
                 if r is not None else None)

            # ---- identity axis, keyed on PSEUDONYM ----------------------
            # Excluded by pseudonym, NOT by sender. One transmitter wearing
            # ten identities must count ten times -- skipping its own sender
            # id here would reintroduce precisely the blindness these three
            # features exist to remove, and silently return zero.
            if pj != ps:
                if dj <= CROWD_R:
                    ps_crowd_set.add(pj)
                # counted at the 200 m ring, matching density_200m, so the
                # two numbers are directly comparable
                if d is not None and d <= DSRC_RANGES[1]:
                    ps_seen.add(pj)

            # ---- the sender-keyed features, behaviour unchanged ---------
            if sj == s:
                continue
            if dj < near:
                near = dj
            if sj in seen or d is None:
                continue
            seen.add(sj)
            for di, D in enumerate(DSRC_RANGES):
                if d <= D:
                    dens[di] += 1

        # 14. packet transmission rate for this sender
        q = rate_q[s]
        q.append(t)
        while q and q[0] < t - RATE_W:
            q.popleft()

        # 15, 17, 18. per-sender consistency checks against the previous
        # beacon from the same sender.
        sp_mag = math.hypot(float(spd[0]), float(spd[1]))
        if s in prev_pos and dt > 0.0:
            dx = px - prev_pos[s][0]
            dy = py - prev_pos[s][1]
            moved = math.hypot(dx, dy)
            mean_spd = 0.5 * (sp_mag + prev_spdmag[s])
            ps_res = abs(moved - mean_spd * dt)          # 15
            accel = abs(sp_mag - prev_spdmag[s]) / dt    # 17
            # 18. angle between the direction actually travelled and the
            # heading advertised. Needs a real displacement and a real
            # heading vector for the angle to mean anything.
            hx, hy = float(hed[0]), float(hed[1])
            hmag = math.hypot(hx, hy)
            if moved > MOVE_EPS and hmag > 1e-6:
                cosang = (dx * hx + dy * hy) / (moved * hmag)
                hd_err = math.acos(max(-1.0, min(1.0, cosang)))
            else:
                hd_err = 0.0
        else:
            ps_res = 0.0          # first beacon from this sender
            accel = 0.0
            hd_err = 0.0
        prev_pos[s] = (px, py)
        prev_spdmag[s] = sp_mag

        # dt is still computed above -- the position-speed residual needs it --
        # but it is no longer an output column, because rcvTime == sendTime
        # throughout this dataset makes it constant.
        out[k] = (px, py,
                  float(spd[0]), float(spd[1]),
                  float(acl[0]), float(acl[1]),
                  float(hed[0]), float(hed[1]),
                  dist,
                  float(dens[0]), float(dens[1]), float(dens[2]),
                  len(q) / RATE_W,
                  ps_res, near, accel, hd_err,
                  float(len(ps_seen)),
                  float(len(new_q)) / DENSITY_W,
                  float(len(ps_crowd_set)))
    return out


def process_file(path_s):
    """One receiving vehicle -> its messages grouped by sender, plus the
    stride-1 window start offsets into that block."""
    path = Path(path_s)
    m = TRACE_RE.search(path.name)
    if m is None:
        return None
    client = int(m.group(1))

    own, msgs = [], []
    with open(path, "rb") as fh:
        for raw in fh:
            raw = raw.strip().rstrip(b",")
            if not raw or raw in (b"[", b"]"):
                continue
            try:
                obj = loads(raw)
            except Exception:
                continue
            if not isinstance(obj, dict):
                continue
            ty = obj.get("type")
            if ty == 2:
                p = obj.get("pos")
                if p:
                    own.append((float(obj.get("rcvTime", 0.0)),
                                float(p[0]), float(p[1])))
            elif ty == 3 and obj.get("pos"):
                msgs.append(obj)

    if not msgs:
        return None

    own.sort(key=lambda z: z[0])
    recv_t = [z[0] for z in own]
    recv_xy = [(z[1], z[2]) for z in own]

    msgs.sort(key=lambda o: float(o.get("rcvTime", 0.0)))
    feats = message_features(recv_t, recv_xy, msgs)

    # Evidence for the parse-time guard: how many distinct pseudonyms each
    # sender used in this log. If senderPseudo is absent or static this is 1
    # everywhere, the three identity features are constant columns, and the
    # run is pointless -- so parse_dataset refuses rather than wasting an hour.
    ps_by_sender = defaultdict(set)
    has_field = 0
    for o in msgs:
        if "senderPseudo" in o:
            has_field += 1
        ps_by_sender[int(o.get("sender", -1))].add(
            int(o.get("senderPseudo", o.get("sender", -1))))
    pseudo_stats = (len(msgs), has_field,
                    max((len(v) for v in ps_by_sender.values()), default=0),
                    sum(len(v) for v in ps_by_sender.values()),
                    len(ps_by_sender))

    by_sender = defaultdict(list)
    for i, o in enumerate(msgs):
        by_sender[int(o.get("sender", -1))].append(i)

    # lay the messages out grouped by sender, contiguous, receive-time ordered,
    # so a window is ten consecutive rows and nothing else has to be stored
    # w_label holds the FAMILY code, assigned here, as the window is built.
    # w_raw holds the individual attack code and is used only for the
    # per-attack window report and for the withheld-attack rule.
    blocks, starts, w_label, w_raw, w_split, w_sender = [], [], [], [], [], []
    offset = 0
    n_msg_used = 0
    for sender, idxs in by_sender.items():
        label = _VEHICLE_CODE.get(sender, -1)
        if label < 0 or len(idxs) < WINDOW:
            continue
        blocks.append(feats[idxs])
        L = len(idxs)
        sp = sender_split(sender, label)
        n_w = (L - WINDOW) // STRIDE + 1
        fam = FAMILY_OF.get(label, 0)       # 0 = benign; grouped at load time
        for w in range(n_w):
            starts.append(offset + w * STRIDE)
            w_label.append(fam)
            w_raw.append(label)
            w_split.append(sp)
            w_sender.append(sender)
        offset += L
        n_msg_used += L

    if not starts:
        return None

    track = np.asarray(recv_xy[::POS_SUBSAMPLE][:POS_CAP], dtype=np.float32)
    if track.size == 0 and recv_xy:
        track = np.asarray(recv_xy[:1], dtype=np.float32)
    rep = (np.median(track[:, 0]), np.median(track[:, 1])) if track.size else None

    return (client,
            np.concatenate(blocks),                     # (n_msg_used, N_FEATS)
            np.asarray(starts, dtype=np.int64),
            np.asarray(w_label, dtype=np.int16),
            np.asarray(w_raw, dtype=np.int16),
            np.asarray(w_split, dtype=np.int8),
            np.asarray(w_sender, dtype=np.int64),
            rep,
            len(msgs) - n_msg_used,
            pseudo_stats)


def parse_dataset(root, workers):
    print("=" * 76)
    print("1  PARSING")
    print("=" * 76)

    files = []
    for dirpath, _d, filenames in os.walk(root):
        for fn in filenames:
            if "traceJSON" not in fn or not fn.endswith(".json"):
                continue
            p = Path(dirpath) / fn
            if SUBSET and SUBSET not in str(p):
                continue
            if TRACE_RE.search(fn):
                files.append(p)
    if not files:
        raise SystemExit(f"no traceJSON files under {root} matching '{SUBSET}'")
    files.sort()

    # ---- STEP 1: read every record and establish the grouping, BEFORE any
    # message is processed. The attack code is carried by the filename
    # (traceJSON-<receiver>-<vehicle>-A<code>), so one pass over all the file
    # names gives the complete vehicle -> attack -> family map. Nothing is
    # regrouped later: this map is what the workers use to stamp each window.
    vehicle_code = {}
    for p in files:
        mm = TRACE_RE.search(p.name)
        if mm:
            vehicle_code[int(mm.group(1))] = int(mm.group(3))
    n_att = sum(1 for c in vehicle_code.values() if c > 0)
    vehicle_family = {v: FAMILY_OF.get(c, 0) for v, c in vehicle_code.items()}

    print(f"  subset              : {SUBSET}")
    print(f"  receiver logs       : {len(files):,}   (1 log = 1 FL client)")
    print(f"  vehicles            : {len(vehicle_code):,}  "
          f"({n_att:,} attackers, {100*n_att/max(1,len(vehicle_code)):.1f}%)")
    print(f"  window              : {WINDOW} messages, stride {STRIDE} "
          f"(overlapping)")
    print(f"  features            : {N_FEATS}  (VeMisNet's 13 usable + "
          f"position-speed residual, nearest other sender, implied "
          f"acceleration, heading error + 3 identity-axis)")
    print("  withheld attacks    : "
          + ", ".join(f"A{c} {ATTACKS[c]}" for c in HELD_OUT))
    print("  grouping            : applied at parse time -- a window carries "
          "its family code from the moment it is built")
    print(f"  workers             : {workers}")

    print()
    print("  GROUPING ESTABLISHED BEFORE PROCESSING")
    print(f"  all {len(files):,} records read; every vehicle placed on the "
          f"paper's three-way taxonomy (section IV-C), and every ATTACK "
          f"vehicle into one of {len(BASE_CLASSES)} Stage-3 families")
    print()
    print(f"    {'stage-1/2 class':<16}{'vehicles':>10}   attack codes")
    sl = {v: int(stage_label(np.asarray([c]))[0])
          for v, c in vehicle_code.items()}
    for s, nm in enumerate(STAGE_NAMES):
        n_v = sum(1 for x in sl.values() if x == s)
        if s == 0:
            codes = "A0 Legitimate"
        elif s == 1:
            codes = ", ".join(("A" + str(a) + "*") if a in HELD_OUT
                              else ("A" + str(a)) for a in MALFUNCTION_CODES)
        else:
            codes = ", ".join(("A" + str(a) + "*") if a in HELD_OUT
                              else ("A" + str(a))
                              for f in BASE_CLASSES for a in FAMILIES[f][1])
        print(f"    {nm:<16}{n_v:>10}   {codes}")
    print()
    print(f"    {'stage-3 family':<16}{'vehicles':>10}   attack codes")
    for f in BASE_CLASSES:
        nm, atks = FAMILIES[f]
        n_v = sum(1 for fam in vehicle_family.values() if fam == f)
        shown = ", ".join(("A" + str(a) + "*") if a in HELD_OUT
                          else ("A" + str(a)) for a in atks)
        print(f"    {nm:<16}{n_v:>10}   {shown}")
    print("    * withheld: these senders go to their own split and are not "
          "trained on; one per Stage-3 family, so every few-shot class "
          "reaches Stage 3")
    print()

    t0 = time.time()
    msg_parts, start_parts, lab_parts = [], [], []
    raw_parts, spl_parts, cli_parts = [], [], []
    reps = {}
    base = 0
    dropped = 0
    done = 0
    ps_msgs = ps_withfield = ps_maxper = ps_total = ps_senders = 0

    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker,
                             initargs=(vehicle_code,)) as ex:
        futs = [ex.submit(process_file, str(p)) for p in files]
        for fut in as_completed(futs):
            done += 1
            try:
                res = fut.result()
            except Exception as e:
                print(f"  worker error: {e}", file=sys.stderr)
                continue
            if res is None:
                continue
            (client, feats, starts, labels, raws, splits, senders,
             rep, drop, pstat) = res
            ps_msgs += pstat[0]
            ps_withfield += pstat[1]
            ps_maxper = max(ps_maxper, pstat[2])
            ps_total += pstat[3]
            ps_senders += pstat[4]
            msg_parts.append(feats)
            start_parts.append(starts + base)
            lab_parts.append(labels)
            raw_parts.append(raws)
            spl_parts.append(splits)
            cli_parts.append(np.full(len(starts), client, dtype=np.int64))
            base += len(feats)
            dropped += drop
            if rep is not None:
                reps[client] = rep
            if done % 2000 == 0 or done == len(files):
                nw = sum(len(a) for a in start_parts)
                print(f"  {done:>6,}/{len(files):,} logs | {nw:>11,} windows | "
                      f"{time.time()-t0:.1f}s", flush=True)

    Xm = np.concatenate(msg_parts); del msg_parts
    start = np.concatenate(start_parts); del start_parts
    label = np.concatenate(lab_parts).astype(np.int64); del lab_parts
    raw = np.concatenate(raw_parts).astype(np.int64); del raw_parts
    split = np.concatenate(spl_parts); del spl_parts
    client = np.concatenate(cli_parts); del cli_parts

    # ---- the identity-axis guard -------------------------------------------
    # Everything the three pseudonym features can do rests on senderPseudo
    # being present AND varying. If it is not, they are constant columns and
    # the run would burn an hour to learn nothing. Checked here, where it
    # costs nothing, rather than discovered in the results.
    print()
    print("  IDENTITY AXIS — senderPseudo check")
    print(f"    messages carrying the field : {ps_withfield:,} of {ps_msgs:,}"
          f"   ({100*ps_withfield/max(ps_msgs,1):.1f}%)")
    print(f"    distinct pseudonyms         : {ps_total:,} over "
          f"{ps_senders:,} sender-slots")
    print(f"    mean pseudonyms per sender  : "
          f"{ps_total/max(ps_senders,1):.2f}")
    print(f"    most used by any one sender : {ps_maxper:,}")
    if ps_withfield == 0:
        raise SystemExit(
            "senderPseudo is absent from every message. The three identity "
            "features would be constant columns. Remove them from "
            "FEATURE_NAMES and rerun, or use a dataset that carries the "
            "field.")
    if ps_maxper <= 1:
        raise SystemExit(
            "senderPseudo never varies within a sender: every sender used "
            "exactly one pseudonym. The identity features cannot separate "
            "Sybil from anything, so this run would not test what it is "
            "meant to test.")
    if ps_total / max(ps_senders, 1) < 1.05:
        print("    WARNING: pseudonym rotation is very rare in this parse. "
              "The identity features will be weak; read their effect in the "
              "Sybil row before drawing conclusions.")

    print(f"\n  messages kept       : {len(Xm):,}   ({Xm.nbytes/1e9:.2f} GB)")
    print(f"  messages dropped    : {dropped:,} (sender heard < {WINDOW} times)")
    print(f"  windows             : {len(start):,}   "
          f"(index only, {start.nbytes/1e6:.0f} MB)")
    print(f"  materialised size   : "
          f"{len(start)*WINDOW*N_FEATS*4/1e9:.1f} GB if stored as tensors "
          f"-- stored as offsets instead")
    for i, name in enumerate(("train", "val", "test", "heldout")):
        print(f"  {name:<20}: {int((split == i).sum()):>12,}")
    print(f"  parse time          : {(time.time()-t0)/60:.1f} min")

    print("\n  windows per attack class  (raw labels, before grouping)")
    for c in sorted(set(int(v) for v in np.unique(raw))):
        tag = ("  withheld" if c in HELD_OUT
               else ("  benign" if c == 0 else ""))
        print(f"    A{c:<3} {ATTACKS.get(c, str(c)):<22} "
              f"{int((raw == c).sum()):>11,}{tag}")

    # Trained windows only: the withheld senders sit in split 3 and never
    # reach a gradient, so counting them here would overstate every row --
    # which the previous version of this log did.
    trained = split != 3
    print("\n  windows per STAGE-1/2 CLASS  (trained windows only)")
    s_all = stage_label(raw)
    for s, nm in enumerate(STAGE_NAMES):
        print(f"    {s}  {nm:<14} {int(((s_all == s) & trained).sum()):>11,}")

    print("\n  windows per STAGE-3 FAMILY  (trained windows only)")
    for f in BASE_CLASSES:
        nm, atks = FAMILIES[f]
        kept = [a for a in atks if a not in HELD_OUT]
        gone = [a for a in atks if a in HELD_OUT]
        note = (f"   [{', '.join('A' + str(a) for a in gone)} withheld]"
                if gone else "")
        print(f"    {f}  {nm:<14} {int(((label == f) & trained).sum()):>11,} "
              f"windows  = {', '.join('A' + str(a) for a in kept)}{note}")

    return Xm, start, client, label, raw, split, reps


# ============================================================================
# GEOGRAPHIC RSU TIER — 3 x 3 grid over the measured map area
# ============================================================================
def build_rsu_tier(reps, clients_needed):
    print()
    print("=" * 76)
    print("2  RSU TIER — geographic 3 x 3 grid")
    print("=" * 76)

    ids = [c for c in clients_needed if c in reps]
    pts = np.array([reps[c] for c in ids], float)
    if len(pts) == 0:
        raise SystemExit("no receiver positions: cannot place RSUs")

    # A grid on equal AREA leaves empty cells wherever the road network does
    # not fill the bounding box. Cut on equal VEHICLE COUNT instead: three
    # north-south bands each holding a third of the fleet, then three
    # east-west bands inside each. Still purely geographic, still
    # deterministic, but every cell is populated.
    xq = np.quantile(pts[:, 0], [1 / 3, 2 / 3])
    client_rsu = {}
    col_of = {}
    for c, (px, _py) in zip(ids, pts):
        col = int(np.searchsorted(xq, px, side="right"))
        col_of[c] = min(col, GRID - 1)
    yq = {}
    for col in range(GRID):
        ys_in = np.array([reps[c][1] for c in ids if col_of[c] == col])
        yq[col] = (np.quantile(ys_in, [1 / 3, 2 / 3]) if len(ys_in)
                   else np.array([0.0, 0.0]))
    for c in ids:
        col = col_of[c]
        row = min(int(np.searchsorted(yq[col], reps[c][1], side="right")),
                  GRID - 1)
        client_rsu[int(c)] = row * GRID + col

    rsu_cluster = {r: r // GRID for r in range(N_RSU)}   # one cluster per band
    cluster_rsus = defaultdict(list)
    for r, cl in rsu_cluster.items():
        cluster_rsus[cl].append(r)

    per_rsu = Counter(client_rsu.values())

    # ---- cluster head: the geometrically central RSU of each cluster -------
    # VeReMi carries no RSU infrastructure, so an RSU's position is a stated
    # modelling assumption: the centroid of the vehicles assigned to it. The
    # head is the RSU with the smallest total distance to the other two in its
    # cluster; the runner-up is the substitute head. This is a design
    # statement, not an optimised result.
    centroid = {}
    for r in range(N_RSU):
        pts_r = np.array([reps[c] for c in ids if client_rsu[c] == r], float)
        centroid[r] = pts_r.mean(axis=0) if len(pts_r) else np.zeros(2)
    head_of, sub_of, head_cost = {}, {}, {}
    for cl, rsus in cluster_rsus.items():
        cost = []
        for r in rsus:
            d = sum(float(np.linalg.norm(centroid[r] - centroid[o]))
                    for o in rsus if o != r)
            cost.append((d, r))
        cost.sort()
        head_of[cl], sub_of[cl] = cost[0][1], cost[1][1]
        head_cost[cl] = cost
    x0, x1 = pts[:, 0].min(), pts[:, 0].max()
    y0, y1 = pts[:, 1].min(), pts[:, 1].max()
    print("  assignment          : receiver's own median type-2 GPS position")
    print("  grid                : equal-vehicle-count cells, not equal area")
    print(f"  map area measured   : x [{x0:.0f}, {x1:.0f}] m   "
          f"y [{y0:.0f}, {y1:.0f}] m")
    print(f"  east-west cuts at x : {xq[0]:.0f} m, {xq[1]:.0f} m")
    print(f"  topology            : {N_RSU} RSUs, {N_CLUSTER} clusters, "
          f"{N_RSU//N_CLUSTER} RSUs per cluster")
    print(f"  clients placed      : {len(client_rsu):,}, none dropped")
    print()
    print("  RSU   cell (col,row)   cluster   clients")
    for r in range(N_RSU):
        print(f"  {r+1:>3}        ({r % GRID + 1}, {r // GRID + 1})        "
              f"{rsu_cluster[r]+1:>4}   {per_rsu.get(r, 0):>9,}")
    print()
    print("  cluster   RSUs              clients    head   substitute")
    for cl in range(N_CLUSTER):
        rs = [r + 1 for r in sorted(cluster_rsus[cl])]
        print(f"   {cl+1:>6}   {str(rs):<18}"
              f"{sum(per_rsu.get(r,0) for r in sorted(cluster_rsus[cl])):>9,}"
              f"{head_of[cl]+1:>8}{sub_of[cl]+1:>13}")
    print()
    print("  cluster head selection: smallest total distance to the other two")
    print("  RSUs in the cluster, measured between vehicle centroids.")
    print("  This is a stated modelling assumption -- VeReMi contains no RSU")
    print("  infrastructure, so RSU positions are defined, not measured.")
    print()
    print("  cluster    RSU   total distance to the other two (m)")
    for cl in range(N_CLUSTER):
        for i, (d, r) in enumerate(head_cost[cl]):
            tag = "  <- head" if i == 0 else ("  <- substitute" if i == 1
                                              else "")
            print(f"   {cl+1:>6}   {r+1:>5}   {d:>14,.0f}{tag}")
    tot = max(sum(per_rsu.values()), 1)
    share = sorted(per_rsu.get(r, 0) / tot for r in range(N_RSU))
    print(f"\n  balance             : smallest RSU {share[0]:.1%}, "
          f"largest {share[-1]:.1%}")

    return client_rsu, rsu_cluster, cluster_rsus, head_of, sub_of


# ============================================================================
# MODELS — two separate networks, no shared parameters
# ============================================================================
class Stage1Transformer(nn.Module):
    """Stage 1: benign vs abnormal, self-attention over the WINDOW messages.

    Chosen by measurement, not by preference. A five-way sweep on this exact
    data and split -- plain cross-entropy, attack-weighted x2, x5, focal loss
    and this encoder, 40 rounds each -- put it first on validation AUC
    (0.9866 against the BiLSTM's 0.9856, non-overlapping 95% intervals) and
    first at every false-alarm budget. Cost: 155,906 parameters against
    152,098, and about 5% more time per round. Reweighting and focal loss made
    no difference at all, which is why Stage 1 and Stage 2 both use plain
    cross-entropy below.

    LayerNorm throughout, for the same reason Stage2BiLSTM uses GroupNorm:
    FedAvg would average BatchNorm's running statistics across clients, and
    under non-IID clients that average describes no client's real data.
    LayerNorm holds no running state.

    The positional embedding is learned rather than sinusoidal -- at a
    sequence length of ten there is nothing for a sinusoid's extrapolation
    property to buy, and ten learned vectors is 960 parameters.
    """

    def __init__(self):
        super().__init__()
        self.inp = nn.Linear(N_FEATS, TF_DMODEL)
        self.pos = nn.Parameter(torch.zeros(1, WINDOW, TF_DMODEL))
        nn.init.trunc_normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=TF_DMODEL, nhead=TF_HEADS, dim_feedforward=TF_FF,
            dropout=DROPOUT, activation="gelu", batch_first=True,
            norm_first=True)
        # enable_nested_tensor=False explicitly: with norm_first it is
        # disabled anyway, and the default emits a UserWarning on every
        # construction, which would be once per client per round.
        self.enc = nn.TransformerEncoder(layer, num_layers=TF_LAYERS,
                                         enable_nested_tensor=False)
        self.norm = nn.LayerNorm(TF_DMODEL)
        self.drop = nn.Dropout(DROPOUT)
        self.fc = nn.Linear(TF_DMODEL, 32)
        self.out = nn.Linear(32, 2)

    def forward(self, x):
        h = self.enc(self.inp(x) + self.pos)
        z = self.norm(h.mean(dim=1))
        z = self.drop(F.relu(self.fc(z)))
        return self.out(z)


class Stage2BiLSTM(nn.Module):
    """Stage 2: malfunction vs attack, over the windows Stage 1 passed.

    The same trunk Stage 1 used before the sweep replaced it, with its own
    weights. A BiLSTM earns its place here: the hard pair is A1 ConstPos (a
    malfunction) against A9 EventualStop (an attack), and both freeze the
    position. What separates them is whether the reported SPEED agrees with
    the frozen position -- A1 leaves speed untouched and non-zero, A9 sets it
    to null -- and whether the freeze begins mid-window or holds throughout.
    Reading position and speed together across the sequence, and noticing
    when the freeze starts, is sequence work.

    Not tested against a transformer: the sweep measured Stage 1's task, not
    this one, so this keeps the baseline encoder rather than inheriting a
    result from a different decision.
    """

    def __init__(self):
        super().__init__()
        self.l1 = nn.LSTM(N_FEATS, 64, batch_first=True, bidirectional=True)
        self.l2 = nn.LSTM(128, 48, batch_first=True, bidirectional=True)
        self.l3 = nn.LSTM(96, 32, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(DROPOUT)
        self.fc1 = nn.Linear(64, 64)
        # GroupNorm, not BatchNorm: FedAvg averages BatchNorm's running
        # statistics across clients, and under non-IID clients that
        # average describes no client's real data. GroupNorm holds no
        # running state and does not depend on batch size, so it
        # federates cleanly and behaves the same on a batch of one.
        self.norm = nn.GroupNorm(GN_GROUPS, 64)
        self.fc2 = nn.Linear(64, 32)
        self.out = nn.Linear(32, 2)
        self.act = nn.ReLU()

    def forward(self, x):
        h, _ = self.l1(x)
        h = self.drop(h)
        h, _ = self.l2(h)
        h = self.drop(h)
        h, _ = self.l3(h)
        z = h.mean(dim=1)
        z = self.act(self.fc1(z))
        z = self.norm(z)
        z = self.drop(z)
        z = self.act(self.fc2(z))
        return self.out(z)


class Stage3Encoder(nn.Module):
    """Separate trunk, separate weights, unit-norm 64-d embedding."""

    def __init__(self):
        super().__init__()
        self.l1 = nn.LSTM(N_FEATS, 64, batch_first=True, bidirectional=True)
        self.l2 = nn.LSTM(128, 48, batch_first=True, bidirectional=True)
        self.l3 = nn.LSTM(96, 32, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(DROPOUT)
        self.fc = nn.Linear(64, EMB_DIM)

    def forward(self, x):
        h, _ = self.l1(x)
        h = self.drop(h)
        h, _ = self.l2(h)
        h = self.drop(h)
        h, _ = self.l3(h)
        return F.normalize(self.fc(h.mean(dim=1)), p=2, dim=1)


# ============================================================================
# WINDOW MATERIALISATION — offsets to tensors, only when needed
# ============================================================================
_OFF = np.arange(WINDOW)


def gather(Xm, starts):
    return Xm[starts[:, None] + _OFF]


def to_device(Xm, starts):
    return torch.from_numpy(gather(Xm, starts)).to(DEVICE)


# ============================================================================
# NORMALISATION — robust, fitted on training messages only
# ============================================================================
def fit_norm(Xm, start, split):
    """Fitted only on messages that belong to training windows."""
    tr = start[split == 0]
    if len(tr) > 400_000:
        tr = tr[:: len(tr) // 400_000]
    sample = gather(Xm, tr).reshape(-1, N_FEATS)
    med = np.median(sample, axis=0)
    q1, q3 = np.percentile(sample, [25, 75], axis=0)
    iqr = np.where((q3 - q1) > 1e-6, q3 - q1, 1.0)
    return med.astype(np.float32), iqr.astype(np.float32)


def apply_norm(Xm, centre, scale, step=2_000_000):
    for i in range(0, len(Xm), step):
        blk = Xm[i:i + step]
        blk -= centre
        blk /= scale
        np.clip(blk, -10.0, 10.0, out=blk)
    return Xm


# ============================================================================
# LOCAL TRAINING — all three stages, same round, FedProx on each separately
# ============================================================================
def prox_term(model, anchors):
    if anchors is None:
        return torch.zeros((), device=DEVICE)
    return sum(((p - a) ** 2).sum()
               for p, a in zip(model.parameters(), anchors))


def local_stage1(model, ref_state, Xm, starts, y):
    """Stage 1: cross-entropy + (MU/2)*||w - w_ref||^2."""
    model.to(DEVICE).train()
    opt = torch.optim.AdamW(model.parameters(), lr=LR)
    lossf = nn.CrossEntropyLoss()
    anchors = ([ref_state[n].detach().to(DEVICE)
                for n, _ in model.named_parameters()] if MU > 0 else None)

    Xt = to_device(Xm, starts)
    yt = torch.from_numpy(y).to(DEVICE)
    n = Xt.shape[0]
    ce_s = prox_s = tot_s = 0.0
    seen = 0
    for _ in range(LOCAL_EPOCHS):
        perm = torch.randperm(n, device=DEVICE)
        for i in range(0, n, BATCH_SIZE):
            idx = perm[i:i + BATCH_SIZE]
            if idx.numel() < 2:
                continue
            opt.zero_grad(set_to_none=True)
            ce = lossf(model(Xt[idx]), yt[idx])
            prox = prox_term(model, anchors)
            loss = ce + (MU / 2.0) * prox
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            opt.step()
            m = int(idx.numel())
            ce_s += float(ce.item()) * m
            prox_s += float(prox.detach()) * m
            tot_s += float(loss.item()) * m
            seen += m
    del Xt
    d = max(seen, 1)
    return {"ce": ce_s / d, "prox": (MU / 2.0) * prox_s / d,
            "total": tot_s / d, "n": n}


@torch.no_grad()
def prototype_stats(sync_enc, Xm, starts, y):
    """Encode the client's base-class attack windows with the ONE frozen
    synchronized encoder for this round. Returns {class: (sum, count)}."""
    out = {}
    mask = np.isin(y, BASE_CLASSES)
    if not mask.any():
        return out
    sync_enc.to(DEVICE).eval()
    sa = starts[mask]
    ya = y[mask]
    Z = []
    for i in range(0, len(sa), 1024):
        Z.append(sync_enc(to_device(Xm, sa[i:i + 1024])).cpu().numpy())
    Z = np.concatenate(Z)
    for c in np.unique(ya):
        sel = ya == c
        out[int(c)] = (Z[sel].sum(axis=0).astype(np.float64), int(sel.sum()))
    return out


def local_stage2(model, ref_state, Xm, starts, y, bank, rng):
    """ProtoNet against the FULL family bank. Local prototypes where the
    client has enough windows, global prototypes everywhere else."""
    model.to(DEVICE).train()
    opt = torch.optim.AdamW(model.parameters(), lr=LR)
    anchors = ([ref_state[n].detach().to(DEVICE)
                for n, _ in model.named_parameters()] if MU > 0 else None)

    bank_t = torch.zeros(len(BASE_CLASSES), EMB_DIM, device=DEVICE)
    for i, c in enumerate(BASE_CLASSES):
        if c in bank:
            bank_t[i] = torch.from_numpy(bank[c][0]).to(DEVICE)
    # The same spreads the prediction score uses, so the encoder is trained
    # under the score it will be judged by.
    sp_t = torch.ones(len(BASE_CLASSES), device=DEVICE)
    if bank:
        cls_b = sorted(bank)
        sp_np = shrunk_spread(bank, cls_b)
        for c, v in zip(cls_b, sp_np):
            sp_t[BASE_CLASSES.index(c)] = float(v)

    support, query_idx, n_local = {}, [], 0
    for c in np.unique(y):
        ci = int(c)
        if ci not in BASE_CLASSES:
            continue
        idx = np.flatnonzero(y == c)
        if len(idx) >= PROTO_MIN:
            perm = rng.permutation(idx)
            support[ci] = starts[perm[:K_SUPPORT]]
            query_idx.extend(perm[K_SUPPORT:].tolist())
            n_local += 1
        elif ci in bank:
            query_idx.extend(idx.tolist())   # too few: global proto, still query

    # A class with neither a global prototype nor enough local windows has no
    # prototype at all. It is masked out of the distance scores rather than
    # represented by a zero vector, which on a unit sphere would sit at a
    # constant distance from every query and act as a phantom class.
    have = set(bank) | set(support)
    valid = torch.tensor([c in have for c in BASE_CLASSES], device=DEVICE)
    n_absent = int((~valid).sum())

    if not query_idx:
        return {"proto": 0.0, "prox": 0.0, "total": 0.0,
                "n_query": 0, "n_local": 0, "absent": n_absent}

    query_idx = np.asarray(query_idx)
    Xq = to_device(Xm, starts[query_idx])
    yq = torch.from_numpy(
        np.array([BASE_CLASSES.index(int(v)) for v in y[query_idx]],
                 dtype=np.int64)).to(DEVICE)
    sup = {c: to_device(Xm, s) for c, s in support.items()}

    p_s = prox_s = tot_s = cmp_s = con_s = 0.0
    seen = n_con = 0
    for _ in range(LOCAL_EPOCHS):
        perm = torch.randperm(len(query_idx), device=DEVICE)
        for i in range(0, len(query_idx), BATCH_SIZE):
            idx = perm[i:i + BATCH_SIZE]
            if idx.numel() < 2:
                continue
            opt.zero_grad(set_to_none=True)
            protos = bank_t.clone()
            for c, xs in sup.items():
                protos[BASE_CLASSES.index(c)] = F.normalize(
                    model(xs).mean(0, keepdim=True), p=2, dim=1)[0]
            Z = model(Xq[idx])
            yb = yq[idx]

            # --- objective 1: prototypical cross-entropy --------------------
            # Scored with the SAME multi-criteria rule used at prediction, so
            # the encoder is optimised under the score it is judged by.
            d2 = torch.cdist(Z, protos).pow(2)
            logits = -d2 / (2.0 * sp_t) - BETA * torch.log(sp_t)
            logits = logits.masked_fill(~valid, float("-inf"))
            ce = F.cross_entropy(logits, yb)

            # --- objective 2: compactness -----------------------------------
            # Absolute distance to one's OWN prototype. Cross-entropy only
            # cares that the right prototype is nearer than the wrong ones;
            # this asks for it to be close. Every client can compute it,
            # including one holding a single family, because the target comes
            # from the shared bank rather than from the batch.
            compact = d2.gather(1, yb.unsqueeze(1)).squeeze(1).mean()

            # --- objective 3: supervised contrastive ------------------------
            # Pushes windows of DIFFERENT families apart, which neither of the
            # above does directly. Needs at least one positive pair and at
            # least two families in the batch; on a single-family client there
            # are no negatives, so the term is skipped rather than collapsing
            # the embedding to a point.
            contrast = Z.new_zeros(())
            if LAMBDA_CONTRAST > 0 and yb.unique().numel() >= 2:
                sim = (Z @ Z.t()) / CONTRAST_T
                eye = torch.eye(len(yb), dtype=torch.bool, device=DEVICE)
                sim = sim.masked_fill(eye, float("-inf"))
                pos = (yb[:, None] == yb[None, :]) & ~eye
                npos = pos.sum(1)
                keep = npos > 0
                if keep.any():
                    logp = sim - torch.logsumexp(sim, dim=1, keepdim=True)
                    # Zero the non-positive entries by SELECTION, not by
                    # multiplying by a 0/1 mask: the masked diagonal holds
                    # -inf, and -inf * 0 is NaN.
                    logp = torch.where(pos, logp, torch.zeros_like(logp))
                    contrast = -(logp.sum(1)[keep] / npos[keep]).mean()
                    n_con += 1

            prox = prox_term(model, anchors)
            loss = (ce + LAMBDA_COMPACT * compact
                    + LAMBDA_CONTRAST * contrast + (MU / 2.0) * prox)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            opt.step()
            m = int(idx.numel())
            p_s += float(ce.item()) * m
            cmp_s += float(compact.detach()) * m
            con_s += float(contrast.detach()) * m
            prox_s += float(prox.detach()) * m
            tot_s += float(loss.item()) * m
            seen += m
    del Xq, sup
    d = max(seen, 1)
    return {"proto": p_s / d, "prox": (MU / 2.0) * prox_s / d,
            "compact": cmp_s / d, "contrast": con_s / d,
            "total": tot_s / d, "n_query": len(query_idx),
            "n_local": n_local, "absent": n_absent, "n_contrast": n_con}


# ============================================================================
# AGGREGATION — weighted FedAvg for models, sums/counts for prototypes
# ============================================================================
def weighted_average(states, weights):
    tot = float(sum(weights))
    heaviest = states[int(np.argmax(weights))]
    out = {}
    for k in states[0]:
        if not torch.is_floating_point(states[0][k]):
            out[k] = heaviest[k].clone()
            continue
        acc = torch.zeros_like(states[0][k], dtype=torch.float64)
        for st, w in zip(states, weights):
            acc += st[k].to(torch.float64) * (w / tot)
        out[k] = acc.to(states[0][k].dtype)
    return out


def merge_stats(dicts):
    """Sum embedding sums and counts. Never averages."""
    agg = {}
    for d in dicts:
        for c, (s, n) in d.items():
            if c in agg:
                agg[c] = (agg[c][0] + s, agg[c][1] + n)
            else:
                agg[c] = (s.copy(), n)
    return agg


def bank_from_stats(agg, previous):
    """prototype_c = total_sum_c / total_count_c; keep the old one if the
    class received nothing this round.

    Each entry is (unit prototype, spread, count). The spread is the mean
    squared distance of the class's windows from their own mean, which for
    unit-length embeddings is exactly 1 - |mean|^2 -- so it falls out of the
    sums and counts already being aggregated and needs nothing extra sent.
    The old code computed |mean| and threw it away when normalising."""
    bank = dict(previous) if previous else {}
    for c, (s, n) in agg.items():
        if n <= 0:
            continue
        p = s / n
        nrm = float(np.linalg.norm(p))
        spread = max(1.0 - nrm * nrm, SPREAD_FLOOR)
        vec = (p / nrm if nrm > 1e-8 else p).astype(np.float32)
        bank[c] = (vec, float(spread), int(n))
    return bank


def shrunk_spread(bank, cls):
    """Each family's spread, pulled toward the pooled spread in proportion to
    how little data built it. A family with plenty of windows keeps its own."""
    s = np.array([bank[c][1] for c in cls], dtype=np.float64)
    n = np.array([bank[c][2] for c in cls], dtype=np.float64)
    pool = float(np.average(s, weights=np.maximum(n, 1.0)))
    lam = n / (n + N0)
    return np.maximum(lam * s + (1.0 - lam) * pool, SPREAD_FLOOR)


def family_score(d2, spread):
    """The score a query gets for a family. Higher is better -- the opposite
    direction from the distance it replaces."""
    return -d2 / (2.0 * spread) - BETA * np.log(spread)


class Hierarchy:
    """vehicle -> RSU -> RSU cluster -> cloud, for one model, with push-down."""

    def __init__(self, client_rsu, rsu_cluster, cluster_rsus, state):
        self.client_rsu = client_rsu
        self.rsu_cluster = rsu_cluster
        self.cluster_rsus = cluster_rsus
        self.rsu = {r: {k: v.clone() for k, v in state.items()}
                    for r in range(N_RSU)}
        self.cluster = {c: {k: v.clone() for k, v in state.items()}
                        for c in range(N_CLUSTER)}
        self.cloud = {k: v.clone() for k, v in state.items()}

    def aggregate(self, rnd, updates):
        by_rsu = defaultdict(list)
        for c in updates:
            by_rsu[self.client_rsu[c]].append(c)

        for r, cs in by_rsu.items():
            self.rsu[r] = weighted_average([updates[c][0] for c in cs],
                                           [updates[c][1] for c in cs])
        tier = "rsu"

        if rnd % CLUSTER_EVERY == 0:
            tier = "cluster"
            for cl, rsus in self.cluster_rsus.items():
                act = [r for r in rsus if r in by_rsu]
                if not act:
                    continue
                self.cluster[cl] = weighted_average(
                    [self.rsu[r] for r in act],
                    [float(sum(updates[c][1] for c in by_rsu[r])) for r in act])
                for r in rsus:                                  # push down
                    self.rsu[r] = {k: v.clone()
                                   for k, v in self.cluster[cl].items()}

        if rnd % CLOUD_EVERY == 0:
            tier = "cloud"
            act = [cl for cl in range(N_CLUSTER)
                   if any(r in by_rsu for r in self.cluster_rsus[cl])]
            if act:
                self.cloud = weighted_average(
                    [self.cluster[cl] for cl in act],
                    [float(sum(updates[c][1]
                               for r in self.cluster_rsus[cl] if r in by_rsu
                               for c in by_rsu[r])) for cl in act])
                for cl in range(N_CLUSTER):                     # push down
                    self.cluster[cl] = {k: v.clone()
                                        for k, v in self.cloud.items()}
                    for r in self.cluster_rsus[cl]:
                        self.rsu[r] = {k: v.clone()
                                       for k, v in self.cloud.items()}
        return tier, len(by_rsu)


class ProtoHierarchy:
    """Prototype sums and counts, aggregated separately from the weights and
    never treated as ordinary parameters."""

    def __init__(self, client_rsu, rsu_cluster, cluster_rsus):
        self.client_rsu = client_rsu
        self.rsu_cluster = rsu_cluster
        self.cluster_rsus = cluster_rsus
        self.rsu_bank = {r: {} for r in range(N_RSU)}
        self.cluster_bank = {c: {} for c in range(N_CLUSTER)}
        self.cloud_bank = {}

    def aggregate(self, rnd, contribs):
        by_rsu = defaultdict(list)
        for c, stats in contribs.items():
            by_rsu[self.client_rsu[c]].append(stats)

        rsu_stats = {}
        for r, ds in by_rsu.items():
            rsu_stats[r] = merge_stats(ds)
            self.rsu_bank[r] = bank_from_stats(rsu_stats[r], self.rsu_bank[r])

        if rnd % CLUSTER_EVERY == 0:
            for cl, rsus in self.cluster_rsus.items():
                act = [r for r in rsus if r in rsu_stats]
                if not act:
                    continue
                st = merge_stats([rsu_stats[r] for r in act])
                self.cluster_bank[cl] = bank_from_stats(st,
                                                        self.cluster_bank[cl])
                for r in rsus:
                    self.rsu_bank[r] = dict(self.cluster_bank[cl])

        if rnd % CLOUD_EVERY == 0:
            allst = merge_stats(list(rsu_stats.values()))
            if allst:
                self.cloud_bank = bank_from_stats(allst, self.cloud_bank)
                for cl in range(N_CLUSTER):
                    self.cluster_bank[cl] = dict(self.cloud_bank)
                    for r in self.cluster_rsus[cl]:
                        self.rsu_bank[r] = dict(self.cloud_bank)
        elif not self.cloud_bank:
            self.cloud_bank = bank_from_stats(merge_stats(
                list(rsu_stats.values())), self.cloud_bank)


# ============================================================================
# LOSS PROBE — the four objectives re-measured on ONE fixed model
# ============================================================================
@torch.no_grad()
def loss_probe(pv, ybin, pm, ystage, Z, fam, bank, seed):
    """Recompute the five training objectives on models that are not moving.

    The per-client loss printed during a round is an average over 200
    DIFFERENT local models, each measured while it is still being updated.
    That number cannot be compared with a validation loss: half the gap
    between them would be the measurement changing rather than the model
    generalising. This probe removes that confound. It takes one fixed model's
    outputs -- probabilities from Stage 1, embeddings from Stage 3 -- over a
    fixed set of windows, and evaluates the same four terms the optimiser
    minimises.

    Called twice per round with the SAME model, the SAME global prototype
    bank, the SAME batch size and the SAME seed: once on a sample of training
    windows, once on the validation windows. The only difference between the
    two is which senders the windows came from, and the split is
    sender-disjoint -- so the gap between them is a generalisation gap.

    Prototypes here are the global bank in both cases. Local support sets
    exist only inside a client's own update and have no counterpart on either
    evaluation set, so including them would reintroduce the asymmetry this
    probe exists to remove.

    The FedProx penalty is deliberately absent: it measures distance from the
    round's starting weights, not fit to data, so it has no validation
    counterpart and no place on a train-versus-validation axis.
    """
    eps = 1e-7
    p = np.clip(np.asarray(pv, dtype=np.float64), eps, 1.0 - eps)
    out = {"s1": float(-np.mean(np.where(ybin == 1,
                                         np.log(p), np.log(1.0 - p)))),
           "s2": 0.0, "proto": 0.0, "compact": 0.0, "contrast": 0.0}

    # Stage 2 is scored ONLY on the windows it actually runs on -- the ones
    # that are genuinely abnormal. Including benign windows would measure a
    # decision Stage 2 is never asked to make, and the curve would be
    # dominated by data the model never trains on.
    ab = np.asarray(ystage) > 0
    if ab.any():
        q = np.clip(np.asarray(pm, dtype=np.float64)[ab], eps, 1.0 - eps)
        ya = (np.asarray(ystage)[ab] == 2)
        out["s2"] = float(-np.mean(np.where(ya, np.log(q), np.log(1.0 - q))))

    cls = sorted(bank)
    if not cls:
        return out
    m = np.isin(fam, cls)
    if int(m.sum()) < 2:
        return out

    Zt = torch.from_numpy(np.ascontiguousarray(Z[m])).to(DEVICE).float()
    yt = torch.from_numpy(np.array([cls.index(int(v)) for v in fam[m]],
                                   dtype=np.int64)).to(DEVICE)
    P = torch.from_numpy(
        np.stack([bank[c][0] for c in cls])).to(DEVICE).float()
    sp = torch.from_numpy(shrunk_spread(bank, cls)).to(DEVICE).float()

    # A fixed permutation, so the contrastive term -- which depends on which
    # families share a batch -- is computed over the same batch composition in
    # every round and the curve shows the model changing, not the shuffle.
    g = torch.Generator()
    g.manual_seed(seed)
    perm = torch.randperm(int(Zt.shape[0]), generator=g).to(DEVICE)

    pr_s = cm_s = ct_s = 0.0
    n_seen = n_con = 0
    for i in range(0, int(Zt.shape[0]), BATCH_SIZE):
        idx = perm[i:i + BATCH_SIZE]
        if idx.numel() < 2:
            continue
        Zb, yb = Zt[idx], yt[idx]
        nb = int(idx.numel())

        d2 = torch.cdist(Zb, P).pow(2)
        logits = -d2 / (2.0 * sp) - BETA * torch.log(sp)
        pr_s += float(F.cross_entropy(logits, yb)) * nb
        cm_s += float(d2.gather(1, yb.unsqueeze(1)).squeeze(1).mean()) * nb
        n_seen += nb

        if yb.unique().numel() >= 2:
            sim = (Zb @ Zb.t()) / CONTRAST_T
            eye = torch.eye(nb, dtype=torch.bool, device=DEVICE)
            sim = sim.masked_fill(eye, float("-inf"))
            pos = (yb[:, None] == yb[None, :]) & ~eye
            npos = pos.sum(1)
            keep = npos > 0
            if keep.any():
                logp = sim - torch.logsumexp(sim, dim=1, keepdim=True)
                # Selection, not multiplication: the masked diagonal holds
                # -inf and -inf * 0 is NaN.
                logp = torch.where(pos, logp, torch.zeros_like(logp))
                ct_s += float(-(logp.sum(1)[keep] / npos[keep]).mean()) * nb
                n_con += nb

    out["proto"] = pr_s / max(n_seen, 1)
    out["compact"] = cm_s / max(n_seen, 1)
    out["contrast"] = ct_s / max(n_con, 1)
    return out


# ============================================================================
# FEDERATED TRAINING — all three stages inside every round
# ============================================================================
def federated_train(Xm, idx_by_client, clients, label, y_stage,
                    h1, h2, h3, protos, val_all, tr_all, rng):
    print()
    print("=" * 76)
    print("3  FEDERATED TRAINING — all three stages in every round")
    print("=" * 76)
    print(f"  clients {len(clients):,} | {CLIENTS_PER_ROUND} per round | "
          f"{ROUNDS} rounds | {LOCAL_EPOCHS} local epochs")
    print(f"  FedProx mu={MU}, client side, separate penalty per model")
    print(f"  aggregation: RSU every round, cluster every {CLUSTER_EVERY}, "
          f"cloud every {CLOUD_EVERY}")
    n1 = sum(p.numel() for p in Stage1Transformer().parameters())
    n2 = sum(p.numel() for p in Stage2BiLSTM().parameters())
    n3 = sum(p.numel() for p in Stage3Encoder().parameters())
    print(f"  Stage 1 (transformer, benign vs abnormal)   : {n1:>9,} params")
    print(f"  Stage 2 (BiLSTM, malfunction vs attack)     : {n2:>9,} params")
    print(f"  Stage 3 (BiLSTM, prototypical, 3 families)  : {n3:>9,} params")
    print(f"  per client per round                        : {n1+n2+n3:>9,} "
          f"params = {(n1+n2+n3)*4/1024/1024:.2f} MB")

    # One validation bundle: window starts, three-way stage labels, family
    # labels. yva1 is 0 benign / 1 malfunction / 2 attack -- the binary views
    # each stage needs are derived from it, so there is one source of truth.
    Xva1, yva1, fva = val_all
    vbase = np.isin(fva, BASE_CLASSES)
    # The matching bundle on the TRAINING side, used only by the loss probe.
    # Same size, same sampler, drawn from the windows the federation actually
    # trains on -- so train and validation differ in senders and nothing else.
    Xtr1, ytr1, ftr = tr_all
    print(f"  loss probe: {len(Xtr1):,} train / {len(Xva1):,} validation "
          f"windows, both scored on the fleet model each round")
    rsu_weight = Counter(h2.client_rsu[c] for c in clients)
    hist, timing = [], []
    # Best-by-validation checkpoints. The Stage-2 encoder is stored together
    # with the prototype bank of that same round -- a bank built by a different
    # encoder would sit in a different embedding space, which is the defect
    # this pipeline already corrects elsewhere.
    # ONE selection criterion for the WHOLE cascade: the end-to-end macro-F1
    # over the attack families, measured on validation, with this round's own
    # threshold and tau. Both stages and the prototype bank are taken from
    # that single round, so the tested system is a state the federation
    # actually reached -- not a pairing of two models that never co-existed.
    # Selecting each stage on its own proxy score was the alternative; it
    # optimises Stage 1 for F1 when the cascade is far more sensitive to
    # Stage-1 recall, because a missed attack can never be recovered.
    best = {"e2e": -1.0, "round": 0,
            "s1_state": None, "s2_state": None, "s3_state": None,
            "s3_bank": None,
            "thr": 0.5, "mthr": 0.5, "tau": float("-inf"),
            "s1_f1": 0.0, "s2_f1": 0.0, "s3_f1": 0.0}
    t0 = time.time()

    for rnd in range(1, ROUNDS + 1):
        print(f"\n===== ROUND {rnd} / {ROUNDS} =====")
        r_t0 = time.time()
        pick = rng.choice(len(clients),
                          size=min(CLIENTS_PER_ROUND, len(clients)),
                          replace=False)
        chosen = [clients[i] for i in pick]

        # ---- the ONE synchronized encoder for this round's prototypes -------
        # Prototypes are not ordinary parameters (methodology 14), so they get
        # their own synchronisation cadence: every round, not every CLOUD_EVERY
        # rounds. The synchronized encoder is the client-weighted average of
        # all RSU Stage-3 models at the start of this round. It is one common
        # version for every selected client, as 13 requires, and it is never
        # more than one round away from the encoders that produce the queries.
        # Taking the cloud state instead left the prototype bank up to
        # CLOUD_EVERY rounds behind the local encoders, so a single logit
        # vector mixed fresh local prototypes with stale global ones.
        sync_state = weighted_average(
            [h3.rsu[r] for r in range(N_RSU)],
            [float(max(rsu_weight.get(r, 0), 1)) for r in range(N_RSU)])
        sync_enc = Stage3Encoder()
        sync_enc.load_state_dict(sync_state)

        contribs = {}
        for c in chosen:
            idx = idx_by_client[c]
            st = prototype_stats(sync_enc, Xm, idx["start"], idx["label"])
            if st:
                contribs[c] = st
        protos.aggregate(rnd, contribs)
        bank = protos.cloud_bank

        # ---- local training: all three stages, same round -------------------
        up1, upm, up2 = {}, {}, {}
        ce_s = px1_s = n1 = 0.0
        cem_s = pxm_s = nm = 0.0
        pr_s = px2_s = cm_s = ct_s = n2 = 0.0
        nloc = nabs = 0
        n_skip_m = 0
        for k, c in enumerate(chosen, 1):
            idx = idx_by_client[c]
            starts, lab = idx["start"], idx["label"]
            ystg = idx["ystage"]                 # 0 benign 1 malfunction 2 attack
            if len(starts) > MAX_LOCAL:
                sel = rng.choice(len(starts), MAX_LOCAL, replace=False)
                starts, lab, ystg = starts[sel], lab[sel], ystg[sel]
            if len(starts) < 2:
                continue
            yb = (ystg > 0).astype(np.int64)     # Stage 1: benign vs abnormal

            rsu = h1.client_rsu[c]
            if DEVICE == "cuda":
                torch.cuda.synchronize()
            c_t0 = time.perf_counter()

            m1 = Stage1Transformer()
            m1.load_state_dict(h1.rsu[rsu])
            r1 = local_stage1(m1, h1.rsu[rsu], Xm, starts, yb)
            up1[c] = ({kk: v.detach().cpu() for kk, v in m1.state_dict().items()},
                      float(r1["n"]))
            ce_s += r1["ce"] * r1["n"]; px1_s += r1["prox"] * r1["n"]
            n1 += r1["n"]

            # ---- Stage 2: malfunction vs attack, on the ABNORMAL windows ----
            # Trained on this client's own abnormal windows, never on Stage 1's
            # output: Stage 1 moves every round, so training Stage 2 on what it
            # happens to pass would give Stage 2 a target distribution that
            # shifts under it.
            #
            # A client whose abnormal windows are all one class is SKIPPED. A
            # binary head trained on a single class learns to answer that class
            # to everything, and FedAvg only partly washes that out. The count
            # is printed so the exclusion is visible rather than silent.
            ab = np.flatnonzero(ystg > 0)
            if len(ab) < 2:
                # Fewer than two abnormal windows cannot form a two-class
                # target either. Counted here so the printed skip figure is
                # the true Stage-2 attrition, not just the one-class part.
                n_skip_m += 1
            if len(ab) >= 2:
                ym = (ystg[ab] == 2).astype(np.int64)
                if ym.min() != ym.max():
                    m2m = Stage2BiLSTM()
                    m2m.load_state_dict(h2.rsu[rsu])
                    rm = local_stage1(m2m, h2.rsu[rsu], Xm, starts[ab], ym)
                    upm[c] = ({kk: v.detach().cpu()
                               for kk, v in m2m.state_dict().items()},
                              float(rm["n"]))
                    cem_s += rm["ce"] * rm["n"]; pxm_s += rm["prox"] * rm["n"]
                    nm += rm["n"]
                else:
                    n_skip_m += 1

            # Stage 3 starts from the SAME synchronized encoder that built this
            # round's prototype bank, so query embeddings and prototypes live
            # in one embedding space. Starting from the RSU model instead left
            # the two in different spaces and made the ProtoNet distances
            # incommensurable. The FedProx anchor is that same state, per 16:
            # the penalty is measured against what the client received.
            m2 = Stage3Encoder()
            m2.load_state_dict(sync_state)
            r2 = local_stage2(m2, sync_state, Xm, starts, lab, bank, rng)
            if r2["n_query"] > 0:
                up2[c] = ({kk: v.detach().cpu()
                           for kk, v in m2.state_dict().items()},
                          float(r2["n_query"]))
                pr_s += r2["proto"] * r2["n_query"]
                cm_s += r2["compact"] * r2["n_query"]
                ct_s += r2["contrast"] * r2["n_query"]
                px2_s += r2["prox"] * r2["n_query"]
                n2 += r2["n_query"]
                nloc += r2["n_local"]
                nabs = max(nabs, r2.get("absent", 0))

            if DEVICE == "cuda":
                torch.cuda.synchronize()
            timing.append((c, len(starts), time.perf_counter() - c_t0))

            if k % LOG_EVERY == 0:
                print(f"  clients {k:>4}/{len(chosen)} | "
                      f"S1 CE {ce_s/max(n1,1):.4f} | "
                      f"S2 CE {cem_s/max(nm,1):.4f} | "
                      f"S3 proto {pr_s/max(n2,1):.4f} "
                      f"cmp {cm_s/max(n2,1):.4f} "
                      f"con {ct_s/max(n2,1):.4f}")

        tier, n_rsu = h1.aggregate(rnd, up1)
        if upm:
            h2.aggregate(rnd, upm)
        if up2:
            h3.aggregate(rnd, up2)

        # ---- round evaluation ------------------------------------------------
        # ONE fixed object every round: the client-weighted average of all
        # nine RSU models after this round's aggregation. The weights are the
        # client counts per RSU, which do not change, so the same quantity is
        # measured in every round and the curve is comparable end to end.
        #
        # Previously this scored the cloud model on cloud rounds and RSU 0 on
        # every other round. The curve then jumped between two different
        # objects, so part of its shape was the measurement changing rather
        # than the model, and "best round" was partly decided by which object
        # happened to be measured. On a cloud round the fleet average equals
        # the cloud model anyway, because the cloud state is pushed down to
        # every RSU -- so nothing is lost on those rounds.
        fleet_w = [float(max(rsu_weight.get(r, 0), 1)) for r in range(N_RSU)]

        e1 = Stage1Transformer()
        e1.load_state_dict(weighted_average(
            [h1.rsu[r] for r in range(N_RSU)], fleet_w))
        e2 = Stage2BiLSTM()
        e2.load_state_dict(weighted_average(
            [h2.rsu[r] for r in range(N_RSU)], fleet_w))
        e3 = Stage3Encoder()
        e3.load_state_dict(weighted_average(
            [h3.rsu[r] for r in range(N_RSU)], fleet_w))

        # Computed once per round and reused by everything below.
        pv = predict_proba(e1, Xm, Xva1)       # p(abnormal)
        pm = predict_proba(e2, Xm, Xva1)       # p(attack | abnormal)
        Zv = embed(e3, Xm, Xva1)
        ybin_v = (yva1 > 0).astype(np.int64)

        # The objectives, on these models, both sides of the split. Validation
        # reuses the forward passes above and costs nothing; the training side
        # is the only extra compute the probe adds.
        l_va = loss_probe(pv, ybin_v, pm, yva1, Zv, fva, bank, SEED)
        l_tr = loss_probe(predict_proba(e1, Xm, Xtr1),
                          (ytr1 > 0).astype(np.int64),
                          predict_proba(e2, Xm, Xtr1), ytr1,
                          embed(e3, Xm, Xtr1), ftr, bank, SEED)

        # Stage-1 and Stage-2 convergence curves at the FIXED 0.5 cutoff, so
        # the curves show the models changing and not an operating point
        # moving. Stage 2 is scored only where it actually runs: the windows
        # that are genuinely abnormal.
        s1 = binary_scores(ybin_v, (pv >= 0.5).astype(np.int64))
        ab_v = yva1 > 0
        s2 = (binary_scores((yva1[ab_v] == 2).astype(np.int64),
                            (pm[ab_v] >= 0.5).astype(np.int64))
              if ab_v.any() else
              {"acc": 0.0, "f1": 0.0, "recall": 0.0, "precision": 0.0,
               "fpr": 0.0, "fnr": 0.0, "tp": 0, "tn": 0, "fp": 0, "fn": 0})

        # Stage-3 probe on the attack-family validation windows.
        pb, _, _ = nearest_prototype(Zv[vbase], bank)
        yb = fva[vbase]
        b_acc = float((pb == yb).mean()) if len(yb) else 0.0
        f1s = []
        for c in BASE_CLASSES:
            tp = int(((pb == c) & (yb == c)).sum())
            fp = int(((pb == c) & (yb != c)).sum())
            fn = int(((pb != c) & (yb == c)).sum())
            pr_ = tp / (tp + fp) if tp + fp else 0.0
            rc_ = tp / (tp + fn) if tp + fn else 0.0
            f1s.append(2 * pr_ * rc_ / (pr_ + rc_) if pr_ + rc_ else 0.0)
        b_f1 = float(np.mean(f1s)) if f1s else 0.0

        # The selection criterion: the whole three-stage cascade, this round.
        e2e, thr_r, mthr_r, tau_r = cascade_score(fva, yva1, pv, pm, Zv, bank)

        if e2e > best["e2e"]:
            best.update(e2e=e2e, round=rnd, thr=thr_r, mthr=mthr_r, tau=tau_r,
                        s1_f1=s1["f1"], s2_f1=s2["f1"], s3_f1=b_f1,
                        s1_state={k: v.detach().cpu().clone()
                                  for k, v in e1.state_dict().items()},
                        s2_state={k: v.detach().cpu().clone()
                                  for k, v in e2.state_dict().items()},
                        s3_state={k: v.detach().cpu().clone()
                                  for k, v in e3.state_dict().items()},
                        s3_bank={c: (v[0].copy(), v[1], v[2])
                                 for c, v in bank.items()})

        hist.append({"round": rnd, "tier": tier, "rsus": n_rsu,
                     "s1_ce": ce_s / max(n1, 1),
                     "s1_prox": px1_s / max(n1, 1),
                     "s2_ce": cem_s / max(nm, 1),
                     "s2_prox": pxm_s / max(nm, 1),
                     "s3_proto": pr_s / max(n2, 1),
                     "s3_compact": cm_s / max(n2, 1),
                     "s3_contrast": ct_s / max(n2, 1),
                     "s3_prox": px2_s / max(n2, 1),
                     **{f"l_tr_{k}": v for k, v in l_tr.items()},
                     **{f"l_va_{k}": v for k, v in l_va.items()},
                     "clients": len(up1), "clients_s2": len(upm),
                     "skipped_s2": n_skip_m, "local_protos": nloc,
                     "bank": len(bank), "base_acc": b_acc, "base_f1": b_f1,
                     "s2_acc": s2["acc"], "s2_f1": s2["f1"],
                     "e2e_f1": e2e, **s1})
        print(f"  Round {rnd} | {tier:<7} | RSUs {n_rsu} | "
              f"clients {len(up1)}/{len(chosen)} "
              f"(S2 {len(upm)}, {n_skip_m} one-class) | "
              f"bank {len(bank)}/{len(BASE_CLASSES)} local-protos {nloc:>4} "
              f"masked {nabs} | "
              f"S1 {ce_s/max(n1,1):.4f} acc {s1['acc']:.4f} | "
              f"S2 {cem_s/max(nm,1):.4f} acc {s2['acc']:.4f} "
              f"F1 {s2['f1']:.4f} | "
              f"S3 {pr_s/max(n2,1):.4f} acc {b_acc:.4f} mF1 {b_f1:.4f} | "
              f"E2E {e2e:.4f} | {time.time()-r_t0:.1f}s")

    # ---- Stage-3 stability across the aggregation cycle --------------------
    # A prototype bank that has fallen out of step with its encoder does not
    # fail loudly: it degrades between global merges and recovers at each one,
    # which reads as noise on a per-round line and is invisible in a final
    # score taken from the best round. These three numbers make it visible.
    # The comparison is made only over rounds AFTER the first global merge:
    # before it the model is simply untrained, and counting those rounds would
    # fire this warning on every run. The "collapsed" test is scale-free --
    # half the best round this run achieved -- because the true one-class floor
    # depends on how the families are balanced, not on how many there are.
    first_cloud = next((h["round"] for h in hist if h["tier"] == "cloud"), None)
    post = [h for h in hist if first_cloud and h["round"] >= first_cloud]
    bf = [h["base_f1"] for h in post]
    cl = [h["base_f1"] for h in post if h["tier"] == "cloud"]
    nc = [h["base_f1"] for h in post if h["tier"] != "cloud"]
    peak = max(bf) if bf else 0.0
    n_low = sum(1 for v in bf if v < 0.5 * peak)
    print()
    print("  STAGE-3 STABILITY ACROSS THE AGGREGATION CYCLE")
    print(f"    (rounds from the first global merge onward: {len(post)})")
    print(f"    validation macro F1, cloud rounds      : "
          f"{(sum(cl)/len(cl) if cl else 0):.4f}  (n={len(cl)})")
    print(f"    validation macro F1, all other rounds  : "
          f"{(sum(nc)/len(nc) if nc else 0):.4f}  (n={len(nc)})")
    print(f"    best round                             : {peak:.4f}")
    print(f"    rounds below half the best round       : "
          f"{n_low} of {len(bf)}")
    if nc and cl and (sum(nc) / len(nc)) < 0.75 * (sum(cl) / len(cl)):
        print("    WARNING: Stage 3 is markedly worse between global merges "
              "than at them.")
        print("    That is the signature of a prototype bank that is older "
              "than the encoder")
        print("    scoring against it -- prototypes are coordinates in the "
              "space that built them.")

    return hist, timing, best


# ============================================================================
# EVALUATION HELPERS
# ============================================================================
@torch.no_grad()
def predict_proba(model, Xm, starts, batch=4096):
    model.to(DEVICE).eval()
    out = []
    for i in range(0, len(starts), batch):
        xb = to_device(Xm, starts[i:i + batch])
        out.append(F.softmax(model(xb), dim=1)[:, 1].cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0, np.float32)


def predict_binary(model, Xm, starts, thr=0.5):
    return (predict_proba(model, Xm, starts) >= thr).astype(np.int64)


@torch.no_grad()
def embed(model, Xm, starts, batch=4096):
    model.to(DEVICE).eval()
    out = []
    for i in range(0, len(starts), batch):
        out.append(model(to_device(Xm, starts[i:i + batch])).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, EMB_DIM), np.float32)


def binary_scores(y, p):
    tp = int(((p == 1) & (y == 1)).sum()); tn = int(((p == 0) & (y == 0)).sum())
    fp = int(((p == 1) & (y == 0)).sum()); fn = int(((p == 0) & (y == 1)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return {"acc": (tp + tn) / max(len(y), 1), "precision": prec, "recall": rec,
            "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
            "fpr": fp / (fp + tn) if fp + tn else 0.0,
            "fnr": fn / (fn + tp) if fn + tp else 0.0,
            "tp": tp, "tn": tn, "fp": fp, "fn": fn}


def nearest_prototype(Z, bank):
    """Best-scoring family for each embedding, by the multi-criteria score.

    Returns (family, BEST SCORE, class list). The second value is a score
    where HIGHER is better, not a distance where lower is better -- every
    caller compares against tau in that direction. Returns empty arrays rather
    than raising when the bank holds no prototypes, so an incomplete bank
    cannot destroy a finished training run at evaluation time."""
    cls = sorted(bank)
    if not cls or len(Z) == 0:
        return (np.full(len(Z), -1, dtype=np.int64),
                np.full(len(Z), -np.inf, dtype=np.float64), [])
    P = np.stack([bank[c][0] for c in cls])
    sp = shrunk_spread(bank, cls)
    d = ((Z[:, None, :] - P[None, :, :]) ** 2).sum(-1)
    s = family_score(d, sp[None, :])
    return np.asarray([cls[i] for i in s.argmax(1)]), s.max(1), cls


def calibrate_threshold(yv, pv, max_fpr=None):
    """Operating point for a binary stage: maximise recall subject to
    FPR <= max_fpr, falling back to best F1 if the budget cannot be met. One
    definition, used per round during training and once at the end.

    Stage 1 uses MAX_FPR, the false-alarm budget on benign traffic. Stage 2
    passes MAX_FPR_S2, which is a different and deliberately looser quantity:
    there a 'false positive' is a MALFUNCTION called an attack, which costs a
    faulty vehicle an unfair accusation, while a false negative is an attacker
    excused as a broken sensor. The second is the dangerous one, so Stage 2
    is allowed more of the first."""
    if max_fpr is None:
        max_fpr = MAX_FPR
    grid = np.unique(np.round(
        np.quantile(pv, np.linspace(0.0005, 0.9995, 800)), 6))
    best_thr, best_rec, met = None, -1.0, False
    for thr in grid:
        sc = binary_scores(yv, (pv >= thr).astype(np.int64))
        if sc["fpr"] <= max_fpr and sc["recall"] > best_rec:
            best_thr, best_rec, met = float(thr), sc["recall"], True
    if not met:
        best_f1 = -1.0
        for thr in grid:
            sc = binary_scores(yv, (pv >= thr).astype(np.int64))
            if sc["f1"] > best_f1:
                best_thr, best_f1 = float(thr), sc["f1"]
    return best_thr, met


def cascade_outcome(ystage, pv, pm, Zv, bank, thr, mthr, tau):
    """Run the three-stage cascade and return one label per window.

        0  benign          Stage 1 said so
       -2  malfunction     Stage 2 said so
       -1  REJECTED        Stage 3's score fell below tau
        c  attack family   c in BASE_CLASSES

    One function, used by the per-round score, by the final evaluation and by
    the figures, so the three can never drift apart.
    """
    named, smax, _ = nearest_prototype(Zv, bank)
    out = np.where(
        pv < thr, 0,                                   # Stage 1: benign
        np.where(pm < mthr, -2,                        # Stage 2: malfunction
                 np.where(smax < tau, -1, named)))     # Stage 3: family or reject
    return out, smax


def cascade_score(ylab, ystage, pv, pm, Zv, bank):
    """End-to-end score of the WHOLE three-stage cascade on validation, for
    one round.

    Every threshold is re-fitted from this round's own outputs, exactly as
    they are at the end of the run, so the number is what this round's system
    would actually deliver.

    The score is the macro-F1 over the ATTACK FAMILIES plus malfunction.
    Benign is excluded: it is about 56% of the data, and including it would
    let a timid Stage 1 look good by answering 'legitimate' to everything.
    Malfunction IS included, because it is a reported outcome the system is
    judged on -- leaving it out would make a Stage 2 that calls everything an
    attack look free.
    """
    # float("-inf"), not +inf: this sentinel can be CHECKPOINTED. `best`
    # starts at e2e = -1.0, so the first round always wins, and if that round
    # is degenerate its tau is carried to the final evaluation. With +inf
    # every window scores below tau and Stage 3 rejects all of them, zeroing
    # every family F1. -inf rejects nothing, which is the recoverable failure.
    if not bank or len(ylab) == 0:
        return 0.0, 0.5, 0.5, float("-inf")
    ybin = (ystage > 0).astype(np.int64)
    thr, _ = calibrate_threshold(ybin, pv)

    # Stage 2's cut is fitted on the windows Stage 2 actually sees: the ones
    # that are genuinely abnormal. 0.5 is the fallback when a round has no
    # abnormal validation windows at all.
    ab = ystage > 0
    if ab.any() and len(np.unique(ystage[ab])) > 1:
        mthr, _ = calibrate_threshold((ystage[ab] == 2).astype(np.int64),
                                      pm[ab], max_fpr=MAX_FPR_S2)
    else:
        mthr = 0.5

    atk = ystage == 2
    if not atk.any():
        return 0.0, thr, mthr, float("-inf")
    _nm, smax, _ = nearest_prototype(Zv, bank)
    # RETAIN of validation ATTACK windows must SCORE AT OR ABOVE tau, so the
    # cut is the lower quantile of the score -- the mirror of the upper
    # quantile of the distance it replaces.
    tau = float(np.quantile(smax[atk], 1.0 - RETAIN))

    final, _ = cascade_outcome(ystage, pv, pm, Zv, bank, thr, mthr, tau)
    f1s = []
    for c, truth in ([(-2, ystage == 1)] +
                     [(c, ylab == c) for c in BASE_CLASSES]):
        tp = int(((final == c) & truth).sum())
        fp = int(((final == c) & ~truth).sum())
        fn = int(((final != c) & truth).sum())
        pr = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * pr * rc / (pr + rc) if pr + rc else 0.0)
    return float(np.mean(f1s)), thr, mthr, tau


def full_metrics(title, y_true, y_pred, labels, names, threshold=None,
                 show_cm=True):
    """The metric set required for every classification the system performs."""
    print()
    print("-" * 76)
    print(title)
    print("-" * 76)
    print(f"  windows {len(y_true):,}")
    if threshold is not None:
        print(f"  decision threshold (validation-calibrated): {threshold:.4f}")

    # Overall accuracy: the share of windows whose predicted label is the
    # true label. Nothing is weighted or averaged -- it is a plain count.
    acc = float((y_true == y_pred).mean())
    print(f"  accuracy {acc:.4f}")

    cm = confusion_matrix(y_true, y_pred, labels=labels)
    rows = []
    dropped = []
    for i, c in enumerate(labels):
        tp = cm[i, i]
        fn = cm[i, :].sum() - tp
        fp = cm[:, i].sum() - tp
        tn = cm.sum() - tp - fn - fp
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        # A label with no true windows cannot be scored: precision, recall and
        # F1 are all undefined for it, and printing zeros would pull every
        # macro average down by one empty class. REJECTED is such a label --
        # the cascade can produce it but no window ever carries it as a true
        # class. Its count is reported in the error breakdown instead.
        if cm[i, :].sum() == 0:
            dropped.append(names[i])
            continue
        rows.append({"label": c, "name": names[i], "support": int(cm[i, :].sum()),
                     "acc": (tp + tn) / cm.sum(),
                     "precision": p, "recall": r,
                     "f1": 2 * p * r / (p + r) if p + r else 0.0,
                     "fpr": fp / (fp + tn) if fp + tn else 0.0,
                     "fnr": fn / (fn + tp) if fn + tp else 0.0})

    # No per-class accuracy column. A class's one-vs-rest accuracy counts
    # every window of every OTHER class that was not given this class's name
    # as a success for this class, so a rare class the model barely finds
    # still reads high. Overall accuracy is printed once, above this table.
    print()
    print(f"  {'class':<22}{'support':>10}{'prec':>9}{'rec':>9}"
          f"{'F1':>9}{'FPR':>9}{'FNR':>9}")
    for r in rows:
        print(f"  {r['name']:<22}{r['support']:>10,}"
              f"{r['precision']:>9.4f}{r['recall']:>9.4f}{r['f1']:>9.4f}"
              f"{r['fpr']:>9.4f}{r['fnr']:>9.4f}")

    if dropped:
        print(f"  ({', '.join(dropped)} is an outcome, not a true class: no "
              f"window carries it as a label, so it has no row here and is "
              f"excluded from every average. Its count is in the error "
              f"breakdown below.)")

    def avg(key, subset):
        v = [r[key] for r in subset]
        return float(np.mean(v)) if v else 0.0

    sup = np.array([r["support"] for r in rows], float)
    wsum = sup.sum() if sup.sum() else 1.0
    print()
    print(f"  {'macro (all labels)':<22}{int(sup.sum()):>10,}"
          f"{avg('precision', rows):>9.4f}"
          f"{avg('recall', rows):>9.4f}{avg('f1', rows):>9.4f}"
          f"{avg('fpr', rows):>9.4f}{avg('fnr', rows):>9.4f}")
    atk = [r for r in rows if r["label"] > 0]
    if len(labels) > 2 and atk and len(atk) != len(rows):
        print(f"  {'macro (attacks only)':<22}"
              f"{sum(r['support'] for r in atk):>10,}"
              f"{avg('precision', atk):>9.4f}"
              f"{avg('recall', atk):>9.4f}{avg('f1', atk):>9.4f}"
              f"{avg('fpr', atk):>9.4f}{avg('fnr', atk):>9.4f}")
    print(f"  {'weighted':<22}{int(sup.sum()):>10,}"
          f"{float(np.dot(sup,[r['precision'] for r in rows])/wsum):>9.4f}"
          f"{float(np.dot(sup,[r['recall'] for r in rows])/wsum):>9.4f}"
          f"{float(np.dot(sup,[r['f1'] for r in rows])/wsum):>9.4f}"
          f"{float(np.dot(sup,[r['fpr'] for r in rows])/wsum):>9.4f}"
          f"{float(np.dot(sup,[r['fnr'] for r in rows])/wsum):>9.4f}")

    if show_cm:
        print("\n  confusion matrix, rows = true, cols = predicted")
        print("  column order: " + " | ".join(names))
        print(cm)
    return {"rows": rows, "cm": cm, "labels": labels, "names": names,
            "acc": acc}


def fewshot_family(Z_new, bank, family, k_shot, rng, episodes=None):
    """Few-shot FAMILY assignment for one unseen attack.

    An operator labels k_shot windows of a newly observed attack. Those
    windows are folded into the prototype of the family the attack belongs to,
    and the remaining windows are then assigned to whichever of the three
    family prototypes is nearest. The answer is always a family -- the same
    unit Stage 3 works in -- so this measures whether a handful of labelled
    examples lets the system place a new variant correctly, not whether it can
    name the variant.

    Z_new  embeddings of the withheld attack's windows
    bank   the trained family prototype bank
    family the family code this attack belongs to
    """
    episodes = FEWSHOT_EPISODES if episodes is None else episodes
    cls = sorted(bank)
    if family not in bank or len(Z_new) < k_shot + FEWSHOT_QUERIES:
        return float("nan"), None
    base = np.stack([bank[c][0] for c in cls])
    spread = shrunk_spread(bank, cls)
    slot = cls.index(family)
    hits = total = 0
    sent = np.zeros(len(cls), dtype=np.int64)   # where the queries went
    n = len(Z_new)
    for _ in range(episodes):
        perm = rng.permutation(n)
        sup = perm[:k_shot]
        qry = perm[k_shot:k_shot + FEWSHOT_QUERIES]
        P = base.copy()
        # The family prototype is a mean, so the labelled windows are folded
        # in by averaging them with it rather than replacing it: the family
        # keeps what it learned and shifts towards the new variant.
        sup_mean = Z_new[sup].mean(axis=0)
        nrm = np.linalg.norm(sup_mean)
        if nrm > 1e-8:
            sup_mean = sup_mean / nrm
        upd = (1.0 - FS_BLEND) * P[slot] + FS_BLEND * sup_mean
        nrm = np.linalg.norm(upd)
        P[slot] = upd / nrm if nrm > 1e-8 else upd
        Q = Z_new[qry]
        # Same multi-criteria score as every other stage. The blended
        # prototype keeps its family's spread -- K windows are far too few
        # to re-estimate a width from.
        d2 = ((Q[:, None, :] - P[None, :, :]) ** 2).sum(-1)
        pred = family_score(d2, spread[None, :]).argmax(1)
        hits += int((pred == slot).sum())
        total += len(qry)
        for j in pred:
            sent[j] += 1
    return hits / max(total, 1), {cls[i]: int(sent[i]) for i in range(len(cls))}


# ============================================================================
# EVALUATION — the five classifications
# ============================================================================
def evaluate(s1, s2, s3, bank, Xm, va, te, ho, label, y_stage, rng):
    print()
    print("=" * 76)
    print("4  EVALUATION")
    print("=" * 76)

    if not bank:
        print("  WARNING: the prototype bank is empty at evaluation time.")
        print("  Stages 1 and 2 are still scored; every Stage-3")
        print("  classification is skipped -- no prototypes to compare to.")

    # ---- every threshold is fitted on VALIDATION, once ---------------------
    pv = predict_proba(s1, Xm, va["start"])
    yv_stage = va["ystage"]
    yv = (yv_stage > 0).astype(np.int64)
    best_thr, met = calibrate_threshold(yv, pv)

    # Stage 2's cut is fitted on the windows Stage 2 actually runs on: the
    # genuinely abnormal ones. Its budget is MAX_FPR_S2, not MAX_FPR -- a
    # false positive here is a malfunction accused of being an attack, which
    # is a milder error than Stage 1's.
    pmv = predict_proba(s2, Xm, va["start"])
    ab_v = yv_stage > 0
    if ab_v.any() and len(np.unique(yv_stage[ab_v])) > 1:
        mthr, m_met = calibrate_threshold(
            (yv_stage[ab_v] == 2).astype(np.int64), pmv[ab_v],
            max_fpr=MAX_FPR_S2)
    else:
        mthr, m_met = 0.5, False

    # ---- Stage-3 rejection threshold, validation attack windows only ------
    va_atk = va["start"][yv_stage == 2]
    Zva = embed(s3, Xm, va_atk)
    _, sva, _ = nearest_prototype(Zva, bank)
    tau = float(np.quantile(sva, 1.0 - RETAIN)) if len(sva) else float("-inf")

    print(f"  Stage-1 threshold : {best_thr:.4f}  "
          f"(FPR budget {MAX_FPR}, {'met' if met else 'NOT met, best F1 used'})")
    print(f"  Stage-2 threshold : {mthr:.4f}  "
          f"(FPR budget {MAX_FPR_S2}, "
          f"{'met' if m_met else 'NOT met, best F1 used'})")
    print(f"  Stage-3 tau       : {tau:.4f}  (retains {RETAIN} of validation "
          f"attack windows)")

    ylab = label[te["idx"]]
    ystg = y_stage[te["idx"]]
    ybin = (ystg > 0).astype(np.int64)

    # ======== 1. Stage 1, binary ============================================
    pt = predict_proba(s1, Xm, te["start"])
    p_bin = (pt >= best_thr).astype(np.int64)
    # ROC over the whole threshold range, not just the operating point the
    # tables use. Stage 1 outputs a probability and the decision is binary,
    # so this is the one place in the system where a ROC is the natural
    # summary. The curve is thinned to at most 2000 points -- 300,000
    # windows give 300,000 thresholds, which no figure can show and no PDF
    # should carry.
    fpr_c, tpr_c, _ = roc_curve(ybin, pt)
    auc1 = float(roc_auc_score(ybin, pt))
    if len(fpr_c) > 2000:
        keep = np.unique(np.linspace(0, len(fpr_c) - 1, 2000).astype(int))
        fpr_c, tpr_c = fpr_c[keep], tpr_c[keep]
    m1 = full_metrics("CLASSIFICATION 1 — STAGE 1, BINARY "
                      "(benign vs abnormal: malfunction or attack)",
                      ybin, p_bin, [0, 1], ["benign", "abnormal"],
                      threshold=best_thr)

    # ======== 2. Stage 2 alone, every truly abnormal window reaches it ======
    pmt = predict_proba(s2, Xm, te["start"])
    ab_mask = ystg > 0
    p_mal = (pmt[ab_mask] >= mthr).astype(np.int64)
    fpr_m, tpr_m, _ = roc_curve((ystg[ab_mask] == 2).astype(np.int64),
                                pmt[ab_mask])
    auc2 = float(roc_auc_score((ystg[ab_mask] == 2).astype(np.int64),
                               pmt[ab_mask]))
    if len(fpr_m) > 2000:
        keep = np.unique(np.linspace(0, len(fpr_m) - 1, 2000).astype(int))
        fpr_m, tpr_m = fpr_m[keep], tpr_m[keep]
    m2 = full_metrics(
        "CLASSIFICATION 2 — STAGE 2 ALONE, MALFUNCTION vs ATTACK "
        "(every truly abnormal window reaches Stage 2, so Stage 1's misses "
        "are not counted against it)",
        (ystg[ab_mask] == 2).astype(np.int64), p_mal, [0, 1],
        ["malfunction", "attack"], threshold=mthr)

    # ======== 3. Stage 3 alone, every true attack window reaches it =========
    base_mask = np.isin(ylab, BASE_CLASSES) & (ystg == 2)
    Zb = embed(s3, Xm, te["start"][base_mask])
    pred_b, sb, _ = nearest_prototype(Zb, bank)
    m3 = full_metrics(
        "CLASSIFICATION 3 — STAGE 3 ALONE, ATTACK FAMILY "
        "(every true attack window reaches Stage 3, so the misses of "
        "Stages 1 and 2 are not counted against it)",
        ylab[base_mask], pred_b, BASE_CLASSES,
        [FAMILY_NAME[c] for c in BASE_CLASSES])

    # ======== 3b. the same windows, the same model, rejection switched ON ===
    # The pair isolates what tau costs. Classification 3 is the naming ability
    # on its own; this is the naming ability once the system may decline.
    # Stages 1 and 2 are absent from both, so the only difference between the
    # two matrices is the rejection rule.
    pred_b_rej = np.where(sb < tau, -1, pred_b)
    m3r = full_metrics(
        "CLASSIFICATION 3b — STAGE 3 ALONE, WITH REJECTION "
        "(the same windows and the same model as above, with tau applied)",
        ylab[base_mask], pred_b_rej, [-1] + BASE_CLASSES,
        ["REJECTED"] + [FAMILY_NAME[c] for c in BASE_CLASSES])
    print(f"    windows rejected: {int((pred_b_rej == -1).sum()):,} "
          f"of {int(base_mask.sum()):,}  "
          f"({float((pred_b_rej == -1).mean()):.4f})")

    # ======== 4. end-to-end cascade =========================================
    Zt = embed(s3, Xm, te["start"])
    final, smax = cascade_outcome(ystg, pt, pmt, Zt, bank,
                                  best_thr, mthr, tau)
    lab4 = [-1, 0, -2] + BASE_CLASSES
    nm4 = ["REJECTED", "benign", "malfunction"] + \
          [FAMILY_NAME[c] for c in BASE_CLASSES]
    # The truth vector in the cascade's own label space: benign 0,
    # malfunction -2, attack -> its family code.
    truth4 = np.where(ystg == 0, 0, np.where(ystg == 1, -2, ylab))
    m4 = full_metrics(
        "CLASSIFICATION 4 — END-TO-END CASCADE "
        "(Stage 1 gate, Stage 2 malfunction/attack, Stage 3 family, "
        "then rejection)",
        truth4, final, lab4, nm4, threshold=best_thr, show_cm=False)

    ben = ystg == 0
    mal = ystg == 1
    atk = ystg == 2
    print()
    print("  error breakdown required by the methodology")
    print(f"    Stage-1 false negatives (abnormal called benign): "
          f"{int((p_bin[~ben]==0).sum()):>9,}  "
          f"{float((p_bin[~ben]==0).mean()):.4f}")
    print(f"    Stage-1 false positives (benign called abnormal): "
          f"{int((p_bin[ben]==1).sum()):>9,}  "
          f"{float((p_bin[ben]==1).mean()):.4f}")
    # A window Stage 1 discards never reaches Stage 2, and one Stage 2 calls a
    # malfunction never reaches Stage 3. Each rate below is therefore taken
    # over the windows that ACTUALLY REACHED that stage. Dividing by the whole
    # split instead understates every downstream rate by the share the earlier
    # gate removed -- for Stage-3 rejection that was about threefold, because
    # benign traffic is most of the test set and never reaches Stage 3 at all.
    reach2 = p_bin == 1                       # passed Stage 1
    reach3 = (final != 0) & (final != -2)     # passed Stage 1 and Stage 2
    r2m = int((reach2 & mal).sum())
    r2a = int((reach2 & atk).sum())
    r3 = int(reach3.sum())
    esc = int(((final[mal] != -2) & (final[mal] != 0)).sum())
    wro = int((final[atk] == -2).sum())
    rej = int((final == -1).sum())
    print(f"    Stage-2 malfunction escaping as attack         : "
          f"{esc:>9,}  {(esc / r2m if r2m else 0):.4f}  "
          f"of the {r2m:,} that reached Stage 2")
    print(f"    Stage-2 attack written off as malfunction      : "
          f"{wro:>9,}  {(wro / r2a if r2a else 0):.4f}  "
          f"of the {r2a:,} that reached Stage 2")
    print(f"    Stage-3 rejected windows                       : "
          f"{rej:>9,}  {(rej / r3 if r3 else 0):.4f}  "
          f"of the {r3:,} that reached Stage 3")

    # ---- which classes the two gates actually drop -------------------------
    # The totals above say how many windows each gate loses; they do not say
    # WHICH. Both losses turn out to be concentrated rather than spread, and a
    # concentrated loss is a label problem, not a capacity problem -- so this
    # breakdown is what decides whether a bigger model could help at all.
    print()
    print("  WHAT STAGE 1 DROPS, BY TRUE CLASS  (called benign)")
    print(f"    {'class':<22}{'support':>10}{'dropped':>10}{'rate':>9}")
    s1_rows = [("malfunction", mal)] + \
              [(FAMILY_NAME[c], atk & (ylab == c)) for c in BASE_CLASSES]
    for nm, msk in s1_rows:
        n = int(msk.sum())
        d = int((p_bin[msk] == 0).sum()) if n else 0
        print(f"    {nm:<22}{n:>10,}{d:>10,}{(d / n if n else 0):>9.4f}")
    n_atk = int(atk.sum())
    d_atk = int((p_bin[atk] == 0).sum()) if n_atk else 0
    print(f"    {'all attacks':<22}{n_atk:>10,}{d_atk:>10,}"
          f"{(d_atk / n_atk if n_atk else 0):>9.4f}")
    print(f"    Stage-1 recall on ATTACK windows alone: "
          f"{(1 - d_atk / n_atk if n_atk else 0):.4f}  -- the headline FNR "
          f"mixes malfunctions in with these")

    print()
    print("  WHAT STAGE 2 WRITES OFF AS MALFUNCTION, BY FAMILY")
    print(f"    {'family':<22}{'reached S2':>12}{'called malf':>13}{'rate':>9}")
    for c in BASE_CLASSES:
        msk = atk & (ylab == c)
        reached = int((msk & (p_bin == 1)).sum())
        wrote = int((final[msk] == -2).sum())
        print(f"    {FAMILY_NAME[c]:<22}{reached:>12,}{wrote:>13,}"
              f"{(wrote / reached if reached else 0):>9.4f}")

    print()
    print("  END-TO-END LOSS PER FAMILY  (Stage 3 alone with tau, vs the "
          "whole cascade)")
    print(f"    {'family':<22}{'S3 alone':>11}{'end to end':>12}"
          f"{'lost':>9}{'share of loss':>15}")
    lost = {}
    for c in BASE_CLASSES:
        msk = atk & (ylab == c)
        alone = int((pred_b_rej[ylab[base_mask] == c] == c).sum())
        e2e = int((final[msk] == c).sum())
        lost[c] = max(alone - e2e, 0)
    tot_lost = sum(lost.values()) or 1
    for c in BASE_CLASSES:
        msk = atk & (ylab == c)
        alone = int((pred_b_rej[ylab[base_mask] == c] == c).sum())
        e2e = int((final[msk] == c).sum())
        print(f"    {FAMILY_NAME[c]:<22}{alone:>11,}{e2e:>12,}"
              f"{lost[c]:>9,}{lost[c] / tot_lost:>15.4f}")
    print("    a loss concentrated in one family is a boundary that the "
          "labels do not separate,")
    print("    not a model that is too small -- read this row before "
          "changing any architecture")

    # ---- where the leaked benign actually went -----------------------------
    # This single row is the evidence for loosening Stage 1 at all. A benign
    # window that slips past Stage 1 is NOT accused of attacking unless Stage
    # 2 sends it onward: if it lands on the malfunction side the vehicle is
    # merely flagged for a sensor check, which is the mildest wrong answer the
    # system can give. Printed explicitly because the whole trade rests on it.
    leaked = ben & (p_bin == 1)
    n_leak = int(leaked.sum())
    print()
    print("  WHERE THE LEAKED BENIGN WENT  (benign windows Stage 1 passed)")
    print(f"    leaked past Stage 1                            : "
          f"{n_leak:>9,}")
    if n_leak:
        n_lm = int((final[leaked] == -2).sum())
        n_lr = int((final[leaked] == -1).sum())
        n_la = int((final[leaked] > 0).sum())
        print(f"      -> called MALFUNCTION (flagged for service) : "
              f"{n_lm:>7,}  {n_lm/n_leak:.4f}")
        print(f"      -> REJECTED by tau                          : "
              f"{n_lr:>7,}  {n_lr/n_leak:.4f}")
        print(f"      -> given an ATTACK name (an accusation)     : "
              f"{n_la:>7,}  {n_la/n_leak:.4f}")
        for c in BASE_CLASSES:
            k = int((final[leaked] == c).sum())
            if k:
                print(f"           {FAMILY_NAME[c]:<22}{k:>7,}")

    # ======== 5. few-shot family assignment of the withheld attacks ========
    print()
    print("-" * 76)
    print("CLASSIFICATION 5 — FEW-SHOT FAMILY ASSIGNMENT OF UNSEEN ATTACKS")
    print("-" * 76)
    for c in HELD_OUT:
        print(f"    A{c} {ATTACKS[c]:<20} -> {FAMILY_NAME[FAMILY_OF[c]]}")
    print(f"  one withheld attack per Stage-3 family, so all three face the "
          f"same {len(BASE_CLASSES)}-way choice and stay comparable with each "
          f"other")
    Zh = embed(s3, Xm, ho["start"])
    yh_raw = ho["raw"]
    avail = {c: int((yh_raw == c).sum()) for c in HELD_OUT}
    print("  withheld windows available: " +
          "  ".join(f"A{c} {n:,}" for c, n in avail.items()))

    rows, sent_last = [], {}
    print(f"\n  {'K':>4}" + "".join(f"{'A' + str(c):>12}" for c in HELD_OUT)
          + f"{'mean':>12}")
    for K in FEWSHOT_K:
        per, ok = {}, True
        for c in HELD_OUT:
            Zc = Zh[yh_raw == c]
            acc, sent = fewshot_family(Zc, bank, FAMILY_OF[c], K,
                                       np.random.default_rng(SEED))
            per[c] = acc
            if sent is not None and K == FEWSHOT_K[-1]:
                sent_last[c] = sent
            if not np.isfinite(acc):
                ok = False
        if not ok:
            print(f"  {K:>4}   insufficient windows for at least one attack")
            continue
        mean = float(np.mean([per[c] for c in HELD_OUT]))
        rows.append({"K": K, "acc": mean, "per": per})
        print(f"  {K:>4}" + "".join(f"{per[c]:>12.4f}" for c in HELD_OUT)
              + f"{mean:>12.4f}")

    print(f"\n  the value is the share of that attack's windows placed in its")
    print(f"  own family; {FEWSHOT_EPISODES} episodes x {FEWSHOT_QUERIES} "
          f"queries each, support and query disjoint within every episode")


    return {"thr": best_thr, "mthr": mthr, "tau": tau,
            "m1": m1, "m2": m2, "m3": m3, "m3r": m3r, "m4": m4,
            "roc1": (fpr_c, tpr_c, auc1),
            "roc2": (fpr_m, tpr_m, auc2),
            "fewshot": rows, "fewshot_sent": sent_last}


# ============================================================================
# FIGURES
# ============================================================================
def make_figures(outdir, idx_by_client, clients, client_rsu, hist, timing, ev):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white",
        "savefig.facecolor": "white", "font.size": 13,
        "axes.titlesize": 15, "axes.labelsize": 14,
        "xtick.labelsize": 12, "ytick.labelsize": 12, "legend.fontsize": 12,
        "axes.edgecolor": "black", "axes.linewidth": 1.0,
        "axes.spines.top": True, "axes.spines.right": True,
        "axes.grid": True, "axes.grid.axis": "y",
        "axes.axisbelow": True,          # grid behind bars, not over them
        "grid.color": "#D9D9D9", "grid.linewidth": 0.6,
        "lines.linewidth": 2.0, "legend.frameon": True,
        "legend.edgecolor": "#999999", "legend.framealpha": 0.95,
    })
    outdir.mkdir(parents=True, exist_ok=True)

    def save(fig, name):
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(outdir / f"{name}.{ext}", dpi=300, bbox_inches="tight")
        plt.close(fig)


    r = [h["round"] for h in hist]

    # --- 1 class distribution, per client and per RSU -----------------------
    # Rows are federation members, columns are the label a window carries.
    # The cell is the raw window count; the shading is that count as a share
    # of the ROW, so a member holding 40 windows is as readable as one holding
    # 400. Shading by raw count would let the few largest members own the
    # colour scale and hide the skew the figure exists to show.
    # Columns are the system's OUTPUT classes: benign, malfunction, and the
    # three attack families. The family label alone cannot build this -- a
    # malfunction has no Stage-3 family and carries code 0, the same as
    # benign -- so the stage label picks the first two columns and the family
    # label the rest.
    CNAME = ["Benign", "Malfunction"] + [FAMILY_NAME[c] for c in BASE_CLASSES]

    def class_counts(client_ids):
        lab = np.concatenate([idx_by_client[c]["label"] for c in client_ids])
        stg = np.concatenate([idx_by_client[c]["ystage"] for c in client_ids])
        return np.array([int((stg == 0).sum()), int((stg == 1).sum())]
                        + [int(((lab == c) & (stg == 2)).sum())
                           for c in BASE_CLASSES], dtype=np.int64)

    # (a) a SAMPLE of clients. 22,557 rows cannot be drawn, so the figure
    # shows a random draw, seeded so it is reproducible, and says so.
    N_SHOW = 24
    rs = np.random.default_rng(SEED)
    sample = [clients[i] for i in
              rs.choice(len(clients), size=min(N_SHOW, len(clients)),
                        replace=False)]
    M_cli = np.stack([class_counts([c]) for c in sample])
    # The RSU is in the label so a reader can see the draw spans the map and
    # is not 24 neighbours from one cell. The sample is uniform over the whole
    # fleet, not stratified, so an uneven spread is possible -- and visible.
    cli_lab = [f"client {c}  (RSU {client_rsu.get(c, -1) + 1})" for c in sample]

    # (b) every RSU, with its client count in the label -- which is what the
    # old "clients per RSU" bar chart carried.
    by_rsu = defaultdict(list)
    for c in clients:
        if c in client_rsu:
            by_rsu[client_rsu[c]].append(c)
    rsu_ids = sorted(by_rsu)
    M_rsu = np.stack([class_counts(by_rsu[r]) for r in rsu_ids])
    rsu_lab = [f"RSU {r + 1}  ({len(by_rsu[r]):,} clients)" for r in rsu_ids]

    def grid(ax, M, rows, title):
        share = M / np.maximum(M.sum(axis=1, keepdims=True), 1)
        im = ax.imshow(share, cmap="Blues", vmin=0.0, vmax=1.0, aspect="auto")
        ax.grid(False)
        ax.set_xticks(np.arange(len(CNAME)))
        ax.set_xticklabels(CNAME, rotation=45, ha="right")
        ax.set_yticks(np.arange(len(rows)))
        ax.set_yticklabels(rows)
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                ax.text(j, i, f"{M[i, j]:,}", ha="center", va="center",
                        fontsize=9,
                        color="white" if share[i, j] > 0.55 else "black")
        ax.set_xlabel("window label")
        ax.set_title(title)
        return im

    # Stacked, with a colourbar PER PANEL. A colourbar shared across two axes
    # is not compatible with tight_layout -- it warns and then draws itself on
    # top of the right-hand column.
    fig, ax = plt.subplots(2, 1, figsize=(11, 13.5),
                           gridspec_kw={"height_ratios": [len(cli_lab),
                                                          max(len(rsu_lab), 1)]})
    for axis, M, rows, ttl in (
            (ax[0], M_cli, cli_lab,
             f"(a) {len(sample)} randomly sampled receiving vehicles "
             f"of {len(clients):,}"),
            (ax[1], M_rsu, rsu_lab,
             "(b) every geographic RSU, all its clients pooled")):
        im = grid(axis, M, rows, ttl)
        cb = fig.colorbar(im, ax=axis, fraction=0.030, pad=0.02,
                          ticks=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        cb.ax.set_yticklabels(["0%", "20%", "40%", "60%", "80%", "100%"])
    save(fig, "01_class_distribution")

    # --- 2 loss curves, train against validation ----------------------------
    # Both lines in a panel are measured the SAME way: after aggregation, on
    # the one fleet-average model of that round, against the global prototype
    # bank, over a 30,000-window sample, batched with the same size and the
    # same fixed seed. The two differ only in which senders the windows came
    # from, and the split is sender-disjoint -- so the gap between them is a
    # generalisation gap and not an artefact of the measurement.
    #
    # The per-client loss printed each round is deliberately NOT plotted here.
    # It is an average over 200 different local models, each read while it is
    # still being updated, so pairing it with a validation number would show
    # the measurement moving as much as the model. The FedProx penalty is also
    # absent: it measures distance from the round's starting weights, not fit
    # to data, so it has no validation counterpart.
    #
    # One panel per term rather than one axes with eight lines: the terms
    # differ by more than an order of magnitude, and overlaid they would
    # flatten each other into straight lines.
    PANELS = (("s1", "cross-entropy loss",
               "(a) Stage 1 — benign vs abnormal"),
              ("s2", "cross-entropy loss",
               "(b) Stage 2 — malfunction vs attack"),
              ("proto", "prototypical loss",
               "(c) Stage 3 objective 1 — classify"),
              ("compact", "compactness loss",
               "(d) Stage 3 objective 2 — tighten"),
              ("contrast", "contrastive loss",
               "(e) Stage 3 objective 3 — separate"))
    fig, axes = plt.subplots(2, 3, figsize=(19, 9.0))
    flat = [a for row in axes for a in row]
    for a, (key, lab, ttl) in zip(flat, PANELS):
        a.plot(r, [h[f"l_tr_{key}"] for h in hist], color=BLUE,
               linewidth=1.8, label="train")
        a.plot(r, [h[f"l_va_{key}"] for h in hist], color=ORANGE,
               linewidth=1.8, label="validation")
        a.set_xlabel("federated round")
        a.set_ylabel(lab)
        a.set_title(ttl)
        a.legend(loc="best")
    # five objectives in a 2x3 grid leaves one empty cell; hiding it is
    # cleaner than an axes with nothing in it
    flat[-1].axis("off")
    save(fig, "02_loss_curves")

    # --- 3 client training time, VERTICAL BAR GRAPH -------------------------
    per_client = defaultdict(list)
    for c, n, sec in timing:
        per_client[c].append(sec)
    items = sorted(((np.mean(v), c) for c, v in per_client.items()),
                   reverse=True)[:60]
    fig, ax = plt.subplots(figsize=(15, 6.0))
    ax.bar(range(len(items)), [m for m, _ in items], 0.75,
           color=BLUE, edgecolor="none")
    ax.set_xticks(range(len(items)))
    ax.set_xticklabels([str(c) for _, c in items], rotation=90, fontsize=8)
    ax.set_xlabel("receiving vehicle (client ID), 60 slowest")
    ax.set_ylabel("mean local training time per round (s)")
    ax.set_title("Per-client local training time")
    save(fig, "03_client_training_time")

    # --- 4 Stage-1 convergence ----------------------------------------------
    # Plain solid lines in distinct colours. No markers on the curves and no
    # aggregation-tier annotation.
    fig, ax = plt.subplots(figsize=(11.5, 5.8))
    ax.plot(r, [h["acc"] for h in hist], color=BLUE, linewidth=1.8,
            label="accuracy")
    ax.plot(r, [h["precision"] for h in hist], color=GREEN, linewidth=1.8,
            label="precision")
    ax.plot(r, [h["recall"] for h in hist], color=ORANGE, linewidth=1.8,
            label="recall")
    ax.plot(r, [h["f1"] for h in hist], color=VERM, linewidth=1.8, label="F1")
    ax.set_xlabel("federated round"); ax.set_ylabel("validation score")
    ax.set_title("Stage 1 convergence under hierarchical aggregation")
    ax.legend(loc="lower right")
    save(fig, "04_stage1_convergence")

    # --- 5 Stage-1 per-class bar charts, one per metric ----------------------
    def metric_bars(rows_, prefix, title, xlab, specs):
        names_ = [r_["name"] for r_ in rows_]
        xs = np.arange(len(rows_))
        for fname, key, colour, ylab in specs:
            v = np.array([r_[key] for r_ in rows_])
            # narrow the canvas when there are few bars, so a 2-class chart
            # does not render as two slabs across a 13-inch figure
            w = min(13.0, max(6.5, 1.35 * len(rows_) + 4.2))
            fig, ax = plt.subplots(figsize=(w, 6.0))
            ax.bar(xs, v, 0.62 if len(rows_) > 3 else 0.38,
                   color=colour, edgecolor="none")
            ax.set_xlim(-0.65, len(rows_) - 0.35)
            ax.axhline(v.mean(), color=VERM, ls="--", linewidth=2.0,
                       label=f"macro average = {v.mean():.4f}")
            ax.set_xticks(xs)
            ax.set_xticklabels(names_, rotation=45 if len(rows_) > 3 else 0,
                               ha="right" if len(rows_) > 3 else "center")
            ax.set_ylim(0, 1.10)
            ax.set_ylabel(ylab); ax.set_xlabel(xlab)
            ax.set_title(title.format(ylab=ylab))
            ax.legend(loc="upper right")
            for i_, val in enumerate(v):
                ax.text(i_, val + 0.012, f"{val:.3f}", ha="center",
                        va="bottom", fontsize=10)
            save(fig, f"{prefix}{fname}")

    # --- confusion matrices, one per classification -------------------------
    # Cells carry the exact window count, which is the unit of this pipeline.
    # The shading is the share of that true class, so a row with 170,000
    # windows and a row with 7,000 are both readable; it carries no
    # information the numbers do not already carry, and the colour bar says
    # so. The diagonal is not marked out -- a correct cell is simply the one
    # on the diagonal, and highlighting it makes a matrix look better than it
    # is at a glance.
    def cm_figure(cm, row_names, col_names, title, fname, row_totals=None):
        cm = np.asarray(cm)
        # Shading is each cell as a share of its TRUE class. row_totals lets a
        # caller pass the real support when some predicted columns are not
        # drawn, so the shades keep meaning "share of this true class" rather
        # than "share of what is shown".
        tot = (np.asarray(row_totals, float).reshape(-1, 1)
               if row_totals is not None else cm.sum(axis=1, keepdims=True))
        share = cm / np.maximum(tot, 1)
        w = max(7.0, 1.15 * len(col_names) + 4.0)
        h = max(5.5, 0.95 * len(row_names) + 3.0)
        fig, ax = plt.subplots(figsize=(w, h))
        im = ax.imshow(share, cmap="Blues", vmin=0.0, vmax=1.0)
        ax.grid(False)
        ax.set_xticks(np.arange(len(col_names)))
        rot = 45 if len(col_names) > 4 else 0
        ax.set_xticklabels(col_names, rotation=rot,
                           ha="right" if rot else "center")
        ax.set_yticks(np.arange(len(row_names)))
        ax.set_yticklabels(row_names)
        fs = 13 if len(col_names) <= 8 else 11
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                if cm[i, j] == 0:
                    continue
                ax.text(j, i, f"{int(cm[i, j]):,}", ha="center", va="center",
                        fontsize=fs,
                        color="white" if share[i, j] > 0.55 else "black")
        ax.set_xlabel("predicted")
        ax.set_ylabel("true class")
        ax.set_title(title)
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04,
                          ticks=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        cb.ax.set_yticklabels(["0%", "20%", "40%", "60%", "80%", "100%"])
        save(fig, fname)

    metric_bars(
        ev["m1"]["rows"], "",
        "Stage 1 — per-class {ylab}   (benign vs abnormal)", "class",
        # No per-class accuracy panel. In a binary problem the one-vs-rest
        # accuracy of both classes equals the overall accuracy, so the chart
        # would be a single number drawn twice. The overall accuracy is
        # reported once, in the Stage-1 table.
        (("05_stage1_precision", "precision", GREEN, "precision"),
         ("06_stage1_recall", "recall", ORANGE, "recall"),
         ("07_stage1_f1", "f1", BLUE, "F1")))

    cm_figure(ev["m1"]["cm"], ev["m1"]["names"], ev["m1"]["names"],
              "Stage 1 — confusion matrix (windows)",
              "08_stage1_confusion_matrix")

    # --- Stage-1 ROC --------------------------------------------------------
    # The tables report ONE operating point. This is every operating point the
    # threshold could have been set to. The diagonal is the no-skill line: a
    # curve on it means the score carries no information.
    fpr_c, tpr_c, auc1 = ev["roc1"]
    fig, ax = plt.subplots(figsize=(7.4, 7.0))
    ax.plot([0, 1], [0, 1], color=GREY, linewidth=1.4)
    ax.plot(fpr_c, tpr_c, color=BLUE, linewidth=2.0,
            label=f"Stage 1   AUC = {auc1:.4f}")
    # The operating point the tables actually use, placed exactly rather than
    # snapped to the nearest sampled point on the thinned curve.
    atk = ev["m1"]["rows"][1]
    ax.plot(atk["fpr"], atk["recall"], "o", color=VERM, markersize=9,
            label=f"operating point   threshold {ev['thr']:.4f}")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.0)
    ax.set_xlabel("false positive rate")
    ax.set_ylabel("true positive rate (abnormal recall)")
    ax.set_title("Stage 1 — ROC   (benign vs abnormal)")
    ax.legend(loc="lower right")
    ax.grid(True, which="both")
    save(fig, "09_stage1_roc")

    # --- Stage 2: per-class bars, confusion matrix and ROC ------------------
    metric_bars(
        ev["m2"]["rows"], "",
        "Stage 2 — per-class {ylab}   (malfunction vs attack)", "class",
        (("10_stage2_precision", "precision", GREEN, "precision"),
         ("11_stage2_recall", "recall", ORANGE, "recall"),
         ("12_stage2_f1", "f1", BLUE, "F1")))

    cm_figure(ev["m2"]["cm"], ev["m2"]["names"], ev["m2"]["names"],
              "Stage 2 alone — confusion matrix (abnormal windows)",
              "13_stage2_confusion_matrix")

    # Stage 2 is binary too, so a ROC is the natural summary here as well.
    # Note what the axes mean: a "false positive" is a MALFUNCTION called an
    # attack, which is why its budget (MAX_FPR_S2) is looser than Stage 1's.
    fpr_m, tpr_m, auc2 = ev["roc2"]
    fig, ax = plt.subplots(figsize=(7.4, 7.0))
    ax.plot([0, 1], [0, 1], color=GREY, linewidth=1.4)
    ax.plot(fpr_m, tpr_m, color=GREEN, linewidth=2.0,
            label=f"Stage 2   AUC = {auc2:.4f}")
    a2 = ev["m2"]["rows"][1]
    ax.plot(a2["fpr"], a2["recall"], "o", color=VERM, markersize=9,
            label=f"operating point   threshold {ev['mthr']:.4f}")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.0)
    ax.set_xlabel("malfunctions called attack")
    ax.set_ylabel("attack recall among abnormal windows")
    ax.set_title("Stage 2 — ROC   (malfunction vs attack)")
    ax.legend(loc="lower right")
    ax.grid(True, which="both")
    save(fig, "14_stage2_roc")

    # --- Stage-3 per-family bar charts, one per metric ----------------------
    rows = ev["m3"]["rows"]
    names = [x["name"] for x in rows]
    x = np.arange(len(rows))
    # No per-family accuracy panel. Per-class one-vs-rest accuracy was removed
    # from the Stage-2 table because it is dominated by the true negatives of
    # the other families and reads high for a family the model handles badly.
    # Plotting the same quantity would have contradicted the table.
    for fname, key, colour, ylab in (
            ("15_stage3_precision", "precision", GREEN, "precision"),
            ("16_stage3_recall", "recall", ORANGE, "recall"),
            ("17_stage3_f1", "f1", BLUE, "F1")):
        v = np.array([x_[key] for x_ in rows])
        fig, ax = plt.subplots(figsize=(13, 6.4))
        ax.bar(x, v, 0.62, color=colour, edgecolor="none")
        ax.axhline(v.mean(), color=VERM, ls="--", linewidth=2.0,
                   label=f"macro average = {v.mean():.4f}")
        ax.set_xticks(x); ax.set_xticklabels(names, rotation=45, ha="right")
        ax.set_ylim(0, 1.10)
        ax.set_ylabel(ylab); ax.set_xlabel("attack family")
        ax.set_title(f"Stage 3 alone — per-family {ylab}   "
                     f"({len(BASE_CLASSES)} attack families)")
        ax.legend(loc="upper right")
        for i, val in enumerate(v):
            ax.text(i, val + 0.012, f"{val:.3f}", ha="center", va="bottom",
                    fontsize=9)
        save(fig, fname)

    cm_figure(ev["m3"]["cm"], ev["m3"]["names"], ev["m3"]["names"],
              f"Stage 3 alone — confusion matrix (windows, "
              f"{len(BASE_CLASSES)} attack families)",
              "18_stage3_confusion_matrix")

    # --- the same matrix with rejection switched on -----------------------
    # REJECTED is a predicted COLUMN only. It has no row because no window
    # carries it as a true class -- it is an outcome, not a label -- so a
    # row would be all zeros. Shading stays against the full support, so a
    # shade means the same thing as in every other matrix here.
    m2r = ev["m3r"]
    l2r, n2r = list(m2r["labels"]), list(m2r["names"])
    rj = l2r.index(-1)
    kp = [k for k in range(len(l2r)) if k != rj]
    cmr = np.asarray(m2r["cm"])
    sup2 = cmr[kp, :].sum(axis=1)
    cm_figure(cmr[np.ix_(kp, kp + [rj])],
              [n2r[k] for k in kp],
              [n2r[k] for k in kp] + [n2r[rj]],
              f"Stage 3 alone WITH rejection — confusion matrix "
              f"(windows, {len(BASE_CLASSES)} attack families)",
              "19_stage3_confusion_matrix_rejected", row_totals=sup2)

    # No end-to-end cascade confusion matrix. It would be the composition of
    # the two matrices above and reports nothing the tables do not already
    # carry: Stage 1's misses are in the per-family recall table under
    # Classification 1, and the cascade's per-class behaviour is the
    # Classification 3 table. The figure is dropped rather than drawn twice.

    # --- 7 few-shot, ONE figure ---------------------------------------------
    fs = ev["fewshot"]
    if fs:
        K = [f["K"] for f in fs]
        x = np.arange(len(K))
        cols = dict(zip(HELD_OUT, (BLUE, GREEN, ORANGE)))
        fig, ax = plt.subplots(figsize=(12, 6.0))
        for i, c in enumerate(HELD_OUT):
            ax.bar(x + (i - 1) * 0.24, [f["per"][c] for f in fs], 0.24,
                   color=cols[c], edgecolor="none",
                   label=f"A{c} {ATTACKS[c]}")
        # Overall accuracy for each K, drawn as a level across that group
        # rather than a line through the bars. Every episode uses the same
        # number of queries per class, so this accuracy is balanced by
        # construction -- it equals the macro-averaged recall of the bars.
        half = 0.42
        for i, f in enumerate(fs):
            ax.hlines(f["acc"], x[i] - half, x[i] + half, color=PURPLE,
                      linewidth=3.0,
                      label="mean over the three" if i == 0 else None)
            ax.text(x[i], f["acc"] + 0.018, f"{f['acc']:.3f}", ha="center",
                    va="bottom", fontsize=11, color=PURPLE)
        ax.set_xticks(x); ax.set_xticklabels([f"K = {k}" for k in K])
        ax.set_ylim(0, 1.08)
        # Name the metric. Every query in an episode comes from the one
        # withheld attack, so the share placed in its own family IS that
        # attack's recall. Precision cannot be computed from this design:
        # no windows of the trained families ever enter the episodes.
        ax.set_ylabel("recall of the withheld attack\n"
                      "(share of its windows placed in its own family)")
        ax.set_xlabel("labelled windows of the unseen attack")
        ax.set_title("Few-shot family assignment of unseen attacks")
        # Outside the axes: at these values the bars reach the top right,
        # and a legend inside sat on top of them.
        ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0),
                  borderaxespad=0.0)
        save(fig, "20_fewshot")



# ============================================================================
# AUDIT
# ============================================================================
def audit(n_windows, n_clients, ev):
    print()
    print("=" * 76)
    print("6  IMPLEMENTATION AUDIT")
    print("=" * 76)

    print("\nA. IMPLEMENTED")
    for line in [
        "1  receiving vehicle is the FL client; sender ID used only for "
        "windowing, sender-disjoint splitting and label lookup",
        "2  natural non-IID preserved; no balancing, no redistribution; "
        "per-client volume reported in figure 01",
        f"3  overlapping windows, {WINDOW} messages, stride {STRIDE}; one "
        f"sender and one receiver per window; {N_FEATS} features "
        f"(13 of VeMisNet's 14 -- the send/receive time difference is "
        f"constant in this dataset and was removed -- plus 4 consistency "
        f"features and 3 identity-axis features)",
        f"4  sender-disjoint train/val/test; "
        f"{', '.join('A'+str(a) for a in HELD_OUT)} excluded from "
        "training, meta-training and prototype construction",
        "5  robust median/IQR scaler fitted on training messages only",
        f"6  geographic {GRID}x{GRID} RSU grid on equal vehicle counts from "
        f"each receiver's own type-2 GPS; {N_RSU} RSUs, {N_CLUSTER} clusters, "
        f"one head and one substitute head per cluster; no hashing",
        "7  three separate encoders, no shared parameters, separate "
        "optimizers, separate losses, separate backward passes",
        "8  ALL THREE stages trained inside every federated round",
        "9  Stage 1: transformer, 2 layers, 4 heads, d=96, learned positional "
        "embedding, LayerNorm, binary benign/abnormal output. Selected by a "
        "five-variant sweep on validation AUC, not by preference",
        "10 Stage-1 threshold calibrated on validation only, recall "
        f"prioritised subject to a false-alarm budget of FPR <= {MAX_FPR}",
        "10b Stage 2: 3-layer BiLSTM 64-48-32 per direction, binary "
        "malfunction/attack, trained on each client's own abnormal windows "
        "and never on Stage-1 output; a client whose abnormal windows are all "
        "one class is skipped and the count is reported",
        "10c Stage-2 threshold calibrated on validation only, under its own "
        f"budget FPR <= {MAX_FPR_S2} -- a looser quantity than Stage 1's, "
        "because a false positive there is a malfunction accused rather than "
        "a benign vehicle accused",
        "11 Stage 3: separate 3-layer BiLSTM, mean pooling, dense 64, L2 "
        "normalisation, prototype distance; no softmax layer",
        f"12 full {len(BASE_CLASSES)}-family attack bank; K'={K_SUPPORT} local "
        "support; global prototypes for absent or too-small classes",
        "13 ONE frozen synchronized Stage-3 encoder -- the client-weighted "
        "average of all RSU Stage-3 models, rebuilt EVERY round -- computes "
        "every client's prototype statistics, AND is the state every client "
        "starts local Stage-3 training from, so prototypes and queries share "
        "one embedding space. The FedProx anchor is that same state",
        "14 prototype sums and counts aggregated separately at RSU, cluster "
        "and cloud; previous prototype retained when a class gets nothing",
        "15 ProtoNet cross-entropy over distances to the full bank, plus "
        "compactness and supervised contrastive terms",
        "16 FedProx client side only, separate penalty per model",
        "17 all three models plus prototype sums and counts uploaded; no raw "
        "messages leave the vehicle",
        "19 weighted FedAvg at all three levels for all three models, each "
        "weighted by the data THAT model saw: Stage 1 by all windows, Stage 2 "
        "by abnormal windows, Stage 3 by attack windows",
        f"20 RSU every round, cluster every {CLUSTER_EVERY}, cloud every "
        f"{CLOUD_EVERY}",
        "21 all models and the prototype bank redistributed downward",
        "22 Stage-3 rejection threshold calibrated on validation only; the "
        "error breakdown reports Stage-1 misses, Stage-2 escapes in both "
        "directions, and rejections separately",
        "23 the three withheld attacks enter only at the final few-shot "
        "evaluation; one per Stage-3 family, so each reaches Stage 3 and all "
        "three face the same choice",
        f"24 few-shot K = {list(FEWSHOT_K)}; a query is assigned among all "
        f"{len(BASE_CLASSES)} family prototypes, support and query disjoint",
        "25 Stage 3 trained on labelled local attack windows, not on the "
        "predictions of Stages 1 or 2",
        "26 the malfunction/attack split is the dataset authors' own "
        "taxonomy (VeReMi Extension section IV-C), not a grouping chosen "
        "here; A12 DelayedMessages sits with the malfunctions accordingly",
        "26b three identity-axis features computed over senderPseudo, which "
        "is what a receiver observes; every other feature is per-sender and "
        "therefore blind to the identity multiplication that defines a Sybil "
        "attack. A parse-time guard aborts if the field is absent or static",
        "26c temporal_difference dropped: rcvTime == sendTime throughout this "
        "dataset, so the column was constant",
        "27 full metric set on all five classifications; figures per spec",
        f"28 the five objectives are re-measured every round on ONE fixed "
        f"model -- the fleet average after aggregation -- over a "
        f"{VAL_SAMPLE:,}-window training sample and the "
        f"{VAL_SAMPLE:,}-window validation set, same bank, same batch size, "
        f"same fixed seed, so figure 02 compares two populations of senders "
        f"and not two ways of measuring; the per-client loss in the round log "
        f"is a different quantity and is not plotted",
    ]:
        print(f"   {line}")

    print("\nB. CHOICES MADE WHERE THE SPECIFICATION LEFT A VALUE OPEN")
    print("   All of these live in CONFIG and are reported here rather than")
    print("   attributed to a paper that does not state them:")
    print(f"      DENSITY_W    = {DENSITY_W} s   (VeMisNet Eq. 3 leaves W open)")
    print(f"      RATE_W       = {RATE_W} s  (VeMisNet defines a count)")
    print(f"      SEP_CAP      = {SEP_CAP} m  (nearest-other-sender cap)")
    print(f"      MOVE_EPS     = {MOVE_EPS} m    (heading check needs this "
          f"much displacement)")
    print(f"      MAX_FPR      = {MAX_FPR}   (Stage-1 false-alarm budget)")
    print(f"      RETAIN       = {RETAIN}   (Stage-2 rejection quantile)")
    print(f"      BETA         = {BETA}   (width penalty in the score)")
    print(f"      N0           = {N0}   (spread shrinkage count)")
    print(f"      LAMBDA_COMPACT  = {LAMBDA_COMPACT}   (compactness term)")
    print(f"      LAMBDA_CONTRAST = {LAMBDA_CONTRAST}   (contrastive term)")
    print(f"      CONTRAST_T   = {CONTRAST_T}   (contrastive temperature)")
    print(f"      FS_BLEND     = {FS_BLEND}   (few-shot prototype update "
          f"weight)")
    print(f"      MIN_WINDOWS  = {MIN_WINDOWS}     (a client needs this many "
          f"training windows)")
    print(f"      MAX_LOCAL    = {MAX_LOCAL}   (windows per client per round)")
    print(f"      ROUNDS       = {ROUNDS}")
    print("   13 CONSEQUENCE of the synchronized Stage-2 start, not a gap:")
    print("      every client begins Stage 2 from the same state each round, so")
    print("      the Stage-2 RSU and cluster tiers still aggregate and still")
    print("      feed the next round's synchronized encoder, but an RSU can no")
    print("      longer specialise its Stage-2 encoder. Stage 2 is therefore")
    print("      flat federated averaging with a hierarchically aggregated")
    print("      prototype bank. Stage 1 keeps the full hierarchy and starts")
    print("      from its own RSU model. This is the price of a coherent")
    print("      embedding space: a ProtoNet loss comparing distances across")
    print("      two different encoders measures nothing.")
    print("   6  the cluster head is a stated modelling assumption, not a")
    print("      measured result. VeReMi contains no RSU infrastructure, so an")
    print("      RSU's position is defined here as the centroid of the vehicles")
    print("      assigned to it, and the head is the most central RSU of its")
    print("      cluster. With clusters formed as rows of three cells the")
    print("      middle cell wins by construction, and the head never changes")
    print("      during a run. It changes no numbers -- averaging three models")
    print("      gives the same result wherever it is computed.")

    print("\nC. FINAL DATA FLOW")
    print(f"   Receiver -> group by sender -> stride-1 {WINDOW} x {N_FEATS} windows")
    print("   -> client-local training")
    print("   -> Stage 1 + Stage 2 ProtoNet in the SAME round")
    print("   -> FedProx (separate penalty per model)")
    print("   -> RSU FedAvg -> Cluster FedAvg -> Cloud FedAvg")
    print("   -> downward redistribution of all three models and the bank")
    print("   -> next round")

    print("\nD. FINAL INFERENCE FLOW")
    print(f"   {WINDOW} x {N_FEATS} window -> Stage 1 -> Benign OR Attack")
    print("   -> if Attack -> Stage 2 ProtoNet -> nearest prototype distance")
    print("   -> score >= tau: attack class | score < tau: REJECTED")

    print("\nE. VERIFY THESE NUMBERS")
    for k, v in [
        ("messages per window", WINDOW),
        ("stride", STRIDE),
        ("features", N_FEATS),
        ("attack families (Stage 2)", len(BASE_CLASSES)),
        ("withheld attacks", len(HELD_OUT)),
        ("K' local support", K_SUPPORT),
        ("few-shot K", list(FEWSHOT_K)),
        ("RSUs", N_RSU),
        ("clusters", N_CLUSTER),
        ("cluster aggregation", f"every {CLUSTER_EVERY} rounds"),
        ("FedProx", f"client side, mu={MU}"),
        ("higher-level aggregation", "weighted FedAvg"),
        ("models federated", "Stage 1 and Stage 2, both"),
        ("prototypes", "sums and counts, aggregated separately"),
        ("authentication", "none"),
        ("zero-day terminology", "none — few-shot adaptation"),
        ("windows built", f"{n_windows:,}"),
        ("FL clients", f"{n_clients:,}"),
    ]:
        print(f"   {k:<28}: {v}")


# ============================================================================
# RUN LOG
# ============================================================================
class Tee:
    def __init__(self, path, stream):
        self.file = open(path, "a", encoding="utf-8", buffering=1)
        self.stream = stream

    def write(self, text):
        self.stream.write(text)
        self.file.write(text)
        self.file.flush()

    def flush(self):
        self.stream.flush()
        self.file.flush()

    def isatty(self):
        return getattr(self.stream, "isatty", lambda: False)()


# ============================================================================
# MAIN
# ============================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=None,
                    help="dataset folder; found automatically if omitted")
    ap.add_argument("--out", type=Path,
                    default=(KAGGLE_WORK / "hfids") if ON_KAGGLE
                    else (Path(COLAB_OUT) if ON_COLAB
                          else Path("./hfids_out")))
    # Kaggle gives 4 vCPU and about 13 GB of RAM. Each parse worker holds its
    # own slice of the data, so more workers means more peak memory, not just
    # more speed. Three is the safe ceiling here.
    # Kaggle gives 4 vCPU and about 13 GB of RAM; Colab about 2 vCPU and
    # 13 GB. Each parse worker holds its own slice, so more workers means more
    # peak memory, not just more speed.
    ap.add_argument("--workers", type=int,
                    default=min(3, max(1, (os.cpu_count() or 4) - 1))
                    if (ON_KAGGLE or ON_COLAB)
                    else max(1, (os.cpu_count() or 4) - 1))
    # parse_known_args, not parse_args: a Kaggle notebook puts its own
    # arguments on sys.argv and parse_args would abort on them.
    args, _unknown = ap.parse_known_args()

    # Resolve the dataset FIRST, before creating anything on disk. On Colab
    # the output path lives inside the Drive mount, and creating it early would
    # make ordinary local folders on the mountpoint -- after which Colab
    # refuses to mount at all ("Mountpoint must not already contain files").
    # Doing this first also keeps gdown's carriage-return progress bar out of
    # run_log.txt, since stdout is still the plain console here.
    root = resolve_root(args.root)

    # Everything is written to LOCAL disk during the run and copied to the
    # final destination at the end. Writing the log straight to a Drive mount
    # means one network round trip per flushed line, thousands of times over,
    # which is slow and can stall the run; and a file still being written is
    # not visible in the Drive web UI anyway.
    final_out = args.out
    work_out = (Path("/content/hfids_run")
                if str(final_out).startswith("/content/drive")
                else final_out)
    work_out.mkdir(parents=True, exist_ok=True)
    args.out = work_out
    log_path = args.out / "run_log.txt"
    if log_path.exists():
        log_path.unlink()
    sys.stdout = Tee(log_path, sys.__stdout__)
    sys.stderr = Tee(log_path, sys.__stderr__)

    rng = np.random.default_rng(SEED)
    torch.manual_seed(SEED)
    t_start = time.time()

    print("=" * 76)
    print("HF-IDS — full run")
    print("=" * 76)
    print(f"  started {time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  device {DEVICE}   seed {SEED}   out {args.out}")
    print(f"  {ROUNDS} federated rounds, all three stages per round | "
          f"cluster every {CLUSTER_EVERY} | cloud every {CLOUD_EVERY}")
    print(f"  full log -> {log_path}")
    where = "Colab" if ON_COLAB else ("Kaggle" if ON_KAGGLE else "local")
    print(f"  environment         : {where}   output -> {args.out}")

    print(f"  dataset root        : {root}")

    # ---- 1 parse -----------------------------------------------------------
    # `label` already holds the FAMILY code -- the parser assigned it while
    # building each window. `raw` is the individual attack code and is used
    # only for the few-shot evaluation over the three withheld attacks.
    Xm, start, client, label, raw, split, reps = parse_dataset(root,
                                                               args.workers)
    # The three-way stage label, derived from the RAW attack code. It cannot
    # come from the family: a malfunction has no Stage-3 family (family 0),
    # which is the same code benign carries, so the family label cannot tell
    # the two apart. One source of truth; every binary view each stage needs
    # is derived from it.
    y_stage = stage_label(raw)

    centre, scale = fit_norm(Xm, start, split)
    apply_norm(Xm, centre, scale)
    print(f"\n  scaler fitted on training messages only "
          f"({int((split==0).sum()):,} training windows)")

    # ---- client index ------------------------------------------------------
    tr = np.flatnonzero(split == 0)
    by_client = defaultdict(list)
    for i in tr:
        by_client[int(client[i])].append(i)
    idx_by_client = {}
    for c, v in by_client.items():
        v = np.asarray(v)
        idx_by_client[c] = {"start": start[v], "label": label[v],
                            "ystage": y_stage[v]}
    clients = sorted(c for c, d in idx_by_client.items()
                     if len(d["start"]) >= MIN_WINDOWS and c in reps)
    print(f"  FL clients with >= {MIN_WINDOWS} training windows: "
          f"{len(clients):,} of {len(idx_by_client):,}")

    # ---- 2 geographic RSU tier ---------------------------------------------
    client_rsu, rsu_cluster, cluster_rsus, head_of, sub_of = build_rsu_tier(
        reps, clients)
    clients = [c for c in clients if c in client_rsu]

    # ---- evaluation subsets -------------------------------------------------
    def subset(mask, cap):
        idx = np.flatnonzero(mask)
        if len(idx) > cap:
            idx = rng.choice(idx, cap, replace=False)
        return {"idx": idx, "start": start[idx], "label": label[idx],
                "ystage": y_stage[idx], "raw": raw[idx]}

    va = subset(split == 1, VAL_SAMPLE)
    te = subset(split == 2, TEST_SAMPLE)
    ho = subset(split == 3, TEST_SAMPLE)

    # A training-side sample of the same size, for the loss probe only. It is
    # drawn from the windows the federation actually fits on -- the retained
    # clients -- not from the whole training split, because clients below
    # MIN_WINDOWS are never selected and their windows never reach a gradient.
    # Sampled per client rather than by masking 12.6 M rows, which would
    # allocate an index array of tens of megabytes to throw away immediately.
    _lens = np.array([len(idx_by_client[c]["start"]) for c in clients])
    _off = np.concatenate([[0], np.cumsum(_lens)])
    _pick = np.sort(rng.choice(int(_off[-1]),
                              min(VAL_SAMPLE, int(_off[-1])), replace=False))
    _who = np.searchsorted(_off, _pick, side="right") - 1
    _ts, _tl, _ty = [], [], []
    for _ci in np.unique(_who):
        _d = idx_by_client[clients[int(_ci)]]
        _loc = _pick[_who == _ci] - _off[_ci]
        _ts.append(_d["start"][_loc])
        _tl.append(_d["label"][_loc])
        _ty.append(_d["ystage"][_loc])
    tr_ev = (np.concatenate(_ts), np.concatenate(_ty), np.concatenate(_tl))
    print(f"  evaluation subsets: val {len(va['start']):,}  "
          f"test {len(te['start']):,}  withheld {len(ho['start']):,}")

    # ---- 3 federated training ----------------------------------------------
    s1, s2, s3 = Stage1Transformer(), Stage2BiLSTM(), Stage3Encoder()
    h1 = Hierarchy(client_rsu, rsu_cluster, cluster_rsus, s1.state_dict())
    h2 = Hierarchy(client_rsu, rsu_cluster, cluster_rsus, s2.state_dict())
    h3 = Hierarchy(client_rsu, rsu_cluster, cluster_rsus, s3.state_dict())
    protos = ProtoHierarchy(client_rsu, rsu_cluster, cluster_rsus)

    hist, timing, best = federated_train(
        Xm, idx_by_client, clients, label, y_stage, h1, h2, h3, protos,
        (va["start"], va["ystage"], va["label"]), tr_ev, rng)

    # All three stages and the bank come from the ONE round that scored best
    # end-to-end on validation. A bank built by a different encoder would sit
    # in a different embedding space, so they are checkpointed together.
    if best["s1_state"] is not None:
        s1.load_state_dict(best["s1_state"])
        s2.load_state_dict(best["s2_state"])
        s3.load_state_dict(best["s3_state"])
        bank = best["s3_bank"]
    else:
        s1.load_state_dict(h1.cloud)
        s2.load_state_dict(h2.cloud)
        s3.load_state_dict(h3.cloud)
        bank = protos.cloud_bank
    print(f"\n  evaluating the system from round {best['round']}, selected "
          f"on validation only")

    # ---- 4 evaluation -------------------------------------------------------
    ev = evaluate(s1, s2, s3, bank, Xm, va, te, ho, label, y_stage, rng)

    # ---- 5 figures ----------------------------------------------------------
    make_figures(args.out / "figures", idx_by_client, clients, client_rsu,
                 hist, timing, ev)

    # ---- 6 audit ------------------------------------------------------------

    print()
    print("=" * 76)
    print(f"done in {(time.time()-t_start)/60:.1f} min")

    # ---- 7 copy the results out, once -------------------------------------
    if work_out != final_out:
        print(f"copying results to {final_out} ...")
        final_out.mkdir(parents=True, exist_ok=True)
        n = 0
        for src_f in sorted(work_out.rglob("*")):
            if src_f.is_dir():
                continue
            dst_f = final_out / src_f.relative_to(work_out)
            dst_f.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src_f, dst_f)
            n += 1
        print(f"  {n} files copied")
    print(f"figures -> {final_out / 'figures'}")
    print(f"full terminal log -> {final_out / 'run_log.txt'}")
    print("=" * 76)
    # flush the log itself to the destination, after the last line is written
    if work_out != final_out:
        try:
            sys.stdout.flush()
            shutil.copyfile(log_path, final_out / "run_log.txt")
        except Exception as e:
            print(f"  could not copy the log: {e}", file=sys.__stderr__)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
