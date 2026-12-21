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


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


DRIVE_FOLDER = "/content/drive/MyDrive/VANETS - IDS"
DRIVE_ZIP_ID = ""


COPY_TO_LOCAL = True


COLAB_OUT = "/content/drive/MyDrive/hfids_out"


KAGGLE_INPUT = Path("/kaggle/input")
KAGGLE_WORK = Path("/kaggle/working")


def _on_kaggle():
    return KAGGLE_WORK.exists() or bool(
        os.environ.get("KAGGLE_KERNEL_RUN_TYPE"))


def _on_colab():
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
    src = Path(src)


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
    if explicit and _has_traces(explicit):
        print(f"  dataset source      : path given on the command line")
        return Path(explicit)

    if (LOCAL_DIR / ".copy_complete").exists() or (
            not ON_COLAB and _has_traces(LOCAL_DIR)):
        print(f"  dataset source      : local copy from earlier in this session")
        return LOCAL_DIR


    if ON_COLAB:
        mount = Path("/content/drive")
        mydrive = mount / "MyDrive"
        mounted = mydrive.is_dir() and any(mydrive.iterdir())
        if not mounted:
            from google.colab import drive
            if mount.exists() and not mount.is_mount():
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
WINDOW = 10
STRIDE = 1
DSRC_RANGES = (100.0, 200.0, 300.0)
DENSITY_W = 1.0
RATE_W = 10.0
SEP_CAP = 1000.0


STILL_EPS = 0.01


STILL_CAP = 500.0
CLIP_Z = 10.0
HIST_CAP = 50.0

MOVE_EPS = 0.5


FAMILIES = {
    1: ("Position",      [1, 2, 3, 4]),
    2: ("Speed",         [5, 6, 7, 8]),
    3: ("Freeze/Replay", [9, 10, 11, 12]),
    4: ("DoS",           [13, 14, 15]),
    5: ("Sybil",         [16, 17, 18, 19]),
}
BASE_CLASSES = sorted(FAMILIES)
FAULT_FAMILIES = (1, 2)


EWMA_ALPHAS = (1.0, 0.5, 0.3, 0.2, 0.1, 0.05)


HONESTY_LAMBDAS = (0.5, 0.7, 0.8, 0.9, 0.95, 0.99, 1.0)


LEAKED = -3

FAMILY_NAME = {f: nm for f, (nm, _) in FAMILIES.items()}
FAMILY_OF = {a: f for f, (_, atks) in FAMILIES.items() for a in atks}


WITHHELD = (11, 13, 18)


def attack_label(code):
    c = np.asarray(code)
    return (c != 0).astype(np.int64)


CLASS_NAMES = ["benign", "attack"]


SPLIT_TRAIN, SPLIT_VAL = 70, 80
MIN_WINDOWS = 20


GRID = 3
N_RSU = GRID * GRID
N_CLUSTER = 3


ROUNDS = 100
CLIENTS_PER_ROUND = 200
LOCAL_EPOCHS = 2
CLUSTER_EVERY = 5

CLOUD_EVERY = 10
MU = 0.01
LR = 1e-3
BATCH_SIZE = 256
GRAD_CLIP = 5.0
DROPOUT = 0.2
GN_GROUPS = 8


TF_DMODEL, TF_LAYERS, TF_HEADS, TF_FF = 96, 2, 4, 192
MAX_LOCAL = 4000


EMB_DIM = 64
K_SUPPORT = 5
PROTO_MIN = 2 * K_SUPPORT + 1
FEWSHOT_K = (1, 5, 10, 20)
FEWSHOT_EPISODES = 200
FEWSHOT_QUERIES = 5


BETA = 0.25
N0 = 1000.0


SPREAD_FLOOR = 1e-3


LAMBDA_COMPACT = 0.1
LAMBDA_CONTRAST = 0.01


CONTRAST_T = 0.1


VAL_CAL_SAMPLE = 2_000_000
TEST_SAMPLE = 4_000_000


SEED = 42
LOG_EVERY = 50
POS_SUBSAMPLE = 5
POS_CAP = 400

FEATURE_NAMES = [

    "pos_x", "pos_y", "spd_x", "spd_y", "acl_x", "acl_y", "hed_x", "hed_y",


    "spatial_distance",
    "density_100m", "density_200m", "density_300m", "tx_rate",

    "pos_speed_residual",

    "nearest_other_sender",

    "accel_implied",

    "heading_error",

    "pseudo_density_200m",
    "pseudo_churn",
    "pseudo_crowding",


    "send_recv_delay",
    "nbr_speed_med",
    "rel_stillness",


    "road_support",


    "pos_step",
    "still_run",


    "history_len",
    "pseudo_age",
]
N_FEATS = len(FEATURE_NAMES)

PROBE_TRAIN = 50_000


CROWD_R = 5.0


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


def sender_split(sender, label):
    if label in WITHHELD:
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
    n = len(msgs)
    t_arr = [float(m.get("rcvTime", 0.0)) for m in msgs]
    pos_arr = [(float(m["pos"][0]), float(m["pos"][1])) for m in msgs]
    snd_arr = [int(m.get("sender", -1)) for m in msgs]


    spdmag_arr = []
    for m in msgs:
        sp = m.get("spd", (0.0, 0.0, 0.0))
        spdmag_arr.append(math.hypot(float(sp[0]), float(sp[1])))


    pse_arr = [int(m.get("senderPseudo", m.get("sender", -1))) for m in msgs]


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
    prev_pos = {}
    prev_spdmag = {}
    still_run = {}
    heard = {}
    pse_heard = {}
    rate_q = defaultdict(deque)


    seen_pseudo = set()
    new_q = deque()
    lo = 0
    for k in range(n):
        t = t_arr[k]
        px, py = pos_arr[k]
        s = snd_arr[k]
        ps = pse_arr[k]
        m = msgs[k]


        if ps not in seen_pseudo:
            seen_pseudo.add(ps)
            new_q.append(t)
        while new_q and new_q[0] < t - DENSITY_W:
            new_q.popleft()

        spd = m.get("spd", (0.0, 0.0, 0.0))
        acl = m.get("acl", (0.0, 0.0, 0.0))
        hed = m.get("hed", (0.0, 0.0, 0.0))


        r = rx[k]
        dist = math.hypot(px - r[0], py - r[1]) if r is not None else 0.0


        st = float(m.get("sendTime", t))
        dt = st - prev_send[s] if s in prev_send else 0.0
        prev_send[s] = st


        while t_arr[lo] < t - DENSITY_W:
            lo += 1
        dens = [0, 0, 0]
        near = SEP_CAP
        seen = set()


        ps_seen = set()
        ps_crowd_set = set()


        nbr_spd = {}
        for j in range(lo, k + 1):
            sj = snd_arr[j]
            pj = pse_arr[j]

            dj = math.hypot(pos_arr[j][0] - px, pos_arr[j][1] - py)
            d = (math.hypot(pos_arr[j][0] - r[0], pos_arr[j][1] - r[1])
                 if r is not None else None)


            if pj != ps:
                if dj <= CROWD_R:
                    ps_crowd_set.add(pj)


                if d is not None and d <= DSRC_RANGES[1]:
                    ps_seen.add(pj)


            if sj == s:
                continue
            if dj < near:
                near = dj


            if dj <= DSRC_RANGES[1]:
                nbr_spd[sj] = spdmag_arr[j]
            if sj in seen or d is None:
                continue
            seen.add(sj)
            for di, D in enumerate(DSRC_RANGES):
                if d <= D:
                    dens[di] += 1


        q = rate_q[s]
        q.append(t)
        while q and q[0] < t - RATE_W:
            q.popleft()


        sp_mag = math.hypot(float(spd[0]), float(spd[1]))
        if s in prev_pos and dt > 0.0:
            dx = px - prev_pos[s][0]
            dy = py - prev_pos[s][1]
            moved = math.hypot(dx, dy)
            mean_spd = 0.5 * (sp_mag + prev_spdmag[s])
            ps_res = abs(moved - mean_spd * dt)
            accel = abs(sp_mag - prev_spdmag[s]) / dt


            hx, hy = float(hed[0]), float(hed[1])
            hmag = math.hypot(hx, hy)
            if moved > MOVE_EPS and hmag > 1e-6:
                cosang = (dx * hx + dy * hy) / (moved * hmag)
                hd_err = math.acos(max(-1.0, min(1.0, cosang)))
            else:
                hd_err = 0.0
            first = False
        else:
            ps_res = 0.0
            accel = 0.0
            hd_err = 0.0
            moved = 0.0
            first = True


        if first:
            run = 0
        else:
            run = (still_run.get(s, 0) + 1) if moved <= STILL_EPS else 0
        still_run[s] = run
        n_heard = heard.get(s, 0)
        heard[s] = n_heard + 1
        n_ps = pse_heard.get(ps, 0)
        pse_heard[ps] = n_ps + 1
        prev_pos[s] = (px, py)
        prev_spdmag[s] = sp_mag


        delay = t - st
        if delay < 0.0:
            delay = 0.0


        if nbr_spd:
            vals = sorted(nbr_spd.values())
            h = len(vals) // 2
            nbr_med = (vals[h] if len(vals) % 2
                       else 0.5 * (vals[h - 1] + vals[h]))
        else:
            nbr_med = 0.0
        rel_still = nbr_med - sp_mag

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
                  float(len(ps_crowd_set)),
                  delay, nbr_med, rel_still,


                  0.0,
                  moved, min(float(run), STILL_CAP),
                  min(float(n_heard), HIST_CAP),
                  min(float(n_ps), HIST_CAP))
    return out


def process_file(path_s):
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
        fam = FAMILY_OF.get(label, 0)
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
            np.concatenate(blocks),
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
          f"acceleration, heading error + 3 identity-axis + send/receive "
          f"delay, neighbourhood median speed, relative stillness + road "
          f"support + position step, still run + history length)")
    print("  withheld attacks    : "
          + ", ".join(f"A{c} {ATTACKS[c]}" for c in WITHHELD))
    print("  grouping            : applied at parse time -- a window carries "
          "its family code from the moment it is built")
    print(f"  workers             : {workers}")

    print()
    print("  GROUPING ESTABLISHED BEFORE PROCESSING")
    print(f"  all {len(files):,} records read; every vehicle placed in benign "
          f"or attack, and every attack vehicle into one of "
          f"{len(BASE_CLASSES)} misbehaviour families (VeMisNet)")
    print()
    print(f"    {'misbehaviour detection class':<16}{'vehicles':>10}")
    sl = {v: int(attack_label(np.asarray([c]))[0])
          for v, c in vehicle_code.items()}
    for s_, nm in enumerate(CLASS_NAMES):
        print(f"    {nm:<16}{sum(1 for x in sl.values() if x == s_):>10}")
    print()
    print(f"    {'attack-family identification family':<16}{'vehicles':>10}   attack codes")
    for f in BASE_CLASSES:
        nm, atks = FAMILIES[f]
        n_v = sum(1 for fam in vehicle_family.values() if fam == f)
        shown = ", ".join(("A" + str(a) + "*") if a in WITHHELD
                          else ("A" + str(a)) for a in atks)
        print(f"    {nm:<16}{n_v:>10}   {shown}")
    print("    * withheld: these senders go to their own split and are not "
          "trained on; one per attack family")
    print("    Position and Speed hold only malfunctions (dataset paper, "
          "section IV-C); they are named, not accused")
    print()

    t0 = time.time()
    msg_parts, start_parts, lab_parts = [], [], []
    raw_parts, spl_parts, cli_parts, snd_parts = [], [], [], []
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
            snd_parts.append(senders)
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
    sender = np.concatenate(snd_parts); del snd_parts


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
        tag = ("  withheld" if c in WITHHELD
               else ("  benign" if c == 0 else ""))
        print(f"    A{c:<3} {ATTACKS.get(c, str(c)):<22} "
              f"{int((raw == c).sum()):>11,}{tag}")


    trained = split != 3
    print("\n  windows per MISBEHAVIOUR DETECTION CLASS  (trained windows only)")
    s_all = attack_label(raw)
    for s, nm in enumerate(CLASS_NAMES):
        print(f"    {s}  {nm:<14} {int(((s_all == s) & trained).sum()):>11,}")

    print("\n  windows per ATTACK-FAMILY IDENTIFICATION FAMILY  (trained windows only)")
    for f in BASE_CLASSES:
        nm, atks = FAMILIES[f]
        kept = [a for a in atks if a not in WITHHELD]
        gone = [a for a in atks if a in WITHHELD]
        note = (f"   [{', '.join('A' + str(a) for a in gone)} withheld]"
                if gone else "")
        print(f"    {f}  {nm:<14} {int(((label == f) & trained).sum()):>11,} "
              f"windows  = {', '.join('A' + str(a) for a in kept)}{note}")

    return Xm, start, client, label, raw, split, sender, reps


def build_rsu_tier(reps, clients_needed):
    print()
    print("=" * 76)
    print("2  RSU TIER — geographic 3 x 3 grid")
    print("=" * 76)

    ids = [c for c in clients_needed if c in reps]
    pts = np.array([reps[c] for c in ids], float)
    if len(pts) == 0:
        raise SystemExit("no receiver positions: cannot place RSUs")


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

    rsu_cluster = {r: r // GRID for r in range(N_RSU)}
    cluster_rsus = defaultdict(list)
    for r, cl in rsu_cluster.items():
        cluster_rsus[cl].append(r)

    per_rsu = Counter(client_rsu.values())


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


class MisbehaviourDetector(nn.Module):
    def __init__(self):
        super().__init__()
        self.inp = nn.Linear(N_FEATS, TF_DMODEL)
        self.pos = nn.Parameter(torch.zeros(1, WINDOW, TF_DMODEL))
        nn.init.trunc_normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=TF_DMODEL, nhead=TF_HEADS, dim_feedforward=TF_FF,
            dropout=DROPOUT, activation="gelu", batch_first=True,
            norm_first=True)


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


class FamilyEncoder(nn.Module):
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


_OFF = np.arange(WINDOW)


def edt_cells(mask):
    INF = 1e18
    f = np.where(mask, 0.0, INF)

    def dt1d(fr):
        n = len(fr)
        d = np.empty(n)
        v = np.zeros(n, dtype=np.int64)
        z = np.empty(n + 1)
        k = 0
        z[0], z[1] = -INF, INF
        for q in range(1, n):
            while True:
                s = (((fr[q] + q * q) - (fr[v[k]] + v[k] * v[k]))
                     / (2.0 * q - 2.0 * v[k]))
                if s <= z[k]:
                    k -= 1
                else:
                    break
            k += 1
            v[k] = q
            z[k] = s
            z[k + 1] = INF
        k = 0
        for q in range(n):
            while z[k + 1] < q:
                k += 1
            d[q] = (q - v[k]) ** 2 + fr[v[k]]
        return d

    out = np.empty_like(f)
    for i in range(f.shape[0]):
        out[i] = dt1d(f[i])
    for j in range(f.shape[1]):
        out[:, j] = dt1d(out[:, j])
    return np.sqrt(out)


def gather(Xm, starts):
    return Xm[starts[:, None] + _OFF]


def to_device(Xm, starts):
    return torch.from_numpy(gather(Xm, starts)).to(DEVICE)


def fit_norm(Xm, start, split):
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
        np.clip(blk, -CLIP_Z, CLIP_Z, out=blk)
    return Xm


def prox_term(model, anchors):
    if anchors is None:
        return torch.zeros((), device=DEVICE)
    return sum(((p - a) ** 2).sum()
               for p, a in zip(model.parameters(), anchors))


def train_detector(model, ref_state, Xm, starts, y):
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


def train_encoder(model, ref_state, Xm, starts, y, bank, rng):
    model.to(DEVICE).train()
    opt = torch.optim.AdamW(model.parameters(), lr=LR)
    anchors = ([ref_state[n].detach().to(DEVICE)
                for n, _ in model.named_parameters()] if MU > 0 else None)

    bank_t = torch.zeros(len(BASE_CLASSES), EMB_DIM, device=DEVICE)
    for i, c in enumerate(BASE_CLASSES):
        if c in bank:
            bank_t[i] = torch.from_numpy(bank[c][0]).to(DEVICE)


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
            query_idx.extend(idx.tolist())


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


            d2 = torch.cdist(Z, protos).pow(2)
            logits = -d2 / (2.0 * sp_t) - BETA * torch.log(sp_t)
            logits = logits.masked_fill(~valid, float("-inf"))
            ce = F.cross_entropy(logits, yb)


            compact = d2.gather(1, yb.unsqueeze(1)).squeeze(1).mean()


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
    agg = {}
    for d in dicts:
        for c, (s, n) in d.items():
            if c in agg:
                agg[c] = (agg[c][0] + s, agg[c][1] + n)
            else:
                agg[c] = (s.copy(), n)
    return agg


def bank_from_stats(agg, previous):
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
    s = np.array([bank[c][1] for c in cls], dtype=np.float64)
    n = np.array([bank[c][2] for c in cls], dtype=np.float64)
    pool = float(np.average(s, weights=np.maximum(n, 1.0)))
    lam = n / (n + N0)
    return np.maximum(lam * s + (1.0 - lam) * pool, SPREAD_FLOOR)


def family_score(d2, spread):
    return -d2 / (2.0 * spread) - BETA * np.log(spread)


class Hierarchy:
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
                for r in rsus:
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
                for cl in range(N_CLUSTER):
                    self.cluster[cl] = {k: v.clone()
                                        for k, v in self.cloud.items()}
                    for r in self.cluster_rsus[cl]:
                        self.rsu[r] = {k: v.clone()
                                       for k, v in self.cloud.items()}
        return tier, len(by_rsu)


class ProtoHierarchy:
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


@torch.no_grad()
def loss_probe(pv, ybin, Z, fam, bank, seed):
    eps = 1e-7
    p = np.clip(np.asarray(pv, dtype=np.float64), eps, 1.0 - eps)
    out = {"s1": float(-np.mean(np.where(ybin == 1,
                                         np.log(p), np.log(1.0 - p)))),
           "proto": 0.0, "compact": 0.0, "contrast": 0.0}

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


                logp = torch.where(pos, logp, torch.zeros_like(logp))
                ct_s += float(-(logp.sum(1)[keep] / npos[keep]).mean()) * nb
                n_con += nb

    out["proto"] = pr_s / max(n_seen, 1)
    out["compact"] = cm_s / max(n_seen, 1)
    out["contrast"] = ct_s / max(n_con, 1)
    return out


def federated_train(Xm, idx_by_client, clients, label, y_attack,
                    h1, h2, protos, val_all, tr_all, rng):
    print()
    print("=" * 76)
    print("3  FEDERATED TRAINING — both modules in every round")
    print("=" * 76)
    print(f"  clients {len(clients):,} | {CLIENTS_PER_ROUND} per round | "
          f"{ROUNDS} rounds | {LOCAL_EPOCHS} local epochs")
    print(f"  FedProx mu={MU}, client side, separate penalty per model")
    print(f"  aggregation: RSU every round, cluster every {CLUSTER_EVERY}, "
          f"cloud every {CLOUD_EVERY}")
    n1 = sum(p.numel() for p in MisbehaviourDetector().parameters())
    n2 = sum(p.numel() for p in FamilyEncoder().parameters())
    print(f"  Misbehaviour Detection (transformer, benign vs attack)          : "
          f"{n1:>9,} params")
    print(f"  Attack-Family Identification (BiLSTM, prototypical, {len(BASE_CLASSES)} families, "
          f"{N_FEATS} feats): {n2:>9,} params")
    print(f"  per client per round                               : "
          f"{n1+n2:>9,} params = {(n1+n2)*4/1024/1024:.2f} MB")


    Xva1, yva1, fva = val_all
    vbase = np.isin(fva, BASE_CLASSES)


    Xtr1, ytr1, ftr = tr_all
    print(f"  loss probe: {len(Xtr1):,} train / {len(Xva1):,} validation "
          f"windows, both scored on the fleet model each round")
    rsu_weight = Counter(h2.client_rsu[c] for c in clients)
    hist, timing = [], []


    best = {"e2e": -1.0, "round": 0,
            "s1_state": None, "s2_state": None, "s2_bank": None,
            "thr": 0.5, "s1_f1": 0.0, "s2_f1": 0.0}

    for rnd in range(1, ROUNDS + 1):
        print(f"\n===== ROUND {rnd} / {ROUNDS} =====")
        r_t0 = time.time()
        pick = rng.choice(len(clients),
                          size=min(CLIENTS_PER_ROUND, len(clients)),
                          replace=False)
        chosen = [clients[i] for i in pick]


        sync_state = weighted_average(
            [h2.rsu[r] for r in range(N_RSU)],
            [float(max(rsu_weight.get(r, 0), 1)) for r in range(N_RSU)])
        sync_enc = FamilyEncoder()
        sync_enc.load_state_dict(sync_state)

        contribs = {}
        for c in chosen:
            idx = idx_by_client[c]
            st = prototype_stats(sync_enc, Xm, idx["start"], idx["label"])
            if st:
                contribs[c] = st
        protos.aggregate(rnd, contribs)
        bank = protos.cloud_bank


        up1, up2 = {}, {}
        ce_s = px1_s = n1 = 0.0
        pr_s = px2_s = cm_s = ct_s = n2 = 0.0
        nloc = nabs = 0
        for k, c in enumerate(chosen, 1):
            idx = idx_by_client[c]
            starts, lab = idx["start"], idx["label"]
            ystg = idx["yattack"]
            if len(starts) > MAX_LOCAL:
                sel = rng.choice(len(starts), MAX_LOCAL, replace=False)
                starts, lab, ystg = starts[sel], lab[sel], ystg[sel]
            if len(starts) < 2:
                continue

            rsu = h1.client_rsu[c]
            if DEVICE == "cuda":
                torch.cuda.synchronize()
            c_t0 = time.perf_counter()

            m1 = MisbehaviourDetector()
            m1.load_state_dict(h1.rsu[rsu])
            r1 = train_detector(m1, h1.rsu[rsu], Xm, starts, ystg)
            up1[c] = ({kk: v.detach().cpu() for kk, v in m1.state_dict().items()},
                      float(r1["n"]))
            ce_s += r1["ce"] * r1["n"]; px1_s += r1["prox"] * r1["n"]
            n1 += r1["n"]


            m2 = FamilyEncoder()
            m2.load_state_dict(sync_state)
            r2 = train_encoder(m2, sync_state, Xm, starts, lab, bank, rng)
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
                      f"S2 proto {pr_s/max(n2,1):.4f} "
                      f"cmp {cm_s/max(n2,1):.4f} "
                      f"con {ct_s/max(n2,1):.4f}")

        tier, n_rsu = h1.aggregate(rnd, up1)
        if up2:
            h2.aggregate(rnd, up2)


        fleet_w = [float(max(rsu_weight.get(r, 0), 1)) for r in range(N_RSU)]
        e1 = MisbehaviourDetector()
        e1.load_state_dict(weighted_average(
            [h1.rsu[r] for r in range(N_RSU)], fleet_w))
        e2 = FamilyEncoder()
        e2.load_state_dict(weighted_average(
            [h2.rsu[r] for r in range(N_RSU)], fleet_w))


        pv = predict_proba(e1, Xm, Xva1)
        Zv = embed(e2, Xm, Xva1)
        ybin_v = yva1

        l_va = loss_probe(pv, ybin_v, Zv, fva, bank, SEED)
        l_tr = loss_probe(predict_proba(e1, Xm, Xtr1), ytr1,
                          embed(e2, Xm, Xtr1), ftr, bank, SEED)


        detector = binary_scores(ybin_v, (pv >= 0.5).astype(np.int64))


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


        e2e, thr_r = system_score(fva, ybin_v, pv, Zv, bank)

        if e2e > best["e2e"]:
            best.update(e2e=e2e, round=rnd, thr=thr_r,
                        det_f1=detector["f1"], fam_f1=b_f1,
                        det_state={k: v.detach().cpu().clone()
                                  for k, v in e1.state_dict().items()},
                        enc_state={k: v.detach().cpu().clone()
                                  for k, v in e2.state_dict().items()},
                        enc_bank={c: (v[0].copy(), v[1], v[2])
                                 for c, v in bank.items()})

        hist.append({"round": rnd, "tier": tier, "rsus": n_rsu,
                     "s1_ce": ce_s / max(n1, 1),
                     "s1_prox": px1_s / max(n1, 1),
                     "s2_proto": pr_s / max(n2, 1),
                     "s2_compact": cm_s / max(n2, 1),
                     "s2_contrast": ct_s / max(n2, 1),
                     "s2_prox": px2_s / max(n2, 1),
                     **{f"l_tr_{k}": v for k, v in l_tr.items()},
                     **{f"l_va_{k}": v for k, v in l_va.items()},
                     "clients": len(up1), "clients_s2": len(up2),
                     "local_protos": nloc,
                     "bank": len(bank), "base_acc": b_acc, "base_f1": b_f1,
                     "e2e_f1": e2e, **detector})
        print(f"  Round {rnd} | {tier:<7} | RSUs {n_rsu} | "
              f"clients {len(up1)}/{len(chosen)} (S2 {len(up2)}) | "
              f"bank {len(bank)}/{len(BASE_CLASSES)} local-protos {nloc:>4} "
              f"masked {nabs} | "
              f"S1 {ce_s/max(n1,1):.4f} acc {detector['acc']:.4f} | "
              f"S2 {pr_s/max(n2,1):.4f} acc {b_acc:.4f} mF1 {b_f1:.4f} | "
              f"E2E {e2e:.4f} | {time.time()-r_t0:.1f}s")


    first_cloud = next((h["round"] for h in hist if h["tier"] == "cloud"), None)
    post = [h for h in hist if first_cloud and h["round"] >= first_cloud]
    bf = [h["base_f1"] for h in post]
    cl = [h["base_f1"] for h in post if h["tier"] == "cloud"]
    nc = [h["base_f1"] for h in post if h["tier"] != "cloud"]
    peak = max(bf) if bf else 0.0
    n_low = sum(1 for v in bf if v < 0.5 * peak)
    print()
    print("  ATTACK-FAMILY IDENTIFICATION STABILITY ACROSS THE AGGREGATION CYCLE")
    print(f"    (rounds from the first global merge onward: {len(post)})")
    print(f"    validation macro F1, cloud rounds      : "
          f"{(sum(cl)/len(cl) if cl else 0):.4f}  (n={len(cl)})")
    print(f"    validation macro F1, all other rounds  : "
          f"{(sum(nc)/len(nc) if nc else 0):.4f}  (n={len(nc)})")
    print(f"    best round                             : {peak:.4f}")
    print(f"    rounds below half the best round       : "
          f"{n_low} of {len(bf)}")
    if nc and cl and (sum(nc) / len(nc)) < 0.75 * (sum(cl) / len(cl)):
        print("    WARNING: Attack-Family Identification is markedly worse between global merges "
              "than at them.")
        print("    That is the signature of a prototype bank that is older "
              "than the encoder")
        print("    scoring against it -- prototypes are coordinates in the "
              "space that built them.")

    return hist, timing, best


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
    cls = sorted(bank)
    if not cls or len(Z) == 0:
        return (np.full(len(Z), -1, dtype=np.int64),
                np.full(len(Z), -np.inf, dtype=np.float64), [])
    P = np.stack([bank[c][0] for c in cls])
    sp = shrunk_spread(bank, cls)
    d = ((Z[:, None, :] - P[None, :, :]) ** 2).sum(-1)
    s = family_score(d, sp[None, :])
    return np.asarray([cls[i] for i in s.argmax(1)]), s.max(1), cls


def calibrate_threshold(yv, pv):
    yv = np.asarray(yv)
    pv = np.asarray(pv, dtype=np.float64)
    if len(pv) == 0:
        return 0.5, True
    o = np.argsort(pv, kind="mergesort")
    ps, ys = pv[o], yv[o]
    pos_before = np.r_[0, np.cumsum(ys == 1)]
    neg_before = np.r_[0, np.cumsum(ys == 0)]
    n_neg = int(neg_before[-1])
    u, first = np.unique(ps, return_index=True)
    errs = pos_before[first] + (n_neg - neg_before[first])
    k = int(np.argmin(errs))
    if int(pos_before[-1]) < int(errs[k]):
        return float(np.nextafter(ps[-1], np.inf)), True
    return float(u[k]), True


def system_outcome(pv, Zv, bank, thr, det_pass=None):
    named, smax, _ = nearest_prototype(Zv, bank)
    det_benign = (pv < thr) if det_pass is None else (det_pass == 0)
    return np.where(det_benign, 0, named), smax


def system_score(ylab, ybin, pv, Zv, bank):
    if not bank or len(ylab) == 0:
        return 0.0, 0.5
    thr, _ = calibrate_threshold(ybin, pv)
    if not (ybin == 1).any():
        return 0.0, thr
    final, _ = system_outcome(pv, Zv, bank, thr)
    f1s = []
    for c in BASE_CLASSES:
        truth = ylab == c
        tp = int(((final == c) & truth).sum())
        fp = int(((final == c) & ~truth).sum())
        fn = int(((final != c) & truth).sum())
        pr = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * pr * rc / (pr + rc) if pr + rc else 0.0)
    return float(np.mean(f1s)), thr


def print_cm(cm, row_names, col_names):
    print("\n  confusion matrix (rows = true class, columns = predicted class)")
    cm = np.asarray(cm)
    cw = max(12, max(len(n) for n in col_names) + 2)
    w0 = max(len(n) for n in row_names + ["total"]) + 2
    print("    " + " " * w0 + "".join(f"{n:>{cw}}" for n in col_names)
          + f"{'total':>{cw}}")
    for n, r in zip(row_names, cm):
        print(f"    {n:<{w0}}" + "".join(f"{int(v):>{cw},}" for v in r)
              + f"{int(r.sum()):>{cw},}")
    print(f"    {'total':<{w0}}" + "".join(f"{int(v):>{cw},}"
                                          for v in cm.sum(0))
          + f"{int(cm.sum()):>{cw},}")


def print_counts(cm, labels, names, unscorable):
    cm = np.asarray(cm)
    n = int(cm.sum())
    print("\n  every window that reached this module, counted for each class "
          "(windows from an earlier module included)")
    w0 = max(len(names[i]) for i, c in enumerate(labels)
             if c not in unscorable) + 2
    print(f"    {'class':<{w0}}{'TP':>11}{'FP':>11}{'FN':>11}{'TN':>11}"
          f"{'total':>12}")
    for i, c in enumerate(labels):
        if c in unscorable:
            continue
        tp = int(cm[i, i])
        fn = int(cm[i, :].sum()) - tp
        fp = int(cm[:, i].sum()) - tp
        tn = n - tp - fn - fp
        print(f"    {names[i]:<{w0}}{tp:>11,}{fp:>11,}{fn:>11,}{tn:>11,}"
              f"{n:>12,}")
    print("  A window passed on by an earlier module is never a TP or FN here: "
          "it is an FP for the class it was")
    print("  given and a TN for every other class.")


def fa_lines(ybin, pred):
    ben, abn = ybin == 0, ybin == 1
    fa = int((pred[ben] == 1).sum())
    ms = int((pred[abn] == 0).sum())
    return [f"false-alarm rate (benign called attack) = {fa:,} / "
            f"{int(ben.sum()):,} = {fa / max(int(ben.sum()), 1):.4f}  "
            f"(the FPR on the attack row)",
            f"miss rate (attack called benign)        = {ms:,} / "
            f"{int(abn.sum()):,} = {ms / max(int(abn.sum()), 1):.4f}  "
            f"(the FPR on the benign row)"]


def full_metrics(title, y_true, y_pred, labels, names, threshold=None,
                 show_cm=True, unscorable=(), hide_unscorable=False,
                 note=None, threshold_note=None):
    print()
    print("-" * 76)
    print(title)
    print("-" * 76)
    _own = int(np.isin(y_true, [c for c in labels if c not in unscorable]
                       ).sum())
    if hide_unscorable and _own != len(y_true):
        print(f"  windows {len(y_true):,}  ({_own:,} of this module's own "
              f"classes + {len(y_true) - _own:,} passed on by an earlier "
              f"module)")
    else:
        print(f"  windows {len(y_true):,}")
    if threshold is not None:
        print(f"  decision threshold (validation-calibrated): {threshold:.4f}"
              + (f"  {threshold_note}" if threshold_note else ""))


    acc = float((y_true == y_pred).mean())
    print(f"  accuracy {acc:.4f}")

    cm = confusion_matrix(y_true, y_pred, labels=labels)
    rows = []
    leaked = []
    dropped = []
    empty_leak = []
    for i, c in enumerate(labels):
        tp = cm[i, i]
        fn = cm[i, :].sum() - tp
        fp = cm[:, i].sum() - tp
        tn = cm.sum() - tp - fn - fp
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0


        if cm[i, :].sum() == 0:
            (empty_leak if c in unscorable else dropped).append(names[i])
            continue
        target = leaked if c in unscorable else rows


        sup = int(cm[i, :].sum())
        if hide_unscorable and c not in unscorable:
            sup += int(sum(cm[u, i] for u, lu in enumerate(labels)
                           if lu in unscorable))
        target.append({"label": c, "name": names[i],
                     "support": sup,
                     "acc": (tp + tn) / cm.sum(),
                     "precision": p, "recall": r,
                     "f1": 2 * p * r / (p + r) if p + r else 0.0,
                     "fpr": fp / (fp + tn) if fp + tn else 0.0,
                     "fnr": fn / (fn + tp) if fn + tp else 0.0})


    print()
    print(f"  {'class':<22}{'support':>10}{'prec':>9}{'rec':>9}"
          f"{'F1':>9}{'FPR':>9}{'FNR':>9}")
    for r in rows + ([] if hide_unscorable else leaked):
        print(f"  {r['name']:<22}{r['support']:>10,}"
              f"{r['precision']:>9.4f}{r['recall']:>9.4f}{r['f1']:>9.4f}"
              f"{r['fpr']:>9.4f}{r['fnr']:>9.4f}")
    if leaked and not hide_unscorable:
        print(f"  ({', '.join(r['name'] for r in leaked)} reached this module "
              f"because an earlier module passed it on. This module has no such "
              f"output, so its recall is zero by construction and it is "
              f"excluded from every average below. It is counted here so the "
              f"contamination is visible, and it is what makes this table "
              f"reconcile with the complete system system.)")

    if empty_leak and not hide_unscorable:
        print(f"  ({', '.join(empty_leak)}: no window of this kind was passed "
              f"on by the earlier module in this run, so it has no row.)")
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


    if len(atk) >= 2 and len(atk) != len(rows):
        print(f"  {'macro (families only)':<22}"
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
    if leaked and hide_unscorable:
        print(f"  support = the class's true windows + the windows passed on "
              f"by an earlier module that this module gave that class; recall "
              f"is over the true windows only.")


    keep = [i for i, c in enumerate(labels) if c not in unscorable]


    show_rows = keep if hide_unscorable else [
        i for i in range(len(labels))
        if cm[i, :].sum() > 0 or labels[i] not in unscorable]
    if show_cm:
        print_cm(cm[np.ix_(show_rows, keep)], [names[i] for i in show_rows],
                 [names[j] for j in keep])
        if hide_unscorable and leaked:
            print_counts(cm, labels, names, unscorable)
    if note:
        print()
        for ln in note:
            print(f"  {ln}")
    return {"rows": rows, "leaked": leaked, "cm": cm, "labels": labels,
            "names": names, "acc": acc, "pred_cols": keep,
            "show_rows": show_rows}


def fewshot_family(Z_new, bank, family, k_shot, rng, episodes=None):
    episodes = FEWSHOT_EPISODES if episodes is None else episodes
    cls = sorted(bank)
    if family not in bank or len(Z_new) < k_shot + FEWSHOT_QUERIES:
        return float("nan"), None
    base = np.stack([bank[c][0] for c in cls])
    spread = shrunk_spread(bank, cls)
    slot = cls.index(family)
    owner = np.array(cls + [family])
    sp_all = np.r_[spread, spread[slot]]
    hits = total = 0
    sent = {c: 0 for c in cls}
    n = len(Z_new)
    for _ in range(episodes):
        perm = rng.permutation(n)
        sup = perm[:k_shot]
        qry = perm[k_shot:k_shot + FEWSHOT_QUERIES]
        m = Z_new[sup].mean(axis=0)
        nrm = np.linalg.norm(m)
        if nrm > 1e-8:
            m = m / nrm
        P = np.vstack([base, m[None, :]])
        Q = Z_new[qry]
        d2 = ((Q[:, None, :] - P[None, :, :]) ** 2).sum(-1)
        pred = owner[family_score(d2, sp_all[None, :]).argmax(1)]
        hits += int((pred == family).sum())
        total += len(qry)
        for j in pred:
            sent[int(j)] += 1
    return hits / max(total, 1), sent


def trace_key(d):
    _, k = np.unique(np.stack([d["client"], d["sender"]], 1), axis=0,
                     return_inverse=True)
    return k.astype(np.int64)


def causal_stat(p, key, order, mode, param=None, l_ref=0.0):
    a = np.empty_like(p)
    srt = np.lexsort((order, key))
    ks = key[srt]
    bounds = np.flatnonzero(np.r_[True, ks[1:] != ks[:-1], True])
    if mode in ("llr", "cusum"):
        q = np.clip(p.astype(np.float64), 1e-6, 1.0 - 1e-6)
        inc = np.log(q / (1.0 - q)) - l_ref
        for b0, b1 in zip(bounds[:-1], bounds[1:]):
            seg = srt[b0:b1]
            t = np.arange(1, len(seg) + 1, dtype=np.float64)
            a[seg] = np.cumsum(inc[seg]) / (t if mode == "llr"
                                            else np.sqrt(t))
        return a
    for b0, b1 in zip(bounds[:-1], bounds[1:]):
        seg = srt[b0:b1]
        acc = float(p[seg[0]])
        a[seg[0]] = acc
        for j in seg[1:]:
            acc = param * float(p[j]) + (1.0 - param) * acc
            a[j] = acc
    return a


def benign_logit_ref(p, ybin):
    q = np.clip(p[ybin == 0].astype(np.float64), 1e-6, 1.0 - 1e-6)
    return float(np.median(np.log(q / (1.0 - q)))) if len(q) else 0.0


def _cm_counts(score, thr, ybin):
    pd_ = (score >= thr).astype(np.int64)
    tp = int(((pd_ == 1) & (ybin == 1)).sum())
    fp = int(((pd_ == 1) & (ybin == 0)).sum())
    fn = int(((pd_ == 0) & (ybin == 1)).sum())
    tn = int(((pd_ == 0) & (ybin == 0)).sum())
    pr = tp / (tp + fp) if tp + fp else 0.0
    rc = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * pr * rc / (pr + rc) if pr + rc else 0.0
    return tp, fp, fn, tn, pr, rc, f1


HONESTY_DELAYS = (0, 5, 10, 20, 50)


def delayed(a, key, order, D):
    srt = np.lexsort((order, key))
    ks = key[srt]
    bounds = np.flatnonzero(np.r_[True, ks[1:] != ks[:-1], True])
    seg = np.repeat(np.arange(len(bounds) - 1), np.diff(bounds))
    end = bounds[1:][seg] - 1
    pos = np.arange(len(srt))
    tgt = end if D is None else np.minimum(pos + D, end)
    out = np.empty_like(a)
    out[srt] = a[srt[tgt]]
    return out


def honesty_stat(p, key, order, lam):
    from scipy.signal import lfilter
    q = np.clip(np.asarray(p, dtype=np.float64), 0.0, 1.0)
    h = np.empty(len(q), dtype=np.float64)
    srt = np.lexsort((order, key))
    ks = key[srt]
    bounds = np.flatnonzero(np.r_[True, ks[1:] != ks[:-1], True])
    a = [1.0, -float(lam)]
    for b0, b1 in zip(bounds[:-1], bounds[1:]):
        seg = srt[b0:b1]
        g = lfilter([1.0], a, 1.0 - q[seg])
        b = lfilter([1.0], a, q[seg])
        h[seg] = (g + 1.0) / (g + b + 2.0)
    return h


def _fp_fn(pf, ybin):
    fp = int(((pf == 1) & (ybin == 0)).sum())
    fn = int(((pf == 0) & (ybin == 1)).sum())
    return fp, fn


def honesty_decision(pbin, pv, pt, yv, ybin, kv, kt, va, te):
    print()
    print("=" * 76)
    print("  HONESTY SCORE — MISBEHAVIOUR DETECTION DECISIONS RE-DECIDED BY THE SENDER HONESTY SCORE")
    print("=" * 76)
    print("  per (receiver, sender) trace, from Misbehaviour Detection's probability p:")
    print("    G = lambda*G + (1 - p)   B = lambda*B + p   "
          "H = (G + 1) / (G + B + 2)")
    print("  H is 0.5 for an unknown sender and moves towards 1 (honest) or")
    print("  0 (misbehaving) as evidence builds up. A window is attack when")
    print("  its sender's H, read D windows later, is at or below the cut.")


    grid = {}
    for lam in HONESTY_LAMBDAS:
        hv = honesty_stat(pv, kv, va["start"], lam)
        for D in HONESTY_DELAYS:
            dv = 1.0 - delayed(hv, kv, va["start"], D)
            thr, _ = calibrate_threshold(yv, dv)
            pd_ = dv >= thr
            vmis = int((pd_ & (yv == 0)).sum() + (~pd_ & (yv == 1)).sum())
            grid[(lam, D)] = (thr, vmis)
    lam_b, D_b = min(grid, key=lambda k: grid[k][1])

    def test_decision(lam, D, ht=None):
        if ht is None:
            ht = honesty_stat(pt, kt, te["start"], lam)
        dt = 1.0 - delayed(ht, kt, te["start"], D)
        return (dt >= grid[(lam, D)][0]).astype(np.int64)

    print(f"\n  chosen on validation: forgetting factor lambda = {lam_b}, "
          f"delay D = {D_b}")
    print("  delay D = how many more windows of the same sender are waited for")
    print("  before the final decision")
    print("  recalled   : dropped by Misbehaviour Detection, attack, now passed up")
    print("  released   : passed by Misbehaviour Detection, benign, now sent back as benign")
    print("  new FA     : dropped by Misbehaviour Detection, benign, now passed up")
    print("  new miss   : passed by Misbehaviour Detection, attack, now dropped")
    print()
    print(f"    {'delay':>7}{'H cut':>9}{'VAL FP+FN':>11}{'TN':>11}{'FP':>9}"
          f"{'FN':>9}{'TP':>11}{'recalled':>10}{'released':>10}{'new FA':>8}"
          f"{'new miss':>9}")

    def row(name, cut, pf, vmis, mark=""):
        tn = int(((pf == 0) & (ybin == 0)).sum())
        fp = int(((pf == 1) & (ybin == 0)).sum())
        fn = int(((pf == 0) & (ybin == 1)).sum())
        tp = int(((pf == 1) & (ybin == 1)).sum())
        rec = int(((pbin == 0) & (pf == 1) & (ybin == 1)).sum())
        rel = int(((pbin == 1) & (pf == 0) & (ybin == 0)).sum())
        nfa = int(((pbin == 0) & (pf == 1) & (ybin == 0)).sum())
        nms = int(((pbin == 1) & (pf == 0) & (ybin == 1)).sum())
        cs = "" if cut is None else f"{cut:.4f}"
        vs = "" if vmis is None else f"{vmis:,}"
        print(f"    {name:>7}{cs:>9}{vs:>11}{tn:>11,}{fp:>9,}{fn:>9,}{tp:>11,}"
              f"{rec:>10,}{rel:>10,}{nfa:>8,}{nms:>9,}{mark}")

    ht_b = honesty_stat(pt, kt, te["start"], lam_b)
    row("S1", None, pbin, None)
    finals = {}
    for D in HONESTY_DELAYS:
        thr, vmis = grid[(lam_b, D)]
        pf = test_decision(lam_b, D, ht_b)
        finals[f"D={D}"] = pf
        row(f"D={D}", 1.0 - thr, pf, vmis,
            "   <- chosen on validation" if D == D_b else "")
    print("    S1 = Misbehaviour Detection alone, per window. All rows are the SAME test")
    print("    windows. lambda, D and the cut are chosen by the fewest")
    print("    misrouted VALIDATION windows, never by test.")


    print()
    print("  FORGETTING FACTOR -- each lambda at the delay validation picks "
          "for it")
    print(f"    {'lambda':>8}{'D':>5}{'VAL FP+FN':>11}{'test FP':>10}"
          f"{'test FN':>10}{'test wrong':>12}")
    for lam in HONESTY_LAMBDAS:
        D_l = min(HONESTY_DELAYS, key=lambda d: grid[(lam, d)][1])
        pf = test_decision(lam, D_l, ht_b if lam == lam_b else None)
        fp, fn = _fp_fn(pf, ybin)
        print(f"    {lam:>8.2f}{D_l:>5}{grid[(lam, D_l)][1]:>11,}{fp:>10,}"
              f"{fn:>10,}{fp + fn:>12,}"
              + ("   <- chosen" if lam == lam_b else ""))


    st_name, av_e, at_e = select_trace_stat(pv, yv, kv, va["start"],
                                            pt, kt, te["start"])
    best_v1 = None
    for D in HONESTY_DELAYS:
        dv = delayed(av_e, kv, va["start"], D)
        thr, _ = calibrate_threshold(yv, dv)
        pd_ = dv >= thr
        vmis = int((pd_ & (yv == 0)).sum() + (~pd_ & (yv == 1)).sum())
        if best_v1 is None or vmis < best_v1[0]:
            best_v1 = (vmis, D, thr)
    vm1, D1, thr1 = best_v1
    pf1 = (delayed(at_e, kt, te["start"], D1) >= thr1).astype(np.int64)
    fp0, fn0 = _fp_fn(pbin, ybin)
    fp1, fn1 = _fp_fn(pf1, ybin)
    fp2, fn2 = _fp_fn(finals[f"D={D_b}"], ybin)
    print()
    print("  COMPARISON ON THE SAME TEST WINDOWS  (each setting chosen on "
          "validation)")
    print(f"    {'Misbehaviour Detection decision':<34}{'setting':<22}{'VAL FP+FN':>10}"
          f"{'test FP':>9}{'test FN':>9}{'wrong':>9}")
    print(f"    {'per window, no honesty score':<34}{'-':<22}{'':>10}"
          f"{fp0:>9,}{fn0:>9,}{fp0 + fn0:>9,}")
    print(f"    {'running average (v1 honesty score)':<34}"
          f"{st_name + ', D=' + str(D1):<22}{vm1:>10,}"
          f"{fp1:>9,}{fn1:>9,}{fp1 + fn1:>9,}")
    print(f"    {'sender honesty score':<34}"
          f"{'lambda ' + str(lam_b) + ', D=' + str(D_b):<22}"
          f"{grid[(lam_b, D_b)][1]:>10,}"
          f"{fp2:>9,}{fn2:>9,}{fp2 + fn2:>9,}   <- used")

    raw = te["raw"]
    print()
    print("  WINDOWS STILL LOST AFTER THE HONESTY SCORE, BY ATTACK CODE  "
          f"(honesty score, lambda {lam_b})")
    print(f"    {'code':<6}{'name':<20}{'support':>10}{'S1':>9}"
          + "".join(f"{n:>9}" for n in finals))
    for c in sorted(set(int(v) for v in np.unique(raw)) - {0}):
        m = raw == c
        k = int(m.sum())
        if not k:
            continue
        print(f"    A{c:<5}{ATTACKS.get(c, '?'):<20}{k:>10,}"
              f"{int((pbin[m] == 0).sum()):>9,}"
              + "".join(f"{int((pf[m] == 0).sum()):>9,}"
                        for pf in finals.values()))
    m = ybin == 1
    print(f"    {'all':<26}{int(m.sum()):>10,}{int((pbin[m] == 0).sum()):>9,}"
          + "".join(f"{int((pf[m] == 0).sum()):>9,}"
                    for pf in finals.values()))
    return {"decision": finals[f"D={D_b}"], "cut": 1.0 - grid[(lam_b, D_b)][0],
            "lam": lam_b, "D": D_b,
            "name": f"sender honesty score, lambda {lam_b}, D={D_b}",
            "v1": {"name": f"{st_name}, D={D1}", "fp": fp1, "fn": fn1}}


def select_trace_stat(pv, yv, kv, va_start, pt, kt, te_start):
    l_ref = benign_logit_ref(pv, yv)
    best = None
    for mode, prm in ([("ewma", a) for a in EWMA_ALPHAS]
                      + [("llr", None), ("cusum", None)]):
        av = causal_stat(pv, kv, va_start, mode, prm, l_ref)
        thr_a, _ = calibrate_threshold(yv, av)
        vf = _cm_counts(av, thr_a, yv)[6]
        if best is None or vf > best[0]:
            best = (vf, mode, prm, av)
    _, mode, prm, av = best
    at = causal_stat(pt, kt, te_start, mode, prm, l_ref)
    name = f"{mode} {prm:.2f}" if prm is not None else mode
    return name, av, at


def evaluate(detector, encoder, bank, Xm, va, te, wh, label, y_attack, rng):
    print()
    print("=" * 76)
    print("4  EVALUATION")
    print("=" * 76)

    if not bank:
        print("  WARNING: the prototype bank is empty at evaluation time.")
        print("  Misbehaviour Detection is still scored; every Attack-Family Identification classification is")
        print("  skipped -- no prototypes to compare to.")


    pv = predict_proba(detector, Xm, va["start"])
    yv = va["yattack"]
    best_thr, _ = calibrate_threshold(yv, pv)
    print(f"  Misbehaviour Detection threshold : {best_thr:.4f}  (fewest wrong validation "
          f"windows)")
    print("  Attack-Family Identification           : no threshold -- every window that reaches it "
          "is given its nearest family")

    ylab = label[te["idx"]]
    ybin = y_attack[te["idx"]]


    pt = predict_proba(detector, Xm, te["start"])
    p_bin = (pt >= best_thr).astype(np.int64)


    fpr_c, tpr_c, _ = roc_curve(ybin, pt)
    auc1 = float(roc_auc_score(ybin, pt))
    if len(fpr_c) > 2000:
        keep = np.unique(np.linspace(0, len(fpr_c) - 1, 2000).astype(int))
        fpr_c, tpr_c = fpr_c[keep], tpr_c[keep]
    m1 = full_metrics("CLASSIFICATION 1 — MISBEHAVIOUR DETECTION, BINARY "
                      "(benign vs attack: any of A1-A19)",
                      ybin, p_bin, [0, 1], ["benign", "attack"],
                      threshold=best_thr, note=fa_lines(ybin, p_bin))


    kv_e, kt_e = trace_key(va), trace_key(te)
    lb = honesty_decision(p_bin, pv, pt, yv, ybin, kv_e, kt_e, va, te)
    p_route = lb["decision"]
    m1L = full_metrics(
        "CLASSIFICATION 1L — MISBEHAVIOUR DETECTION AFTER THE HONESTY SCORE",
        ybin, p_route, [0, 1], ["benign", "attack"], threshold=lb["cut"],
        threshold_note=f"(sender honesty score H: attack when H <= this; "
                       f"lambda {lb['lam']}, D={lb['D']})",
        note=fa_lines(ybin, p_route))
    p_win = p_bin
    p_bin = p_route
    print(f"\n  Misbehaviour Detection alone dropped {int(((p_win == 0) & (ybin == 1)).sum()):,}"
          f" attack windows; after the honesty score "
          f"{int(((p_bin == 0) & (ybin == 1)).sum()):,} are dropped and the "
          f"rest go on to Attack-Family Identification.")


    fam_mask = p_bin == 1
    truth2 = np.where(ybin == 1, ylab, LEAKED)[fam_mask]
    Zb = embed(encoder, Xm, te["start"][fam_mask])
    pred2, _, _ = nearest_prototype(Zb, bank)
    lk = truth2 == LEAKED
    fam_names = [FAMILY_NAME[c] for c in BASE_CLASSES]

    note2 = None
    if lk.any():
        note2 = [f"Also reached Attack-Family Identification: {int(lk.sum()):,} benign windows "
                 f"(Misbehaviour Detection's false alarms) -> " + ", ".join(
                     f"{FAMILY_NAME[c]} {int((pred2[lk] == c).sum()):,}"
                     for c in BASE_CLASSES) + ".",
                 f"Total at Attack-Family Identification: {len(truth2):,} = " + " + ".join(
                     f"{int((truth2 == c).sum()):,} {FAMILY_NAME[c]}"
                     for c in BASE_CLASSES)
                 + f" + {int(lk.sum()):,} benign."]
    m2 = full_metrics(
        "CLASSIFICATION 2 — ATTACK-FAMILY IDENTIFICATION, MISBEHAVIOUR FAMILY (exactly the windows "
        "Misbehaviour Detection passed on, its false alarms included; every window named)",
        truth2, pred2, BASE_CLASSES + [LEAKED],
        fam_names + ["benign (from Misbehaviour Detection)"],
        unscorable=(LEAKED,), hide_unscorable=True, note=note2)


    Zt = embed(encoder, Xm, te["start"])
    final, _ = system_outcome(pt, Zt, bank, best_thr, det_pass=p_bin)
    lab3 = [0] + BASE_CLASSES
    nm3 = ["benign"] + fam_names
    m3 = full_metrics(
        "CLASSIFICATION 3 — COMPLETE SYSTEM "
        "(Misbehaviour Detection with the honesty-score honesty score, Attack-Family Identification family)",
        ylab, final, lab3, nm3, threshold=lb["cut"],
        threshold_note=f"(Misbehaviour Detection on the sender honesty score, "
                       f"lambda {lb['lam']}, D={lb['D']})",
        show_cm=False)

    ben = ybin == 0
    abn = ybin == 1
    print()
    print("  error breakdown")
    print("    (Misbehaviour Detection here = Misbehaviour Detection + honesty score, the final benign/attack "
          "decision)")
    print(f"    Misbehaviour Detection false negatives (attack called benign): "
          f"{int((p_bin[abn] == 0).sum()):>9,}  "
          f"{float((p_bin[abn] == 0).mean()):.4f}")
    print(f"    Misbehaviour Detection false positives (benign called attack): "
          f"{int((p_bin[ben] == 1).sum()):>9,}  "
          f"{float((p_bin[ben] == 1).mean()):.4f}")
    reach2 = abn & (p_bin == 1)
    wrong2 = int((final[reach2] != ylab[reach2]).sum())
    print(f"    Attack-Family Identification attack windows given the wrong family : "
          f"{wrong2:>9,}  {(wrong2 / max(int(reach2.sum()), 1)):.4f}  "
          f"of the {int(reach2.sum()):,} that reached Attack-Family Identification")


    print()
    print("  WHAT MISBEHAVIOUR DETECTION DROPS, BY FAMILY  (called benign after the honesty score)")
    print(f"    {'family':<22}{'support':>10}{'dropped':>10}{'rate':>9}")
    for c in BASE_CLASSES:
        msk = ylab == c
        n = int(msk.sum())
        d = int((p_bin[msk] == 0).sum()) if n else 0
        print(f"    {FAMILY_NAME[c]:<22}{n:>10,}{d:>10,}{(d / n if n else 0):>9.4f}")
    n_ab = int(abn.sum())
    d_ab = int((p_bin[abn] == 0).sum())
    print(f"    {'all attack':<22}{n_ab:>10,}{d_ab:>10,}"
          f"{(d_ab / n_ab if n_ab else 0):>9.4f}")


    leaked = ben & (p_bin == 1)
    n_leak = int(leaked.sum())
    print()
    print("  WHERE THE LEAKED BENIGN WENT  (benign windows passed up after "
          "the honesty score)")
    print(f"    passed up to Attack-Family Identification                           : "
          f"{n_leak:>9,}")
    if n_leak:
        n_lf = int(np.isin(final[leaked], FAULT_FAMILIES).sum())
        n_la = n_leak - n_lf
        print(f"      -> named a FAULT family (sensor check)      : "
              f"{n_lf:>7,}  {n_lf / n_leak:.4f}")
        print(f"      -> named an ATTACK family (an accusation)   : "
              f"{n_la:>7,}  {n_la / n_leak:.4f}")
        for c in BASE_CLASSES:
            k = int((final[leaked] == c).sum())
            if k:
                print(f"           {FAMILY_NAME[c]:<22}{k:>7,}")


    print()
    print("-" * 76)
    print("CLASSIFICATION 4 — FEW-SHOT FAMILY ASSIGNMENT OF WITHHELD ATTACKS")
    print("-" * 76)
    for c in WITHHELD:
        print(f"    A{c} {ATTACKS[c]:<20} -> {FAMILY_NAME[FAMILY_OF[c]]}")
    print(f"  one withheld attack per attack family; each faces the same "
          f"{len(BASE_CLASSES)}-way choice among the families")
    Zh = embed(encoder, Xm, wh["start"])
    yh_raw = wh["raw"]
    avail = {c: int((yh_raw == c).sum()) for c in WITHHELD}
    print("  withheld windows available: " +
          "  ".join(f"A{c} {n:,}" for c, n in avail.items()))

    rows = []
    print(f"\n  {'K':>4}" + "".join(f"{'A' + str(c):>12}" for c in WITHHELD)
          + f"{'mean':>12}")
    for K in FEWSHOT_K:
        per, ok = {}, True
        for c in WITHHELD:
            acc, _ = fewshot_family(Zh[yh_raw == c], bank, FAMILY_OF[c], K,
                                    np.random.default_rng(SEED))
            per[c] = acc
            if not np.isfinite(acc):
                ok = False
        if not ok:
            print(f"  {K:>4}   insufficient windows for at least one attack")
            continue
        mean = float(np.mean([per[c] for c in WITHHELD]))
        rows.append({"K": K, "acc": mean, "per": per})
        print(f"  {K:>4}" + "".join(f"{per[c]:>12.4f}" for c in WITHHELD)
              + f"{mean:>12.4f}")

    return {"thr": best_thr, "lb": lb,
            "m1": m1, "m1L": m1L, "m2": m2, "m3": m3,
            "roc1": (fpr_c, tpr_c, auc1),
            "fewshot": rows}


FIG_RC = {
    "figure.facecolor": "white", "axes.facecolor": "white",
    "savefig.facecolor": "white", "font.size": 13,
    "axes.titlesize": 15, "axes.labelsize": 14,
    "xtick.labelsize": 12, "ytick.labelsize": 12, "legend.fontsize": 12,
    "axes.edgecolor": "black", "axes.linewidth": 1.0,
    "axes.spines.top": True, "axes.spines.right": True,
    "axes.grid": True, "axes.grid.axis": "y",
    "axes.axisbelow": True,
    "grid.color": "#D9D9D9", "grid.linewidth": 0.6,
    "lines.linewidth": 2.0, "legend.frameon": True,
    "legend.edgecolor": "#999999", "legend.framealpha": 0.95,
}


def draw_confusion(plt, cm, row_names, col_names, row_totals=None):
    cm = np.asarray(cm)
    nr, nc = cm.shape
    tot = (np.asarray(row_totals, float).reshape(-1, 1)
           if row_totals is not None else cm.sum(axis=1, keepdims=True))
    share = np.full((nr + 1, nc + 1), np.nan)
    share[:nr, :nc] = cm / np.maximum(tot, 1)
    full = np.zeros((nr + 1, nc + 1), dtype=np.int64)
    full[:nr, :nc] = cm
    full[:nr, nc] = cm.sum(axis=1)
    full[nr, :nc] = cm.sum(axis=0)
    full[nr, nc] = cm.sum()
    cols = list(col_names) + ["total"]
    rows = list(row_names) + ["total"]
    w = max(7.0, 1.15 * len(cols) + 4.0)
    h = max(5.5, 0.95 * len(rows) + 3.0)
    fig, ax = plt.subplots(figsize=(w, h))
    cmap = plt.get_cmap("Blues").copy()
    cmap.set_bad("white")
    im = ax.imshow(np.ma.masked_invalid(share), cmap=cmap, vmin=0.0,
                   vmax=1.0)
    ax.grid(False)
    ax.axhline(nr - 0.5, color="black", linewidth=1.2)
    ax.axvline(nc - 0.5, color="black", linewidth=1.2)
    ax.set_xticks(np.arange(len(cols)))
    rot = 45 if len(cols) > 5 else 0
    ax.set_xticklabels(cols, rotation=rot, ha="right" if rot else "center")
    ax.set_yticks(np.arange(len(rows)))
    ax.set_yticklabels(rows)
    fs = 13 if len(cols) <= 8 else 11
    for i in range(nr + 1):
        for j in range(nc + 1):
            v = int(full[i, j])
            if v == 0 and i < nr and j < nc:
                continue
            dark = (i < nr and j < nc and share[i, j] > 0.55)
            ax.text(j, i, f"{v:,}", ha="center", va="center", fontsize=fs,
                    color="white" if dark else "black")
    ax.set_xlabel("predicted")
    ax.set_ylabel("true class")
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04,
                      ticks=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    cb.ax.set_yticklabels(["0%", "20%", "40%", "60%", "80%", "100%"])
    return fig


def make_figures(outdir, idx_by_client, clients, client_rsu, hist, timing, ev):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(FIG_RC)
    outdir.mkdir(parents=True, exist_ok=True)

    def save(fig, name):
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(outdir / f"{name}.{ext}", dpi=300, bbox_inches="tight")
        plt.close(fig)


    r = [h["round"] for h in hist]


    CNAME = ["Benign"] + [FAMILY_NAME[c] for c in BASE_CLASSES]

    def class_counts(client_ids):
        lab = np.concatenate([idx_by_client[c]["label"] for c in client_ids])
        return np.array([int((lab == c).sum()) for c in [0] + BASE_CLASSES],
                        dtype=np.int64)


    N_SHOW = 24
    rs = np.random.default_rng(SEED)
    sample = [clients[i] for i in
              rs.choice(len(clients), size=min(N_SHOW, len(clients)),
                        replace=False)]
    M_cli = np.stack([class_counts([c]) for c in sample])


    cli_lab = [f"client {c}  (RSU {client_rsu.get(c, -1) + 1})" for c in sample]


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


    PANELS = (("s1", "cross-entropy loss",
               "(a) Misbehaviour Detection — benign vs attack"),
              ("proto", "prototypical loss",
               "(b) Attack-Family Identification objective 1 — classify"),
              ("compact", "compactness loss",
               "(c) Attack-Family Identification objective 2 — tighten"),
              ("contrast", "contrastive loss",
               "(d) Attack-Family Identification objective 3 — separate"))
    fig, axes = plt.subplots(2, 2, figsize=(14, 9.0))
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
    save(fig, "02_loss_curves")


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
    save(fig, "03_client_training_time")


    fig, ax = plt.subplots(figsize=(11.5, 5.8))
    ax.plot(r, [h["acc"] for h in hist], color=BLUE, linewidth=1.8,
            label="accuracy")
    ax.plot(r, [h["precision"] for h in hist], color=GREEN, linewidth=1.8,
            label="precision")
    ax.plot(r, [h["recall"] for h in hist], color=ORANGE, linewidth=1.8,
            label="recall")
    ax.plot(r, [h["f1"] for h in hist], color=VERM, linewidth=1.8, label="F1")
    ax.set_xlabel("federated round"); ax.set_ylabel("validation score")
    ax.legend(loc="lower right")
    save(fig, "04_detector_convergence")


    def metric_bars(rows_, prefix, title, xlab, specs):
        names_ = [r_["name"] for r_ in rows_]
        xs = np.arange(len(rows_))
        for fname, key, colour, ylab in specs:
            v = np.array([r_[key] for r_ in rows_])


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
            ax.legend(loc="upper right")
            for i_, val in enumerate(v):
                ax.text(i_, val + 0.012, f"{val:.3f}", ha="center",
                        va="bottom", fontsize=10)
            save(fig, f"{prefix}{fname}")


    def cm_figure(cm, row_names, col_names, title, fname, row_totals=None):
        save(draw_confusion(plt, cm, row_names, col_names, row_totals), fname)

    metric_bars(
        ev["m1"]["rows"], "",
        "Misbehaviour Detection — per-class {ylab}   (benign vs attack)", "class",


        (("05_detector_precision", "precision", GREEN, "precision"),
         ("06_detector_recall", "recall", ORANGE, "recall"),
         ("07_detector_f1", "f1", BLUE, "F1")))

    cm_figure(ev["m1"]["cm"], ev["m1"]["names"], ev["m1"]["names"],
              "Misbehaviour Detection — confusion matrix (windows)",
              "08_detector_confusion_matrix")
    cm_figure(ev["m1L"]["cm"], ev["m1L"]["names"], ev["m1L"]["names"],
              "Misbehaviour Detection after the honesty score — confusion matrix (windows)",
              "08b_detector_confusion_matrix_after_honesty score")


    fpr_c, tpr_c, auc1 = ev["roc1"]
    fig, ax = plt.subplots(figsize=(7.4, 7.0))
    ax.plot([0, 1], [0, 1], color=GREY, linewidth=1.4)
    ax.plot(fpr_c, tpr_c, color=BLUE, linewidth=2.0,
            label=f"Misbehaviour Detection   AUC = {auc1:.4f}")


    atk = ev["m1"]["rows"][1]
    ax.plot(atk["fpr"], atk["recall"], "o", color=VERM, markersize=9,
            label=f"operating point   threshold {ev['thr']:.4f}")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.0)
    ax.set_xlabel("false positive rate")
    ax.set_ylabel("true positive rate (attack recall)")
    ax.legend(loc="lower right")
    ax.grid(True, which="both")
    save(fig, "09_detector_roc")


    metric_bars(
        ev["m2"]["rows"], "",
        "Attack-Family Identification — per-family {ylab}", "misbehaviour family",
        (("10_family_precision", "precision", GREEN, "precision"),
         ("11_family_recall", "recall", ORANGE, "recall"),
         ("12_family_f1", "f1", BLUE, "F1")))
    _k2 = ev["m2"]["pred_cols"]
    _r2 = ev["m2"]["show_rows"]
    cm_figure(ev["m2"]["cm"][np.ix_(_r2, _k2)],
              [ev["m2"]["names"][i] for i in _r2],
              [ev["m2"]["names"][i] for i in _k2],
              "Attack-Family Identification — confusion matrix (windows passed by Misbehaviour Detection)",
              "13_family_confusion_matrix")


    fs = ev["fewshot"]
    if fs:
        K = [f["K"] for f in fs]
        x = np.arange(len(K))
        cols = dict(zip(WITHHELD, (BLUE, GREEN, ORANGE)))
        fig, ax = plt.subplots(figsize=(12, 6.0))
        for i, c in enumerate(WITHHELD):
            ax.bar(x + (i - 1) * 0.24, [f["per"][c] for f in fs], 0.24,
                   color=cols[c], edgecolor="none",
                   label=f"A{c} {ATTACKS[c]}")


        half = 0.42
        for i, f in enumerate(fs):
            ax.hlines(f["acc"], x[i] - half, x[i] + half, color=PURPLE,
                      linewidth=3.0,
                      label="mean over the three" if i == 0 else None)
            ax.text(x[i], f["acc"] + 0.018, f"{f['acc']:.3f}", ha="center",
                    va="bottom", fontsize=11, color=PURPLE)
        ax.set_xticks(x); ax.set_xticklabels([f"K = {k}" for k in K])
        ax.set_ylim(0, 1.08)


        ax.set_ylabel("recall of the withheld attack\n"
                      "(share of its windows placed in its own family)")
        ax.set_xlabel("labelled windows of the withheld attack")


        ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0),
                  borderaxespad=0.0)
        save(fig, "14_fewshot")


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=None,
                    help="dataset folder; found automatically if omitted")
    ap.add_argument("--out", type=Path,
                    default=(KAGGLE_WORK / "metafh_ids") if ON_KAGGLE
                    else (Path(COLAB_OUT) if ON_COLAB
                          else Path("./hfids_out")))


    ap.add_argument("--workers", type=int,
                    default=min(3, max(1, (os.cpu_count() or 4) - 1))
                    if (ON_KAGGLE or ON_COLAB)
                    else max(1, (os.cpu_count() or 4) - 1))


    args, _unknown = ap.parse_known_args()


    root = resolve_root(args.root)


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
    print("MetaFH-IDS — full run (two modules, five families, sender honesty "
          "score)")
    print("=" * 76)
    print(f"  started {time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  device {DEVICE}   seed {SEED}   out {args.out}")
    print(f"  {ROUNDS} federated rounds, both modules per round | "
          f"cluster every {CLUSTER_EVERY} | cloud every {CLOUD_EVERY}")
    print(f"  full log -> {log_path}")
    where = "Colab" if ON_COLAB else ("Kaggle" if ON_KAGGLE else "local")
    print(f"  environment         : {where}   output -> {args.out}")

    print(f"  dataset root        : {root}")


    Xm, start, client, label, raw, split, sender, reps = parse_dataset(
        root, args.workers)

    y_attack = attack_label(raw)


    ROAD_CELL, ROAD_MIN_SUP = 5.0, 1
    _ix = FEATURE_NAMES.index("pos_x")
    _iy = FEATURE_NAMES.index("pos_y")
    _rs = FEATURE_NAMES.index("road_support")


    _ben = start[(split == 0) & (y_attack == 0)]
    _px = Xm[_ben, _ix].astype(np.float64)
    _py = Xm[_ben, _iy].astype(np.float64)
    _x0, _y0 = float(_px.min()), float(_py.min())
    _w = int((float(_px.max()) - _x0) / ROAD_CELL) + 2
    _h = int((float(_py.max()) - _y0) / ROAD_CELL) + 2
    _occ = np.zeros((_w, _h), dtype=np.int32)
    np.add.at(_occ,
              (np.clip(((_px - _x0) / ROAD_CELL).astype(np.int32), 0, _w - 1),
               np.clip(((_py - _y0) / ROAD_CELL).astype(np.int32), 0, _h - 1)),
              1)
    _mask = _occ >= ROAD_MIN_SUP

    _dist = (edt_cells(_mask) * ROAD_CELL).astype(np.float32)
    for _i0 in range(0, len(Xm), 2_000_000):
        _blk = Xm[_i0:_i0 + 2_000_000]
        _ci = np.clip(((_blk[:, _ix] - _x0) / ROAD_CELL).astype(np.int32),
                      0, _w - 1)
        _cj = np.clip(((_blk[:, _iy] - _y0) / ROAD_CELL).astype(np.int32),
                      0, _h - 1)
        _blk[:, _rs] = _dist[_ci, _cj]
    print(f"\n  ROAD SUPPORT -- metres to the nearest benign-reported cell")
    print(f"    grid {_w} x {_h} cells of {ROAD_CELL:.0f} m, built from "
          f"{len(_ben):,} benign training windows")
    print(f"    cells with >= {ROAD_MIN_SUP} benign reports: "
          f"{int(_mask.sum()):,} of {_mask.size:,} "
          f"({100.0 * _mask.mean():.1f}%)")
    print(f"    {'code':<6}{'name':<20}{'windows':>10}{'median':>9}"
          f"{'p90':>9}{'>10 m':>9}{'>20 m':>9}")
    _col = Xm[start, _rs]
    for _c in [0] + sorted(set(int(v) for v in np.unique(raw)) - {0}):
        _m = raw == _c
        if not _m.any():
            continue
        _v = _col[_m]
        print(f"    A{_c:<5}{ATTACKS.get(_c, '?'):<20}{len(_v):>10,}"
              f"{float(np.median(_v)):>9.1f}{float(np.percentile(_v, 90)):>9.1f}"
              f"{float((_v > 10).mean()):>9.3f}{float((_v > 20).mean()):>9.3f}")
    print("    Compare the A2 row against A0. If A2 does not separate, its")
    print("    offsets are too small to leave the road and this feature")
    print("    cannot reach it -- which is then a stated dataset limit.")
    del _occ, _dist, _col


    _ps = FEATURE_NAMES.index("pos_step")
    _sr = FEATURE_NAMES.index("still_run")
    _pcol, _scol = Xm[start, _ps], Xm[start, _sr]
    print("\n  FROZEN POSITION -- metres moved since the sender's last beacon,")
    print("  and the run of consecutive un-moved beacons")
    print(f"    {'code':<6}{'name':<20}{'windows':>10}"
          f"{'step=0':>9}{'med step':>10}{'med run':>9}{'run>=10':>9}")
    for _c in [0] + sorted(set(int(v) for v in np.unique(raw)) - {0}):
        _m = raw == _c
        if not _m.any():
            continue
        _p, _r = _pcol[_m], _scol[_m]
        print(f"    A{_c:<5}{ATTACKS.get(_c, '?'):<20}{len(_p):>10,}"
              f"{float((_p <= STILL_EPS).mean()):>9.3f}"
              f"{float(np.median(_p)):>10.2f}{float(np.median(_r)):>9.1f}"
              f"{float((_r >= 10).mean()):>9.3f}")
    print("    Read A9 against A0. A9 freezes its position, so step=0 should")
    print("    approach 1.000 and the run should grow without bound; an honest")
    print("    stopped vehicle jitters and resets. If A0 matches A9, positions")
    print("    carry no noise and this pair cannot reach A9.")
    del _pcol, _scol


    _di = FEATURE_NAMES.index("send_recv_delay")
    _dcol = Xm[start, _di]
    _nz = float((_dcol > 0).mean())
    print("\n  TIMING CHANNEL -- rcvTime minus sendTime, raw seconds")
    print(f"    all windows   n {len(_dcol):>12,}   min {_dcol.min():.6f}   "
          f"max {_dcol.max():.6f}   mean {_dcol.mean():.6f}   "
          f"nonzero {_nz:.4f}")
    for _c in (0, 12):
        _m = raw == _c
        if not _m.any():
            continue
        _v = _dcol[_m]
        print(f"    A{_c:<2} {ATTACKS.get(_c, '?'):<16} n {len(_v):>12,}   "
              f"mean {_v.mean():.6f}   median {float(np.median(_v)):.6f}   "
              f"nonzero {float((_v > 0).mean()):.4f}")
    if _nz < 1e-9:
        print("    -> channel EMPTY. rcvTime == sendTime throughout, so A12 "
              "carries no signal in this feature space;")
        print("       send_recv_delay is a constant column and fit_norm's "
              "IQR guard reduces it to zeros.")
    else:
        print("    -> channel CARRIES DATA. Compare the A12 row with A0: if "
              "they separate, this is the feature A12 was missing.")
    del _dcol

    centre, scale = fit_norm(Xm, start, split)
    apply_norm(Xm, centre, scale)


    print(f"\n  scaler fitted on training windows only "
          f"({int((split==0).sum()):,} training windows, 1 in every "
          f"{max(1, int((split==0).sum()) // 400_000)} taken before the "
          f"median/IQR)")


    tr = np.flatnonzero(split == 0)
    by_client = defaultdict(list)
    for i in tr:
        by_client[int(client[i])].append(i)
    idx_by_client = {}
    for c, v in by_client.items():
        v = np.asarray(v)
        idx_by_client[c] = {"start": start[v], "label": label[v],
                            "yattack": y_attack[v], "raw": raw[v]}
    clients = sorted(c for c, d in idx_by_client.items()
                     if len(d["start"]) >= MIN_WINDOWS and c in reps)
    print(f"  FL clients with >= {MIN_WINDOWS} training windows: "
          f"{len(clients):,} of {len(idx_by_client):,}")


    client_rsu, rsu_cluster, cluster_rsus, head_of, sub_of = build_rsu_tier(
        reps, clients)
    clients = [c for c in clients if c in client_rsu]


    def pack(idx):
        return {"idx": idx, "start": start[idx], "label": label[idx],
                "yattack": y_attack[idx], "raw": raw[idx],


                "sender": sender[idx], "client": client[idx]}

    def subset(mask, cap):
        idx = np.flatnonzero(mask)
        if len(idx) > cap:
            idx = rng.choice(idx, cap, replace=False)
        return pack(idx)

    def subset_traces(mask, cap):
        idx = np.flatnonzero(mask)
        _, k = np.unique(np.stack([client[idx], sender[idx]], 1), axis=0,
                         return_inverse=True)
        n_tr = int(k.max()) + 1 if len(k) else 0
        if not n_tr:
            return pack(idx)
        sizes = np.bincount(k, minlength=n_tr)
        order = rng.permutation(n_tr)
        keep = order[np.cumsum(sizes[order]) <= cap]
        if not len(keep):
            keep = order[:1]
        return pack(np.sort(idx[np.isin(k, keep)]))


    va = subset(split == 1, VAL_CAL_SAMPLE)
    te = subset(split == 2, TEST_SAMPLE)
    wh = subset(split == 3, TEST_SAMPLE)

    va_tr = subset_traces(split == 1, VAL_CAL_SAMPLE)
    te_tr = subset_traces(split == 2, TEST_SAMPLE)


    _tr_start = np.concatenate([idx_by_client[c]["start"] for c in clients])
    _tr_ystg = np.concatenate([idx_by_client[c]["yattack"] for c in clients])
    _tr_lab = np.concatenate([idx_by_client[c]["label"] for c in clients])
    _tr_raw = np.concatenate([idx_by_client[c]["raw"] for c in clients])


    _n_all = len(_tr_start)
    if _n_all > PROBE_TRAIN:
        _codes, _cnt = np.unique(_tr_raw, return_counts=True)
        _exact = _cnt * (PROBE_TRAIN / _n_all)
        _take = np.floor(_exact).astype(np.int64)
        _rest = PROBE_TRAIN - int(_take.sum())
        _take[np.argsort(-(_exact - _take))[:_rest]] += 1
        _prng = np.random.default_rng(SEED + 7)
        _sel = np.sort(np.concatenate([
            _prng.choice(np.flatnonzero(_tr_raw == c), k, replace=False)
            for c, k in zip(_codes, _take) if k > 0]))
    else:
        _sel = np.arange(_n_all)
    tr_ev = (_tr_start[_sel], _tr_ystg[_sel], _tr_lab[_sel])
    print(f"  validation set    : {len(va['start']):,} of "
          f"{int((split == 1).sum()):,} windows -- ONE set for the round "
          f"curve, best-round selection and the final threshold")
    print(f"  test set          : {len(te['start']):,} of "
          f"{int((split == 2).sum()):,} windows")
    print(f"  trace-complete    : val {len(va_tr['start']):,}  "
          f"test {len(te_tr['start']):,}   withheld {len(wh['start']):,}")
    print(f"  train loss probe  : {len(tr_ev[0]):,} of {_n_all:,} training "
          f"windows -- stratified by attack code, each code at its exact "
          f"share; same windows every round; used for the loss curve only")


    detector, encoder = MisbehaviourDetector(), FamilyEncoder()
    h1 = Hierarchy(client_rsu, rsu_cluster, cluster_rsus, detector.state_dict())
    h2 = Hierarchy(client_rsu, rsu_cluster, cluster_rsus, encoder.state_dict())
    protos = ProtoHierarchy(client_rsu, rsu_cluster, cluster_rsus)

    hist, timing, best = federated_train(
        Xm, idx_by_client, clients, label, y_attack, h1, h2, protos,
        (va["start"], va["yattack"], va["label"]), tr_ev, rng)


    if best["s1_state"] is not None:
        detector.load_state_dict(best["s1_state"])
        encoder.load_state_dict(best["s2_state"])
        bank = best["s2_bank"]
    else:
        detector.load_state_dict(h1.cloud)
        encoder.load_state_dict(h2.cloud)
        bank = protos.cloud_bank
    print(f"\n  evaluating the system from round {best['round']}, selected "
          f"on validation only")


    ev = evaluate(detector, encoder, bank, Xm, va, te, wh, label, y_attack, rng)


    ckpt_path = args.out / "metafh_ids_model.pt"
    print(f"\n  saving model checkpoint -> {ckpt_path} ...")
    torch.save({
        "round": best["round"],
        "s1_state": detector.state_dict(),
        "s2_state": encoder.state_dict(),
        "bank": bank,
        "centre": centre,
        "scale": scale,
        "s1_thresh": ev["thr"],
        "s1_honesty score": {"lambda": ev["lb"]["lam"], "D": ev["lb"]["D"],
                        "honesty_cut": ev["lb"]["cut"]},
        "feature_names": FEATURE_NAMES,
        "window": WINDOW,
    }, ckpt_path)
    print(f"  checkpoint saved: round {best['round']}, Misbehaviour Detection threshold "
          f"{ev['thr']:.4f}, honesty score {ev['lb']['name']}, honesty cut "
          f"{ev['lb']['cut']:.4f}")


    make_figures(args.out / "figures", idx_by_client, clients, client_rsu,
                 hist, timing, ev)

    print("=" * 76)
    print(f"done in {(time.time()-t_start)/60:.1f} min")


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
