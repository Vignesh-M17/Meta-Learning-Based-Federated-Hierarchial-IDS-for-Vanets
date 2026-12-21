"""
HF-IDS — STAGE 1 SWEEP
======================
One file, one run. Trains several Stage-1 variants on exactly the same data,
the same split, the same federation and the same number of rounds, then reports
them side by side.

WHY THIS FILE EXISTS, SEPARATELY FROM Krun.py
---------------------------------------------
Stage 1 currently reaches attack recall 0.9270 at FPR 0.88%. The question is
whether that is the model's limit or only the operating point we chose. Those
are different questions and they need different answers:

  * the OPERATING POINT is free -- one trained model gives every threshold,
    because a threshold is only a cut on a probability vector that already
    exists. No retraining. Moving it cannot improve the model; it slides along
    a curve the model already has, and AUC does not change by a single digit.

  * the CURVE is what training changes. Cost-sensitive weighting, focal loss
    and a different encoder are attempts to lift the whole curve, so that the
    same recall costs fewer false alarms.

This file measures both, for every variant, in one run.

Krun.py is IMPORTED, not copied. Every variant therefore uses the same parser,
the same features, the same sender-disjoint split, the same RSU tier, the same
FedProx objective and the same aggregation as the full pipeline. If this file
duplicated any of that, the sweep would be measuring a different system from
the one it is meant to inform, and the comparison would be worthless.

HOW THE COMPARISON IS KEPT HONEST
---------------------------------
1. Variants are compared at EQUAL false-alarm rate, and by AUC, which has no
   operating point at all. Comparing one variant's accuracy at its own best
   threshold against another's at a different threshold measures nothing:
   cost-sensitive training buys recall by spending false alarms, so it wins
   such a comparison by construction while being no better.

2. The round is selected by VALIDATION AUC. Threshold-free, so the selection
   does not quietly bake in an operating point.

3. Every threshold is fitted on VALIDATION and then applied, untouched, to
   test. The test numbers are read once, from a threshold that never saw them.

4. Both validation and test are printed. If you pick the winning variant by
   its TEST column you have selected on test, and the test number stops being
   an estimate of anything. Pick on validation; read test afterwards.

RUN IT
------
  E:/path/to/python.exe E:/path/to/Krun_stage1.py --out E:/hfids_stage1

Everything else -- dataset location, workers -- behaves exactly as in Krun.py.
"""

import argparse
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, roc_curve

import hfids as K


# ============================================================================
# CONFIG
# ============================================================================
# 40, not 100. Stage-1 validation F1 in the 2026-10-08 run was flat from round
# 40 onward: mean 0.9614, sd 0.0012, range 0.9585-0.9637 across rounds 40-100.
# The remaining 60 rounds buy about 0.004 of F1 for 2.5x the compute, and this
# file trains five models rather than one. Raise it if a variant still looks
# like it is climbing at the end -- the per-round line will show that.
S1_ROUNDS = 40

# Where the operating points are read off. Each is a false-alarm BUDGET: the
# threshold is the one giving the highest recall while holding FPR at or below
# this value on VALIDATION.
FPR_BUDGETS = (0.005, 0.01, 0.02, 0.05, 0.10)

# Transformer sizing. Stage1BiLSTM has 151,074 parameters; these values put the
# transformer within a few per cent of it, so the comparison is between
# architectures and not between a small model and a large one.
TF_DMODEL, TF_LAYERS, TF_HEADS, TF_FF = 96, 2, 4, 192


# ============================================================================
# THE VARIANTS
# ============================================================================
# Each entry changes exactly ONE thing against the baseline. A variant that
# changed two would leave the result unattributable.
#
# NOT INCLUDED, deliberately: class-balanced local sampling. Stage 1 is binary,
# so the only label skew it can see is each client's benign/attack ratio.
# Forcing that to 50/50 on every client makes the clients IID in the one
# dimension Stage 1 looks at, and contradicts the audit line "natural non-IID
# preserved; no balancing, no redistribution". Cost-sensitive weighting and
# focal loss reach for the same goal through the GRADIENT instead, so every
# client keeps exactly the windows it heard.
VARIANTS = [
    dict(key="baseline", enc="bilstm", loss="ce", w=1.0,
         note="plain cross-entropy -- the control"),
    dict(key="cost_w2", enc="bilstm", loss="ce", w=2.0,
         note="attack class weighted x2 in the loss"),
    dict(key="cost_w5", enc="bilstm", loss="ce", w=5.0,
         note="attack class weighted x5 in the loss"),
    dict(key="focal_g2", enc="bilstm", loss="focal", w=1.0, gamma=2.0,
         note="focal loss, gamma=2 -- down-weights easy windows"),
    dict(key="transformer", enc="transformer", loss="ce", w=1.0,
         note="self-attention encoder, same features and windows"),
]


# ============================================================================
# THE TRANSFORMER ENCODER
# ============================================================================
class Stage1Transformer(nn.Module):
    """Self-attention over the WINDOW messages, in place of the BiLSTM stack.

    LayerNorm rather than BatchNorm throughout, for the reason Krun's Stage-1
    model uses GroupNorm: FedAvg would average BatchNorm's running statistics
    across clients, and under non-IID clients that average describes no
    client's real data. LayerNorm holds no running state.

    The positional embedding is learned rather than sinusoidal. At a sequence
    length of 10 there is nothing for a sinusoid's extrapolation property to
    buy, and ten learned vectors is 960 parameters.
    """

    def __init__(self):
        super().__init__()
        self.inp = nn.Linear(K.N_FEATS, TF_DMODEL)
        self.pos = nn.Parameter(torch.zeros(1, K.WINDOW, TF_DMODEL))
        nn.init.trunc_normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=TF_DMODEL, nhead=TF_HEADS, dim_feedforward=TF_FF,
            dropout=K.DROPOUT, activation="gelu", batch_first=True,
            norm_first=True)
        # enable_nested_tensor=False is passed explicitly: with norm_first it
        # is disabled anyway, and leaving it at the default prints a UserWarning
        # on every construction that would otherwise clutter the run log.
        self.enc = nn.TransformerEncoder(layer, num_layers=TF_LAYERS,
                                         enable_nested_tensor=False)
        self.norm = nn.LayerNorm(TF_DMODEL)
        self.drop = nn.Dropout(K.DROPOUT)
        self.fc = nn.Linear(TF_DMODEL, 32)
        self.out = nn.Linear(32, 2)

    def forward(self, x):
        h = self.inp(x) + self.pos
        h = self.enc(h)
        z = self.norm(h.mean(dim=1))
        z = self.drop(F.relu(self.fc(z)))
        return self.out(z)


ENCODERS = {"bilstm": K.Stage1BiLSTM, "transformer": Stage1Transformer}


# ============================================================================
# LOSSES
# ============================================================================
def make_loss(v):
    """Return loss(logits, y). The baseline MUST reduce to Krun's own
    nn.CrossEntropyLoss() -- test_stage1.py asserts the two agree bit for bit
    on the same seed, so a drift here cannot pass unnoticed."""
    w = None
    if v["w"] != 1.0:
        # index 0 is benign, index 1 is attack
        w = torch.tensor([1.0, float(v["w"])], device=K.DEVICE)

    if v["loss"] == "ce":
        # A note on what the weight does, because it is easy to misread as a
        # learning-rate change. PyTorch's weighted cross-entropy divides by the
        # SUM OF THE WEIGHTS present in the batch, not by the batch size. So
        # w = 5 does not multiply the loss by five; it makes one attack window
        # count as much as five benign ones WITHIN the batch, and renormalises.
        # On an all-attack batch the result is identical to w = 1. The effect
        # is purely a change of balance, which is what is wanted here: the
        # gradient scale stays comparable across clients, and FedAvg is
        # averaging updates of the same magnitude whatever mix a client holds.
        ce = nn.CrossEntropyLoss(weight=w)
        return lambda logits, y: ce(logits, y)

    gamma = float(v.get("gamma", 2.0))

    def focal(logits, y):
        # Lin et al., ICCV 2017. (1 - p_t)^gamma scales down windows the model
        # already gets right, so the gradient concentrates on the hard ones --
        # which here are the subtle position and replay attacks.
        logp = F.log_softmax(logits, dim=1)
        lp = logp.gather(1, y.unsqueeze(1)).squeeze(1)
        loss = -((1.0 - lp.exp()) ** gamma) * lp
        if w is not None:
            loss = loss * w[y]
        return loss.mean()

    return focal


def local_stage1_v(model, ref_state, Xm, starts, y, lossf):
    """Krun.local_stage1 with the loss made pluggable. Everything else --
    optimiser, learning rate, epochs, batching, FedProx penalty, gradient
    clipping -- is identical, so the loss is the only thing that differs
    between variants."""
    model.to(K.DEVICE).train()
    opt = torch.optim.AdamW(model.parameters(), lr=K.LR)
    anchors = ([ref_state[n].detach().to(K.DEVICE)
                for n, _ in model.named_parameters()] if K.MU > 0 else None)

    Xt = K.to_device(Xm, starts)
    yt = torch.from_numpy(y).to(K.DEVICE)
    n = Xt.shape[0]
    ce_s = prox_s = 0.0
    seen = 0
    for _ in range(K.LOCAL_EPOCHS):
        perm = torch.randperm(n, device=K.DEVICE)
        for i in range(0, n, K.BATCH_SIZE):
            idx = perm[i:i + K.BATCH_SIZE]
            if idx.numel() < 2:
                continue
            opt.zero_grad(set_to_none=True)
            ce = lossf(model(Xt[idx]), yt[idx])
            prox = K.prox_term(model, anchors)
            (ce + (K.MU / 2.0) * prox).backward()
            nn.utils.clip_grad_norm_(model.parameters(), K.GRAD_CLIP)
            opt.step()
            m = int(idx.numel())
            ce_s += float(ce.item()) * m
            prox_s += float(prox.detach()) * m
            seen += m
    del Xt
    d = max(seen, 1)
    return {"ce": ce_s / d, "prox": (K.MU / 2.0) * prox_s / d, "n": n}


# ============================================================================
# OPERATING POINTS
# ============================================================================
def fit_threshold(y, p, budget):
    """The threshold giving the highest recall while holding FPR <= budget.
    Fitted on validation ONLY; the caller applies it to test unchanged.

    Returns (threshold, met) where met is False if no threshold meets the
    budget at all -- in which case the budget is reported as unreachable
    rather than quietly replaced by something else."""
    fpr, tpr, thr = roc_curve(y, p)
    ok = np.flatnonzero(fpr <= budget)
    if len(ok) == 0:
        return None, False
    j = ok[int(np.argmax(tpr[ok]))]
    t = float(thr[j])
    # roc_curve's first threshold is +inf by construction (the point where
    # nothing is predicted positive); it is not a usable cut.
    if not np.isfinite(t):
        return None, False
    return t, True


def fit_best(y, p, how):
    """Threshold maximising F1, or Youden's J (= TPR - FPR). Validation only."""
    fpr, tpr, thr = roc_curve(y, p)
    fin = np.isfinite(thr)
    fpr, tpr, thr = fpr[fin], tpr[fin], thr[fin]
    if len(thr) == 0:
        return 0.5
    if how == "youden":
        return float(thr[int(np.argmax(tpr - fpr))])
    # F1 from the ROC: with P positives and N negatives,
    # precision = TP / (TP + FP) = tpr*P / (tpr*P + fpr*N)
    P = float((y == 1).sum())
    N = float((y == 0).sum())
    tp, fp = tpr * P, fpr * N
    prec = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
    f1 = np.divide(2 * prec * tpr, prec + tpr,
                   out=np.zeros_like(tp), where=(prec + tpr) > 0)
    return float(thr[int(np.argmax(f1))])


def operating_table(yv, pv, yt, pt):
    """One row per operating point. The threshold comes from validation; the
    reported numbers come from both so the gap between them is visible."""
    rows = []
    for b in FPR_BUDGETS:
        t, met = fit_threshold(yv, pv, b)
        if not met:
            rows.append({"name": f"FPR <= {b:.1%}", "thr": None})
            continue
        rows.append({"name": f"FPR <= {b:.1%}", "thr": t,
                     "val": K.binary_scores(yv, (pv >= t).astype(np.int64)),
                     "test": K.binary_scores(yt, (pt >= t).astype(np.int64))})
    for how, label in (("f1", "best F1"), ("youden", "best Youden")):
        t = fit_best(yv, pv, how)
        rows.append({"name": label, "thr": t,
                     "val": K.binary_scores(yv, (pv >= t).astype(np.int64)),
                     "test": K.binary_scores(yt, (pt >= t).astype(np.int64))})
    return rows


def print_table(rows):
    print(f"    {'operating point':<16}{'threshold':>11}"
          f"{'val FPR':>10}{'val rec':>10}"
          f"{'test FPR':>11}{'test rec':>11}{'test prec':>11}"
          f"{'test F1':>10}{'test acc':>11}")
    for r in rows:
        if r["thr"] is None:
            print(f"    {r['name']:<16}{'unreachable':>11}")
            continue
        v, t = r["val"], r["test"]
        print(f"    {r['name']:<16}{r['thr']:>11.4f}"
              f"{v['fpr']:>10.4f}{v['recall']:>10.4f}"
              f"{t['fpr']:>11.4f}{t['recall']:>11.4f}{t['precision']:>11.4f}"
              f"{t['f1']:>10.4f}{t['acc']:>11.4f}")


# ============================================================================
# TRAIN ONE VARIANT
# ============================================================================
def train_variant(v, Xm, idx_by_client, clients, tier_args, va, seed):
    """Stage 1 only, federated exactly as in Krun: same clients per round, same
    RSU/cluster/cloud cadence, same FedProx anchor.

    Every variant starts from the SAME seed, so they see the same client draw
    in the same order and the same initial weights where the architecture
    allows it. A difference between two variants is then the variant, not the
    luck of the draw.
    """
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)

    enc_cls = ENCODERS[v["enc"]]
    lossf = make_loss(v)
    h1 = K.Hierarchy(*tier_args, enc_cls().state_dict())
    rsu_weight = Counter(h1.client_rsu[c] for c in clients)
    fleet_w = [float(max(rsu_weight.get(r, 0), 1)) for r in range(K.N_RSU)]

    Xva, yva = va
    nparam = sum(p.numel() for p in enc_cls().parameters())
    print(f"\n  {v['key']} -- {v['note']}")
    print(f"    encoder {v['enc']}, {nparam:,} parameters | "
          f"{S1_ROUNDS} rounds x {K.CLIENTS_PER_ROUND} clients")

    # Selected on validation AUC: threshold-free, so the choice of round does
    # not smuggle in an operating point. Selecting on accuracy or F1 at a fixed
    # 0.5 cut would favour whichever variant happens to sit well at 0.5, which
    # cost-sensitive training deliberately does not.
    best = {"auc": -1.0, "round": 0, "state": None}
    t0 = time.time()

    for rnd in range(1, S1_ROUNDS + 1):
        pick = rng.choice(len(clients),
                          size=min(K.CLIENTS_PER_ROUND, len(clients)),
                          replace=False)
        chosen = [clients[i] for i in pick]

        up1 = {}
        ce_s = nn_ = 0.0
        for c in chosen:
            idx = idx_by_client[c]
            starts, yb = idx["start"], idx["ybin"]
            if len(starts) > K.MAX_LOCAL:
                sel = rng.choice(len(starts), K.MAX_LOCAL, replace=False)
                starts, yb = starts[sel], yb[sel]
            if len(starts) < 2:
                continue
            m = enc_cls()
            m.load_state_dict(h1.rsu[h1.client_rsu[c]])
            r = local_stage1_v(m, h1.rsu[h1.client_rsu[c]], Xm, starts, yb,
                               lossf)
            up1[c] = ({kk: t.detach().cpu()
                       for kk, t in m.state_dict().items()}, float(r["n"]))
            ce_s += r["ce"] * r["n"]
            nn_ += r["n"]

        tier, n_rsu = h1.aggregate(rnd, up1)

        # The same fixed object every round: the client-weighted average of all
        # RSU models after aggregation. Scoring the cloud model on cloud rounds
        # and one RSU otherwise would make the curve partly a record of which
        # object was measured.
        e1 = enc_cls()
        e1.load_state_dict(K.weighted_average(
            [h1.rsu[r] for r in range(K.N_RSU)], fleet_w))
        pv = K.predict_proba(e1, Xm, Xva)
        auc = float(roc_auc_score(yva, pv))
        if auc > best["auc"]:
            best.update(auc=auc, round=rnd,
                        state={kk: t.detach().cpu().clone()
                               for kk, t in e1.state_dict().items()})

        if rnd % 5 == 0 or rnd == 1 or rnd == S1_ROUNDS:
            s = K.binary_scores(yva, (pv >= 0.5).astype(np.int64))
            print(f"    round {rnd:>3} | {tier:<7} | loss {ce_s/max(nn_,1):.4f}"
                  f" | val AUC {auc:.4f} | val acc {s['acc']:.4f}"
                  f" rec {s['recall']:.4f} | {time.time()-t0:.0f}s")

    print(f"    selected round {best['round']} on validation AUC "
          f"{best['auc']:.4f}  ({time.time()-t0:.0f}s total)")
    model = enc_cls()
    model.load_state_dict(best["state"])
    return model, best, nparam


# ============================================================================
# FIGURES
# ============================================================================
def make_figures(outdir, results):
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
        "axes.grid": True, "axes.axisbelow": True,
        "grid.color": "#D9D9D9", "grid.linewidth": 0.6,
        "lines.linewidth": 2.0, "legend.frameon": True,
        "legend.edgecolor": "#999999", "legend.framealpha": 0.95,
    })
    outdir.mkdir(parents=True, exist_ok=True)
    cols = [K.BLUE, K.ORANGE, K.GREEN, K.VERM, K.PURPLE, K.GREY]

    def save(fig, name):
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(outdir / f"{name}.{ext}", dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"    {name}")

    # --- 1 ROC, all variants, on test ---------------------------------------
    # Log x-axis. On a linear axis every curve is pinned to the left edge and
    # the region that decides this question -- FPR below 10% -- is a few pixels
    # wide. The chance diagonal is meaningless here and is left off.
    fig, ax = plt.subplots(figsize=(10, 7.5))
    for i, r in enumerate(results):
        f, t = r["roc"]
        ax.plot(np.maximum(f, 1e-5), t, color=cols[i % len(cols)],
                label=f"{r['key']}  (AUC {r['auc_test']:.4f})")
    ax.set_xscale("log")
    ax.set_xlim(1e-4, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_xlabel("false alarm rate on benign windows (log scale)")
    ax.set_ylabel("attack recall")
    ax.set_title("Stage 1 — ROC on test, all variants")
    ax.legend(loc="lower right")
    save(fig, "s1_01_roc_comparison")

    # --- 2 recall at each false-alarm budget --------------------------------
    # The same information as the tables, as a picture: what each variant
    # gives you for a false-alarm rate you are willing to pay.
    fig, ax = plt.subplots(figsize=(10, 6.5))
    xs = [b * 100 for b in FPR_BUDGETS]
    for i, r in enumerate(results):
        ys = [(row["test"]["recall"] if row["thr"] is not None else np.nan)
              for row in r["rows"][:len(FPR_BUDGETS)]]
        ax.plot(xs, ys, color=cols[i % len(cols)], label=r["key"])
    ax.set_xlabel("false alarm budget (%), fitted on validation")
    ax.set_ylabel("attack recall on test")
    ax.set_title("Stage 1 — what recall each false-alarm budget buys")
    ax.legend(loc="lower right")
    save(fig, "s1_02_recall_vs_budget")


# ============================================================================
# MAIN
# ============================================================================
def main():
    # Declared before the first mention of the name anywhere in this function:
    # Python rejects a `global` statement that follows a use of that name.
    global S1_ROUNDS

    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=Path("./hfids_stage1"))
    ap.add_argument("--workers", type=int,
                    default=max(1, (__import__("os").cpu_count() or 4) - 1))
    ap.add_argument("--rounds", type=int, default=S1_ROUNDS)
    ap.add_argument("--only", type=str, default=None,
                    help="comma-separated variant keys, to rerun a subset")
    args, _ = ap.parse_known_args()
    S1_ROUNDS = args.rounds

    root = K.resolve_root(args.root)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    log_path = out / "stage1_sweep_log.txt"
    if log_path.exists():
        log_path.unlink()
    sys.stdout = K.Tee(log_path, sys.__stdout__)
    sys.stderr = K.Tee(log_path, sys.__stderr__)

    rng = np.random.default_rng(K.SEED)
    torch.manual_seed(K.SEED)
    t_start = time.time()

    print("=" * 76)
    print("HF-IDS — STAGE 1 SWEEP")
    print("=" * 76)
    print(f"  started {time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  device {K.DEVICE}   seed {K.SEED}   out {out}")
    print(f"  dataset root        : {root}")
    print(f"  rounds per variant  : {S1_ROUNDS}")
    print(f"  full log -> {log_path}")

    # ---- data, parsed ONCE and shared by every variant ---------------------
    Xm, start, client, label, raw, split, reps = K.parse_dataset(
        root, args.workers)
    y_bin = (label > 0).astype(np.int64)

    tr = np.flatnonzero(split == 0)
    by_client = {}
    for i in tr:
        by_client.setdefault(int(client[i]), []).append(i)
    idx_by_client = {}
    for c, v in by_client.items():
        v = np.asarray(v)
        idx_by_client[c] = {"start": start[v], "label": label[v],
                            "ybin": y_bin[v]}
    clients = sorted(c for c, d in idx_by_client.items()
                     if len(d["start"]) >= K.MIN_WINDOWS and c in reps)
    client_rsu, rsu_cluster, cluster_rsus, _h, _s = K.build_rsu_tier(
        reps, clients)
    clients = [c for c in clients if c in client_rsu]
    tier_args = (client_rsu, rsu_cluster, cluster_rsus)

    def subset(mask, cap):
        idx = np.flatnonzero(mask)
        if len(idx) > cap:
            idx = rng.choice(idx, cap, replace=False)
        return start[idx], y_bin[idx]

    Xva, yva = subset(split == 1, K.VAL_SAMPLE)
    Xte, yte = subset(split == 2, K.TEST_SAMPLE)
    print(f"  FL clients          : {len(clients):,}")
    print(f"  validation windows  : {len(Xva):,}  "
          f"({int((yva == 1).sum()):,} attack)")
    print(f"  test windows        : {len(Xte):,}  "
          f"({int((yte == 1).sum()):,} attack)")

    wanted = (set(args.only.split(",")) if args.only else None)
    todo = [v for v in VARIANTS if wanted is None or v["key"] in wanted]

    print()
    print("=" * 76)
    print("TRAINING")
    print("=" * 76)

    results = []
    for v in todo:
        model, best, nparam = train_variant(
            v, Xm, idx_by_client, clients, tier_args, (Xva, yva), K.SEED)
        pv = K.predict_proba(model, Xm, Xva)
        pt = K.predict_proba(model, Xm, Xte)
        auc_v = float(roc_auc_score(yva, pv))
        auc_t = float(roc_auc_score(yte, pt))
        rows = operating_table(yva, pv, yte, pt)
        f, t, _ = roc_curve(yte, pt)
        if len(f) > 3000:                      # thin for the figure only
            keep = np.unique(np.linspace(0, len(f) - 1, 3000).astype(int))
            f, t = f[keep], t[keep]
        results.append({"key": v["key"], "note": v["note"], "nparam": nparam,
                        "round": best["round"], "auc_val": auc_v,
                        "auc_test": auc_t, "rows": rows, "roc": (f, t)})

        print(f"\n    AUC   validation {auc_v:.4f}   test {auc_t:.4f}")
        print_table(rows)

    # ---- the comparison ----------------------------------------------------
    print()
    print("=" * 76)
    print("COMPARISON")
    print("=" * 76)
    print("  AUC is threshold-free, so it compares the CURVES. The recall")
    print("  columns compare the variants at EQUAL false-alarm rate, which is")
    print("  the only way a cost-sensitive variant can be judged fairly: it")
    print("  buys recall with false alarms, so at its own threshold it would")
    print("  win any comparison while being no better.")
    print()
    hdr = (f"  {'variant':<14}{'params':>10}{'round':>7}{'AUC val':>10}"
           f"{'AUC test':>10}")
    for b in FPR_BUDGETS:
        hdr += f"{'rec@' + format(b, '.1%'):>11}"
    print(hdr)
    for r in results:
        line = (f"  {r['key']:<14}{r['nparam']:>10,}{r['round']:>7}"
                f"{r['auc_val']:>10.4f}{r['auc_test']:>10.4f}")
        for row in r["rows"][:len(FPR_BUDGETS)]:
            line += ("{:>11}".format("--") if row["thr"] is None
                     else f"{row['test']['recall']:>11.4f}")
        print(line)

    print()
    print("  Reference — the 2026-10-08 full run, same split, same features:")
    print("    attack recall 0.9270 at FPR 0.0088 on test, AUC not measured")
    print()
    print("  Choose the variant on the AUC val column. Choosing on a test")
    print("  column is selection on test, and the test number then stops")
    print("  being an estimate of anything.")

    print()
    print("=" * 76)
    print("FIGURES")
    print("=" * 76)
    make_figures(out / "figures", results)

    print()
    print("=" * 76)
    print(f"done in {(time.time() - t_start) / 60:.1f} min")


if __name__ == "__main__":
    main()
