"""
Self Learning - Lab Program 1 (Continuous Evaluation)
-----------------------------------------------------
Parts
 A. Batch vs Stochastic vs Mini-batch Gradient Descent (small synthetic dataset, NumPy)
 B. MLP on a Fashion-MNIST subset: momentum-based & adaptive optimizers,
    constant vs scheduled learning rate
 C. Overfitting investigation
 D. Dropout, L2 regularization, data augmentation
 E. Early stopping
 F. Plain MLP vs Residual MLP under controlled conditions
All figures are saved to ./outputs and a text log to ./outputs/results.txt
"""
import os, copy, time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
from torchvision import datasets

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "outputs"); os.makedirs(OUT, exist_ok=True)
LOG = open(os.path.join(OUT, "results.txt"), "w", encoding="utf-8")

def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True); LOG.write(s + "\n"); LOG.flush()

def seed_all(s=0):
    np.random.seed(s); torch.manual_seed(s)

seed_all(0)

# =====================================================================
# PART A - Batch / Stochastic / Mini-batch gradient descent
# =====================================================================
log("=" * 70); log("PART A: Batch vs Stochastic vs Mini-batch Gradient Descent"); log("=" * 70)
N = 200
X = np.random.uniform(-1, 1, (N, 1))
y = 3.0 * X[:, 0] + 2.0 + np.random.normal(0, 0.2, N)   # true w=3, b=2
Xb = np.hstack([X, np.ones((N, 1))])

def run_gd(mode, lr=0.1, epochs=40, bs=16):
    w = np.zeros(2); losses = []; updates = 0
    for ep in range(epochs):
        idx = np.random.permutation(N)
        size = {"batch": N, "sgd": 1, "mini": bs}[mode]
        for i in range(0, N, size):
            b = idx[i:i + size]
            g = 2 * Xb[b].T @ (Xb[b] @ w - y[b]) / len(b)
            w -= lr * g; updates += 1
        losses.append(np.mean((Xb @ w - y) ** 2))
    return w, losses, updates

plt.figure(figsize=(7, 4))
for mode, lr, label in [("batch", 0.1, "Batch (N=200)"), ("sgd", 0.02, "Stochastic (1)"), ("mini", 0.1, "Mini-batch (16)")]:
    seed_all(1)
    w, l, u = run_gd(mode, lr)
    log(f"{label:18s} lr={lr:<5} updates={u:5d} final MSE={l[-1]:.4f}  w={w[0]:.3f} b={w[1]:.3f}")
    plt.plot(l, label=f"{label} ({u} updates)")
plt.yscale("log"); plt.xlabel("epoch"); plt.ylabel("MSE"); plt.title("A: Gradient descent variants (true w=3, b=2)")
plt.legend(); plt.grid(alpha=.3); plt.tight_layout(); plt.savefig(os.path.join(OUT, "A_gd_variants.png"), dpi=130); plt.close()

# =====================================================================
# Data: Fashion-MNIST subset
# =====================================================================
dev = "cpu"
root = os.path.join(HERE, "data")
tr = datasets.FashionMNIST(root, train=True, download=True)
te = datasets.FashionMNIST(root, train=False, download=True)

def prep(ds, n, seed, start=0):
    g = np.random.RandomState(seed)
    idx = g.permutation(len(ds))[start:start + n]
    x = ds.data[idx].float().div(255.).sub(0.2860).div(0.3530)
    return x.unsqueeze(1), ds.targets[idx].clone()

Xtr_big, ytr_big = prep(tr, 6000, 0)     # used for optimizer comparison
Xval, yval = prep(tr, 2000, 0, start=6000)   # same permutation, disjoint from the 6000 training images
Xte, yte = prep(te, 2000, 2)
Xtr_small, ytr_small = Xtr_big[:600], ytr_big[:600]  # small set to provoke overfitting
log(f"\nFashion-MNIST subset: train_big={len(Xtr_big)}, train_small={len(Xtr_small)}, val={len(Xval)}, test={len(Xte)}")

class MLP(nn.Module):
    def __init__(self, hidden=(256, 128), p=0.0):
        super().__init__()
        dims = [784, *hidden]; L = []
        for a, b in zip(dims[:-1], dims[1:]):
            L += [nn.Linear(a, b), nn.ReLU()]
            if p > 0: L.append(nn.Dropout(p))
        L.append(nn.Linear(dims[-1], 10))
        self.net = nn.Sequential(*L)
    def forward(self, x): return self.net(x.flatten(1))

class ResBlock(nn.Module):
    def __init__(self, d):
        super().__init__(); self.f1 = nn.Linear(d, d); self.f2 = nn.Linear(d, d)
    def forward(self, x): return F.relu(x + self.f2(F.relu(self.f1(x))))

class ResMLP(nn.Module):
    def __init__(self, d=128, blocks=4):
        super().__init__()
        self.inp = nn.Linear(784, d); self.blocks = nn.Sequential(*[ResBlock(d) for _ in range(blocks)]); self.out = nn.Linear(d, 10)
    def forward(self, x): return self.out(self.blocks(F.relu(self.inp(x.flatten(1)))))

class PlainDeep(nn.Module):  # same depth/width as ResMLP but without skips
    def __init__(self, d=128, blocks=4):
        super().__init__()
        L = [nn.Linear(784, d), nn.ReLU()]
        for _ in range(blocks): L += [nn.Linear(d, d), nn.ReLU(), nn.Linear(d, d), nn.ReLU()]
        L.append(nn.Linear(d, 10)); self.net = nn.Sequential(*L)
    def forward(self, x): return self.net(x.flatten(1))

@torch.no_grad()
def evaluate(m, x, y):
    m.eval(); out = m(x)
    return F.cross_entropy(out, y).item(), (out.argmax(1) == y).float().mean().item()

def augment(xb):
    """Random shifts (+-2 px) and horizontal flips on a batch of 1x28x28 images."""
    B = xb.size(0)
    flip = torch.rand(B) < 0.5
    xb = torch.where(flip.view(-1, 1, 1, 1), xb.flip(3), xb)
    dx, dy = np.random.randint(-2, 3, 2)
    return torch.roll(xb, shifts=(int(dy), int(dx)), dims=(2, 3))

def train(model, Xt, yt, opt_name="adam", lr=1e-3, epochs=30, bs=64, wd=0.0, sched=None,
          aug=False, patience=None, Xv=Xval, yv=yval, seed=0):
    seed_all(seed)
    kw = dict(lr=lr, weight_decay=wd)
    opt = {"sgd": lambda p: torch.optim.SGD(p, **kw),
           "momentum": lambda p: torch.optim.SGD(p, momentum=0.9, **kw),
           "nesterov": lambda p: torch.optim.SGD(p, momentum=0.9, nesterov=True, **kw),
           "rmsprop": lambda p: torch.optim.RMSprop(p, **kw),
           "adam": lambda p: torch.optim.Adam(p, **kw)}[opt_name](model.parameters())
    sch = None
    if sched == "step": sch = torch.optim.lr_scheduler.StepLR(opt, step_size=max(1, epochs // 3), gamma=0.3)
    elif sched == "cosine": sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    dl = DataLoader(TensorDataset(Xt, yt), batch_size=bs, shuffle=True)
    H = {k: [] for k in ["tr_loss", "tr_acc", "va_loss", "va_acc"]}
    best, best_state, bad, stop_ep = 1e9, None, 0, None
    for ep in range(epochs):
        model.train(); tl = 0; n = 0
        for xb, yb in dl:
            if aug: xb = augment(xb)
            opt.zero_grad(); loss = F.cross_entropy(model(xb), yb); loss.backward(); opt.step()
        if sch: sch.step()
        trl, tra = evaluate(model, Xt, yt); val, vaa = evaluate(model, Xv, yv)
        for k, v in zip(H, [trl, tra, val, vaa]): H[k].append(v)
        if patience:
            if val < best - 1e-4: best, best_state, bad = val, copy.deepcopy(model.state_dict()), 0
            else:
                bad += 1
                if bad >= patience: stop_ep = ep + 1; break
    if patience and best_state: model.load_state_dict(best_state)
    H["stop_epoch"] = stop_ep
    return H

# =====================================================================
# PART B - Optimizers x LR schedule
# =====================================================================
log("\n" + "=" * 70); log("PART B: Optimizers (momentum / adaptive) with constant vs scheduled LR"); log("=" * 70)
cfg = {"sgd": 0.05, "momentum": 0.02, "nesterov": 0.02, "rmsprop": 1e-3, "adam": 2e-3}
EP = 25
resB = {}
fig, axs = plt.subplots(1, 3, figsize=(16, 4.2))
for sched in [None, "cosine"]:
    for o, lr in cfg.items():
        t0 = time.time(); m = MLP()
        H = train(m, Xtr_big, ytr_big, o, lr, EP, sched=sched)
        te_loss, te_acc = evaluate(m, Xte, yte)
        key = f"{o}|{'constant' if sched is None else 'cosine'}"
        resB[key] = (H, te_acc)
        log(f"{o:9s} lr={lr:<6} {'constant' if sched is None else 'cosine  '}  final train loss={H['tr_loss'][-1]:.4f}  val acc={H['va_acc'][-1]:.4f}  test acc={te_acc:.4f}  ({time.time()-t0:.1f}s)")
        ax = axs[0] if sched is None else axs[1]
        ax.plot(H["tr_loss"], label=o)
for ax, t in zip(axs[:2], ["Training loss - constant LR", "Training loss - cosine schedule"]):
    ax.set_title(t); ax.set_xlabel("epoch"); ax.set_ylabel("loss"); ax.set_yscale("log"); ax.legend(); ax.grid(alpha=.3)
names = list(cfg); x = np.arange(len(names)); wd_ = 0.38
axs[2].bar(x - wd_/2, [resB[f"{n}|constant"][1] for n in names], wd_, label="constant")
axs[2].bar(x + wd_/2, [resB[f"{n}|cosine"][1] for n in names], wd_, label="cosine")
axs[2].set_xticks(x); axs[2].set_xticklabels(names); axs[2].set_ylim(0.75, 0.9); axs[2].set_title("Test accuracy"); axs[2].legend(); axs[2].grid(alpha=.3, axis="y")
plt.tight_layout(); plt.savefig(os.path.join(OUT, "B_optimizers.png"), dpi=130); plt.close()

# =====================================================================
# PART C - Overfitting
# =====================================================================
log("\n" + "=" * 70); log("PART C: Overfitting (large MLP on 600 training images)"); log("=" * 70)
big = lambda p=0.0: MLP((512, 512), p)
Hc = train(big(), Xtr_small, ytr_small, "adam", 1e-3, 60)
gap = Hc["tr_acc"][-1] - Hc["va_acc"][-1]
log(f"train acc={Hc['tr_acc'][-1]:.4f}  val acc={Hc['va_acc'][-1]:.4f}  gap={gap:.4f}")
log(f"min val loss={min(Hc['va_loss']):.4f} at epoch {int(np.argmin(Hc['va_loss']))+1}; final val loss={Hc['va_loss'][-1]:.4f}  (val loss rises while train loss -> 0 = overfitting)")
fig, axs = plt.subplots(1, 2, figsize=(11, 4))
axs[0].plot(Hc["tr_loss"], label="train"); axs[0].plot(Hc["va_loss"], label="val"); axs[0].set_title("C: Loss"); axs[0].set_xlabel("epoch")
axs[1].plot(Hc["tr_acc"], label="train"); axs[1].plot(Hc["va_acc"], label="val"); axs[1].set_title("C: Accuracy"); axs[1].set_xlabel("epoch")
for a in axs: a.legend(); a.grid(alpha=.3)
plt.tight_layout(); plt.savefig(os.path.join(OUT, "C_overfitting.png"), dpi=130); plt.close()

# =====================================================================
# PART D - Regularization
# =====================================================================
log("\n" + "=" * 70); log("PART D: Dropout, L2 and data augmentation (same overfit-prone setting)"); log("=" * 70)
settings = {
    "baseline":        dict(p=0.0, wd=0.0, aug=False),
    "dropout 0.3":     dict(p=0.3, wd=0.0, aug=False),
    "L2 (wd=1e-3)":    dict(p=0.0, wd=1e-3, aug=False),
    "augmentation":    dict(p=0.0, wd=0.0, aug=True),
    "all combined":    dict(p=0.3, wd=1e-4, aug=True),
}
resD = {}
for name, s in settings.items():
    m = big(s["p"]); H = train(m, Xtr_small, ytr_small, "adam", 1e-3, 60, wd=s["wd"], aug=s["aug"])
    _, ta = evaluate(m, Xte, yte); resD[name] = (H, ta)
    log(f"{name:15s} train acc={H['tr_acc'][-1]:.4f}  val acc={H['va_acc'][-1]:.4f}  val loss={H['va_loss'][-1]:.4f}  test acc={ta:.4f}  gap={H['tr_acc'][-1]-H['va_acc'][-1]:.4f}")
fig, axs = plt.subplots(1, 2, figsize=(12, 4))
for n, (H, _) in resD.items():
    axs[0].plot(H["va_loss"], label=n); axs[1].plot(H["va_acc"], label=n)
axs[0].set_title("D: Validation loss"); axs[1].set_title("D: Validation accuracy")
for a in axs: a.set_xlabel("epoch"); a.legend(); a.grid(alpha=.3)
plt.tight_layout(); plt.savefig(os.path.join(OUT, "D_regularization.png"), dpi=130); plt.close()

# =====================================================================
# PART E - Early stopping
# =====================================================================
log("\n" + "=" * 70); log("PART E: Early stopping (patience=5, restore best weights)"); log("=" * 70)
m = big(); He = train(m, Xtr_small, ytr_small, "adam", 1e-3, 100, patience=5)
_, ta_es = evaluate(m, Xte, yte)
_, ta_no = resD["baseline"][1], resD["baseline"][1]
log(f"stopped at epoch {He['stop_epoch']} (best epoch {int(np.argmin(He['va_loss']))+1}); test acc with early stopping={ta_es:.4f} vs no stopping (60 ep)={resD['baseline'][1]:.4f}")
plt.figure(figsize=(7, 4)); plt.plot(He["tr_loss"], label="train"); plt.plot(He["va_loss"], label="val")
bst = int(np.argmin(He["va_loss"])); plt.axvline(bst, color="r", ls="--", label=f"best epoch {bst+1}")
plt.title("E: Early stopping"); plt.xlabel("epoch"); plt.ylabel("loss"); plt.legend(); plt.grid(alpha=.3); plt.tight_layout()
plt.savefig(os.path.join(OUT, "E_early_stopping.png"), dpi=130); plt.close()

# =====================================================================
# PART F - Plain vs Residual MLP (same width/depth/optimizer/lr/seed/epochs)
# =====================================================================
log("\n" + "=" * 70); log("PART F: Plain deep MLP vs Residual MLP (9 linear layers, width 128, SGD)"); log("=" * 70)
resF = {}
for name, cls in [("Plain MLP", PlainDeep), ("Residual MLP", ResMLP)]:
    accs = []
    for seed in range(3):
        seed_all(seed); m = cls()
        H = train(m, Xtr_big, ytr_big, "sgd", 0.02, 25, seed=seed)
        accs.append(evaluate(m, Xte, yte)[1])
        if seed == 0: resF[name] = H
    log(f"{name:13s} params={sum(p.numel() for p in m.parameters()):,}  final train loss={resF[name]['tr_loss'][-1]:.4f}  test acc (3 seeds) mean={np.mean(accs):.4f} +/- {np.std(accs):.4f}")
fig, axs = plt.subplots(1, 2, figsize=(11, 4))
for n, H in resF.items(): axs[0].plot(H["tr_loss"], label=n); axs[1].plot(H["va_acc"], label=n)
axs[0].set_title("F: Training loss"); axs[1].set_title("F: Validation accuracy")
for a in axs: a.set_xlabel("epoch"); a.legend(); a.grid(alpha=.3)
plt.tight_layout(); plt.savefig(os.path.join(OUT, "F_plain_vs_residual.png"), dpi=130); plt.close()

log("\nDone. Figures saved in: " + OUT)
LOG.close()
