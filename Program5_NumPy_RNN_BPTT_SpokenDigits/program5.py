import os, time, glob, warnings
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import librosa

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "outputs"); os.makedirs(OUT, exist_ok=True)
LOG = open(os.path.join(OUT, "results.txt"), "w", encoding="utf-8")
def log(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()
rng = np.random.RandomState(0)

SR, N_MFCC, MAX_T, HIDDEN = 8000, 13, 60, 128
REC = glob.glob(os.path.join(HERE, "data", "free-spoken-digit-dataset-master", "recordings", "*.wav"))


class RNN:
    def __init__(self, D, H, C, seed=0, dtype=np.float64):
        r = np.random.RandomState(seed)
        q, _ = np.linalg.qr(r.randn(H, H))
        self.p = {
            "Wxh": (r.randn(D, H) * np.sqrt(1.0 / D)).astype(dtype),
            "Whh": (0.9 * q).astype(dtype),
            "bh": np.zeros(H, dtype),
            "Why": (r.randn(H, C) * np.sqrt(1.0 / H)).astype(dtype),
            "by": np.zeros(C, dtype),
        }

    def forward(self, X, lens):
        B, T, _ = X.shape; H = self.p["Whh"].shape[0]
        hs = np.zeros((B, T + 1, H), X.dtype)
        for t in range(T):
            hs[:, t + 1] = np.tanh(X[:, t] @ self.p["Wxh"] + hs[:, t] @ self.p["Whh"] + self.p["bh"])
        last = hs[np.arange(B), lens]
        logits = last @ self.p["Why"] + self.p["by"]
        return hs, logits

    def loss_and_grads(self, X, y, lens):
        B, T, _ = X.shape
        hs, logits = self.forward(X, lens)
        z = logits - logits.max(1, keepdims=True)
        P = np.exp(z); P /= P.sum(1, keepdims=True)
        loss = -np.log(P[np.arange(B), y] + 1e-12).mean()
        dl = P.copy(); dl[np.arange(B), y] -= 1; dl /= B
        g = {k: np.zeros_like(v) for k, v in self.p.items()}
        last = hs[np.arange(B), lens]
        g["Why"] = last.T @ dl; g["by"] = dl.sum(0)
        dh_inject = dl @ self.p["Why"].T
        dh = np.zeros_like(last)
        for t in range(T - 1, -1, -1):
            dh = dh + dh_inject * (lens == t + 1)[:, None]
            da = dh * (1 - hs[:, t + 1] ** 2)
            g["Wxh"] += X[:, t].T @ da
            g["Whh"] += hs[:, t].T @ da
            g["bh"] += da.sum(0)
            dh = da @ self.p["Whh"].T
        return loss, g, P

    def predict(self, X, lens):
        _, logits = self.forward(X, lens)
        return logits.argmax(1)


class Adam:
    def __init__(self, params, lr=3e-3, b1=0.9, b2=0.999):
        self.lr, self.b1, self.b2, self.t = lr, b1, b2, 0
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}
    def step(self, params, grads):
        self.t += 1
        for k in params:
            self.m[k] = self.b1 * self.m[k] + (1 - self.b1) * grads[k]
            self.v[k] = self.b2 * self.v[k] + (1 - self.b2) * grads[k] ** 2
            mh = self.m[k] / (1 - self.b1 ** self.t); vh = self.v[k] / (1 - self.b2 ** self.t)
            params[k] -= self.lr * mh / (np.sqrt(vh) + 1e-8)


def clip(grads, c):
    n = np.sqrt(sum((g ** 2).sum() for g in grads.values()))
    if n > c:
        for k in grads: grads[k] *= c / n
    return n


log("=" * 70); log("Program 5: NumPy RNN + BPTT, gradient check, hidden states, spoken digits"); log("=" * 70)

log("\nA. Gradient check (analytic BPTT vs centred finite differences)")
log("-" * 70)
Dg, Hg, Cg, Tg, Bg = 5, 7, 4, 6, 3
net = RNN(Dg, Hg, Cg, seed=1)
Xg = rng.randn(Bg, Tg, Dg); yg = rng.randint(0, Cg, Bg); lg = np.array([6, 4, 5])
_, grads, _ = net.loss_and_grads(Xg, yg, lg)
eps = 1e-5; worst = 0
log(f"{'param':6s}{'shape':>10s}{'max |analytic-numeric|':>26s}{'max rel. error':>18s}")
for k in net.p:
    num = np.zeros_like(net.p[k]); it = np.nditer(net.p[k], flags=["multi_index"])
    for _ in it:
        i = it.multi_index; old = net.p[k][i]
        net.p[k][i] = old + eps; lp = net.loss_and_grads(Xg, yg, lg)[0]
        net.p[k][i] = old - eps; lm = net.loss_and_grads(Xg, yg, lg)[0]
        net.p[k][i] = old; num[i] = (lp - lm) / (2 * eps)
    absd = np.abs(grads[k] - num).max()
    rel = (np.abs(grads[k] - num) / (np.abs(grads[k]) + np.abs(num) + 1e-12)).max()
    worst = max(worst, rel)
    log(f"{k:6s}{str(net.p[k].shape):>10s}{absd:>26.3e}{rel:>18.3e}")
log(f"\nWorst relative error = {worst:.2e}  ->  {'PASS' if worst < 1e-6 else 'FAIL'} (threshold 1e-6)")

log("\nB. Spoken digit data: Free Spoken Digit Dataset -> MFCC sequences")
log("-" * 70)
def mfcc_seq(path):
    y, _ = librosa.load(path, sr=SR)
    y, _ = librosa.effects.trim(y, top_db=30)
    m = librosa.feature.mfcc(y=y, sr=SR, n_mfcc=N_MFCC, n_fft=256, hop_length=160, n_mels=32)
    d = librosa.feature.delta(m, width=5) if m.shape[1] >= 5 else np.zeros_like(m)
    return np.vstack([m, d]).T

seqs, labels, speakers, idxs = [], [], [], []
for f in sorted(REC):
    name = os.path.basename(f)[:-4].split("_")
    seqs.append(mfcc_seq(f)); labels.append(int(name[0])); speakers.append(name[1]); idxs.append(int(name[2]))
labels, idxs = np.array(labels), np.array(idxs)
lens_all = np.array([min(len(s), MAX_T) for s in seqs])
log(f"clips={len(seqs)}  speakers={sorted(set(speakers))}  features/frame={seqs[0].shape[1]} (13 MFCC + 13 delta)")
log(f"frames per clip: min={lens_all.min()} mean={lens_all.mean():.1f} max={max(len(s) for s in seqs)} (truncated to {MAX_T})")

D = seqs[0].shape[1]
X = np.zeros((len(seqs), MAX_T, D))
for i, s in enumerate(seqs): X[i, :lens_all[i]] = s[:MAX_T]
test_mask = idxs < 5
tr_mean = X[~test_mask][np.arange(MAX_T)[None, :] < lens_all[~test_mask][:, None]].mean(0)
tr_std = X[~test_mask][np.arange(MAX_T)[None, :] < lens_all[~test_mask][:, None]].std(0) + 1e-8
valid = np.arange(MAX_T)[None, :] < lens_all[:, None]
X = np.where(valid[..., None], (X - tr_mean) / tr_std, 0.0)
Xtr, ytr, ltr = X[~test_mask], labels[~test_mask], lens_all[~test_mask]
Xte, yte, lte = X[test_mask], labels[test_mask], lens_all[test_mask]
log(f"train={len(ytr)}  test={len(yte)} (official split: recording index 0-4 held out)")

log("\nC. Training the NumPy RNN with BPTT (Adam, global-norm clipping=5)")
log("-" * 70)
net = RNN(D, HIDDEN, 10, seed=0)
nparams = sum(v.size for v in net.p.values())
log(f"hidden={HIDDEN}  parameters={nparams:,}")
opt = Adam(net.p, lr=3e-3)
EPOCHS, BS = 40, 64
hist = {"loss": [], "tr": [], "te": [], "gn": []}
untrained_states = net.forward(Xte[:1], lte[:1])[0]
t0 = time.time()
for ep in range(EPOCHS):
    perm = rng.permutation(len(ytr)); tot, gns = 0, []
    for i in range(0, len(ytr), BS):
        b = perm[i:i + BS]
        T_b = ltr[b].max()
        loss, g, _ = net.loss_and_grads(Xtr[b][:, :T_b], ytr[b], ltr[b])
        gns.append(clip(g, 5.0)); opt.step(net.p, g); tot += loss * len(b)
    tr_acc = (net.predict(Xtr, ltr) == ytr).mean(); te_acc = (net.predict(Xte, lte) == yte).mean()
    hist["loss"].append(tot / len(ytr)); hist["tr"].append(tr_acc); hist["te"].append(te_acc); hist["gn"].append(np.mean(gns))
    if ep % 4 == 3 or ep == 0:
        log(f"epoch {ep + 1:2d}/{EPOCHS} loss={tot / len(ytr):.4f} train_acc={tr_acc:.4f} test_acc={te_acc:.4f} mean_grad_norm={np.mean(gns):.3f} ({time.time() - t0:.0f}s)")
pred = net.predict(Xte, lte)
final = (pred == yte).mean()
log(f"\nFinal test accuracy = {final:.4f} ({int(final * len(yte))}/{len(yte)})")
cm = np.zeros((10, 10), int)
for t, p in zip(yte, pred): cm[t, p] += 1
log("Per-digit accuracy: " + "  ".join(f"{d}:{cm[d, d] / cm[d].sum():.2f}" for d in range(10)))

fig, ax = plt.subplots(1, 3, figsize=(15, 4))
ax[0].plot(hist["loss"]); ax[0].set_title("Training loss"); ax[0].set_xlabel("epoch")
ax[1].plot(hist["tr"], label="train"); ax[1].plot(hist["te"], label="test"); ax[1].set_title("Accuracy"); ax[1].legend(); ax[1].set_xlabel("epoch")
ax[2].plot(hist["gn"]); ax[2].set_title("Mean gradient norm (before clipping)"); ax[2].set_xlabel("epoch")
for a in ax: a.grid(alpha=.3)
plt.tight_layout(); plt.savefig(os.path.join(OUT, "A_training_curves.png"), dpi=130); plt.close()

plt.figure(figsize=(6, 5)); plt.imshow(cm, cmap="Blues")
for i in range(10):
    for j in range(10): plt.text(j, i, cm[i, j], ha="center", va="center", fontsize=7, color="red" if cm[i, j] > cm.max() / 2 else "black")
plt.xticks(range(10)); plt.yticks(range(10)); plt.xlabel("predicted"); plt.ylabel("true"); plt.title(f"Confusion matrix (test acc {final:.3f})")
plt.tight_layout(); plt.savefig(os.path.join(OUT, "B_confusion_matrix.png"), dpi=130); plt.close()

fig, ax = plt.subplots(2, 5, figsize=(16, 5))
for d in range(10):
    i = np.where((ytr == d))[0][0]
    ax[d // 5, d % 5].imshow(Xtr[i, :ltr[i]].T[:N_MFCC], aspect="auto", origin="lower", cmap="magma")
    ax[d // 5, d % 5].set_title(f"digit {d}")
fig.suptitle("Normalised MFCC sequences (13 coefficients x time)"); plt.tight_layout()
plt.savefig(os.path.join(OUT, "C_mfcc_examples.png"), dpi=130); plt.close()

log("\nD. Hidden-state evolution")
log("-" * 70)
picks = [np.where(yte == d)[0][0] for d in range(10)]
fig, ax = plt.subplots(2, 5, figsize=(17, 6))
for d, i in enumerate(picks):
    hs, _ = net.forward(Xte[i:i + 1], lte[i:i + 1])
    h = hs[0, 1:lte[i] + 1]
    im = ax[d // 5, d % 5].imshow(h.T, aspect="auto", cmap="coolwarm", vmin=-1, vmax=1)
    ax[d // 5, d % 5].set_title(f"digit {d} -> pred {pred[i]}"); ax[d // 5, d % 5].set_xlabel("time step"); ax[d // 5, d % 5].set_ylabel("hidden unit")
fig.colorbar(im, ax=ax, shrink=.6); fig.suptitle("Hidden state h_t (128 units) over time, trained RNN")
plt.savefig(os.path.join(OUT, "D_hidden_state_heatmaps.png"), dpi=120, bbox_inches="tight"); plt.close()

allh = []
for i in range(len(yte)):
    hs, _ = net.forward(Xte[i:i + 1], lte[i:i + 1]); allh.append(hs[0, 1:lte[i] + 1])
cat = np.vstack(allh); mu = cat.mean(0)
_, _, Vt = np.linalg.svd(cat - mu, full_matrices=False); pc = Vt[:2].T
cmap = plt.get_cmap("tab10")
plt.figure(figsize=(7, 6))
for i in range(len(yte)):
    if i % 3: continue
    z = (allh[i] - mu) @ pc
    plt.plot(z[:, 0], z[:, 1], color=cmap(yte[i]), alpha=.5, lw=1)
    plt.scatter(z[-1, 0], z[-1, 1], color=cmap(yte[i]), s=22, edgecolors="k", linewidths=.4)
for d in range(10): plt.plot([], [], color=cmap(d), label=str(d))
plt.legend(ncol=5, fontsize=8); plt.title("Hidden-state trajectories (PCA of h_t); dots = final state")
plt.xlabel("PC1"); plt.ylabel("PC2"); plt.grid(alpha=.3); plt.tight_layout()
plt.savefig(os.path.join(OUT, "E_hidden_state_pca.png"), dpi=130); plt.close()

fin = np.array([h[-1] for h in allh])
within = np.mean([np.linalg.norm(fin[yte == d] - fin[yte == d].mean(0), axis=1).mean() for d in range(10)])
cent = np.array([fin[yte == d].mean(0) for d in range(10)])
between = np.mean([np.linalg.norm(cent[a] - cent[b]) for a in range(10) for b in range(a + 1, 10)])
log(f"Final hidden states: mean within-class spread={within:.3f}, mean between-class centroid distance={between:.3f}")
unt = untrained_states[0, 1:lte[0] + 1]
log(f"Mean |h_t| of an untrained net={np.abs(unt).mean():.3f} vs trained net={np.abs(allh[0]).mean():.3f}")

hs, _ = net.forward(Xte[picks[3]:picks[3] + 1], lte[picks[3]:picks[3] + 1])
top = np.argsort(-hs[0, 1:lte[picks[3]] + 1].var(0))[:6]
plt.figure(figsize=(8, 4))
for u in top: plt.plot(hs[0, 1:lte[picks[3]] + 1, u], label=f"unit {u}")
plt.title("Six most active hidden units while processing digit '3'"); plt.xlabel("time step"); plt.ylabel("h_t"); plt.legend(ncol=3, fontsize=8); plt.grid(alpha=.3)
plt.tight_layout(); plt.savefig(os.path.join(OUT, "F_hidden_unit_traces.png"), dpi=130); plt.close()

log("\nFigures and log saved to", OUT)
