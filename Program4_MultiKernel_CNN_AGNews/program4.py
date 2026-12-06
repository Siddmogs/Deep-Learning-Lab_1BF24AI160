import os, re, time, random
from collections import Counter
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch, torch.nn as nn, torch.nn.functional as F
from datasets import load_dataset

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "outputs"); os.makedirs(OUT, exist_ok=True)
LOG = open(os.path.join(OUT, "results.txt"), "w", encoding="utf-8")
def log(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()

SEED = 0
torch.set_num_threads(os.cpu_count())
CLASSES = ["World", "Sports", "Business", "Sci/Tech"]
MAX_WORDS, MAX_CHARS, VOCAB, EMB, EPOCHS, BATCH = 48, 12, 30000, 100, 4, 256
ALPHABET = "abcdefghijklmnopqrstuvwxyz0123456789"
CH2I = {c: i + 2 for i, c in enumerate(ALPHABET)}
TOKEN = re.compile(r"[a-z0-9]+")

def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)

def tokenize(t):
    return TOKEN.findall(t.lower())[:MAX_WORDS]

def perturb(text, p, rng):
    out = []
    for w in text.split():
        if len(w) > 3 and rng.random() < p:
            i = rng.randrange(len(w)); op = rng.choice(["swap", "del", "sub", "ins"])
            c = rng.choice("abcdefghijklmnopqrstuvwxyz")
            if op == "swap" and i < len(w) - 1: w = w[:i] + w[i + 1] + w[i] + w[i + 2:]
            elif op == "del": w = w[:i] + w[i + 1:]
            elif op == "sub": w = w[:i] + c + w[i + 1:]
            else: w = w[:i] + c + w[i:]
        out.append(w)
    return " ".join(out)

def encode(texts, w2i):
    n = len(texts)
    W = np.zeros((n, MAX_WORDS), dtype=np.int64)
    C = np.zeros((n, MAX_WORDS, MAX_CHARS), dtype=np.int64)
    for r, t in enumerate(texts):
        for j, w in enumerate(tokenize(t)):
            W[r, j] = w2i.get(w, 1)
            for k, ch in enumerate(w[:MAX_CHARS]):
                C[r, j, k] = CH2I.get(ch, 1)
    return torch.from_numpy(W), torch.from_numpy(C)

class MeanEmbed(nn.Module):
    def __init__(self, V):
        super().__init__()
        self.emb = nn.Embedding(V, EMB, padding_idx=0); self.fc = nn.Linear(EMB, 4)
    def forward(self, w, c):
        m = (w > 0).float().unsqueeze(-1)
        return self.fc((self.emb(w) * m).sum(1) / m.sum(1).clamp(min=1))

class TextCNN(nn.Module):
    def __init__(self, V, kernels=(2, 3, 4, 5), filters=128, char_fusion=False, char_filters=48, drop=0.5):
        super().__init__()
        self.emb = nn.Embedding(V, EMB, padding_idx=0)
        self.char_fusion = char_fusion
        d = EMB
        if char_fusion:
            self.cemb = nn.Embedding(len(ALPHABET) + 2, 16, padding_idx=0)
            self.cconv = nn.Conv1d(16, char_filters, 3, padding=1)
            d += char_filters
        self.convs = nn.ModuleList([nn.Conv1d(d, filters, k, padding=k // 2) for k in kernels])
        self.drop = nn.Dropout(drop); self.fc = nn.Linear(filters * len(kernels), 4)
    def forward(self, w, c):
        x = self.emb(w)
        if self.char_fusion:
            B, L, K = c.shape
            ce = self.cemb(c.view(B * L, K)).transpose(1, 2)
            cf = F.relu(self.cconv(ce)).max(2).values.view(B, L, -1)
            x = torch.cat([x, cf], -1)
        x = x.transpose(1, 2)
        mask = (w > 0).unsqueeze(1)
        feats = []
        for conv in self.convs:
            h = F.relu(conv(x))[:, :, :w.size(1)]
            h = h.masked_fill(~mask, -1e9)
            feats.append(h.max(2).values)
        return self.fc(self.drop(torch.cat(feats, 1)))

def count(m): return sum(p.numel() for p in m.parameters())

@torch.no_grad()
def evaluate(m, W, C, y):
    m.eval(); preds = []
    for i in range(0, len(y), 1024):
        preds.append(m(W[i:i + 1024], C[i:i + 1024]).argmax(1))
    p = torch.cat(preds)
    return (p == y).float().mean().item(), p

def train(name, m, tr, va, seed=SEED):
    set_seed(seed)
    W, C, y = tr; opt = torch.optim.Adam(m.parameters(), lr=2e-3)
    hist = {"loss": [], "val": []}; t0 = time.time(); best, best_state = 0, None
    for ep in range(EPOCHS):
        m.train(); perm = torch.randperm(len(y)); tot = 0
        for i in range(0, len(y), BATCH):
            idx = perm[i:i + BATCH]
            loss = F.cross_entropy(m(W[idx], C[idx]), y[idx])
            opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item() * len(idx)
        acc, _ = evaluate(m, *va)
        hist["loss"].append(tot / len(y)); hist["val"].append(acc)
        if acc > best: best, best_state = acc, {k: v.clone() for k, v in m.state_dict().items()}
        log(f"  [{name}] epoch {ep + 1}/{EPOCHS} loss={tot / len(y):.4f} val_acc={acc:.4f} ({time.time() - t0:.0f}s)")
    m.load_state_dict(best_state)
    return hist, time.time() - t0

log("=" * 70); log("Program 4: Multi-kernel 1D CNN vs mean-pooled embedding on AG News"); log("=" * 70)
ds = load_dataset("fancyzhx/ag_news")
tr_text, tr_y = ds["train"]["text"], np.array(ds["train"]["label"])
te_text, te_y = ds["test"]["text"], np.array(ds["test"]["label"])
rs = np.random.RandomState(SEED); perm = rs.permutation(len(tr_text))
val_idx, tr_idx = perm[:6000], perm[6000:]
log(f"train={len(tr_idx)}  val={len(val_idx)}  test={len(te_text)}  classes={CLASSES}")

cnt = Counter(w for i in tr_idx for w in tokenize(tr_text[i]))
vocab = ["<pad>", "<unk>"] + [w for w, _ in cnt.most_common(VOCAB - 2)]
w2i = {w: i for i, w in enumerate(vocab)}
log(f"vocab size={len(vocab)}  max_words={MAX_WORDS}  max_chars/word={MAX_CHARS}")

trW, trC = encode([tr_text[i] for i in tr_idx], w2i); trY = torch.from_numpy(tr_y[tr_idx])
vaW, vaC = encode([tr_text[i] for i in val_idx], w2i); vaY = torch.from_numpy(tr_y[val_idx])
teW, teC = encode(te_text, w2i); teY = torch.from_numpy(te_y)

noise_levels = [0.0, 0.1, 0.2, 0.3, 0.4]
noisy = {}
for p in noise_levels:
    r = random.Random(123)
    nt = [perturb(t, p, r) for t in te_text] if p > 0 else te_text
    noisy[p] = encode(nt, w2i)
log("\nExample spelling corruption (p=0.3):")
r = random.Random(5); sample = te_text[0]
log("  clean :", sample[:110]); log("  noisy :", perturb(sample, 0.3, r)[:110])

V = len(vocab)
configs = [
    ("MeanEmbed (baseline)", lambda: MeanEmbed(V)),
    ("CNN k=3 only", lambda: TextCNN(V, kernels=(3,), filters=128)),
    ("CNN k=2,3,4,5", lambda: TextCNN(V)),
    ("CNN k=2,3,4,5 + char fusion", lambda: TextCNN(V, char_fusion=True)),
]
results, hists = {}, {}
for name, mk in configs:
    log("\n" + "-" * 70); m = mk(); log(f"{name}: parameters={count(m):,}")
    h, secs = train(name, m, (trW, trC, trY), (vaW, vaC, vaY))
    accs = {p: evaluate(m, *noisy[p][:2], teY)[0] for p in noise_levels}
    _, pred = evaluate(m, teW, teC, teY)
    results[name] = dict(params=count(m), secs=secs, accs=accs, pred=pred.numpy())
    hists[name] = h
    log(f"{name}: train_time={secs:.0f}s  " + "  ".join(f"noise{p:.1f}={a:.4f}" for p, a in accs.items()))

log("\n" + "=" * 70); log("Summary / Ablation (test accuracy on AG News, 7600 samples)"); log("=" * 70)
hdr = f"{'Model':32s}{'Params':>10s}{'Time(s)':>9s}" + "".join(f"{'noise '+str(p):>11s}" for p in noise_levels)
log(hdr); log("-" * len(hdr))
for n, r_ in results.items():
    log(f"{n:32s}{r_['params']:>10,d}{r_['secs']:>9.0f}" + "".join(f"{r_['accs'][p]:>11.4f}" for p in noise_levels))

b, k1, km, cf = [results[c[0]] for c in configs]
log("\nAblation reading:")
log(f"  Multi-kernel vs single kernel (clean)      : {100 * (km['accs'][0.0] - k1['accs'][0.0]):+.2f} pts")
log(f"  CNN vs mean-pooled baseline (clean)         : {100 * (km['accs'][0.0] - b['accs'][0.0]):+.2f} pts")
log(f"  Char fusion vs word-only CNN (clean)        : {100 * (cf['accs'][0.0] - km['accs'][0.0]):+.2f} pts")
for p in noise_levels[1:]:
    log(f"  Char fusion vs word-only CNN (noise {p:.1f})     : {100 * (cf['accs'][p] - km['accs'][p]):+.2f} pts")

fig, ax = plt.subplots(1, 2, figsize=(12, 4))
for n, h in hists.items():
    ax[0].plot(range(1, EPOCHS + 1), h["loss"], marker="o", label=n)
    ax[1].plot(range(1, EPOCHS + 1), h["val"], marker="o", label=n)
ax[0].set_title("Training loss"); ax[1].set_title("Validation accuracy")
for a in ax: a.set_xlabel("epoch"); a.grid(alpha=.3)
ax[1].legend(fontsize=8); plt.tight_layout(); plt.savefig(os.path.join(OUT, "A_training_curves.png"), dpi=130); plt.close()

plt.figure(figsize=(7, 4.5))
for n, r_ in results.items():
    plt.plot(noise_levels, [r_["accs"][p] for p in noise_levels], marker="o", label=n)
plt.xlabel("fraction of words with a spelling error"); plt.ylabel("test accuracy")
plt.title("Robustness to spelling errors"); plt.grid(alpha=.3); plt.legend(fontsize=8)
plt.tight_layout(); plt.savefig(os.path.join(OUT, "B_noise_robustness.png"), dpi=130); plt.close()

plt.figure(figsize=(7, 4))
names = list(results); xs = np.arange(len(names))
plt.bar(xs, [results[n]["accs"][0.0] for n in names], width=.4, label="clean")
plt.bar(xs + .4, [results[n]["accs"][0.3] for n in names], width=.4, label="30% noisy")
plt.xticks(xs + .2, [n.replace(" + ", "\n+ ").replace("(", "\n(") for n in names], fontsize=7)
lo = min(results[n]["accs"][0.3] for n in names) - .03
plt.ylim(lo, 1); plt.ylabel("test accuracy"); plt.title("Ablation"); plt.legend()
plt.tight_layout(); plt.savefig(os.path.join(OUT, "C_ablation.png"), dpi=130); plt.close()

fig, axs = plt.subplots(1, 2, figsize=(10, 4.2))
for a, n in zip(axs, ["CNN k=2,3,4,5", "CNN k=2,3,4,5 + char fusion"]):
    cm = np.zeros((4, 4), int)
    for t, p_ in zip(te_y, results[n]["pred"]): cm[t, p_] += 1
    a.imshow(cm, cmap="Blues"); a.set_title(n, fontsize=9)
    a.set_xticks(range(4)); a.set_xticklabels(CLASSES, rotation=30, fontsize=8)
    a.set_yticks(range(4)); a.set_yticklabels(CLASSES, fontsize=8)
    for i in range(4):
        for j in range(4): a.text(j, i, cm[i, j], ha="center", va="center", fontsize=8, color="red" if cm[i, j] > cm.max() / 2 else "black")
plt.tight_layout(); plt.savefig(os.path.join(OUT, "D_confusion_matrices.png"), dpi=130); plt.close()
log("\nFigures and log saved to", OUT)
