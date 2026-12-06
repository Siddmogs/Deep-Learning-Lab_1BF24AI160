import os, re, time, random
from collections import Counter
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch, torch.nn as nn, torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "outputs"); os.makedirs(OUT, exist_ok=True)
LOG = open(os.path.join(OUT, "results.txt"), "w", encoding="utf-8")
def log(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()
torch.set_num_threads(os.cpu_count())

def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)

def count(m): return sum(p.numel() for p in m.parameters())

log("=" * 70); log("Program 6: SimpleRNN vs LSTM vs GRU; gradients; sentiment with masking"); log("=" * 70)

N_SYM, NOISE = 5, 3
def memory_batch(B, T, g):
    x = torch.randn(B, T, N_SYM + NOISE, generator=g) * 0.5
    x[:, :, :N_SYM] = 0
    y = torch.randint(0, N_SYM, (B,), generator=g)
    x[torch.arange(B), 0, y] = 1.0
    return x, y

class MemNet(nn.Module):
    def __init__(self, kind, H=64, nonlin="tanh"):
        super().__init__()
        d = N_SYM + NOISE
        self.rnn = {"SimpleRNN": lambda: nn.RNN(d, H, batch_first=True, nonlinearity=nonlin),
                    "LSTM": lambda: nn.LSTM(d, H, batch_first=True),
                    "GRU": lambda: nn.GRU(d, H, batch_first=True)}[kind]()
        if kind == "LSTM":
            for n, p in self.rnn.named_parameters():
                if "bias_ih" in n: p.data[H:2 * H] = 1.0
        self.fc = nn.Linear(H, N_SYM)
    def forward(self, x, keep=False):
        out, _ = self.rnn(x)
        if keep: out.retain_grad()
        return self.fc(out[:, -1]), out

log("\nA. Synthetic memory task: recall the first symbol after T distractor steps")
log("-" * 70)
log(f"chance accuracy = {1 / N_SYM:.2f}; 2500 Adam steps (lr 1e-2), batch 32, hidden 64, grad-clip 5")
Ts = [10, 30, 60, 100]; kinds = ["SimpleRNN", "LSTM", "GRU"]
mem_acc, mem_curves, mem_time = {}, {}, {}
for T in Ts:
    for kind in kinds:
        set_seed(0); g = torch.Generator().manual_seed(0)
        m = MemNet(kind); opt = torch.optim.Adam(m.parameters(), lr=1e-2)
        t0 = time.time(); curve = []
        for step in range(2500):
            x, y = memory_batch(32, T, g)
            logits, _ = m(x); loss = F.cross_entropy(logits, y)
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 5.0); opt.step()
            if step % 25 == 0: curve.append(loss.item())
        gt = torch.Generator().manual_seed(999); x, y = memory_batch(2000, T, gt)
        with torch.no_grad(): acc = (m(x)[0].argmax(1) == y).float().mean().item()
        mem_acc[(kind, T)] = acc; mem_curves[(kind, T)] = curve; mem_time[(kind, T)] = time.time() - t0
        log(f"  T={T:3d} {kind:10s} params={count(m):6,d} final_loss={np.mean(curve[-4:]):.3f} test_acc={acc:.3f} ({mem_time[(kind, T)]:.0f}s)")

log(f"\n{'Accuracy':12s}" + "".join(f"{'T=' + str(T):>9s}" for T in Ts))
for kind in kinds: log(f"{kind:12s}" + "".join(f"{mem_acc[(kind, T)]:>9.3f}" for T in Ts))

fig, ax = plt.subplots(1, 2, figsize=(13, 4))
for kind in kinds: ax[0].plot(Ts, [mem_acc[(kind, T)] for T in Ts], marker="o", label=kind)
ax[0].axhline(1 / N_SYM, color="gray", ls="--", label="chance"); ax[0].set_xlabel("sequence length T"); ax[0].set_ylabel("accuracy")
ax[0].set_title("Memory task accuracy vs delay"); ax[0].legend(); ax[0].grid(alpha=.3)
for kind in kinds: ax[1].plot(np.arange(len(mem_curves[(kind, 60)])) * 25, mem_curves[(kind, 60)], label=kind)
ax[1].set_title("Training loss, T=60"); ax[1].set_xlabel("step"); ax[1].legend(); ax[1].grid(alpha=.3)
plt.tight_layout(); plt.savefig(os.path.join(OUT, "A_memory_task.png"), dpi=130); plt.close()

log("\nB. Vanishing / exploding gradients: ||dL/dh_t|| back through time (T=100, at initialisation)")
log("-" * 70)
def grad_profile(kind, scale=None, nonlin="tanh", T=100):
    set_seed(1); H, d = 64, N_SYM + NOISE
    cell = {"SimpleRNN": lambda: nn.RNNCell(d, H, nonlinearity=nonlin), "LSTM": lambda: nn.LSTMCell(d, H), "GRU": lambda: nn.GRUCell(d, H)}[kind]().double()
    if scale is not None:
        q, _ = torch.linalg.qr(torch.randn(H, H, dtype=torch.float64)); cell.weight_hh.data = scale * q
    g = torch.Generator().manual_seed(3); x, y = memory_batch(128, T, g); x = x.double()
    h = torch.zeros(128, H, dtype=torch.float64); c = torch.zeros_like(h); hs = []
    for t in range(T):
        if kind == "LSTM": h, c = cell(x[:, t], (h, c))
        else: h = cell(x[:, t], h)
        h.retain_grad(); hs.append(h)
    F.cross_entropy(nn.Linear(H, N_SYM).double()(h), y).backward()
    return torch.stack([a.grad.norm(dim=1).mean() for a in hs]).numpy()

profiles = {}
for s in [0.5, 1.0, 1.5, 3.0]: profiles[f"SimpleRNN tanh, rho(Whh)={s}"] = grad_profile("SimpleRNN", s)
profiles["SimpleRNN relu, rho(Whh)=2.0"] = grad_profile("SimpleRNN", 2.0, "relu")
profiles["LSTM (default init)"] = grad_profile("LSTM"); profiles["GRU (default init)"] = grad_profile("GRU")
log(f"{'model':36s}{'|g| at t=T':>13s}{'|g| at t=0':>13s}{'ratio t0/tT':>14s}")
for n, p in profiles.items(): log(f"{n:36s}{p[-1]:>13.3e}{p[0]:>13.3e}{p[0] / (p[-1] + 1e-30):>14.3e}")
plt.figure(figsize=(8, 5))
for n, p in profiles.items(): plt.semilogy(np.maximum(p, 1e-300) / p[-1], label=n)
plt.xlabel("time step t"); plt.ylabel("||dL/dh_t|| / ||dL/dh_T||"); plt.title("Gradient flow back to early time steps")
plt.legend(fontsize=8); plt.grid(alpha=.3, which="both"); plt.tight_layout(); plt.savefig(os.path.join(OUT, "B_gradient_flow.png"), dpi=130); plt.close()

log("\nC. Gradient clipping on an exploding-gradient RNN (ReLU, rho(Whh)=2.0, T=40, SGD lr=0.05)")
log("-" * 70)
def run_clip(clipv, steps=400):
    set_seed(2); m = MemNet("SimpleRNN", nonlin="relu")
    for name, p in m.rnn.named_parameters():
        if "weight_hh" in name:
            q, _ = torch.linalg.qr(torch.randn(p.shape[0], p.shape[0])); p.data = 2.0 * q
    opt = torch.optim.SGD(m.parameters(), lr=0.05); g = torch.Generator().manual_seed(0)
    losses, norms = [], []
    for s in range(steps):
        x, y = memory_batch(64, 40, g); loss = F.cross_entropy(m(x)[0], y)
        opt.zero_grad(); loss.backward()
        n = torch.sqrt(sum((p.grad ** 2).sum() for p in m.parameters())).item()
        if clipv: nn.utils.clip_grad_norm_(m.parameters(), clipv)
        if not np.isfinite(n):
            losses.append(float("nan")); norms.append(float("nan")); break
        opt.step(); losses.append(loss.item()); norms.append(n)
    return np.array(losses), np.array(norms)
res_clip = {"no clipping": run_clip(None), "clip norm=1.0": run_clip(1.0), "clip norm=5.0": run_clip(5.0)}
for n, (l, g_) in res_clip.items():
    fin = l[np.isfinite(l)]
    log(f"  {n:15s}: steps run={len(l)}  max grad-norm={np.nanmax(g_):.3e}  last finite loss={fin[-1] if len(fin) else float('nan'):.4g}  diverged={'yes' if not np.isfinite(l[-1]) or np.nanmax(g_) > 1e6 else 'no'}")
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
for n, (l, g_) in res_clip.items():
    ax[0].plot(g_, label=n); ax[1].plot(l, label=n)
ax[0].set_yscale("log"); ax[0].set_title("Gradient norm (pre-clipping)"); ax[1].set_title("Training loss"); ax[1].set_ylim(0, 5)
for a in ax: a.set_xlabel("step"); a.legend(); a.grid(alpha=.3)
plt.tight_layout(); plt.savefig(os.path.join(OUT, "C_gradient_clipping.png"), dpi=130); plt.close()

log("\nD. Sentiment classification (IMDB): stacked / bidirectional recurrent layers with masking")
log("-" * 70)
from datasets import load_dataset
ds = load_dataset("stanfordnlp/imdb")
TOK = re.compile(r"[a-z0-9']+|[!?]")
MAXLEN, VOCAB, EMB, HID, NTR, NTE, EPOCHS = 200, 20000, 64, 64, 12000, 5000, 3
rs = np.random.RandomState(0)
tri = rs.permutation(len(ds["train"]))[:NTR]; tei = rs.permutation(len(ds["test"]))[:NTE]
tr_t = [ds["train"][int(i)]["text"] for i in tri]; tr_y = np.array([ds["train"][int(i)]["label"] for i in tri])
te_t = [ds["test"][int(i)]["text"] for i in tei]; te_y = np.array([ds["test"][int(i)]["label"] for i in tei])
tk = lambda t: TOK.findall(re.sub(r"<[^>]+>", " ", t.lower()))[:MAXLEN]
cnt = Counter(w for t in tr_t for w in tk(t))
w2i = {w: i + 2 for i, (w, _) in enumerate(cnt.most_common(VOCAB - 2))}
def enc(texts):
    X = np.zeros((len(texts), MAXLEN), dtype=np.int64); L = np.zeros(len(texts), dtype=np.int64)
    for i, t in enumerate(texts):
        ids = [w2i.get(w, 1) for w in tk(t)] or [1]
        X[i, :len(ids)] = ids; L[i] = len(ids)
    return torch.from_numpy(X), torch.from_numpy(L)
trX, trL = enc(tr_t); teX, teL = enc(te_t); trY, teY = torch.from_numpy(tr_y), torch.from_numpy(te_y)
log(f"train={NTR} test={NTE} vocab={VOCAB} max_len={MAXLEN}  mean length={trL.float().mean():.0f}  padded fraction={(trX == 0).float().mean():.2f}")

class Sentiment(nn.Module):
    def __init__(self, kind, layers=1, bi=False, mask=True):
        super().__init__()
        self.emb = nn.Embedding(VOCAB, EMB, padding_idx=0); self.mask, self.bi = mask, bi
        cls = {"SimpleRNN": nn.RNN, "LSTM": nn.LSTM, "GRU": nn.GRU}[kind]
        kw = dict(batch_first=True, num_layers=layers, bidirectional=bi)
        if layers > 1: kw["dropout"] = 0.2
        self.rnn = cls(EMB, HID, **kw); self.fc = nn.Linear(HID * (2 if bi else 1), 2); self.kind = kind
    def forward(self, x, L):
        e = self.emb(x)
        if self.mask:
            _, h = self.rnn(pack_padded_sequence(e, L.cpu(), batch_first=True, enforce_sorted=False))
            h = h[0] if self.kind == "LSTM" else h
            feat = torch.cat([h[-2], h[-1]], 1) if self.bi else h[-1]
        else:
            out, _ = self.rnn(e)
            feat = torch.cat([out[:, -1, :HID], out[:, 0, HID:]], 1) if self.bi else out[:, -1]
        return self.fc(feat)

def run_sent(name, m, seed=0):
    set_seed(seed); opt = torch.optim.Adam(m.parameters(), lr=2e-3); t0 = time.time(); accs = []
    for ep in range(EPOCHS):
        m.train(); perm = torch.randperm(NTR)
        for i in range(0, NTR, 64):
            b = perm[i:i + 64]; loss = F.cross_entropy(m(trX[b], trL[b]), trY[b])
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 5.0); opt.step()
        m.eval()
        with torch.no_grad(): acc = np.mean([(m(teX[i:i + 500], teL[i:i + 500]).argmax(1) == teY[i:i + 500]).float().mean().item() for i in range(0, NTE, 500)])
        accs.append(acc)
    secs = time.time() - t0
    log(f"  {name:34s} params={count(m):>8,d} acc/epoch={[round(a, 3) for a in accs]} time={secs:.0f}s")
    return dict(params=count(m), accs=accs, secs=secs)

configs = [
    ("SimpleRNN 1-layer (masked)", lambda: Sentiment("SimpleRNN")),
    ("LSTM 1-layer (masked)", lambda: Sentiment("LSTM")),
    ("GRU 1-layer (masked)", lambda: Sentiment("GRU")),
    ("LSTM 2-layer stacked (masked)", lambda: Sentiment("LSTM", layers=2)),
    ("GRU 2-layer stacked (masked)", lambda: Sentiment("GRU", layers=2)),
    ("BiLSTM 1-layer (masked)", lambda: Sentiment("LSTM", bi=True)),
    ("BiGRU 1-layer (masked)", lambda: Sentiment("GRU", bi=True)),
    ("BiLSTM 2-layer (masked)", lambda: Sentiment("LSTM", layers=2, bi=True)),
    ("BiLSTM 1-layer (NO masking)", lambda: Sentiment("LSTM", bi=True, mask=False)),
    ("LSTM 1-layer (NO masking)", lambda: Sentiment("LSTM", mask=False)),
]
sent = {}
for n, mk in configs: sent[n] = run_sent(n, mk())

log("\nSummary")
hdr = f"{'Model':34s}{'Params':>10s}{'Time(s)':>9s}{'Final acc':>11s}{'Best acc':>10s}"
log(hdr); log("-" * len(hdr))
for n, r in sent.items(): log(f"{n:34s}{r['params']:>10,d}{r['secs']:>9.0f}{r['accs'][-1]:>11.4f}{max(r['accs']):>10.4f}")
log("\nMasking effect:")
log(f"  LSTM  : masked {sent['LSTM 1-layer (masked)']['accs'][-1]:.4f} vs unmasked {sent['LSTM 1-layer (NO masking)']['accs'][-1]:.4f}")
log(f"  BiLSTM: masked {sent['BiLSTM 1-layer (masked)']['accs'][-1]:.4f} vs unmasked {sent['BiLSTM 1-layer (NO masking)']['accs'][-1]:.4f}")

names = list(sent); xs = np.arange(len(names))
fig, ax = plt.subplots(1, 3, figsize=(17, 5))
ax[0].barh(xs, [sent[n]["accs"][-1] for n in names], color="tab:blue"); ax[0].set_xlim(0.45, 0.95); ax[0].set_title("Test accuracy")
ax[1].barh(xs, [sent[n]["params"] / 1e3 for n in names], color="tab:green"); ax[1].set_title("Recurrent+head parameters (K, embedding incl.)")
ax[2].barh(xs, [sent[n]["secs"] for n in names], color="tab:orange"); ax[2].set_title("Training time (s)")
for a in ax: a.set_yticks(xs); a.invert_yaxis()
ax[0].set_yticklabels(names, fontsize=8); ax[1].set_yticklabels([]); ax[2].set_yticklabels([])
plt.tight_layout(); plt.savefig(os.path.join(OUT, "D_sentiment_comparison.png"), dpi=130); plt.close()

plt.figure(figsize=(8, 5))
for n in names: plt.plot(range(1, EPOCHS + 1), sent[n]["accs"], marker="o", label=n)
plt.xlabel("epoch"); plt.ylabel("test accuracy"); plt.legend(fontsize=7); plt.grid(alpha=.3); plt.title("Sentiment accuracy per epoch")
plt.tight_layout(); plt.savefig(os.path.join(OUT, "E_sentiment_curves.png"), dpi=130); plt.close()
log("\nFigures and log saved to", OUT)
