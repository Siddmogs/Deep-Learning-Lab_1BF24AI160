"""
Self Learning - Lab Program 2 (Continuous Evaluation)
-----------------------------------------------------
 A. Hugging Face Hub: browse dataset/model metadata, read a model card
 B. Load CIFAR-10 with the `datasets` library
 C. Convolution and max-pooling from scratch in NumPy (verified against PyTorch)
 D. Effect of kernel size, stride and padding
 E. Basic CNN for CIFAR-10 + a model card of our own
Outputs (figures, log, MODEL_CARD.md) go to ./outputs
"""
import os, time, itertools
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch, torch.nn as nn, torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "outputs"); os.makedirs(OUT, exist_ok=True)
LOG = open(os.path.join(OUT, "results.txt"), "w", encoding="utf-8")
def log(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()
np.random.seed(0); torch.manual_seed(0)

# =====================================================================
# A. Hugging Face Hub
# =====================================================================
log("=" * 70); log("A: Hugging Face Hub - datasets, models and model cards"); log("=" * 70)
log("The Hub hosts git-based repos of three kinds: models, datasets and Spaces.")
log("Each repo has a README.md; for models it is the *model card* (YAML metadata + description,")
log("intended use, training data, evaluation, limitations, bias).")
try:
    from huggingface_hub import HfApi, ModelCard
    api = HfApi()
    ds_info = api.dataset_info("uoft-cs/cifar10")
    log(f"\nDataset repo : {ds_info.id}  | downloads={ds_info.downloads}  likes={ds_info.likes}")
    log(f"  tags       : {[t for t in ds_info.tags if t.startswith(('task_categories','size_categories','license'))]}")
    log("\nTop 5 image-classification models trained on cifar10 (by downloads):")
    for m in api.list_models(filter="image-classification", search="cifar10", sort="downloads", limit=5):
        log(f"  - {m.id:55s} downloads={m.downloads}")
    card = ModelCard.load("microsoft/resnet-18")
    log("\nModel card of microsoft/resnet-18 -> YAML metadata: " + str(card.data.to_dict()))
    body = [l for l in card.text.splitlines() if l.strip()][:6]
    log("First lines of its card text:\n  " + "\n  ".join(body))
except Exception as e:
    log(f"(Hub metadata calls failed: {type(e).__name__}: {e})")

# =====================================================================
# B. Load CIFAR-10 with `datasets`
# =====================================================================
log("\n" + "=" * 70); log("B: Loading CIFAR-10 through datasets.load_dataset('uoft-cs/cifar10')"); log("=" * 70)
from datasets import load_dataset
ds = load_dataset("uoft-cs/cifar10", cache_dir=os.path.join(HERE, "data"))
log(str(ds)); log("Features: " + str(ds["train"].features))
classes = ds["train"].features["label"].names
log("Classes: " + ", ".join(classes))

def to_np(split, n=None, seed=0):
    d = ds[split]
    if n: d = d.shuffle(seed=seed).select(range(n))
    x = np.stack([np.asarray(im.convert("RGB")) for im in d["img"]]).astype(np.float32) / 255.
    return x, np.array(d["label"])
Xtr, ytr = to_np("train", 20000, 0)
Xte, yte = to_np("test", 5000, 1)
log(f"Using subset: train={Xtr.shape}, test={Xte.shape}")
fig, axs = plt.subplots(2, 8, figsize=(13, 3.6))
for a, i in zip(axs.ravel(), range(16)):
    a.imshow(Xtr[i]); a.set_title(classes[ytr[i]], fontsize=9); a.axis("off")
plt.suptitle("B: CIFAR-10 samples loaded from the Hub"); plt.tight_layout(); plt.savefig(os.path.join(OUT, "B_cifar10_samples.png"), dpi=130); plt.close()

# =====================================================================
# C. Convolution and max-pooling in NumPy
# =====================================================================
log("\n" + "=" * 70); log("C: Convolution and max-pooling from scratch (NumPy)"); log("=" * 70)

def conv2d(x, k, stride=1, padding=0):
    """x: (H,W) or (H,W,C); k: (kh,kw) or (kh,kw,C). Cross-correlation, as in deep learning."""
    if x.ndim == 2: x = x[..., None]; k = k[..., None]
    H, W, C = x.shape; kh, kw, _ = k.shape
    xp = np.pad(x, ((padding, padding), (padding, padding), (0, 0)))
    oh = (H + 2 * padding - kh) // stride + 1
    ow = (W + 2 * padding - kw) // stride + 1
    out = np.zeros((oh, ow))
    for i in range(oh):
        for j in range(ow):
            patch = xp[i * stride:i * stride + kh, j * stride:j * stride + kw, :]
            out[i, j] = np.sum(patch * k)
    return out

def maxpool2d(x, size=2, stride=2):
    H, W = x.shape
    oh, ow = (H - size) // stride + 1, (W - size) // stride + 1
    out = np.zeros((oh, ow))
    for i in range(oh):
        for j in range(ow):
            out[i, j] = x[i * stride:i * stride + size, j * stride:j * stride + size].max()
    return out

# verification against PyTorch
img = Xtr[0]                                   # 32x32x3
k3 = np.random.randn(3, 3, 3).astype(np.float32)
for s, p in [(1, 0), (1, 1), (2, 1), (3, 2)]:
    mine = conv2d(img, k3, s, p)
    ref = F.conv2d(torch.tensor(img).permute(2, 0, 1)[None], torch.tensor(k3).permute(2, 0, 1)[None], stride=s, padding=p)[0, 0].numpy()
    log(f"conv2d stride={s} pad={p}: out shape {mine.shape}, max |NumPy - PyTorch| = {np.abs(mine - ref).max():.2e}")
g = img.mean(2)
mp = maxpool2d(g, 2, 2); ref = F.max_pool2d(torch.tensor(g)[None, None], 2, 2)[0, 0].numpy()
log(f"maxpool2d 2x2/2: out shape {mp.shape}, max |NumPy - PyTorch| = {np.abs(mp - ref).max():.2e}")

# classic kernels on a grayscale image
sobel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32)
sobel_y = sobel_x.T
blur = np.ones((3, 3), dtype=np.float32) / 9
sharp = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float32)
big = Xtr[3].mean(2)
fig, axs = plt.subplots(2, 4, figsize=(13, 6.5))
panels = [("original", big), ("blur 3x3", conv2d(big, blur, 1, 1)), ("sharpen", conv2d(big, sharp, 1, 1)),
          ("Sobel-X (vertical edges)", conv2d(big, sobel_x, 1, 1)), ("Sobel-Y (horizontal edges)", conv2d(big, sobel_y, 1, 1))]
edge = np.hypot(panels[3][1], panels[4][1]); panels.append(("edge magnitude", edge))
panels.append(("edge -> maxpool 2x2", maxpool2d(edge, 2, 2))); panels.append(("edge -> maxpool 4x4/4", maxpool2d(edge, 4, 4)))
for a, (t, im) in zip(axs.ravel(), panels):
    a.imshow(im, cmap="gray"); a.set_title(f"{t}\n{im.shape}", fontsize=9); a.axis("off")
plt.suptitle("C: NumPy convolution and max-pooling"); plt.tight_layout(); plt.savefig(os.path.join(OUT, "C_numpy_conv_pool.png"), dpi=130); plt.close()

# =====================================================================
# D. Kernel size / stride / padding
# =====================================================================
log("\n" + "=" * 70); log("D: Kernel size, stride, padding  -  out = floor((N + 2P - K)/S) + 1"); log("=" * 70)
N = 32
log(f"{'K':>3} {'S':>3} {'P':>3} | output size (input {N}x{N})")
rows = []
for K, S, P in itertools.product([3, 5, 7], [1, 2], [0, 1, 2]):
    o = (N + 2 * P - K) // S + 1; rows.append((K, S, P, o))
    log(f"{K:>3} {S:>3} {P:>3} | {o}x{o}")
assert all(o == conv2d(np.zeros((N, N)), np.zeros((K, K)), S, P).shape[0] for K, S, P, o in rows)
log("(all sizes verified by running the NumPy conv2d)")
log("'same' padding for stride 1 requires P=(K-1)/2: K=3->1, K=5->2, K=7->3.")

g = Xtr[7].mean(2)
cfgs = [(3, 1, 0), (3, 1, 1), (3, 2, 1), (5, 1, 2), (7, 1, 3), (7, 2, 0)]
fig, axs = plt.subplots(1, 6, figsize=(16, 3.2))
k_edge = lambda K: np.outer(np.ones(K), np.linspace(-1, 1, K)).astype(np.float32)   # horizontal-gradient kernel
for a, (K, S, P) in zip(axs, cfgs):
    r = conv2d(g, k_edge(K), S, P); a.imshow(r, cmap="gray"); a.set_title(f"K={K} S={S} P={P}\n-> {r.shape[0]}x{r.shape[1]}", fontsize=9); a.axis("off")
plt.suptitle("D: same kernel family, different kernel size / stride / padding"); plt.tight_layout(); plt.savefig(os.path.join(OUT, "D_kernel_stride_padding.png"), dpi=130); plt.close()

# =====================================================================
# E. Basic CNN on CIFAR-10
# =====================================================================
log("\n" + "=" * 70); log("E: Basic CNN for CIFAR-10"); log("=" * 70)
mean = Xtr.mean((0, 1, 2)); std = Xtr.std((0, 1, 2))
prep = lambda x: torch.tensor((x - mean) / std).permute(0, 3, 1, 2).contiguous()
Xt, Yt, Xe, Ye = prep(Xtr), torch.tensor(ytr), prep(Xte), torch.tensor(yte)

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.c1 = nn.Conv2d(3, 32, 3, padding=1); self.c2 = nn.Conv2d(32, 64, 3, padding=1); self.c3 = nn.Conv2d(64, 128, 3, padding=1)
        self.pool = nn.MaxPool2d(2); self.fc1 = nn.Linear(128 * 4 * 4, 128); self.fc2 = nn.Linear(128, 10); self.drop = nn.Dropout(0.3)
    def forward(self, x):
        x = self.pool(F.relu(self.c1(x)))      # 32 -> 16
        x = self.pool(F.relu(self.c2(x)))      # 16 -> 8
        x = self.pool(F.relu(self.c3(x)))      # 8  -> 4
        return self.fc2(self.drop(F.relu(self.fc1(x.flatten(1)))))
model = CNN()
log(model); nparams = sum(p.numel() for p in model.parameters()); log(f"Trainable parameters: {nparams:,}")

opt = torch.optim.Adam(model.parameters(), 1e-3); EP = 12; bs = 128
H = {"tr_loss": [], "te_loss": [], "tr_acc": [], "te_acc": []}
t0 = time.time()
for ep in range(EP):
    model.train(); perm = torch.randperm(len(Xt)); tl = tc = 0
    for i in range(0, len(Xt), bs):
        b = perm[i:i + bs]; xb = Xt[b]
        if True:  # light augmentation: random horizontal flip
            fl = torch.rand(len(b)) < 0.5; xb = torch.where(fl.view(-1, 1, 1, 1), xb.flip(3), xb)
        opt.zero_grad(); out = model(xb); loss = F.cross_entropy(out, Yt[b]); loss.backward(); opt.step()
        tl += loss.item() * len(b); tc += (out.argmax(1) == Yt[b]).sum().item()
    model.eval()
    with torch.no_grad():
        oe = model(Xe); el = F.cross_entropy(oe, Ye).item(); ea = (oe.argmax(1) == Ye).float().mean().item()
    for k, v in zip(H, [tl / len(Xt), el, tc / len(Xt), ea]): H[k].append(v)
    log(f"epoch {ep+1:2d}/{EP}  train loss={H['tr_loss'][-1]:.4f} acc={H['tr_acc'][-1]:.4f} | test loss={el:.4f} acc={ea:.4f}  ({time.time()-t0:.0f}s)")

with torch.no_grad(): pred = model(Xe).argmax(1).numpy()
final_acc = (pred == yte).mean()
log(f"\nFinal test accuracy (5000 test images): {final_acc:.4f}")
log("Per-class accuracy:")
per = {}
for c in range(10):
    per[classes[c]] = (pred[yte == c] == c).mean(); log(f"  {classes[c]:11s} {per[classes[c]]:.3f}")

cm = np.zeros((10, 10), int)
for t, p in zip(yte, pred): cm[t, p] += 1
fig, axs = plt.subplots(1, 3, figsize=(18, 4.8))
axs[0].plot(H["tr_loss"], label="train"); axs[0].plot(H["te_loss"], label="test"); axs[0].set_title("E: Loss"); axs[0].set_xlabel("epoch")
axs[1].plot(H["tr_acc"], label="train"); axs[1].plot(H["te_acc"], label="test"); axs[1].set_title("E: Accuracy"); axs[1].set_xlabel("epoch")
for a in axs[:2]: a.legend(); a.grid(alpha=.3)
axs[2].imshow(cm, cmap="Blues"); axs[2].set_xticks(range(10)); axs[2].set_yticks(range(10))
axs[2].set_xticklabels(classes, rotation=60, fontsize=8); axs[2].set_yticklabels(classes, fontsize=8)
for i in range(10):
    for j in range(10): axs[2].text(j, i, cm[i, j], ha="center", va="center", fontsize=7, color="white" if cm[i, j] > cm.max() / 2 else "black")
axs[2].set_title("Confusion matrix (rows=true)"); axs[2].set_xlabel("predicted")
plt.tight_layout(); plt.savefig(os.path.join(OUT, "E_cnn_training.png"), dpi=130); plt.close()

# feature maps of first conv layer + filters
model.eval()
with torch.no_grad():
    fm = F.relu(model.c1(Xe[:1]))[0].numpy()
fig, axs = plt.subplots(2, 8, figsize=(14, 4))
for i, a in enumerate(axs[0]):
    w = model.c1.weight[i].detach().numpy().transpose(1, 2, 0); w = (w - w.min()) / (w.max() - w.min()); a.imshow(w); a.axis("off"); a.set_title(f"filter {i}", fontsize=8)
for i, a in enumerate(axs[1]): a.imshow(fm[i], cmap="viridis"); a.axis("off"); a.set_title(f"map {i}", fontsize=8)
plt.suptitle(f"E: first-layer filters and feature maps (test image: {classes[yte[0]]})"); plt.tight_layout()
plt.savefig(os.path.join(OUT, "E_filters_feature_maps.png"), dpi=130); plt.close()

# our own model card
card = f"""---
license: mit
datasets:
- uoft-cs/cifar10
metrics:
- accuracy
pipeline_tag: image-classification
tags:
- cnn
- cifar10
- pytorch
---

# Basic CIFAR-10 CNN (lab model card)

## Model description
Three conv blocks (Conv3x3 + ReLU + MaxPool2x2; 32/64/128 channels) followed by a 128-unit
fully connected layer with dropout 0.3 and a 10-way output. {nparams:,} trainable parameters.

## Intended use
Educational demonstration of convolution, pooling and CNN training. Not for production use.

## Training data
20,000-image random subset of the CIFAR-10 training split loaded from the Hugging Face Hub
(`uoft-cs/cifar10`); per-channel mean/std normalisation; random horizontal flip.

## Training procedure
Adam (lr 1e-3), batch size 128, {EP} epochs, CPU.

## Evaluation
Accuracy on a 5,000-image random subset of the CIFAR-10 test split: **{final_acc:.4f}**.

| class | accuracy |
|---|---|
""" + "\n".join(f"| {k} | {v:.3f} |" for k, v in per.items()) + """

## Limitations and bias
32x32 low-resolution images of ten object classes only; trained on a subset for few epochs, so
accuracy is well below state of the art. Cat/dog and deer/horse are most often confused. The model
should not be used on data far from the CIFAR-10 distribution.
"""
open(os.path.join(OUT, "MODEL_CARD.md"), "w", encoding="utf-8").write(card)
log("\nModel card written to outputs/MODEL_CARD.md\nDone.")
LOG.close()
