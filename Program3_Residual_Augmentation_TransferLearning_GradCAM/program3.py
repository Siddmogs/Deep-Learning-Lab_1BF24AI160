import os, copy, time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch, torch.nn as nn, torch.nn.functional as F
from torchvision import datasets, models

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "outputs")
os.makedirs(OUT, exist_ok=True)
LOG = open(os.path.join(OUT, "results.txt"), "w", encoding="utf-8")
CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
MEAN = torch.tensor([0.4914, 0.4822, 0.4465]).view(1, 3, 1, 1)
STD = torch.tensor([0.2470, 0.2435, 0.2616]).view(1, 3, 1, 1)
IMNET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMNET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.write(s + "\n")
    LOG.flush()


def seed_all(s=0):
    np.random.seed(s)
    torch.manual_seed(s)


def load_subset(n_train, n_test, seed=0):
    root = os.path.join(HERE, "data")
    tr = datasets.CIFAR10(root, train=True, download=True)
    te = datasets.CIFAR10(root, train=False, download=True)
    rng = np.random.RandomState(seed)

    def pick(ds, n):
        per = n // 10
        y = np.array(ds.targets)
        idx = np.concatenate([rng.choice(np.where(y == c)[0], per, replace=False) for c in range(10)])
        rng.shuffle(idx)
        x = torch.from_numpy(ds.data[idx]).permute(0, 3, 1, 2).float() / 255.0
        return x, torch.from_numpy(y[idx]).long()

    xtr, ytr = pick(tr, n_train)
    xte, yte = pick(te, n_test)
    return xtr, ytr, xte, yte


def augment(x):
    n = x.size(0)
    flip = torch.rand(n) < 0.5
    x = torch.where(flip.view(-1, 1, 1, 1), x.flip(3), x)
    pad = F.pad(x, (4, 4, 4, 4), mode="reflect")
    out = torch.empty_like(x)
    ox = torch.randint(0, 9, (n,))
    oy = torch.randint(0, 9, (n,))
    for i in range(n):
        out[i] = pad[i, :, oy[i]:oy[i] + x.size(2), ox[i]:ox[i] + x.size(3)]
    jitter = 1 + 0.2 * (torch.rand(n, 1, 1, 1) - 0.5)
    return (out * jitter).clamp(0, 1)


def evaluate(model, x, y, prep, bs=250):
    model.eval()
    correct, loss = 0, 0.0
    with torch.no_grad():
        for i in range(0, len(x), bs):
            out = model(prep(x[i:i + bs]))
            loss += F.cross_entropy(out, y[i:i + bs], reduction="sum").item()
            correct += (out.argmax(1) == y[i:i + bs]).sum().item()
    return loss / len(x), correct / len(x)


def train(model, xtr, ytr, xte, yte, prep, epochs, lr, bs=64, aug=False, wd=5e-4, params=None, train_mode=None, tag=""):
    params = list(model.parameters()) if params is None else params
    opt = torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=wd, nesterov=True)
    steps = epochs * ((len(xtr) + bs - 1) // bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)
    hist = {"train_loss": [], "train_acc": [], "test_loss": [], "test_acc": []}
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        if train_mode is not None:
            train_mode(model)
        perm = torch.randperm(len(xtr))
        tl, tc = 0.0, 0
        for i in range(0, len(xtr), bs):
            idx = perm[i:i + bs]
            xb, yb = xtr[idx], ytr[idx]
            if aug:
                xb = augment(xb)
            out = model(prep(xb))
            loss = F.cross_entropy(out, yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tl += loss.item() * len(idx)
            tc += (out.argmax(1) == yb).sum().item()
        te_l, te_a = evaluate(model, xte, yte, prep)
        hist["train_loss"].append(tl / len(xtr))
        hist["train_acc"].append(tc / len(xtr))
        hist["test_loss"].append(te_l)
        hist["test_acc"].append(te_a)
        log(f"[{tag}] ep {ep + 1:2d}/{epochs} train_loss {tl / len(xtr):.4f} train_acc {tc / len(xtr):.4f} test_loss {te_l:.4f} test_acc {te_a:.4f}")
    hist["time"] = time.time() - t0
    return hist


def count_params(m):
    return sum(p.numel() for p in m.parameters())


def cifar_prep(x):
    return (x - MEAN) / STD


class Block(nn.Module):
    def __init__(self, cin, cout, stride, residual, bn):
        super().__init__()
        self.residual = residual
        self.c1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=not bn)
        self.b1 = nn.BatchNorm2d(cout) if bn else nn.Identity()
        self.c2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=not bn)
        self.b2 = nn.BatchNorm2d(cout) if bn else nn.Identity()
        if residual and (stride != 1 or cin != cout):
            self.short = nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=not bn), nn.BatchNorm2d(cout) if bn else nn.Identity())
        else:
            self.short = nn.Identity()

    def forward(self, x):
        out = F.relu(self.b1(self.c1(x)))
        out = self.b2(self.c2(out))
        if self.residual:
            out = out + self.short(x)
        return F.relu(out)


class SmallNet(nn.Module):
    def __init__(self, residual=True, bn=True, widths=(16, 32, 64), blocks_per_stage=3):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, widths[0], 3, 1, 1, bias=not bn), nn.BatchNorm2d(widths[0]) if bn else nn.Identity(), nn.ReLU())
        layers, cin = [], widths[0]
        for i, w in enumerate(widths):
            for j in range(blocks_per_stage):
                layers.append(Block(cin, w, 2 if (j == 0 and i > 0) else 1, residual, bn))
                cin = w
        self.layers = nn.Sequential(*layers)
        self.fc = nn.Linear(cin, 10)

    def forward(self, x):
        x = self.stem(x)
        x = self.layers(x)
        return self.fc(F.adaptive_avg_pool2d(x, 1).flatten(1))


def plot_curves(hists, title, fname):
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.4))
    for name, h in hists.items():
        ep = range(1, len(h["train_loss"]) + 1)
        ax[0].plot(ep, h["train_loss"], label=name)
        ax[1].plot(ep, h["test_loss"], label=name)
        ax[2].plot(ep, h["test_acc"], label=name)
    for a, t in zip(ax, ["Train loss", "Test loss", "Test accuracy"]):
        a.set_title(t)
        a.set_xlabel("epoch")
        a.grid(alpha=0.3)
    ax[0].legend(fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, fname), dpi=130)
    plt.close(fig)


def grad_norm_per_stage(model, x, y):
    model.train()
    model.zero_grad()
    F.cross_entropy(model(cifar_prep(x)), y).backward()
    g = [model.stem[0].weight.grad.norm().item()]
    for b in model.layers:
        g.append(b.c1.weight.grad.norm().item())
    return g


seed_all(0)
torch.set_num_threads(max(1, os.cpu_count() or 1))

log("=" * 70)
log("PART A: Plain CNN vs Residual CNN, Batch Normalization, Data Augmentation")
log("=" * 70)
xtr, ytr, xte, yte = load_subset(5000, 2000)
log(f"CIFAR-10 subset: train {tuple(xtr.shape)}  test {tuple(xte.shape)}")
EP_A = 12
runs = {
    "plain  | BN | no-aug": dict(residual=False, bn=True, aug=False),
    "resnet | BN | no-aug": dict(residual=True, bn=True, aug=False),
    "resnet | no-BN | no-aug": dict(residual=True, bn=False, aug=False),
    "plain  | no-BN | no-aug": dict(residual=False, bn=False, aug=False),
    "resnet | BN | aug": dict(residual=True, bn=True, aug=True),
    "plain  | BN | aug": dict(residual=False, bn=True, aug=True),
}
hists, models_a = {}, {}
for name, cfg in runs.items():
    seed_all(0)
    m = SmallNet(residual=cfg["residual"], bn=cfg["bn"])
    lr = 0.05 if cfg["bn"] else 0.01
    log(f"\n--- {name}   params={count_params(m):,} lr={lr}")
    hists[name] = train(m, xtr, ytr, xte, yte, cifar_prep, EP_A, lr, aug=cfg["aug"], tag=name)
    models_a[name] = m

log("\nSummary Part A")
log(f"{'config':28s} {'params':>9s} {'final train acc':>16s} {'final test acc':>15s} {'gap':>7s} {'time(s)':>8s}")
for name, h in hists.items():
    pc = count_params(models_a[name])
    log(f"{name:28s} {pc:9,d} {h['train_acc'][-1]:16.4f} {h['test_acc'][-1]:15.4f} {h['train_acc'][-1] - h['test_acc'][-1]:7.4f} {h['time']:8.1f}")

plot_curves({k: hists[k] for k in ["plain  | BN | no-aug", "resnet | BN | no-aug", "plain  | no-BN | no-aug", "resnet | no-BN | no-aug"]},
            "A1: Plain vs Residual CNN, with and without Batch Normalization", "A1_plain_vs_residual_bn.png")
plot_curves({k: hists[k] for k in ["plain  | BN | no-aug", "plain  | BN | aug", "resnet | BN | no-aug", "resnet | BN | aug"]},
            "A2: Effect of data augmentation (flip + crop + brightness)", "A2_augmentation.png")

fig, ax = plt.subplots(1, 2, figsize=(13, 4.4))
xb, yb = xtr[:128], ytr[:128]
for name in ["plain  | BN | no-aug", "resnet | BN | no-aug", "plain  | no-BN | no-aug", "resnet | no-BN | no-aug"]:
    seed_all(1)
    m = SmallNet(residual="resnet" in name, bn="| BN" in name)
    g = grad_norm_per_stage(m, xb, yb)
    ax[0].semilogy(g, marker="o", label=name)
    log(f"gradient norm at init [{name}]: first={g[0]:.3e} last={g[-1]:.3e} ratio first/last={g[0] / g[-1]:.3e}")
ax[0].set_title("Gradient norm per layer at initialisation (layer 0 = stem)")
ax[0].set_xlabel("layer index")
ax[0].set_ylabel("||grad||")
ax[0].legend(fontsize=8)
ax[0].grid(alpha=0.3)
aug_x = augment(xtr[:8])
strip = torch.cat([torch.cat(list(xtr[:8]), 2), torch.cat(list(aug_x), 2)], 1)
ax[1].imshow(strip.permute(1, 2, 0).numpy())
ax[1].set_title("Top: original   Bottom: augmented")
ax[1].axis("off")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "A3_gradient_flow_and_augmentation_samples.png"), dpi=130)
plt.close(fig)

log("\n" + "=" * 70)
log("PART B: Pretrained MobileNetV2 - frozen feature extraction vs partial fine-tuning")
log("=" * 70)
xtr2, ytr2, xte2, yte2 = load_subset(2000, 1000, seed=1)
RES = 96


def mobile_prep(x):
    x = F.interpolate(x, size=RES, mode="bilinear", align_corners=False)
    return (x - IMNET_MEAN) / IMNET_STD


def build_mobilenet():
    m = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)
    m.classifier = nn.Sequential(nn.Dropout(0.2), nn.Linear(1280, 10))
    return m


def set_frozen_eval(m, n_trainable_blocks):
    m.features.eval()
    if n_trainable_blocks > 0:
        for blk in m.features[len(m.features) - n_trainable_blocks:]:
            blk.train()
    m.classifier.train()


def trainable_summary(m):
    t = sum(p.numel() for p in m.parameters() if p.requires_grad)
    return t, count_params(m)


EP_B = 8
res_b = {}

seed_all(0)
mf = build_mobilenet()
for p in mf.features.parameters():
    p.requires_grad = False
tp, tot = trainable_summary(mf)
log(f"\n--- Frozen feature extractor: trainable {tp:,} / {tot:,}")
res_b["Frozen backbone"] = train(mf, xtr2, ytr2, xte2, yte2, mobile_prep, EP_B, 0.05, bs=32,
                                  params=[p for p in mf.parameters() if p.requires_grad],
                                  train_mode=lambda m: set_frozen_eval(m, 0), tag="frozen", wd=1e-4)

seed_all(0)
mp = build_mobilenet()
N_FT = 3
for p in mp.features.parameters():
    p.requires_grad = False
for blk in mp.features[len(mp.features) - N_FT:]:
    for p in blk.parameters():
        p.requires_grad = True
tp, tot = trainable_summary(mp)
log(f"\n--- Partial fine-tuning (last {N_FT} feature blocks + head): trainable {tp:,} / {tot:,}")
res_b[f"Partial fine-tune (last {N_FT} blocks)"] = train(mp, xtr2, ytr2, xte2, yte2, mobile_prep, EP_B, 0.02, bs=32,
                                                         params=[p for p in mp.parameters() if p.requires_grad],
                                                         train_mode=lambda m: set_frozen_eval(m, N_FT), tag="partial-ft", wd=1e-4)

seed_all(0)
ms = SmallNet(residual=True, bn=True)
log("\n--- Reference: ResNet-style CNN trained from scratch on the same 2000 images")
res_b["Scratch ResNet-CNN"] = train(ms, xtr2, ytr2, xte2, yte2, cifar_prep, EP_B, 0.05, bs=32, aug=True, tag="scratch")

plot_curves(res_b, "B: MobileNetV2 (ImageNet) frozen vs partial fine-tuning on CIFAR-10 subset", "B_frozen_vs_finetune.png")

log("\nSummary Part B")
log(f"{'method':38s} {'final test acc':>15s} {'best test acc':>14s} {'time(s)':>8s}")
for name, h in res_b.items():
    log(f"{name:38s} {h['test_acc'][-1]:15.4f} {max(h['test_acc']):14.4f} {h['time']:8.1f}")


def confusion(model, x, y, prep):
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(x), 250):
            preds.append(model(prep(x[i:i + 250])).argmax(1))
    p = torch.cat(preds)
    cm = torch.zeros(10, 10, dtype=torch.long)
    for t, q in zip(y, p):
        cm[t, q] += 1
    return cm, p


fig, ax = plt.subplots(1, 2, figsize=(14, 6))
for a, (name, m) in zip(ax, [("Frozen backbone", mf), (f"Partial fine-tune (last {N_FT} blocks)", mp)]):
    cm, _ = confusion(m, xte2, yte2, mobile_prep)
    a.imshow(cm.numpy(), cmap="Blues")
    a.set_xticks(range(10))
    a.set_yticks(range(10))
    a.set_xticklabels(CLASSES, rotation=60, ha="right", fontsize=8)
    a.set_yticklabels(CLASSES, fontsize=8)
    a.set_title(f"{name}  acc={cm.diag().sum().item() / cm.sum().item():.3f}")
    for i in range(10):
        for j in range(10):
            a.text(j, i, int(cm[i, j]), ha="center", va="center", fontsize=6, color="white" if cm[i, j] > cm.max() / 2 else "black")
    a.set_xlabel("predicted")
    a.set_ylabel("true")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "B2_confusion_matrices.png"), dpi=130)
plt.close(fig)

log("\n" + "=" * 70)
log("PART C: Feature map visualisation and Grad-CAM")
log("=" * 70)


def get_feature_maps(model, x, layer):
    store = {}
    h = layer.register_forward_hook(lambda m, i, o: store.__setitem__("f", o.detach()))
    model.eval()
    with torch.no_grad():
        model(x)
    h.remove()
    return store["f"]


sample_idx = [int((yte2 == c).nonzero()[0]) for c in (0, 3, 8)]
sample = xte2[sample_idx]

fig, axes = plt.subplots(3, 1 + 2 * 8, figsize=(22, 4.6))
for r, i in enumerate(sample_idx):
    img = xte2[i:i + 1]
    fm_early = get_feature_maps(mp, mobile_prep(img), mp.features[1])[0]
    fm_late = get_feature_maps(mp, mobile_prep(img), mp.features[14])[0]
    axes[r, 0].imshow(img[0].permute(1, 2, 0).numpy())
    axes[r, 0].set_title(CLASSES[int(yte2[i])], fontsize=8)
    for k in range(8):
        axes[r, 1 + k].imshow(fm_early[k].numpy(), cmap="viridis")
        axes[r, 9 + k].imshow(fm_late[k].numpy(), cmap="viridis")
        if r == 0:
            axes[r, 1 + k].set_title(f"early ch{k}", fontsize=7)
            axes[r, 9 + k].set_title(f"deep ch{k}", fontsize=7)
for a in axes.ravel():
    a.axis("off")
fig.suptitle("C1: MobileNetV2 feature maps - early block (features[1]) vs deep block (features[14])")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "C1_mobilenet_feature_maps.png"), dpi=130)
plt.close(fig)

res_net = models_a["resnet | BN | aug"]
stages = [("stem", res_net.stem), ("stage1 out", res_net.layers[2]), ("stage2 out", res_net.layers[5]), ("stage3 out", res_net.layers[8])]
fig, axes = plt.subplots(len(stages), 9, figsize=(14, 6.4))
img = xte[0:1]
for r, (nm, layer) in enumerate(stages):
    fm = get_feature_maps(res_net, cifar_prep(img), layer)[0]
    axes[r, 0].imshow(img[0].permute(1, 2, 0).numpy())
    axes[r, 0].set_title(nm, fontsize=8)
    for k in range(8):
        axes[r, 1 + k].imshow(fm[k].numpy(), cmap="magma")
for a in axes.ravel():
    a.axis("off")
fig.suptitle(f"C2: Residual CNN feature maps across depth (input class: {CLASSES[int(yte[0])]})")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "C2_resnet_feature_maps.png"), dpi=130)
plt.close(fig)

k0 = mp.features[0][0].weight.detach().clone()
k0 = (k0 - k0.amin()) / (k0.amax() - k0.amin())
fig, axes = plt.subplots(4, 8, figsize=(8, 4.4))
for i, a in enumerate(axes.ravel()):
    a.imshow(k0[i].permute(1, 2, 0).numpy())
    a.axis("off")
fig.suptitle("C3: First-layer convolution filters of MobileNetV2 (3x3 RGB)")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "C3_first_layer_filters.png"), dpi=130)
plt.close(fig)


class GradCAM:
    def __init__(self, model, layer):
        self.model = model
        self.acts = None
        self.grads = None
        layer.register_forward_hook(self._f)
        layer.register_full_backward_hook(self._b)

    def _f(self, m, i, o):
        self.acts = o

    def _b(self, m, gi, go):
        self.grads = go[0]

    def __call__(self, x, cls=None):
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(True)
        x = x.clone().requires_grad_(True)
        out = self.model(x)
        if cls is None:
            cls = out.argmax(1)
        self.model.zero_grad()
        out.gather(1, cls.view(-1, 1)).sum().backward()
        w = self.grads.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((w * self.acts).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[2:], mode="bilinear", align_corners=False)
        cam = cam.detach().squeeze(1)
        mn = cam.flatten(1).min(1)[0].view(-1, 1, 1)
        mx = cam.flatten(1).max(1)[0].view(-1, 1, 1)
        return (cam - mn) / (mx - mn + 1e-8), out.detach().softmax(1), cls


def overlay(img, cam):
    import matplotlib.cm as cm
    heat = cm.jet(cam.numpy())[..., :3]
    return np.clip(0.55 * img + 0.45 * heat, 0, 1)


def run_gradcam_figure(model_map, idxs, fname, title):
    names = list(model_map.keys())
    fig, axes = plt.subplots(len(idxs), 1 + 2 * len(names), figsize=(2.3 * (1 + 2 * len(names)), 2.4 * len(idxs)))
    for r, i in enumerate(idxs):
        img = xte2[i:i + 1]
        x = mobile_prep(img)
        big = F.interpolate(img, size=RES, mode="bilinear", align_corners=False)[0].permute(1, 2, 0).numpy()
        axes[r, 0].imshow(big)
        axes[r, 0].set_title(f"true: {CLASSES[int(yte2[i])]}", fontsize=8)
        for j, nm in enumerate(names):
            m = model_map[nm]
            gc = GradCAM(m, m.features[-1])
            cam, prob, cls = gc(x)
            axes[r, 1 + 2 * j].imshow(cam[0].numpy(), cmap="jet")
            axes[r, 1 + 2 * j].set_title(f"{nm}\nCAM", fontsize=7)
            axes[r, 2 + 2 * j].imshow(overlay(big, cam[0]))
            ok = "OK" if int(cls) == int(yte2[i]) else "WRONG"
            axes[r, 2 + 2 * j].set_title(f"pred: {CLASSES[int(cls)]} ({prob[0, int(cls)]:.2f}) {ok}", fontsize=7)
    for a in axes.ravel():
        a.axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, fname), dpi=130)
    plt.close(fig)


with torch.no_grad():
    _, pf = confusion(mf, xte2, yte2, mobile_prep)
    _, pp = confusion(mp, xte2, yte2, mobile_prep)
good = [i for i in range(len(yte2)) if pp[i] == yte2[i] and pf[i] == yte2[i]][:3]
fixed = [i for i in range(len(yte2)) if pp[i] == yte2[i] and pf[i] != yte2[i]][:2]
broken = [i for i in range(len(yte2)) if pp[i] != yte2[i]][:2]
run_gradcam_figure({"Frozen": mf, "Fine-tuned": mp}, good + fixed + broken,
                   "C4_gradcam_frozen_vs_finetuned.png",
                   "C4: Grad-CAM on last conv block - rows: both correct / only fine-tuned correct / fine-tuned wrong")
log(f"Grad-CAM samples: both-correct={good}, fixed-by-finetune={fixed}, still-wrong={broken}")

fig, axes = plt.subplots(2, 5, figsize=(13, 5.6))
sel = []
for c in range(10):
    sel.append(int((yte2 == c).nonzero()[1]))
for k, i in enumerate(sel):
    r, c = divmod(k, 5)
    img = xte2[i:i + 1]
    big = F.interpolate(img, size=RES, mode="bilinear", align_corners=False)[0].permute(1, 2, 0).numpy()
    gc = GradCAM(mp, mp.features[-1])
    cam, prob, cls = gc(mobile_prep(img), cls=torch.tensor([int(yte2[i])]))
    axes[r, c].imshow(overlay(big, cam[0]))
    axes[r, c].set_title(f"{CLASSES[int(yte2[i])]} | pred {CLASSES[int(prob.argmax())]}", fontsize=8)
    axes[r, c].axis("off")
fig.suptitle("C5: Grad-CAM of the fine-tuned MobileNetV2 for the true class, one image per class")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "C5_gradcam_per_class.png"), dpi=130)
plt.close(fig)

log("\n" + "=" * 70)
log("FINAL OBSERVATIONS")
log("=" * 70)
a_p, a_r = hists["plain  | BN | no-aug"], hists["resnet | BN | no-aug"]
log(f"Residual vs plain (BN, no aug): test acc {a_r['test_acc'][-1]:.4f} vs {a_p['test_acc'][-1]:.4f}")
log(f"Batch norm effect on residual net: {hists['resnet | BN | no-aug']['test_acc'][-1]:.4f} (BN) vs {hists['resnet | no-BN | no-aug']['test_acc'][-1]:.4f} (no BN)")
log(f"Augmentation effect on residual net: {hists['resnet | BN | aug']['test_acc'][-1]:.4f} (aug) vs {hists['resnet | BN | no-aug']['test_acc'][-1]:.4f} (no aug)")
fk = list(res_b.keys())
log(f"Transfer learning: frozen {res_b[fk[0]]['test_acc'][-1]:.4f} vs partial fine-tune {res_b[fk[1]]['test_acc'][-1]:.4f} vs scratch {res_b[fk[2]]['test_acc'][-1]:.4f}")
log("All figures saved in ./outputs")
