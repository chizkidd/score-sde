"""Figures that need no trained model: how the VP, sub-VP and VE SDEs add noise.
Run: python figures.py --data-root data   (needs matplotlib)"""
import argparse, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torchvision
from process import SDES

ap = argparse.ArgumentParser()
ap.add_argument("--data-root", default="data")
ap.add_argument("--out", default="figures")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
torch.manual_seed(0)
sdes = {name: cls() for name, cls in SDES.items()}
ds = torchvision.datasets.CIFAR10(a.data_root, train=True, download=True)
x0 = torchvision.transforms.functional.to_tensor(ds[4][0])[None]

t = torch.linspace(1e-3, 1.0, 500)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 3.5))
for name, s in sdes.items():
    ax1.plot(t, s.marginal_mean_coeff(t), label=name)
    ax2.plot(t, s.marginal_std(t), label=name)
ax1.set_title("signal coefficient")
ax2.set_title("noise standard deviation")
ax2.set_yscale("log")
for ax in (ax1, ax2):
    ax.set_xlabel("t")
    ax.legend()
fig.tight_layout()
fig.savefig(f"{a.out}/sde_marginals.png", dpi=150)

times = [1e-3, 0.1, 0.25, 0.4, 0.6, 0.8, 1.0]
noise = torch.randn_like(x0)
fig, axes = plt.subplots(len(sdes), len(times), figsize=(len(times) + 1, len(sdes) + 0.4))
for i, (name, s) in enumerate(sdes.items()):
    x = x0 * 2 - 1  # utils.get_dataset scales data to [-1, 1] for every SDE
    for j, tj in enumerate(times):
        mean, std = s.marginal_prob(x, torch.tensor([tj]))
        xt = mean + std.view(-1, 1, 1, 1) * noise
        img = (xt[0] + 1) / 2
        axes[i, j].imshow(img.clamp(0, 1).permute(1, 2, 0), interpolation="nearest")
        axes[i, j].set_xticks([])
        axes[i, j].set_yticks([])
        if i == 0:
            axes[i, j].set_title(f"t={tj:g}", fontsize=9)
    axes[i, 0].set_ylabel(name, fontsize=9)
fig.suptitle("Forward SDEs (pixels clipped for display)", fontsize=10)
fig.tight_layout()
fig.savefig(f"{a.out}/forward_sdes.png", dpi=150)
