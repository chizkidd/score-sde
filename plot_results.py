"""Redraw the training figures from results/. Run: python plot_results.py (needs matplotlib and pillow)"""
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

rows = {int(r["epoch"]): r for r in csv.DictReader(open("results/metrics.csv"))}  # later rows win after a resume
ep = sorted(rows)
fig, ax = plt.subplots(figsize=(6, 3.5))
ax.plot(ep, [float(rows[e]["loss"]) for e in ep])
ax.set(title=f"sub-VP SDE on CIFAR-10, {ep[-1]} epochs", xlabel="epoch", ylabel="noise-prediction MSE", yscale="log")
ax.grid(alpha=0.3, which="both")
fig.tight_layout()
fig.savefig("figures/train_loss.png", dpi=150)


def grid(e):
    im = Image.open(f"results/epoch_{e}.png").convert("RGB")
    return im.resize((im.width * 3, im.height * 3), Image.NEAREST)


grid(200).save("figures/samples_epoch_200.png")

fig, axes = plt.subplots(1, 4, figsize=(12, 3.3))
for ax, e in zip(axes, (25, 50, 100, 200)):
    ax.imshow(grid(e), interpolation="nearest")
    ax.set_title(f"epoch {e}")
    ax.axis("off")
fig.tight_layout()
fig.savefig("figures/progression.png", dpi=150)
