"""Helpers: seeding, data, EMA, metrics, logging, plotting.

Everything here is incidental to the core method and can be merged into
``train.py`` if desired. Heavy metrics (FID/IS) degrade gracefully: if a
dependency or pretrained weight is unavailable they warn and return ``None``
instead of crashing the run.
"""

import csv
import os
import random
import warnings

import numpy as np
import torch
import torchvision
from torchvision import datasets, transforms


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_rng_state():
    """Python, NumPy, torch CPU and CUDA RNG state, for exact-resume checkpoints."""
    return {"py": random.getstate(), "np": np.random.get_state(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def set_rng_state(state):
    if not state:
        return
    random.setstate(state["py"])
    np.random.set_state(state["np"])
    torch.set_rng_state(state["torch"].cpu())
    if state.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda"]])


def bf16_native():
    """True only for GPUs with native bf16 (Ampere and newer). Recent PyTorch reports True on a T4
    through emulation, which is slow and memory hungry, so ask without emulation."""
    if not torch.cuda.is_available():
        return False
    try:
        return torch.cuda.is_bf16_supported(including_emulation=False)
    except TypeError:  # older PyTorch: fall back to the compute capability
        return torch.cuda.get_device_capability()[0] >= 8


def resolve_amp(args, device):
    """--amp bf16 on a GPU without native bf16 would be emulated (slow); fall back to fp32 with a warning."""
    if args.amp == "bf16" and device.type == "cuda" and not bf16_native():
        print("[warn] this GPU has no native bf16; running in fp32 instead.")
        args.amp = "none"
    return args.amp


def enable_fast_matmul():
    """TF32 matmuls/convs: ~free speedup on Ampere (A10G/A100) with negligible effect."""
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True


def get_data_root(override=None):
    """Resolve a data directory, auto-detecting Colab / Kaggle when unset."""
    if override:
        root = override
    elif os.path.isdir("/kaggle"):
        root = "/kaggle/working/data"
    elif os.path.isdir("/content"):
        root = "/content/data"
    else:
        root = "./data"
    os.makedirs(root, exist_ok=True)
    return root


def get_dataset(name, root, train=True):
    """CIFAR-10 / CIFAR-100 scaled to [-1, 1] with random flips (as in the paper), or ``fake`` noise."""
    tf = [transforms.RandomHorizontalFlip()] if train else []
    tf += [transforms.ToTensor(), transforms.Normalize((0.5,) * 3, (0.5,) * 3)]
    tf = transforms.Compose(tf)
    if name == "cifar10":
        return datasets.CIFAR10(root, train=train, download=True, transform=tf)
    if name == "cifar100":
        return datasets.CIFAR100(root, train=train, download=True, transform=tf)
    if name == "fake":  # offline smoke-testing: random images, no download
        return datasets.FakeData(size=2048, image_size=(3, 32, 32), num_classes=10, transform=tf)
    raise ValueError(f"Unknown dataset: {name!r}")


def fid_reference_name(dataset):
    """Registered torch-fidelity==0.4.0 input for the real reference set of ``dataset``."""
    return {"cifar10": "cifar10-train", "cifar100": "cifar100-train"}.get(dataset, "cifar10-train")


def get_dataloader(args, train=True):
    root = get_data_root(args.data_root)
    dataset = get_dataset(args.dataset, root, train=train)
    workers = args.num_workers
    return torch.utils.data.DataLoader(
        dataset, batch_size=args.batch_size, shuffle=train, num_workers=workers,
        drop_last=train, pin_memory=torch.cuda.is_available(),
        persistent_workers=workers > 0,
    )


def count_params(model):
    return sum(p.numel() for p in model.parameters())


class EMA:
    """Exponential moving average with the official warmup ``min(d, (1+n)/(10+n))``."""

    def __init__(self, model, decay=0.9999):
        self.decay = decay
        self.num_updates = 0
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model):
        self.num_updates += 1
        decay = min(self.decay, (1 + self.num_updates) / (10 + self.num_updates))
        for k, v in model.state_dict().items():
            if torch.is_floating_point(v):
                self.shadow[k].mul_(decay).add_(v.detach(), alpha=1 - decay)
            else:
                self.shadow[k].copy_(v)

    def copy_to(self, model):
        model.load_state_dict(self.shadow, strict=True)

    def state_dict(self):
        return {"shadow": self.shadow, "num_updates": self.num_updates}

    def load_state_dict(self, sd):
        if "shadow" not in sd:  # checkpoints written before warmup tracking
            sd = {"shadow": sd, "num_updates": 10 ** 6}
        self.shadow = {k: v.clone() for k, v in sd["shadow"].items()}
        self.num_updates = sd["num_updates"]


def save_image_grid(x, path, nrow=8):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torchvision.utils.save_image((x.clamp(-1, 1) + 1) / 2, path, nrow=nrow)


def git_sha():
    """Commit of the running code: git if available, else the GIT_SHA baked into the Modal image."""
    import subprocess

    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    except OSError:  # no git binary (the Modal image): fall through to the env var
        sha = ""
    return sha or os.environ.get("GIT_SHA") or None


def run_tag(args):
    """Name of what this invocation does, so run records of different phases never collide."""
    if getattr(args, "bench", 0):
        return "bench"
    if getattr(args, "generate", False):
        return "generate"
    return str(getattr(args, "mode", None) or "train")


def write_run_metadata(args, out_dir, tag="run"):
    """Write config.<tag>.<utc>.json + environment.<tag>.<utc>.json (never overwrites an earlier run): git SHA, CLI args, dataset, seed,
    and library versions, so every artifact directory is self-describing."""
    import json
    import platform
    import subprocess

    os.makedirs(out_dir, exist_ok=True)
    stamp = __import__("datetime").datetime.now(__import__("datetime").timezone.utc).strftime("%Y%m%dT%H%M%S")
    sha = git_sha()
    cfg = {"git_sha": sha, "args": {k: v for k, v in vars(args).items()}}
    with open(os.path.join(out_dir, f"config.{tag}.{stamp}.json"), "w") as f:
        json.dump(cfg, f, indent=2, default=str)
    env = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "numpy": np.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda if torch.cuda.is_available() else None,
    }
    try:
        import torch_fidelity
        env["torch_fidelity"] = torch_fidelity.__version__
    except Exception:
        pass
    with open(os.path.join(out_dir, f"environment.{tag}.{stamp}.json"), "w") as f:
        json.dump(env, f, indent=2, default=str)


def atomic_save(obj, path):
    """Write-then-rename so a preempted container never leaves a corrupt checkpoint."""
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


CSV_FIELDS = ["epoch", "step", "loss", "fid", "is", "seconds"]


def append_csv(path, row, fields=CSV_FIELDS):
    """Append a metrics row, writing a header only when the file is new."""
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    exists = os.path.exists(path)
    full = {k: row.get(k, "") for k in fields}
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        if not exists:
            writer.writeheader()
        writer.writerow(full)


# --- Heavy metrics (only invoked when --eval_every > 0) -----------------------

class _UInt8Images(torch.utils.data.Dataset):
    """Wrap images in [-1, 1] as the uint8 CHW dataset torch-fidelity expects."""

    def __init__(self, images):
        self.data = ((images.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, i):
        return self.data[i]


def compute_fid_is(fake, device, real_name=None, batch_size=500, want=("fid", "is")):
    """FID / Inception Score with the standard TF-Inception weights via torch-fidelity.

    FID is measured against the full real training set of the selected dataset
    (registered torch-fidelity input, statistics cached after the first call).
    Pass ``real_name=None`` when FID is not requested so no reference dataset
    is opened for IS-only evaluation.
    """
    try:
        from torch_fidelity import calculate_metrics

        m = calculate_metrics(
            input1=_UInt8Images(fake), input2=real_name, cuda=str(device).startswith("cuda"),
            isc="is" in want, fid="fid" in want and real_name is not None, batch_size=batch_size, verbose=False,
            input2_cache_name=real_name, samples_find_deep=False,
        )
        return {"fid": m.get("frechet_inception_distance"), "is": m.get("inception_score_mean")}
    except Exception as e:  # missing torch-fidelity / weights / network
        warnings.warn(f"FID/IS unavailable, skipping: {e}")
        return {}


def evaluate(sample_fn, args, device):
    """Compute requested metrics, warning and continuing on any that fail.

    ``args.metrics`` is a list of metric names; unknown names warn and are
    skipped so a typo or a missing dependency never crashes training.
    """
    known = [m for m in args.metrics if m in ("fid", "is")]
    for name in args.metrics:
        if name not in ("fid", "is"):
            warnings.warn(f"Unknown metric {name!r}, skipping")
    if not known:
        return {}
    fake = sample_fn(args.fid_num_samples)
    real = fid_reference_name(args.dataset) if "fid" in known else None
    return {k: v for k, v in compute_fid_is(
        fake, device, real_name=real, batch_size=args.fid_batch_size, want=known).items() if v is not None}
