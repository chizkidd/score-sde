"""Modal execution layer for score-sde: a thin wrapper around ``train.py``.

Modes:

    modal run modal_app.py::preflight                          # no GPU: imports, versions, volume
    modal run modal_app.py::smoke                 # tiny train + commit/reload check
    modal run modal_app.py::bench --steps 30       # measured s/step and projected cost
    modal run modal_app.py::train --sde subvp --epochs 350 --time-budget-hours 9
    modal run modal_app.py::evaluate --checkpoint /vol/runs/sde/ckpt.pt

Checkpoints are made durable by committing the Volume
every 5 minutes while a job runs and again when it ends; readers call volume.reload() first.
"""

import os
import subprocess
import sys
import time

import modal

VOL_MOUNT = "/vol"
VOL_NAME = "score-sde"
GPU = os.environ.get("MODAL_GPU", "L4")  # e.g. MODAL_GPU=A100 modal run ...


def _git_sha():
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                              cwd=os.path.dirname(os.path.abspath(__file__))).stdout.strip() or "unknown"
    except Exception:
        return "unknown"


app = modal.App("score-sde")
volume = modal.Volume.from_name(VOL_NAME, create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.6.0", "torchvision==0.21.0",
                 index_url="https://download.pytorch.org/whl/cu124")
    .pip_install("numpy", "scipy", "torch-fidelity==0.4.0", "pillow", "tqdm")
    .env({"GIT_SHA": _git_sha()})
    .add_local_python_source("train", "model", "process", "sampler", "utils")
)

CACHE_ENV = {"TORCH_HOME": f"{VOL_MOUNT}/cache/torch", "HF_HOME": f"{VOL_MOUNT}/cache/hf"}


def _run(cmd, timeout_s, commit_every=300):
    """Run ``cmd``; commit the Volume every ``commit_every`` s so checkpoints survive preemption.
    Raises RuntimeError (with the exit code) when the command fails or times out."""
    print("+ " + " ".join(cmd), flush=True)
    p = subprocess.Popen(cmd)
    start = time.time()
    try:
        while True:
            try:
                rc = p.wait(timeout=commit_every)
                break
            except subprocess.TimeoutExpired:
                if time.time() - start > timeout_s:
                    p.kill()
                    raise RuntimeError(f"command timed out after {timeout_s}s: {' '.join(cmd)}")
                try:
                    volume.commit()
                except Exception as e:  # keep training; the final commit still runs
                    print(f"[warn] periodic volume.commit failed: {e}", flush=True)
    except BaseException:
        if p.poll() is None:
            p.kill()
        raise
    if rc != 0:
        raise RuntimeError(f"command failed ({rc}): {' '.join(cmd)}")


@app.function(image=image, volumes={VOL_MOUNT: volume}, timeout=3600)
def preflight():
    import torch
    import torch_fidelity
    print(f"python={sys.version.split()[0]} torch={torch.__version__} "
          f"cuda_available={torch.cuda.is_available()} cuda={torch.version.cuda} "
          f"torch_fidelity={torch_fidelity.__version__}")
    if torch.cuda.is_available():
        print(f"gpu={torch.cuda.get_device_name(0)}")
    volume.reload()
    print(f"volume {VOL_NAME!r} mounted at {VOL_MOUNT}:", os.path.isdir(VOL_MOUNT))
    return {"torch": str(torch.__version__), "cuda": torch.cuda.is_available()}


def _column(csv_path, name):
    import csv
    with open(csv_path) as f:
        return [int(r[name]) for r in csv.DictReader(f)]


@app.function(image=image, volumes={VOL_MOUNT: volume}, gpu=GPU, timeout=5400, env=CACHE_ENV)
def smoke(epochs: int = 1, sde: str = "subvp"):
    # Run twice in a fresh folder: the second call must resume on the GPU, not start over.
    run_dir = f"{VOL_MOUNT}/smoke/{int(time.time())}"
    for n in (epochs, epochs + 1):
        _run([sys.executable, "train.py", "--dataset", "fake", "--epochs", str(n), "--sde", sde,
              "--base_channels", "32", "--ch_mult", "1,2", "--num_res_blocks", "1", "--dropout", "0.0",
              "--num_workers", "0", "--warmup_steps", "10", "--max_train_batches", "5",
              "--sample_every", "1", "--sample_steps", "20", "--num_samples", "16", "--eval_every", "0",
              "--checkpoint", f"{run_dir}/ckpt.pt", "--sample_dir", f"{run_dir}/samples",
              "--log_csv", f"{run_dir}/metrics.csv"], 3600)
        volume.commit()  # durable before the next run reads it
        volume.reload()
    assert os.path.exists(f"{run_dir}/ckpt.pt"), "checkpoint missing after commit+reload"
    seen = _column(f"{run_dir}/metrics.csv", "epoch")
    assert seen == list(range(1, epochs + 2)), f"resume did not continue: epochs logged {seen}"
    print("smoke OK: checkpoint committed, reloaded and resumed")
    return {"checkpoint": f"{run_dir}/ckpt.pt"}


@app.function(image=image, volumes={VOL_MOUNT: volume}, gpu=GPU, timeout=5400, env=CACHE_ENV)
def bench(steps: int = 30, sde: str = "subvp", amp: str = "none"):
    _run([sys.executable, "train.py", "--bench", str(steps), "--sde", sde, "--amp", amp], 3600)
    volume.commit()
    return {"bench_steps": steps}


@app.function(image=image, volumes={VOL_MOUNT: volume}, gpu=GPU, timeout=86400, env=CACHE_ENV)
def train(epochs: int = 350, sde: str = "subvp", time_budget_hours: float = 9.0,
          num_res_blocks: int = 4, amp: str = "none", run_name: str = "sde"):
    run_dir = f"{VOL_MOUNT}/runs/{run_name}"
    _run([sys.executable, "train.py", "--sde", sde, "--epochs", str(epochs),
          "--sample_every", "25", "--time_budget_hours", str(time_budget_hours),
          "--num_res_blocks", str(num_res_blocks), "--amp", amp, "--data_root", f"{VOL_MOUNT}/data",
          "--checkpoint", f"{run_dir}/ckpt.pt", "--sample_dir", f"{run_dir}/samples",
          "--log_csv", f"{run_dir}/metrics.csv"], int(time_budget_hours * 3600) + 1800)
    volume.commit()
    volume.reload()
    assert os.path.exists(f"{run_dir}/ckpt.pt")
    return {"checkpoint": f"{run_dir}/ckpt.pt", "metrics": f"{run_dir}/metrics.csv"}


@app.function(image=image, volumes={VOL_MOUNT: volume}, gpu=GPU, timeout=32400, env=CACHE_ENV)
def evaluate(checkpoint: str = f"{VOL_MOUNT}/runs/sde/ckpt.pt", sample_steps: int = 1000,
             fid_num_samples: int = 1000):
    volume.reload()
    run_dir = os.path.dirname(checkpoint)
    _run([sys.executable, "train.py", "--mode", "eval", "--checkpoint", checkpoint,
          "--sample_steps", str(sample_steps), "--num_samples", "64",
          "--fid_num_samples", str(fid_num_samples), "--data_root", f"{VOL_MOUNT}/data",
          "--sample_dir", f"{run_dir}/samples", "--log_csv", f"{run_dir}/metrics.csv"], 28800)
    volume.commit()
    return {"eval_results": f"{run_dir}/eval_results.csv"}
