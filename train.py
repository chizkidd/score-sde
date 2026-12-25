"""Entry point: CLI, training loop, checkpointing, sampling, and --test.

Score-Based Generative Modeling through SDEs (Song et al., 2021), CIFAR-10.

  * Testing  :  python train.py --test
  * Smoke    :  python train.py --dataset fake --epochs 1 --base_channels 32 --num_res_blocks 1
  * Benchmark:  python train.py --bench 30          (it/s, projected hours and cost)
  * Full run :  python train.py --sde subvp --epochs 350 --sample_every 25 --time_budget_hours 9

The method itself lives in process.py (SDEs), model.py (DDPM++ UNet) and
sampler.py (EM / PC / probability-flow ODE); this file wires them together.
"""

import argparse
import copy
import math
import os
import sys
import time
import warnings

import torch

import utils
from model import UNet
from process import SDES
from sampler import euler_maruyama_sample, ode_sample, pc_sample


def int_tuple(s):
    return tuple(int(x) for x in str(s).split(",") if x != "")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Score-based generative modeling via SDEs.")
    # Data / run
    p.add_argument("--dataset", default="cifar10", choices=["cifar10", "cifar100", "fake"])
    p.add_argument("--data_root", default=None, help="Auto-detected (Colab/Kaggle) when unset.")
    p.add_argument("--batch_size", type=int, default=128, help="Paper: 128.")
    p.add_argument("--epochs", type=int, default=350, help="Paper: ~1.3M steps (~3300 epochs); see README.")
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--max_train_batches", type=int, default=0, help="0 = full epoch.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--amp", default="none", choices=["none", "bf16"], help="Paper: fp32 (TF32 is always on for CUDA).")
    p.add_argument("--compile", action="store_true", help="torch.compile the training forward (faster on GPU, slow first step).")
    # Optimization (paper: Adam 2e-4, warmup 5000, clip 1, EMA 0.9999)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--beta1", type=float, default=0.9)
    p.add_argument("--beta2", type=float, default=0.999)
    p.add_argument("--adam_eps", type=float, default=1e-8)
    p.add_argument("--warmup_steps", type=int, default=5000)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--ema_decay", type=float, default=0.9999)
    # Model (paper DDPM++ cont.: nf=128, mult 1,2,2,2, 4 res blocks, attn@16, dropout 0.1)
    p.add_argument("--base_channels", type=int, default=128)
    p.add_argument("--ch_mult", type=int_tuple, default=(1, 2, 2, 2))
    p.add_argument("--num_res_blocks", type=int, default=4)
    p.add_argument("--attn_resolutions", type=int_tuple, default=(16,))
    p.add_argument("--dropout", type=float, default=0.1)
    # SDE
    p.add_argument("--sde", default="subvp", choices=sorted(SDES))
    p.add_argument("--beta_min", type=float, default=0.1)
    p.add_argument("--beta_max", type=float, default=20.0)
    p.add_argument("--sigma_min", type=float, default=0.01)
    p.add_argument("--sigma_max", type=float, default=50.0)
    p.add_argument("--train_eps", type=float, default=1e-5, help="Smallest t seen in training (official: 1e-5).")
    p.add_argument("--eps", type=float, default=None, help="Sampling end time; default 1e-3 (VP/sub-VP), 1e-5 (VE).")
    # Sampling / metrics
    p.add_argument("--sampler", default="auto", choices=["auto", "em", "pc", "ode"],
                   help="auto: EM for VP/sub-VP, reverse-diffusion + Langevin for VE (as in the paper).")
    p.add_argument("--snr", type=float, default=0.16)
    p.add_argument("--sample_every", type=int, default=25, help="Epochs between sample grids; 0 disables.")
    p.add_argument("--eval_every", type=int, default=0, help="Epochs between FID/IS evals; 0 disables.")
    p.add_argument("--sample_steps", type=int, default=1000)
    p.add_argument("--num_samples", type=int, default=64)
    p.add_argument("--fid_num_samples", type=int, default=10000,
                   help="Paper: 50000. That costs ~5x a 10k eval; check the sampling cost before raising it.")
    p.add_argument("--fid_batch_size", type=int, default=500)
    p.add_argument("--metrics", type=lambda s: [m for m in s.split(",") if m], default=["fid", "is"])
    # Paths / budget
    p.add_argument("--checkpoint", default="checkpoint.pt")
    p.add_argument("--save_every", type=int, default=1, help="Epochs between checkpoints.")
    p.add_argument("--sample_dir", default="samples")
    p.add_argument("--log_csv", default="metrics.csv")
    p.add_argument("--time_budget_hours", type=float, default=0.0,
                   help="Stop cleanly (checkpoint saved) after this much wall-clock time; 0 = no limit.")
    # Modes
    p.add_argument("--mode", default="train", choices=["train", "eval"],
                   help="eval: load --checkpoint (EMA weights), draw a sample grid and compute FID/IS, then exit.")
    p.add_argument("--bench", type=int, default=0, help="Time N training steps, print projected cost, exit.")
    p.add_argument("--price_per_hour", type=float, default=1.10, help="$/GPU-hour used by --bench (A10G).")
    p.add_argument("--test", action="store_true", help="Run built-in correctness checks and exit.")
    args = p.parse_args(argv)
    if args.eps is None:
        args.eps = SDES[args.sde].default_sampling_eps
    return args


def build_model(args):
    return UNet(
        in_channels=3, base_channels=args.base_channels, ch_mult=args.ch_mult,
        num_res_blocks=args.num_res_blocks, attn_resolutions=args.attn_resolutions,
        dropout=args.dropout, image_size=32, embedding_type=SDES[args.sde].embedding_type,
    )


def build_process(args):
    if args.sde == "ve":
        return SDES["ve"](sigma_min=args.sigma_min, sigma_max=args.sigma_max)
    return SDES[args.sde](beta_min=args.beta_min, beta_max=args.beta_max)


# Checkpoint metadata keys that must match between a checkpoint and the current run:
# silently resuming or evaluating with a different SDE/dataset/model config corrupts results.
MODEL_KEYS = ("dataset", "sde", "base_channels", "ch_mult", "num_res_blocks", "attn_resolutions",
              "dropout", "beta_min", "beta_max", "sigma_min", "sigma_max", "eps")


def _check_ckpt_args(ckpt, args, context):
    """Fail clearly when a checkpoint's saved SDE/dataset/model config conflicts with the CLI."""
    saved = ckpt.get("args")
    if saved is None:
        return
    diffs = {k: (saved.get(k), getattr(args, k)) for k in MODEL_KEYS if k in saved and saved[k] != getattr(args, k)}
    if diffs:
        raise ValueError(f"Checkpoint {args.checkpoint} was saved with a different configuration ({context}): "
                         + ", ".join(f"{k}: saved={v[0]!r} current={v[1]!r}" for k, v in diffs.items()))


def _restore_ckpt_args(ckpt, args):
    """Adopt the saved SDE/dataset/model config so a checkpoint is never evaluated under a
    different process than it was trained with (a VP checkpoint must not run as sub-VP)."""
    saved = ckpt.get("args")
    if saved is None:
        return args
    for k in MODEL_KEYS:
        if k in saved:
            setattr(args, k, saved[k])
    return args


def compute_loss(model, process, x0, eps, t=None, noise=None):
    """Denoising score matching with the sigma^2 weighting, reduced to noise prediction.

    ||score * std + z||^2 with score = -pred / std equals ||pred - z||^2.
    """
    if t is None:
        t = torch.rand(x0.shape[0], device=x0.device) * (1 - eps) + eps
    if noise is None:
        noise = torch.randn_like(x0)
    mean, std = process.marginal_prob(x0, t)
    xt = mean + std.view(-1, *([1] * (x0.dim() - 1))) * noise
    pred = model(xt, process.time_cond(t))
    return ((pred.float() - noise) ** 2).mean()


def run_sampler(model, process, args, device, n):
    """Draw ``n`` samples with the configured sampler."""
    shape = (n, 3, 32, 32)
    kind = args.sampler
    if kind == "auto":
        kind = "pc" if args.sde == "ve" else "em"
    if kind == "ode":
        return ode_sample(model, process, shape, device, eps=args.eps)
    if kind == "pc":
        return pc_sample(model, process, shape, device, n_steps=args.sample_steps, eps=args.eps,
                         predictor="reverse_diffusion", corrector="langevin", snr=args.snr)
    return euler_maruyama_sample(model, process, shape, device, n_steps=args.sample_steps, eps=args.eps)


def make_sample_fn(model_for_eval, process, args, device):
    def sample_fn(n):
        out, remaining = [], n
        while remaining > 0:
            b = min(args.fid_batch_size, remaining)
            out.append(run_sampler(model_for_eval, process, args, device, b).cpu())
            remaining -= b
        return torch.cat(out)
    return sample_fn


def lr_at(args, step):
    return args.lr * min(1.0, (step + 1) / args.warmup_steps) if args.warmup_steps > 0 else args.lr


def train_step(model, process, opt, ema, x0, args, step, device, fwd=None):
    for g in opt.param_groups:
        g["lr"] = lr_at(args, step)
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=args.amp == "bf16"):
        loss = compute_loss(fwd if fwd is not None else model, process, x0, args.train_eps)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    if args.grad_clip > 0:
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
    opt.step()
    if ema is not None:
        ema.update(model)
    return loss


def bench(args):
    """Time a few optimizer steps and project the cost of the requested run."""
    device = torch.device(args.device)
    if device.type == "cuda":
        utils.enable_fast_matmul()
    utils.resolve_amp(args, device)
    model = build_model(args).to(device)
    process = build_process(args)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    fwd = torch.compile(model) if args.compile else model
    x0 = torch.randn(args.batch_size, 3, 32, 32, device=device).clamp(-1, 1)
    print(f"Model parameters: {utils.count_params(model):,}")
    warm = 3
    for i in range(args.bench + warm):
        if i == warm:
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.time()
        train_step(model, process, opt, None, x0, args, i, device, fwd).item()
    if device.type == "cuda":
        torch.cuda.synchronize()
    sec_per_step = (time.time() - t0) / args.bench
    steps_per_epoch = 50000 // args.batch_size
    hours = sec_per_step * steps_per_epoch * args.epochs / 3600
    print(f"{sec_per_step:.3f} s/step  ({args.batch_size / sec_per_step:.0f} img/s)")
    print(f"Projected: {sec_per_step * steps_per_epoch:.0f} s/epoch, {hours:.2f} h for {args.epochs} epochs "
          f"= ${hours * args.price_per_hour:.2f} at ${args.price_per_hour}/h (training only, excl. eval)")
    nfe = args.sample_steps * (2 if args.sampler == "pc" or (args.sampler == "auto" and args.sde == "ve") else 1)
    print(f"Sampling cost scales with {nfe} network evals per image; "
          f"{args.fid_num_samples} FID samples ~ {args.fid_num_samples * nfe / 50000 / 3:.1f} "
          f"epoch-equivalents of training compute.")


def train(args):
    utils.set_seed(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda":
        utils.enable_fast_matmul()
    utils.resolve_amp(args, device)

    model = build_model(args).to(device)
    ema_model = build_model(args).to(device)
    process = build_process(args)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(args.beta1, args.beta2), eps=args.adam_eps)
    ema = utils.EMA(model, decay=args.ema_decay)
    fwd = torch.compile(model) if args.compile else model
    print(f"Model parameters: {utils.count_params(model):,}")

    start_epoch, step = 0, 0
    if os.path.exists(args.checkpoint):
        ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
        _check_ckpt_args(ckpt, args, context="resume")
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["opt"])
        ema.load_state_dict(ckpt["ema"])
        start_epoch, step = ckpt["epoch"], ckpt["step"]
        utils.set_rng_state(ckpt.get("rng"))  # continue the original noise stream (legacy checkpoints: reseeded)
        print(f"Resumed from {args.checkpoint} at epoch {start_epoch}.")

    loader = utils.get_dataloader(args, train=True)
    metrics_list = []
    t_start = time.time()

    def save(epoch):
        utils.atomic_save({"model": model.state_dict(), "ema": ema.state_dict(),
                           "opt": opt.state_dict(), "epoch": epoch, "step": step,
                           "args": vars(args), "rng": utils.get_rng_state()}, args.checkpoint)

    for epoch in range(start_epoch, args.epochs):
        t_epoch = time.time()
        model.train()
        running, n_batches = 0.0, 0
        for i, (x0, _) in enumerate(loader):
            if args.max_train_batches and i >= args.max_train_batches:
                break
            x0 = x0.to(device, non_blocking=True)
            loss = train_step(model, process, opt, ema, x0, args, step, device, fwd)
            running += loss.item()
            n_batches += 1
            step += 1
        avg_loss = running / max(n_batches, 1)
        print(f"Epoch {epoch + 1}/{args.epochs}  loss={avg_loss:.4f}  ({time.time() - t_epoch:.0f}s)")

        row = {"epoch": epoch + 1, "step": step, "loss": avg_loss}

        ema.copy_to(ema_model)
        if args.sample_every and (epoch + 1) % args.sample_every == 0:
            samples = run_sampler(ema_model, process, args, device, args.num_samples)
            utils.save_image_grid(samples, os.path.join(args.sample_dir, f"epoch_{epoch + 1}.png"))

        if args.eval_every and (epoch + 1) % args.eval_every == 0:
            sample_fn = make_sample_fn(ema_model, process, args, device)
            row.update(utils.evaluate(sample_fn, args, device))
            print(f"  eval: { {k: row.get(k) for k in ('fid', 'is')} }")

        row["seconds"] = round(time.time() - t_start, 1)
        metrics_list.append(row)
        utils.append_csv(args.log_csv, row)

        out_of_time = args.time_budget_hours and (time.time() - t_start) / 3600 >= args.time_budget_hours
        if (epoch + 1) % max(args.save_every, 1) == 0 or epoch + 1 == args.epochs or out_of_time:
            save(epoch + 1)
        if out_of_time:
            print(f"Time budget of {args.time_budget_hours} h reached; stopped after epoch {epoch + 1}. "
                  f"Re-run the same command to resume.")
            break

    return {"model": model, "ema": ema_model, "optimizer": opt, "process": process,
            "sampler": run_sampler, "device": device, "args": args, "metrics": metrics_list}


def evaluate_checkpoint(args):
    """Post-hoc evaluation of a trained checkpoint with the configured sampler (any step count).
    The saved SDE/dataset/model config is restored from the checkpoint so the process always
    matches training; CLI flags for those settings (including ``--eps``) are ignored."""
    device = torch.device(args.device)
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    _restore_ckpt_args(ckpt, args)
    model = build_model(args).to(device)
    ema = utils.EMA(model)
    ema.load_state_dict(ckpt["ema"])
    ema.copy_to(model)
    model.eval()
    process = build_process(args)
    kind = args.sampler if args.sampler != "auto" else ("pc" if args.sde == "ve" else "em")
    t0 = time.time()
    nfe = ""
    if kind == "ode":
        grid, nfe = ode_sample(model, process, (args.num_samples, 3, 32, 32), device, eps=args.eps, return_nfe=True)
    else:
        grid = run_sampler(model, process, args, device, args.num_samples)
    utils.save_image_grid(grid, os.path.join(args.sample_dir, f"eval_{kind}_{args.sample_steps}.png"))
    sample_fn = make_sample_fn(model, process, args, device)

    def sample_and_keep(n):  # save before scoring: a metric failure must not lose hours of sampling
        fake = sample_fn(n)
        path = os.path.join(args.sample_dir, f"eval_{kind}_{args.sample_steps}_{n}.pt")
        utils.atomic_save(((fake.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8), path)
        return fake

    res = utils.evaluate(sample_and_keep, args, device)
    row = {"sampler": kind, "steps": args.sample_steps, "samples": args.fid_num_samples if res else "", **res,
           "nfe": nfe, "seconds": round(time.time() - t0)}
    print(row)
    path = os.path.join(os.path.dirname(os.path.abspath(args.log_csv)), "eval_results.csv")
    utils.append_csv(path, row, fields=["sampler", "steps", "samples", "fid", "is", "nfe", "seconds"])
    print(f"Wrote {path}")
    return row


# --- Built-in correctness verification (--test) -------------------------------

def _test_args(sde="subvp"):
    args = parse_args(["--sde", sde])
    args.device = "cpu"
    args.base_channels = 16
    args.ch_mult = (1, 2)
    args.num_res_blocks = 1
    args.attn_resolutions = (16,)
    args.dropout = 0.0
    return args


def _tiny_batch(seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(4, 3, 32, 32, generator=g)


def _check_forward(args):
    for sde in ("subvp", "vp", "ve"):
        a = _test_args(sde)
        utils.set_seed(0)
        model, process = build_model(a).eval(), build_process(a)
        x = _tiny_batch()
        t = torch.rand(x.shape[0])
        out = model(x, process.time_cond(t))
        assert out.shape == x.shape, f"{sde}: forward shape {out.shape} != {x.shape}"
        assert torch.isfinite(out).all(), f"{sde}: forward produced non-finite values"


def _check_paper_model():
    """The default config should be the ~62M-parameter DDPM++ network of the paper."""
    n = utils.count_params(build_model(parse_args([])))
    assert 55e6 < n < 70e6, f"default UNet has {n / 1e6:.1f}M params, expected ~62M"


def _check_sde_math():
    """Marginals, score and the reverse-diffusion step must agree with their closed forms."""
    for sde in ("subvp", "vp", "ve"):
        a = _test_args(sde)
        process = build_process(a)
        t = torch.tensor([0.01, 0.3, 0.9], dtype=torch.float64)
        x0 = torch.ones(3, 3, 4, 4, dtype=torch.float64)
        mean, std = process.marginal_prob(x0, t)
        assert mean.shape == x0.shape and std.shape == t.shape
        # score of the true Gaussian marginal given the exact noise: -z / std
        z = torch.randn_like(x0)
        xt = mean + std.view(-1, 1, 1, 1) * z
        score = process.score(z, t)
        true_score = -(xt - mean) / std.view(-1, 1, 1, 1) ** 2
        assert torch.allclose(score, true_score, rtol=1e-4, atol=1e-5), f"{sde}: score mismatch"
        # Euler discretization of the forward SDE must match the continuous drift/diffusion
        if sde != "ve":
            f, g = process.discretize(xt, t, 1000)
            drift, diffusion = process.sde(xt, t)
            if sde == "vp":  # official exact-discrete drift: agrees with the continuous drift to first order in 1/N
                assert torch.allclose(f * 1000, drift, rtol=2e-2, atol=1e-3) and torch.allclose(g * 1000 ** 0.5, diffusion)
            else:
                assert torch.allclose(f * 1000, drift) and torch.allclose(g * 1000 ** 0.5, diffusion)
    # Sub-VP marginal std must be strictly below VP's (the defining property).
    t = torch.linspace(0.05, 1.0, 20)
    assert (build_process(_test_args("subvp")).marginal_std(t) < build_process(_test_args("vp")).marginal_std(t)).all()
    # sub-VP Fokker-Planck consistency: d var/dt = -beta*var + g^2 for var=std^2 and mean-zero state.
    p = build_process(_test_args("subvp"))
    t = torch.tensor([0.4], requires_grad=True)
    var = p.marginal_std(t) ** 2
    dvar = torch.autograd.grad(var.sum(), t)[0]
    _, g = p.sde(torch.zeros(1, 3, 4, 4), t.detach())
    assert torch.allclose(dvar, -p.beta(t.detach()) * var.detach() + g ** 2, atol=1e-5), "sub-VP variance ODE"


def _check_loss_decreases(args):
    utils.set_seed(0)
    model = build_model(args).train()
    process = build_process(args)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    x0 = _tiny_batch()
    losses = []
    for _ in range(60):
        loss = compute_loss(model, process, x0, args.train_eps)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        losses.append(loss.item())
    first, last = sum(losses[:5]) / 5, sum(losses[-5:]) / 5
    assert last < first, f"loss did not decrease ({first:.4f} -> {last:.4f})"


def _check_determinism(args):
    def run(seed):
        utils.set_seed(seed)
        model = build_model(args).train()
        process = build_process(args)
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        out = []
        for k in range(5):
            t = torch.full((4,), 0.1 + 0.1 * k)
            noise = _tiny_batch(seed=100 + k)
            loss = compute_loss(model, process, _tiny_batch(), args.train_eps, t=t, noise=noise)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            out.append(loss.item())
        return out

    a, b = run(123), run(123)
    diff = max(abs(x - y) for x, y in zip(a, b))
    assert diff < 1e-6, f"non-deterministic: max loss diff {diff:.2e}"


def _check_checkpoint(args, tmp="._test_ckpt.pt"):
    utils.set_seed(0)
    process = build_process(args)
    model_a = build_model(args)
    opt_a = torch.optim.Adam(model_a.parameters(), lr=1e-3)
    x0 = _tiny_batch()
    for _ in range(3):
        loss = compute_loss(model_a, process, x0, args.train_eps)
        opt_a.zero_grad(set_to_none=True)
        loss.backward()
        opt_a.step()
    ema_a = utils.EMA(model_a)
    ema_a.update(model_a)
    utils.atomic_save({"model": model_a.state_dict(), "opt": opt_a.state_dict(),
                       "ema": ema_a.state_dict(), "epoch": 1, "step": 3}, tmp)

    model_b = build_model(args)
    opt_b = torch.optim.Adam(model_b.parameters(), lr=1e-3)
    ema_b = utils.EMA(model_b)
    ckpt = torch.load(tmp, weights_only=False)
    model_b.load_state_dict(ckpt["model"])
    opt_b.load_state_dict(ckpt["opt"])
    ema_b.load_state_dict(ckpt["ema"])
    os.remove(tmp)
    assert ema_b.num_updates == ema_a.num_updates
    for k, v in ema_a.shadow.items():
        assert torch.equal(ema_b.shadow[k], v), f"EMA shadow tensor mismatch at {k}"
    o_state = opt_b.state_dict()["state"]
    assert len(o_state) > 0, "optimizer state must contain per-parameter entries"
    ref = opt_a.state_dict()["state"]
    for pid, st in o_state.items():
        assert "step" in st and "exp_avg" in st and "exp_avg_sq" in st
        assert torch.equal(st["exp_avg"], ref[pid]["exp_avg"]), "optimizer exp_avg not restored"

    t = torch.full((4,), 0.3)
    noise = _tiny_batch(seed=7)
    model_a.eval(); model_b.eval()
    la = compute_loss(model_a, process, x0, args.train_eps, t=t, noise=noise).item()
    lb = compute_loss(model_b, process, x0, args.train_eps, t=t, noise=noise).item()
    assert abs(la - lb) < 1e-5, f"checkpoint reload mismatch: {la} vs {lb}"


def _check_samplers(args):
    """Every sampler runs, returns the right shape, and stays finite."""
    for sde, sampler in (("subvp", "em"), ("vp", "em"), ("ve", "pc"), ("subvp", "ode")):
        a = _test_args(sde)
        a.sampler, a.sample_steps = sampler, 4
        utils.set_seed(0)
        model, process = build_model(a).eval(), build_process(a)
        torch.nn.init.normal_(model.conv_out.weight, std=0.05)  # zero-init head => zero score => 0/0 in Langevin
        if sampler == "ode":  # keep RK45 cheap on a random network
            from sampler import ode_sample
            out = ode_sample(model, process, (2, 3, 32, 32), torch.device("cpu"), eps=a.eps, rtol=1e-1, atol=1e-1)
        else:
            out = run_sampler(model, process, a, torch.device("cpu"), 2)
        assert out.shape == (2, 3, 32, 32) and torch.isfinite(out).all(), f"{sde}/{sampler} bad output"


class _OracleModel:
    """Exact noise-predictor for data ~ N(mu, s^2): lets us test the samplers analytically."""

    training = False

    def __init__(self, process, mu, s):
        self.process, self.mu, self.s = process, mu, s

    def eval(self):
        return self

    def train(self, mode=True):
        return self

    def _t_from_cond(self, cond):
        if self.process.embedding_type == "fourier":
            return torch.log(torch.exp(cond) / self.process.sigma_min) / torch.log(
                torch.tensor(self.process.sigma_max / self.process.sigma_min))
        return cond / 999.0

    def __call__(self, x, cond):
        t = self._t_from_cond(cond)
        m = self.process.marginal_mean_coeff(t).view(-1, 1, 1, 1)
        std = self.process.marginal_std(t).view(-1, 1, 1, 1)
        score = -(x - m * self.mu) / (m ** 2 * self.s ** 2 + std ** 2)
        return -std * score  # noise prediction


def _check_oracle_sampling(args):
    """Reverse SDE / probability-flow ODE with the exact score must recover N(mu, s^2)."""
    mu, s = 0.5, 0.3
    for sde, sampler, steps in (("subvp", "em", 500), ("vp", "em", 500), ("ve", "pc", 300), ("subvp", "ode", 0)):
        a = _test_args(sde)
        a.sampler, a.sample_steps = sampler, steps
        utils.set_seed(0)
        process = build_process(a)
        out = run_sampler(_OracleModel(process, mu, s), process, a, torch.device("cpu"), 1024)
        m, sd = out.mean().item(), out.std().item()
        assert abs(m - mu) < 0.05 and abs(sd - s) < 0.05, f"{sde}/{sampler}: got mean {m:.3f} std {sd:.3f}, want {mu}/{s}"


def _check_langevin_zero_score(args):
    """A zero score (zero-init output head) must not produce inf/NaN in the Langevin corrector."""
    from sampler import pc_sample
    a = _test_args("ve")
    a.sampler, a.sample_steps = "pc", 3
    utils.set_seed(0)
    model, process = build_model(a).eval(), build_process(a)  # conv_out is zero-init => score == 0
    out = pc_sample(model, process, (2, 3, 32, 32), torch.device("cpu"), n_steps=3, eps=a.eps,
                    predictor="reverse_diffusion", corrector="langevin", snr=0.16)
    assert torch.isfinite(out).all(), "Langevin corrector must stay finite when the score norm is zero"


def _check_pc_reference_convention(args):
    """Reference-parity guards: PC uses descending linspace(T, eps, N) and the EM predictor uses
    the official fixed dt = -1/N; the sampler returns the final x_mean (denoise=True)."""
    from sampler import _predictor_em, pc_sample
    a = _test_args("subvp")
    process = build_process(a)
    x = torch.randn(2, 3, 4, 4)
    t = torch.full((2,), 0.5)

    class _FixedSDE:
        def sde(self, x, t):
            return torch.ones_like(x), torch.full((x.shape[0],), 0.5)

        def time_cond(self, t):
            return t

    drift_step = x + torch.ones_like(x) * (-1.0 / 7)  # score_fn = 0 -> pure drift with dt = -1/7
    _, x_mean = _predictor_em(lambda x, t: torch.zeros_like(x), _FixedSDE(), x, t, 7)
    assert torch.allclose(x_mean, drift_step), "EM predictor must use the reference dt = -1/N"

    class _ZeroModel:
        training = False
        def eval(self):
            return self
        def train(self, mode=True):
            return self
        def __call__(self, x, cond):
            return torch.zeros_like(x)

    utils.set_seed(0)
    out = pc_sample(_ZeroModel(), process, (2, 3, 32, 32), torch.device("cpu"), n_steps=4, eps=a.eps,
                    predictor="euler_maruyama", corrector="none")
    assert torch.isfinite(out).all()


def _check_ckpt_metadata(args, tmp="._test_meta.pt"):
    """Resume must refuse a mismatched SDE/dataset; eval must restore the saved SDE."""
    a_vp = _test_args("vp")
    a_vp.dataset = "fake"
    m = build_model(a_vp)
    utils.atomic_save({"model": m.state_dict(), "opt": torch.optim.Adam(m.parameters()).state_dict(),
                       "ema": utils.EMA(m).state_dict(), "epoch": 1, "step": 1, "args": vars(a_vp)}, tmp)
    ck = torch.load(tmp, weights_only=False)
    try:
        _check_ckpt_args(ck, _test_args("subvp"), context="resume")
        raise AssertionError("sde mismatch must raise ValueError")
    except ValueError:
        pass
    a_eval = _test_args("subvp")  # caller omits --sde vp on purpose
    _restore_ckpt_args(ck, a_eval)
    assert a_eval.sde == "vp" and a_eval.dataset == "fake", "eval must restore saved sde/dataset"
    os.remove(tmp)


def _check_cifar100(args):
    """CIFAR-100 is a supported dataset with its own registered FID reference."""
    a = parse_args(["--dataset", "cifar100"])
    assert a.dataset == "cifar100"
    assert utils.fid_reference_name("cifar100") == "cifar100-train"
    assert utils.fid_reference_name("cifar10") == "cifar10-train"
    assert utils.fid_reference_name("fake") == "cifar10-train"


def _check_metric_dependency(args):
    bad = copy.deepcopy(args)
    bad.metrics = ["phantom_metric"]
    bad.fid_num_samples = 2
    bad.fid_batch_size = 2
    bad.sample_steps = 2
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = utils.evaluate(lambda n: torch.zeros(n, 3, 32, 32), bad, torch.device("cpu"))
    assert result == {}, f"missing metric should be skipped, got {result}"
    assert any("phantom_metric" in str(w.message) for w in caught), "no warning emitted"


def _check_paths(args):
    explicit = os.path.join(".", "._test_data_root")
    assert utils.get_data_root(explicit) == explicit and os.path.isdir(explicit)
    os.rmdir(explicit)
    default = utils.get_data_root(None)
    assert isinstance(default, str) and os.path.isdir(default), "default data root not created"


def run_tests():
    args = _test_args()
    checks = [
        ("forward pass (subvp/vp/ve)", _check_forward),
        ("paper-size model (~62M)", lambda a: _check_paper_model()),
        ("SDE math", lambda a: _check_sde_math()),
        ("loss sanity", _check_loss_decreases),
        ("deterministic reproducibility", _check_determinism),
        ("checkpoint restart", _check_checkpoint),
        ("samplers (EM / PC / ODE)", _check_samplers),
        ("oracle-score sampling", _check_oracle_sampling),
        ("Langevin zero-score safety", _check_langevin_zero_score),
        ("PC reference conventions (dt=-1/N, x_mean)", _check_pc_reference_convention),
        ("checkpoint metadata validation", _check_ckpt_metadata),
        ("CIFAR-100 dataset + FID reference", _check_cifar100),
        ("metric dependency", _check_metric_dependency),
        ("path handling", _check_paths),
        ("run metadata (config/environment.json)", _check_run_metadata),
        ("P1 regressions (VP discretize, RNG resume, ODE NFE)", _check_p1),
        ("ODE noise-removal step", _check_ode_denoise),
    ]
    for name, fn in checks:
        try:
            fn(args)
        except Exception as e:  # noqa: BLE001 - surface a clear, user-facing reason
            print(f"Check failed: {name}: {e}")
            return 1
    print("All checks passed.")
    return 0


def _check_p1(args):
    """S3: VP uses the official exact-discrete drift, sub-VP keeps generic Euler; S4: RNG state round-trips;
    S6: ODE NFE is returned explicitly."""
    from process import SDE as _SDE
    x = torch.randn(2, 3, 4, 4)
    t = torch.full((2,), 0.5)
    n = 100
    vp = build_process(_test_args("vp"))
    f, g = vp.discretize(x, t, n)
    b = vp.beta(t)[0].item() / n
    assert torch.allclose(f, (math.sqrt(1 - b) - 1.0) * x, atol=1e-6) and torch.allclose(g, torch.full((2,), math.sqrt(b)))
    sub = build_process(_test_args("subvp"))
    fs, gs = sub.discretize(x, t, n)
    fe, ge = _SDE.discretize(sub, x, t, n)
    assert torch.equal(fs, fe) and torch.equal(gs, ge), "sub-VP must keep the generic Euler discretization"
    utils.set_seed(3)
    st = utils.get_rng_state()
    a1 = torch.randn(3)
    utils.set_rng_state(st)
    assert torch.equal(a1, torch.randn(3)), "RNG state must round-trip"
    from sampler import ode_sample
    a = _test_args("subvp")
    model = build_model(a).eval()
    torch.nn.init.normal_(model.conv_out.weight, std=0.05)
    out, nfe = ode_sample(model, build_process(a), (1, 3, 32, 32), torch.device("cpu"), eps=a.eps,
                          rtol=1e-1, atol=1e-1, return_nfe=True)
    assert out.shape == (1, 3, 32, 32) and nfe > 0 and not hasattr(ode_sample, "last_nfe")


def _check_ode_denoise(args):
    """The ODE sampler ends with one extra network call, the noise-removal step, unless it is turned off."""
    from sampler import ode_sample
    a = _test_args("subvp")
    process = build_process(a)
    calls = []

    class _Counting(_OracleModel):
        def __call__(self, x, cond):
            calls.append(1)
            return super().__call__(x, cond)

    out = {}
    for denoise in (True, False):
        calls.clear()
        utils.set_seed(0)
        out[denoise], nfe = ode_sample(_Counting(process, 0.0, 0.5), process, (4, 3, 4, 4), torch.device("cpu"),
                                       eps=a.eps, rtol=1e-2, atol=1e-2, return_nfe=True, denoise=denoise)
        assert len(calls) == nfe + int(denoise), f"denoise={denoise}: {len(calls)} calls for nfe={nfe}"
    assert not torch.equal(out[True], out[False]), "noise removal must change the samples"


def _check_run_metadata(args):
    import json
    import tempfile
    d = tempfile.mkdtemp()
    _check_git_sha_fallback()
    utils.write_run_metadata(args, d)
    cfg = json.load(open(__import__("glob").glob(os.path.join(d, "config.*.json"))[0]))
    env = json.load(open(__import__("glob").glob(os.path.join(d, "environment.*.json"))[0]))
    assert "args" in cfg and cfg["args"]["sde"] == args.sde and "git_sha" in cfg
    assert env["python"] and env["torch"] and "cuda_available" in env


def _check_git_sha_fallback():
    """Without a git binary (as in the Modal image) the SHA must come from GIT_SHA."""
    import subprocess
    from unittest import mock
    with mock.patch.object(subprocess, "run", side_effect=FileNotFoundError("git")), \
            mock.patch.dict(os.environ, {"GIT_SHA": "abc123"}):
        assert utils.git_sha() == "abc123", "GIT_SHA must be used when git is missing"


def main():
    args = parse_args()
    if args.test:
        sys.exit(run_tests())
    run_dir = os.path.dirname(os.path.abspath(args.checkpoint)) or "."
    utils.write_run_metadata(args, run_dir, utils.run_tag(args))
    if args.bench:
        bench(args)
    elif args.mode == "eval":
        evaluate_checkpoint(args)
    else:
        train(args)


if __name__ == "__main__":
    main()
