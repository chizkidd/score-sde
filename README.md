# SDE Diffusion

A PyTorch implementation of [Score-Based Generative Modeling through Stochastic Differential Equations](https://arxiv.org/abs/2011.13456) (Song et al., 2021) on CIFAR-10, based on the official `cifar10_ddpmpp_continuous` setup (differences are listed below): VP / **sub-VP** / VE SDEs, the DDPM++ UNet (62.9M parameters), Euler-Maruyama, Predictor-Corrector and probability-flow ODE samplers.

## What matches the paper

| Component | Here | Paper / official code |
|---|---|---|
| SDEs | `subvp` (default), `vp`, `ve` in `process.py` | Sec. 3, App. B; beta 0.1 to 20, sigma 0.01 to 50 |
| Network | DDPM++: BigGAN resblocks with in-block down/up-sampling, skip rescale 1/sqrt(2), attention at 16x16 and mid, GroupNorm(min(C/4, 32)), swish, nf=128, mult 1-2-2-2, 4 blocks, dropout 0.1 | `cifar10_ddpmpp_continuous`, except for attention in the up path (below); `--num_res_blocks 8` gives the "deep" variant (108.7M here) |
| Time input | `999 t` through sinusoidal embedding (VP / sub-VP), `log sigma` through Gaussian Fourier features (VE) | same |
| Loss | denoising score matching with sigma^2 weighting, written as noise prediction (`score = -eps_hat / std`, equivalent to the paper's sigma-scaled score network) | same objective |
| Training | Adam 2e-4, **5000-step warmup**, grad clip 1, batch 128, EMA 0.9999 with warmup, t in [1e-5, 1] | same for VP / sub-VP |
| Samplers | Euler-Maruyama (sub-VP / VP), reverse-diffusion predictor + Langevin corrector with snr 0.16 (VE), RK45 probability-flow ODE (rtol = atol = 1e-5); final noise-removal step | Sec. 4, Algorithms 1-2; ODE in App. D |
| Metrics | FID and Inception Score with the standard TF-Inception weights (`torch-fidelity`) against the CIFAR-10 train set | 50k samples |

## CIFAR-100 extension

`--dataset cifar100` trains the same unconditional model on CIFAR-100 (no architecture change; 32x32 RGB). FID uses the registered `cifar100-train` reference of the pinned `torch-fidelity==0.4.0`; IS-only evals do not open a reference dataset. CIFAR-10 stays the default paper-aligned baseline. Checkpoints record their SDE/dataset/model config in `args`: resuming with a conflicting `--sde`/`--dataset` fails with a clear error, and `--mode eval` uses the saved config (ignoring the matching flags, `--eps` included) so a checkpoint is never evaluated under the wrong SDE.

## Where it differs (on purpose)

- **Training length.** The paper trains 1.3M steps (about 3,300 epochs). The default 350 epochs is about 137k steps and the run below used 200 (78k steps), so expect a worse FID than the paper's (2.61 for DDPM++ cont. sub-VP with 50k samples, Table 3).
- **FID sample count** defaults to 10k (paper: 50k) to keep evaluation affordable. Sampling 10k images with 1000 steps costs about as much compute as 70 training epochs.
- **Attention in the up path.** At 16x16 this code attends after every residual block; the official code attends once. That adds four attention blocks, about 1.05M parameters (62.86M in total). The attention projections also use Xavier scale 1 instead of 0.1.
- **VE is further from the paper.** No NCSN++ (FIR resampling, progressive growing): all SDEs use DDPM++. Data stays in [-1, 1] (official VE: [0, 1]), EMA is 0.9999 (official VE: 0.999) and the loss is averaged over pixels (official VE: summed).
- No likelihood (bits/dim) evaluation.
- `--amp bf16` and `--compile` are optional speed-ups that are not in the paper; fp32 with TF32 matmuls is the default.

## Results

200 epochs (78,000 steps) of sub-VP, seed 42, full precision with TF32 matmuls. Samples come from the EMA weights with 1000-step Euler-Maruyama. On 10,000 samples the **FID is 7.39** and the Inception Score 8.38 (one training run, one sampling run; `results/eval_results.csv`). The paper reports an FID of 2.61 for this model, from 50,000 samples and about 17 times as many training steps; FID on fewer samples tends to come out higher, so the two numbers are not directly comparable.

![Samples at epoch 200](figures/samples_epoch_200.png)

Most samples read as vehicles, ships or animals, though many are blurry or misshapen.

![Progression](figures/progression.png)

Each grid starts from fresh noise, so cells do not correspond across epochs.

![Training loss](figures/train_loss.png)

The loss is 0.068 at epoch 25 and 0.063 at epoch 200. `python plot_results.py` redraws these three figures from `results/`.

**Compute and cost:** one NVIDIA L4 on Modal, about 18.8 hours of training, about $15.50 including CPU and memory. The FID/IS evaluation took another 6.6 hours and about $5.30, and the total with short test and benchmark runs was about $21 (billed, December 2026).

## Figures

How the sub-VP, VP and VE SDEs add noise to one CIFAR-10 image (data scaled to [-1, 1], as in `utils.get_dataset`; pixels clipped for display). No trained model involved.

![Forward SDEs](figures/forward_sdes.png)

Signal coefficient and noise standard deviation over time. VP and sub-VP share the signal curve, so only one of the two is visible.

![SDE marginals](figures/sde_marginals.png)

Redraw with `pip install matplotlib && python figures.py`.

## Quickstart

```bash
pip install -r requirements.txt

python train.py --test                    # correctness suite (a minute or two on CPU, no download)
python train.py --bench 30                # s/step and projected cost on this GPU
python train.py --dataset fake --epochs 1 --base_channels 32 --num_res_blocks 1 --max_train_batches 5

# full run, resumable (re-run the same command to continue), stops cleanly at the time budget.
# On an L4 an epoch takes about 335 s, so 350 epochs need several 9-hour sessions.
python train.py --sde subvp --epochs 350 --sample_every 25 --time_budget_hours 9 \
    --checkpoint /vol/sde/ckpt.pt --sample_dir /vol/sde/samples --log_csv /vol/sde/metrics.csv
```

```bash
# post-hoc evaluation of a trained checkpoint (any sampler / step count): sample grid + FID/IS
python train.py --mode eval --sde subvp --sampler em --sample_steps 1000 --fid_num_samples 10000 \
    --checkpoint /vol/sde/ckpt.pt --sample_dir /vol/sde/samples --log_csv /vol/sde/metrics.csv
```

Other SDEs and samplers: `--sde ve` (uses the PC sampler by default), `--sde vp`, `--sampler {em,pc,ode}`.

## Modal runs

`modal_app.py` is a thin execution layer around `train.py` (image with pinned torch and torch-fidelity, local source packaged
in, named Volume `score-sde` mounted at `/vol`, `volume.commit()` every 5 minutes and when the
run ends, `volume.reload()` before reads). Install the CLI (`pip install modal`) and authenticate
(`modal token new`), then:

```bash
modal run modal_app.py::preflight                          # no GPU: imports, versions, volume check
# GPU is chosen by env var: MODAL_GPU=A100 modal run ... (default L4)
modal run modal_app.py::smoke                    # tiny train + commit/reload verification
modal run modal_app.py::bench    --steps 30       # measured s/step and projected cost
modal run modal_app.py::train    --sde subvp --epochs 350 --time-budget-hours 9   # re-run to resume
modal run modal_app.py::evaluate --checkpoint /vol/runs/sde/ckpt.pt --sample-steps 1000   # FID on 1,000 samples unless --fid-num-samples
```

Checkpoints, samples, metrics and caches live under `/vol`.

## Repository structure

```
score-sde/
├── train.py          # CLI: train / eval, EMA, checkpoint/resume, --bench, --test
├── modal_app.py      # Modal execution layer: preflight / smoke / bench / train / evaluate
├── model.py          # DDPM++ UNet
├── process.py        # VP / sub-VP / VE SDEs (marginals, drift/diffusion, score, discretization)
├── sampler.py        # Euler-Maruyama, Predictor-Corrector, probability-flow ODE
├── utils.py          # seeding, data, EMA, FID/IS, atomic checkpoints, CSV logging
├── figures.py        # draws the figures that need no trained model
├── plot_results.py   # redraws the result figures from results/
├── results/          # metrics, FID/IS and sample grids
├── figures/          # images shown above
├── requirements.txt
└── .github/workflows/ci.yml
```

## References

```bibtex
@inproceedings{
    song2021scorebased,
    title={Score-Based Generative Modeling through Stochastic Differential Equations},
    author={Yang Song and Jascha Sohl-Dickstein and Diederik P Kingma and Abhishek Kumar and Stefano Ermon and Ben Poole},
    booktitle={International Conference on Learning Representations},
    year={2021},
    url={https://openreview.net/forum?id=PxTIG12RRHS}
}
```
