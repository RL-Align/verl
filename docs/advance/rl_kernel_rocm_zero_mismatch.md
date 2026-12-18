# Zero-mismatch GRPO on DeepSeek-V4-Flash (ROCm) with RL-Kernel

Last updated: 12/18/2026.

[RL-Kernel](https://github.com/RL-Align/RL-Kernel) runs GRPO on the original 43-layer
DeepSeek-V4-Flash on AMD Instinct gfx942 GPUs with every sampled token's rollout log-prob
bit-identical to the actor's recompute. verl and vLLM need no change: RL-Kernel registers a
Megatron-based engine (`rlk_dsv4_rocm`) through `model.external_lib` and supplies the rollout
model through vLLM's `worker_cls` / `worker_extension_cls`. For the CUDA LoRA path, see
[Zero-mismatch RL on DeepSeek-V4 with RL-Kernel](rl_kernel_zero_mismatch.md).

Supported: DeepSeek-V4-Flash (43 layers), two nodes with eight gfx942 GPUs each, the M2F-1,
M2F-2 and M2F-3 layouts below. The original FP4/FP8 projection and expert weights stay frozen;
the 834 BF16/FP32 tensors (embedding, output layer, norms, mHC, router, attention sink,
compressor and indexer parameters) are trained and synced to the rollout. The example script is
`examples/grpo_trainer/run_deepseek_v4_flash_rlkernel.sh`.

## Pinned versions

The example is tested with this set. RL-Kernel checks the verl, vLLM, Megatron-Core and
RL-Kernel source commits on every worker and refuses to start on a mismatch.

| Component | Version |
| --- | --- |
| verl | `cc35929bf8eedf5f3eb7c4ace3441dfd9f6d4c0e` |
| RL-Kernel | `15b25b946232466fbd94e1c5dc0b0fb035ceae8c` (`dsv4-rocm`, RL-Align/RL-Kernel#1248) |
| vLLM | `c07d58dc82d75f7d1a947b3264b460384ec3e18d` |
| Megatron-Core | `97b50bdd936022ef58031c35db6d10581c181be0` |
| PyTorch | `2.13.0+rocm10.0.0` |
| AITER / Transformers | `amd-aiter==0.1.29` / `5.13.1` |

```bash
git clone https://github.com/verl-project/verl.git verl-pinned
git -C verl-pinned checkout cc35929bf8eedf5f3eb7c4ace3441dfd9f6d4c0e
git clone https://github.com/RL-Align/RL-Kernel.git
git -C RL-Kernel checkout 15b25b946232466fbd94e1c5dc0b0fb035ceae8c
python -m pip install --no-deps -e RL-Kernel
```

Install verl, vLLM and Megatron-Core from the commits above (as VCS installs, so that their
commits can be checked). Use the same image on both nodes. The
[RL-Kernel ROCm recipe](https://github.com/RL-Align/recipes/tree/main/models/deepseek-v4/rocm/full-43l-no-dp)
has the image build and the container launch.

## Parallel layouts

All layouts use the original 43 layers, actor PP2 (22 / 21 layers, one stage per node), TP1 and
CP1. The actor and the rollout share the 16 GPUs in sequential phases; each rollout engine is
node-local.

| Profile | Actor TP / PP / EP | Actor dense DP / expert DP | Rollout TP | Rollout engines |
| --- | --- | --- | ---: | ---: |
| M2F-1 | 1 / 2 / 8 | 8 / 1 | 8 | 2 |
| M2F-2 | 1 / 2 / 8 | 8 / 1 | 4 | 4 |
| M2F-3 | 1 / 2 / 4 | 8 / 2 | 8 | 2 |

Cross-node rollout TP and cross-node actor EP (M2F-4 / M2F-5) are not supported; the launcher
refuses them.

## Turning it on

Start a Ray cluster with exactly the two GPU nodes (eight GPUs each). Set `RL_KERNEL_COMMIT` and
`VERL_FILE_LOGGER_PATH` before `ray start`, since the Ray workers inherit that environment. Then,
on the head node:

```bash
export MODEL_PATH=/models/DeepSeek-V4-Flash
export TRAIN_DATA=/data/dapo-math-17k/train.parquet
export VALIDATION_DATA=/data/dapo-math-17k/test.parquet
export NODE_IPS=10.0.0.1,10.0.0.2        # sorted; the first node holds PP stage 0
export RAY_ADDRESS=10.0.0.1:6379
export OUTPUT=/shared/runs/dsv4-m2f1    # shared path, must not exist
export RL_KERNEL_COMMIT=15b25b946232466fbd94e1c5dc0b0fb035ceae8c

PROFILE=M2F-1 STEPS=3 bash examples/grpo_trainer/run_deepseek_v4_flash_rlkernel.sh \
  --lr-decay-style linear --fixed-data-order
```

The script calls RL-Kernel's launcher. It checks the checkpoint (43 layers), the Ray nodes and the
source commits, then runs `python -m verl.trainer.main_ppo` with RL-Kernel's packaged
`dsv4_rocm_m2f1` config. The RL-Kernel part of that config:

| Setting | Value |
| --- | --- |
| `actor_rollout_ref.model.external_lib` | `rl_engine.integrations.orchestrators.verl.plugin` |
| `actor_rollout_ref.actor.megatron.strategy` | `rlk_dsv4_rocm` |
| `actor_rollout_ref.rollout.engine_kwargs.vllm.worker_cls` | `rl_engine.integrations.engines.rollout.vllm.plugin_worker.DSV4ROCmWorker` |
| `actor_rollout_ref.rollout.engine_kwargs.vllm.worker_extension_cls` | `rl_engine.integrations.engines.rollout.vllm.plugin_worker.DSV4ROCmWorkerExtension` |

Training settings: 8 prompts x 16 responses per step, 1024 / 7168 prompt / response tokens, one
PPO epoch, no KL loss, Adam (0.9, 0.999), learning rate 1e-4, weight decay 0, gradient clip 1.0.

Launcher options (extra arguments of the script):

| Option | Effect |
| --- | --- |
| `--lr-decay-style linear` | Decays the learning rate linearly to 0 over `STEPS` (default: constant). |
| `--fixed-data-order` | `data.shuffle=False`. |
| `--no-per-request-seed` | Keeps verl's sampling parameters. By default each request is seeded from its dataset index and replicate number. |
| `--no-deterministic-batch-order` | Keeps verl's batch order (completion order). By default the batch is ordered by dataset index and the micro-batches by token rows. |
| `--record-raw-data` | Writes raw samples, micro-batch tensors, gradient hashes and timers (debugging; not for performance runs). |
| `--dry-run` | Prints the resolved command only. |

The per-request seed and the deterministic batch order are needed only to compare different
layouts with each other; train–rollout agreement within a run does not depend on them.

## Checking it

In every actor update, RL-Kernel compares the recomputed FP32 log-prob of each valid response
token with the rollout's raw FP32 log-prob bit for bit; one mismatch stops the run. After each
weight sync, every rollout TP worker reads the synced tensors back and checks them against the
actor's manifest. When the trainer exits, the launcher checks these records and writes
`$OUTPUT/qualification.json` (`status: RECEIPTS_VERIFIED`, `mismatch_count: 0`).

For a performance run, use a new `OUTPUT` with `STEPS=28` and summarize steps 9-28:

```bash
python -m rl_engine.integrations.orchestrators.verl.m2f1_report "$OUTPUT" \
  --warmup 8 --measured 20 > "$OUTPUT/performance.json"
```

## Results

2 x 8 AMD Instinct gfx942 GPUs, DAPO-Math-17k (rows 128-151 of the training file, 8 prompts per
step), three GRPO updates per layout with `--lr-decay-style linear --fixed-data-order`:

| Profile | Response tokens compared (updates 1 / 2 / 3) | Mismatched tokens | Mean abs. log-prob diff |
| --- | --- | ---: | ---: |
| M2F-1 | 149,761 / 409,624 / 387,307 | 0 | 0.0 |
| M2F-2 | 149,761 / 409,624 / 387,307 | 0 | 0.0 |
| M2F-3 | 149,761 / 409,624 / 387,307 | 0 | 0.0 |

With the default seed and batch order, M2F-2, M2F-3 and a second M2F-1 run produce the same
samples, gradients and trained weights as M2F-1 in all three updates.

M2F-1, 28 steps on the full training set (8 warmup, 20 measured): 0 mismatched tokens in every
step; 5,034.9 s per step, 81.0 response tokens/s rollout throughput, 55.2 s weight sync, 116.5 GiB
peak allocated memory per GPU.

The runs used `80efd9dd`, the pre-merge head of RL-Align/RL-Kernel#1248; its runtime code is
identical to the pinned commit. These results cover the three layouts above on gfx942. Other AMD GPUs, cross-node TP/EP and
longer runs have not been validated.
