# DeepSeek-V4-Flash GRPO on ROCm with RL-Kernel

Last updated: 12/11/2026.

This example uses official verl with RL-Kernel's external ROCm Engine Plugin
for the original 43-layer DeepSeek-V4-Flash model. **Plugin GPU regression is
NOT_RUN.** AMD's earlier M2F-1–3 runs are reported by the project owner; their
source/image/configuration receipts are unavailable. They do not qualify this
new Plugin path. Keep this contribution as a Draft until AMD regression passes.

## Extension boundaries

The example delegates to RL-Kernel's packaged `dsv4_rocm_m2f1` configuration and
ultimately runs `python -m verl.trainer.main_ppo`. All ROCm implementation stays
in RL-Kernel; verl retains its native Trainer, workers, scheduling, model and
optimizer lifecycle, and bucket transport.

| Interface | RL-Kernel setting |
| --- | --- |
| `actor_rollout_ref.model.external_lib` | `rl_engine.integrations.orchestrators.verl.plugin` |
| EngineRegistry backend | `rlk_dsv4_rocm` (`language_model`, vendor `amd`) |
| `actor_rollout_ref.actor.megatron.strategy` | `rlk_dsv4_rocm` |
| `actor_rollout_ref.rollout.engine_kwargs.vllm.worker_cls` | `rl_engine.integrations.engines.rollout.vllm.plugin_worker.DSV4ROCmWorker` |
| `actor_rollout_ref.rollout.engine_kwargs.vllm.worker_extension_cls` | `rl_engine.integrations.engines.rollout.vllm.plugin_worker.DSV4ROCmWorkerExtension` |

Actor's outer `strategy` remains `megatron`. The configuration selects V1 sync
training, hybrid GPU reuse, vLLM asynchronous serving with raw logprobs,
`checkpoint_engine.backend=naive`, and level-one sleep. Versioned named tensors
use the pinned official IPC receiver and real vLLM loader/readback interfaces.
The original frozen FP4/FP8 bases remain quantized; native BF16/FP32 trainable
state is updated. No LoRA or full-parameter RL result is claimed.

## Compatible candidate runtime

Install on two eight-GPU gfx942/MI308X nodes with shared model/data/output paths.
Use the same compiled environment on both hosts:

| Component | Pin |
| --- | --- |
| Official verl | `cc35929bf8eedf5f3eb7c4ace3441dfd9f6d4c0e` |
| RL-Kernel | `c85db2d3121425dc9780f1e4e8b4c2220da3f61c` (RL-Kernel #1037 candidate) |
| vLLM | `c07d58dc82d75f7d1a947b3264b460384ec3e18d` |
| Megatron-Core | `97b50bdd936022ef58031c35db6d10581c181be0` |
| PyTorch / AITER / Transformers | `2.13.0+rocm10.0.0` / `amd-aiter==0.1.29` / `5.13.1` |

This documentation lives on main, but its executable example targets the
immutable official verl pin above. It does not establish compatibility with
latest verl or CUDA's pin. RL-Kernel checks VCS source identities and records
actual driver/HIP/RCCL, Triton, TE and Bridge versions on each worker. Missing
provenance, wrong topology or mismatched runtime fails closed. Build details,
historical dependency-image reference and remaining AMD provenance gaps are
in the [Plugin Recipe](https://github.com/RL-Align/recipes/blob/main/models/deepseek-v4/rocm/full-43l-no-dp/PLUGIN.md).
Do not treat that historical image as a qualified Plugin image.

## Run M2F-1

Use a dedicated Ray cluster with exactly the two GPU hosts, eight GPUs each,
and NODE_IPS in official verl's lexicographic node-IP order. Activate the
pinned official verl environment and install the reviewed RL-Kernel checkout
with `python -m pip install --no-deps -e .`. Use the original checkpoint,
tokenizer and native DAPO-Math-17k reward/data fields used for the AMD workload.

```bash
export DEVICE=rocm
export RL_KERNEL_COMMIT=c85db2d3121425dc9780f1e4e8b4c2220da3f61c
export MODEL_PATH=/shared/models/DeepSeek-V4-Flash
export TRAIN_DATA=/shared/data/dapo-train.parquet
export VALIDATION_DATA=/shared/data/dapo-val.parquet
export NODE_IPS=10.0.0.1,10.0.0.2  # replace with ordered actual node IPs
export RAY_ADDRESS=10.0.0.1:6379
export OUTPUT=/shared/runs/m2f1-plugin-qualification  # fresh shared directory
# Set these from the actual AMD launch configuration, not official defaults.
export LR WEIGHT_DECAY
STEPS=3 bash examples/grpo_trainer/run_deepseek_v4_flash_rlkernel.sh
```

`PYTHON` selects the interpreter; `STEPS` defaults to three and must be at least
three. `NODE_IPS` orders Actor PP stages and the corresponding node-local
Rollout engines. M2F-1 fixes Actor TP1/PP2/EP8, 22/21 original layers, dense
DP8/expert DP1; Rollout uses two independent TP8/PP1/EP1 engines. Actual physical
GPU and communicator membership are checked before admission. Other topology
profiles remain blocked in the Plugin launcher.

The public configuration retains 8 prompts × 16 responses, 1024/7168 token
caps, seed 1234, no KL, one PPO epoch, Adam betas 0.9/0.999 and clip 1.0.
`LR` and `WEIGHT_DECAY` are mandatory because the old native runner and official
verl have different defaults. Exact equivalence with AMD's historical optimizer,
dataset and binaries cannot be established without the corresponding artifacts.
`--dry-run` only prints a plan and does not pass runtime or training checks.

## Regression evidence

RL-Kernel records actual placement and runtime, per-version policy manifests,
every Actor rank's effective update and both Rollout engines' eight TP worker
readbacks. Acceptance requires at least three effective GRPO updates, finite
nonzero gradients, changed trainable weights, zero valid-response raw FP32
logprob bit mismatches, and zero mean absolute difference. Missing or stale
evidence fails; native trainer metrics retain throughput and phase/step times,
while worker receipts retain sync latency and peak GPU memory.

After qualification, collect five warmups and twenty measured steps where
resources permit. Use `STEPS=28` in a fresh run and inspect steps 9–28:

```bash
python -m rl_engine.integrations.orchestrators.verl.m2f1_report "$OUTPUT" \
  --warmup 8 --measured 20 > "$OUTPUT/performance.json"
```

Keep native logs and all receipts. Compare with AMD only under matched
configuration; historical comparison and new Plugin GPU regression remain
pending. CPU contract checks and receipt consistency checks do not independently
prove GPU execution, capacity, zero mismatch or a performance improvement.
