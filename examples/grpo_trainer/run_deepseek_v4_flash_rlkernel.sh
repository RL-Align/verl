#!/usr/bin/env bash
# Copyright 2026 Individual Contributor
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
set -euo pipefail

# ---- user-adjustable: pinned runtime and acceptance are documented in
# docs/advance/rl_kernel_rocm_zero_mismatch.md ----
DEVICE=${DEVICE:-rocm}
STEPS=${STEPS:-3}
PYTHON=${PYTHON:-python}
: "${MODEL_PATH:?Original 43-layer DeepSeek-V4-Flash directory}"
: "${TRAIN_DATA:?Native DAPO-Math-17k training parquet}"
: "${VALIDATION_DATA:?Matching validation parquet}"
: "${NODE_IPS:?Ordered Ray node IPs, stage0-node,stage1-node}"
: "${RAY_ADDRESS:?Existing two-node Ray cluster address}"
: "${OUTPUT:?Fresh absolute shared run directory}"
: "${RL_KERNEL_COMMIT:?Reviewed 40-character RL-Kernel Plugin commit}"
: "${LR:?Learning rate from the AMD launch configuration}"
: "${WEIGHT_DECAY:?Weight decay from the AMD launch configuration}"
# ---- derived defaults ----
if [[ "$DEVICE" != rocm ]]; then
  echo "This candidate requires DEVICE=rocm; see the CUDA RL-Kernel example for CUDA." >&2
  exit 2
fi
exec "$PYTHON" -m rl_engine.integrations.orchestrators.verl.plugin_launch \
  --profile M2F-1 --checkpoint "$MODEL_PATH" \
  --train "$TRAIN_DATA" --validation "$VALIDATION_DATA" \
  --node-ips "$NODE_IPS" --ray-address "$RAY_ADDRESS" --output "$OUTPUT" \
  --steps "$STEPS" --learning-rate "$LR" --weight-decay "$WEIGHT_DECAY" "$@"
