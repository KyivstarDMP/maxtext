# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Exercise a joint MoE logging step with expert columns split across two JAX processes."""

import os
import socket
import subprocess
import sys

import jax
from jax.sharding import NamedSharding, PartitionSpec as P
import numpy as np


def _check_joint_sample(axis_type):
  # Initialize distributed JAX before importing trainer dependencies that may query devices.
  from maxtext.common import metric_logger, moe_metrics  # pylint: disable=import-outside-toplevel

  mesh = jax.make_mesh((2,), ("fsdp",), axis_types=(axis_type,))

  def place(data, spec):
    return jax.make_array_from_callback(data.shape, NamedSharding(mesh, spec), lambda index: data[index])

  experts = np.arange(1, 9, dtype=np.float32).reshape(2, 4)
  sharded = place(experts, P(None, "fsdp"))
  assert not sharded.is_fully_addressable and not sharded.is_fully_replicated
  replicated = place(np.ones(2, dtype=np.float32), P())
  metrics = {
      "scalar": {"learning/loss": place(np.array(1.25, np.float32), P())},
      "moe_sample": {
          "counts": place(experts.astype(np.int32), P(None, "fsdp")),
          "batches": replicated,
          "drop": np.zeros(2),
          "combine": sharded,
          "routed_sq": replicated,
          "shared_sq": replicated,
          "expert_grad_rms": sharded,
          "expert_update_ratio": sharded,
      },
      "moe_reference": {
          "topk_overlap/uk": place(np.array([0.25, 0.75], np.float32), P("fsdp")),
          "top1_match_fraction": replicated,
      },
  }
  metric_logger._materialize_metric_scalars(metrics)  # pylint: disable=protected-access
  assert metrics["moe_sample"]["counts"].dtype == np.int32
  moe_metrics.Window().expand(metrics, flush=True)
  row = metric_logger._prepare_metrics_for_json(metrics, 19, "smoke")  # pylint: disable=protected-access
  for key in ("expert_token_counts", "expert_grad_rms_by_expert", "expert_update_ratio_by_expert"):
    np.testing.assert_array_equal(row["learning/moe_" + key], experts)
  assert row["learning/moe_expert_grad_rms"] == 4.5
  assert row["eval/moe_topk_overlap/uk"] == 0.5
  assert row["eval/moe_top1_match_fraction"] == 1.0
  assert row["learning/loss"] == 1.25


def test_joint_sample_on_two_processes():
  """Both processes must see the global matrices, with no extra process dimension."""
  env = {
      k: v
      for k, v in os.environ.items()
      if not k.startswith(("JAX_", "TPU_", "LIBTPU_", "XML_OUTPUT_FILE", "GTEST_")) and not k.lower().endswith("_proxy")
  }
  env.update(
      JAX_PLATFORMS="cpu",
      JAX_CPU_COLLECTIVES_IMPLEMENTATION="gloo",
      XLA_FLAGS="--xla_force_host_platform_device_count=1",
      PYTHONPATH=os.pathsep.join(sys.path),
  )
  with socket.socket() as listener:
    listener.bind(("127.0.0.1", 0))
    address = f"127.0.0.1:{listener.getsockname()[1]}"
  workers = []
  try:
    for rank in range(2):
      cmd = [sys.executable, __file__, address, str(rank)]
      workers.append(subprocess.Popen(cmd, env=env))  # pylint: disable=consider-using-with
    for worker in workers:
      assert worker.wait(timeout=120) == 0
  finally:
    for worker in workers:
      if worker.poll() is None:
        worker.kill()
        worker.wait()


if __name__ == "__main__":
  jax.distributed.initialize(
      coordinator_address=sys.argv[1], num_processes=2, process_id=int(sys.argv[2]), initialization_timeout=60
  )
  try:
    for mode in (jax.sharding.AxisType.Auto, jax.sharding.AxisType.Explicit):
      _check_joint_sample(mode)
  finally:
    jax.distributed.shutdown()
