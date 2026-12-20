# Copyright 2023–2026 Google LLC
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


"""Tests for passive Gemma 4 CPT telemetry."""

import functools
from pathlib import Path
from types import SimpleNamespace

from flax import nnx
from flax.core.spmd import logical_axis_rules
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from maxtext.common import moe_metrics as mm
from maxtext.common import train_state_nnx
from maxtext.configs import pyconfig, types
from maxtext.models import models
from maxtext.trainers.pre_train import train
from maxtext.utils import maxtext_utils


def test_sampling():
  config = types.MoEGeneral()
  assert mm.sampling(config, 1000) == mm.Sample.OFF
  config = types.MoEGeneral(
      moe_routing_metrics=True, moe_routing_metrics_interval=2, moe_gradient_metrics=True, moe_gradient_metrics_interval=3
  )
  assert [mm.sampling(config, i) for i in (1, 2, 3, 6)] == [
      mm.Sample.LOAD,
      mm.Sample.ROUTING,
      mm.Sample.LOAD | mm.Sample.GRADIENT,
      mm.Sample.ROUTING | mm.Sample.GRADIENT,
  ]
  with pytest.raises(ValueError, match="moe_metrics_log_interval"):
    types.MoEGeneral(moe_metrics_log_interval=0)


@pytest.mark.parametrize("axis_type", [jax.sharding.AxisType.Auto, jax.sharding.AxisType.Explicit])
def test_sharded_routes(axis_type):
  mesh = jax.make_mesh((4,), ("data",), axis_types=(axis_type,))
  sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("data"))

  def stats(logits, mask):
    _, ids = jax.lax.top_k(logits, 2)
    return mm.route_stats(mm.Sample.ROUTING | mm.Sample.GRADIENT, logits, ids, jnp.ones_like(ids) * 0.5, mask)

  with jax.set_mesh(mesh):
    logits = jax.device_put(np.tile(np.eye(4, dtype=np.float32)[:, None, :], (1, 2, 1)), sharding)
    mask = jax.device_put(np.array([[1, 1], [1, 0], [0, 1], [0, 0]], bool), sharding)
    result = jax.jit(stats)(logits, mask)
    np.testing.assert_array_equal(result["counts"], [4, 3, 1, 0])
    np.testing.assert_array_equal(result["combine"], [2, 1.5, 0.5, 0])
    np.testing.assert_allclose(result["topk_probability_mass"], 4 * (np.e + 1) / (np.e + 3), rtol=1e-6)
    assert result["topk_margin"] == 0
    assert result["router_logits_ms"] == 1


def test_unequal_windows():
  window = mm.Window()

  def sample(expert, tokens, flush):
    ids = jnp.full((1, tokens, 1), expert)
    stats = mm.route_stats(
        mm.Sample.ROUTING, jnp.zeros((1, tokens, 2)), ids, jnp.ones_like(ids), jnp.ones((1, tokens), bool)
    )
    sample = {key: np.asarray([value]) for key, value in stats.items()}
    sample["drop"] = np.array([0.25])
    metrics = {"moe_sample": sample, "scalar": {}}
    window.expand(metrics, flush)
    return metrics

  assert not sample(0, 3, False)["scalar"]
  output = sample(1, 1, True)
  np.testing.assert_array_equal(output["moe_matrices"]["learning/moe_expert_token_counts"], [[3, 1]])
  for name, expected in (
      ("expert_load_cv", 0.5),
      ("expert_max_load_ratio", 1.5),
      ("inactive_expert_fraction", 0),
      ("router_entropy", 1),
      ("topk_probability_mass", 0.5),
      ("dropped_assignment_fraction", 0.25),
  ):
    assert output["scalar"]["learning/moe_" + name] == pytest.approx(expected)
  assert sample(1, 2, True)["scalar"]["learning/moe_inactive_expert_fraction"] == 0.5


def test_reference_and_restart(tmp_path):
  path = tmp_path / "probe.npz"
  ids = np.array([[[[0, 1], [2, 3]]]], np.int32)
  probs = np.array([[[[0.5, 0.5, 0, 0], [0, 0, 0.5, 0.5]]]], np.float32)
  tokens = np.array([[2, 0]], np.int32)
  np.savez(path, inputs=tokens, inputs_position=tokens * 0, inputs_segmentation=tokens)
  config = SimpleNamespace(
      moe_reference_batch_path=str(path),
      metrics_dir=tmp_path,
      max_target_length=2,
      vocab_size=4,
      num_decoder_layers=1,
      num_experts=4,
      num_experts_per_tok=2,
  )
  batch, cache = mm.reference_batch(config)
  with pytest.raises(ValueError, match="seed reference missing"):
    mm.load_reference(cache, config, batch)
  mm.save_reference(cache, {"ids": ids, "probabilities": probs})
  reference = mm.load_reference(cache, config, batch)
  mask = batch["inputs_segmentation"] != 0
  compare = jax.jit(mm.drift)
  for current, expected in (
      (reference, [1, 1, 0, 0]),
      ({"ids": ids[..., ::-1], "probabilities": probs}, [0, 1, 0, 0]),
      ({"ids": ids[:, :, ::-1], "probabilities": probs[:, :, ::-1]}, [0, 0, np.log(2), 2]),
  ):
    values = compare(reference, current, mask)
    for name, value in zip(("top1_match_fraction", "topk_overlap", "js_divergence", "topk_load_l1"), expected):
      np.testing.assert_allclose(values[name], [value], atol=1e-6)
  np.savez(path, inputs=tokens + 1, inputs_position=tokens * 0, inputs_segmentation=tokens)
  assert mm.reference_batch(config)[1] != cache


def test_gradient_only_window_keeps_scalar_and_heatmap_distinct():
  metrics = {
      "scalar": {},
      "moe_sample": {
          "combine": np.array([[1.0, 3.0]]),
          "routed_sq": np.array([4.0]),
          "shared_sq": np.array([16.0]),
          "expert_grad_rms": np.array([[0.125, 0.375]]),
      },
  }
  mm.Window().expand(metrics, flush=True)
  assert metrics["scalar"]["learning/moe_routed_shared_output_rms_ratio"] == 0.5
  assert metrics["scalar"]["learning/moe_expert_grad_rms"] == 0.25
  np.testing.assert_array_equal(metrics["moe_matrices"]["learning/moe_expert_grad_rms_by_expert"], [[0.125, 0.375]])
  assert set(metrics["scalar"]).isdisjoint(metrics["moe_matrices"])


def test_nested_scan_order_and_actual_updates():
  def tree(offset):
    def layer(rows):
      # [expert * rows, block, (local layer), column] with param_scan_axis=1.
      w = jnp.broadcast_to(jnp.array(rows)[None, ..., None], (4, *np.shape(rows), 2)) + offset
      return {"mlp": {"moe_block": {"MoeBlock_0": {"wi": w, "gate": {"kernel": w}}, "shared_experts": {"wo": w}}}}

    return {
        "decoder": {
            "scanned_blocks": {"local_layers": layer([[1, 2], [4, 5]]), "global_layer": layer([3, 6])},
            "layers_remainder": layer([7]),
        }
    }

  stats = mm.parameter_stats(tree(0), tree(1), tree(2), axis=1, experts=2)
  values = np.arange(1, 8)
  np.testing.assert_allclose(stats["router_grad_rms"], values + 2)
  np.testing.assert_allclose(stats["shared_expert_grad_rms"], values + 2)
  for expert in (0, 1):
    np.testing.assert_allclose(stats["expert_grad_rms"][:, expert], values + 2)
    np.testing.assert_allclose(stats["expert_update_ratio"][:, expert], 1 / values)


@pytest.mark.parametrize("sparse, accumulation, explicit", [(False, 1, False), (True, 2, False), (True, 1, True)])
def test_gemma4_train_step_parity(tmp_path, sparse, accumulation, explicit):
  """Exercise the real six-layer Gemma scan, optimizer, diagnostics and read-only probe."""
  config = pyconfig.initialize(
      ["", str(Path(pyconfig.__file__).with_name("base.yml"))],
      model_name="gemma4-26b",
      run_name="moe_metrics",
      hardware="cpu",
      attention="dot_product",
      megablox=False,
      sparse_matmul=sparse,
      scan_layers=True,
      dtype="float32",
      shard_mode="explicit" if explicit else "auto",
      gradient_accumulation_steps=accumulation,
      jax_cache_dir=str(tmp_path / "jax_cache"),
      weight_dtype="float32",
      dropout_rate=0.0,
      max_target_length=8,
      per_device_batch_size=1,
      moe_routing_metrics=True,
      moe_gradient_metrics=True,
      moe_reference_metrics=True,
      moe_reference_batch_path=str(tmp_path / "batch.npz"),
  ).replace(
      emb_dim=16,
      num_query_heads=4,
      num_kv_heads=2,
      head_dim=4,
      global_head_dim=8,
      global_num_kv_heads=2,
      mlp_dim=16,
      moe_mlp_dim=8,
      num_experts=4,
      num_experts_per_tok=2,
      vocab_size=32,
      num_decoder_layers=6,
      metrics_dir=str(tmp_path),
  )
  axis_type = jax.sharding.AxisType.Explicit if explicit else jax.sharding.AxisType.Auto
  mesh = jax.sharding.Mesh(
      maxtext_utils.create_device_mesh(config), config.mesh_axes, axis_types=(axis_type,) * len(config.mesh_axes)
  )
  inputs = np.arange(32, dtype=np.int32).reshape(4, 8)
  probe = {"inputs": inputs, "inputs_position": inputs % 8, "inputs_segmentation": (inputs % 8 < 7).astype(np.int32)}
  np.savez(config.moe_reference_batch_path, **probe, mask_uk=inputs < 16, mask_en=inputs >= 16)
  batch = jax.tree.map(
      lambda x: np.tile(x, (accumulation, 1)),
      {**probe, "targets": inputs ^ 1, "targets_segmentation": probe["inputs_segmentation"]},
  )
  with jax.set_mesh(mesh), logical_axis_rules(config.logical_axis_rules):

    def init():
      model = models.Transformer(config, mesh, None, rngs=nnx.Rngs(12))
      optimizer = nnx.Optimizer(model, optax.adam(0.01), wrt=nnx.Param)
      return train_state_nnx.TrainStateNNX(model, optimizer)

    initial = nnx.jit(init)()
    shardings = jax.tree.map(lambda x: x.sharding, nnx.state(initial.model, nnx.Param))
    graph, state = nnx.split(initial)
    compare = train._build_moe_probe(config, graph, state, mesh, 0)
    seed = compare(state)
    np.testing.assert_allclose(seed["topk_overlap"], np.ones(6))
    np.testing.assert_allclose(seed["topk_overlap/uk"], np.ones(6))
    np.testing.assert_allclose(seed["js_divergence"], 0, atol=1e-6)
    step = functools.partial(train.train_step, graph, config, None, shardings)
    baseline, base_metrics = jax.jit(step)(state, batch)
    assert "moe_sample" not in base_metrics
    if sparse:
      _, ordinary = jax.jit(functools.partial(step, sample=mm.sampling(config, 1)))(state, batch)
      assert set(ordinary["moe_sample"]) == {"counts", "drop", "batches"}
      np.testing.assert_array_equal(ordinary["scalar"]["learning/loss"], base_metrics["scalar"]["learning/loss"])
    sampled, result = jax.jit(functools.partial(step, sample=mm.Sample.ROUTING | mm.Sample.GRADIENT))(state, batch)
    for name in ("loss", "moe_lb_loss", "grad_norm", "raw_grad_norm"):
      np.testing.assert_array_equal(base_metrics["scalar"]["learning/" + name], result["scalar"]["learning/" + name])
    assert jax.tree.structure(baseline) == jax.tree.structure(sampled)
    for left, right in zip(jax.tree.leaves(baseline), jax.tree.leaves(sampled)):
      if jax.dtypes.issubdtype(left.dtype, jax.dtypes.prng_key):
        left, right = jax.random.key_data(left), jax.random.key_data(right)
      np.testing.assert_array_equal(left, right)
    stats = result["moe_sample"]
    if sparse:
      np.testing.assert_array_equal(stats["counts"], ordinary["moe_sample"]["counts"])
    np.testing.assert_array_equal(stats["counts"].sum(-1), np.full(6, 56 * accumulation))
    np.testing.assert_array_equal(stats["drop"], np.zeros(6))
    for key in (
        "expert_grad_rms",
        "router_grad_rms",
        "shared_expert_grad_rms",
        "expert_update_ratio",
        "combine",
        "routed_sq",
        "shared_sq",
    ):
      assert np.all(np.asarray(stats[key]) > 0), key
    resumed = train._build_moe_probe(config, graph, sampled, mesh, 1)
    drift = resumed(sampled)
    assert np.all(np.asarray(drift["js_divergence"]) > 0)
    np.testing.assert_allclose(
        drift["js_divergence"], (drift["js_divergence/uk"] + drift["js_divergence/en"]) / 2, atol=1e-6
    )
