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


"""Passive Gemma 4 MoE diagnostics. Keep only additive statistics in the training scan."""

from collections import defaultdict
from enum import IntFlag
import hashlib
import io
import math

from etils import epath
import jax
import jax.numpy as jnp
import numpy as np


class Sample(IntFlag):
  OFF = 0
  LOAD = 1
  ROUTER = 2
  ROUTING = LOAD | ROUTER
  GRADIENT = 4
  REFERENCE = 8


def sampling(config, completed_steps: int) -> Sample:
  """Choose a static train program so unsampled steps pay no diagnostic reductions."""
  mode = Sample.OFF
  if config.moe_routing_metrics:
    mode |= Sample.LOAD
    if completed_steps % config.moe_routing_metrics_interval == 0:
      mode |= Sample.ROUTER
  if config.moe_gradient_metrics and completed_steps % config.moe_gradient_metrics_interval == 0:
    mode |= Sample.GRADIENT
  return mode


def _histogram(ids: jax.Array, weights: jax.Array, experts: int) -> jax.Array:
  # Fixed length keeps the result small. Invalid replay slots carry zero weight.
  out = None if jax.sharding.get_abstract_mesh().empty else jax.sharding.PartitionSpec()
  return jnp.zeros(experts, weights.dtype).at[ids].add(weights, out_sharding=out)


def route_stats(
    mode: Sample, logits: jax.Array, ids: jax.Array, weights: jax.Array, mask: jax.Array
) -> dict[str, jax.Array]:
  """Measure choices before dispatch and actual combine weights after expert scaling."""
  k, experts = ids.shape[-1], logits.shape[-1]
  valid = mask[..., None] & (ids >= 0) & (ids < experts)
  safe_ids = jnp.where(valid, ids, 0)
  stats = {}
  if mode & Sample.GRADIENT:
    stats["combine"] = _histogram(safe_ids, jnp.where(valid, jnp.abs(weights.astype(jnp.float32)), 0), experts)
  if mode & Sample.LOAD:
    stats["counts"] = _histogram(safe_ids, valid.astype(jnp.int32), experts)
    stats["batches"] = jnp.asarray(1, jnp.int32)
  if mode & (Sample.ROUTER | Sample.REFERENCE):
    logits = logits.astype(jnp.float32)
    probs = jax.nn.softmax(logits, axis=-1)
    if mode == Sample.REFERENCE:
      return {"probabilities": probs, "ids": ids}
    stats["tokens"] = mask.sum()
    # Do not change training's top-k to top-(k+1), even when scores tie.
    scores = jax.lax.top_k(logits, k + 1)[0]
    selected = jnp.take_along_axis(probs, safe_ids, axis=-1)
    entropy = -jnp.sum(jax.scipy.special.xlogy(probs, probs), axis=-1)
    for key, value in (
        ("router_entropy", entropy / math.log(experts)),
        ("topk_probability_mass", jnp.where(valid, selected, 0).sum(-1)),
        ("topk_margin", scores[..., -2] - scores[..., -1]),
        ("router_logits_ms", jnp.mean(jnp.square(logits), axis=-1)),
    ):
      stats[key] = jnp.sum(jnp.where(mask, value, 0))
  return stats


def _stack(groups: dict[str | int, jax.Array]) -> jax.Array:
  """Recover decoder order from [block, local, ...], [block, ...] and any tail."""
  rows = []
  if "scanned_blocks" in groups:
    local, global_ = groups["scanned_blocks"], groups["global_layer"]
    block = jnp.concatenate((local, global_[:, None]), axis=1)
    rows.append(block.reshape((-1, *block.shape[2:])))
  if "layers_remainder" in groups:
    rows.append(groups["layers_remainder"])
  rows.extend(groups[key][None] for key in sorted(k for k in groups if isinstance(k, int)))
  return jnp.concatenate(rows)


def _group(path: tuple) -> tuple[str | int, int]:
  """Return the layer group and the number of nested scan axes."""
  if "scanned_blocks" in path:
    return ("scanned_blocks", 2) if "local_layers" in path else ("global_layer", 1)
  if "layers_remainder" in path:
    return "layers_remainder", 1
  return int(next(key for key in path if str(key).startswith("layers_")).split("_")[-1]), 0


def collect(intermediates: dict, mode: Sample) -> dict[str, jax.Array]:
  """Stack diagnostic leaves after the forward pass, before gradient accumulation."""
  groups = defaultdict(dict)
  for path, value in jax.tree_util.tree_leaves_with_path(intermediates):
    keys = tuple(key.key for key in path if isinstance(key, jax.tree_util.DictKey))
    if not keys:
      continue
    if keys[-1] == "moe_dropped_frac" and mode & Sample.LOAD:
      name = "drop"
      value = value.squeeze(-1)
    elif str(keys[-1]).startswith("moe_diag_"):
      name = keys[-1].removeprefix("moe_diag_")
    else:
      continue
    group, _ = _group(keys)
    groups[name][group] = value
  return {name: _stack(parts) for name, parts in groups.items()}


def parameter_stats(before: dict, after: dict, grads: dict, axis: int, experts: int) -> dict[str, jax.Array]:
  """Reduce raw gradients and actual, post-optimizer parameter deltas in FP32."""
  totals = defaultdict(dict)
  for path, grad in jax.tree_util.tree_leaves_with_path(grads):
    keys = tuple(k.key for k in path)
    if "moe_block" not in keys and "pre_forward_scale_2" not in keys:
      continue
    if "shared_experts" in keys:
      kind = "shared_expert"
    elif "gate" in keys or keys[-1] in ("pre_forward_scale_2", "per_expert_scale"):
      kind = "router"
    elif keys[-1] in ("wi", "wi_0", "wi_1", "wo"):
      kind = "expert"
    else:
      continue
    old, new = before, after
    for key in keys:
      old, new = old[key], new[key]
    group, depth = _group(keys)

    def layout(x):
      if depth:
        x = jnp.moveaxis(x, tuple(range(axis, axis + depth)), tuple(range(depth)))
      if kind == "expert" and x.ndim == depth + 2:
        # Both [E, rows, cols] and flattened [E * rows, cols] store contiguous experts.
        x = x.reshape((*x.shape[:depth], experts, -1, x.shape[-1]))
      return x.astype(jnp.float32)

    g, w, updated = map(layout, (grad, old, new))
    dims = tuple(range(depth + int(kind == "expert"), g.ndim))
    size = math.prod(g.shape[i] for i in dims)
    grad_sq = jnp.sum(jnp.square(g), axis=dims)
    parts = {"grad": grad_sq, "size": jnp.full_like(grad_sq, size)}
    if kind == "expert":
      parts["delta"] = jnp.sum(jnp.square(updated - w), axis=dims)
      parts["param"] = jnp.sum(jnp.square(w), axis=dims)
    for name, value in parts.items():
      accum = totals[kind, name]
      accum[group] = accum.get(group, 0) + value

  def total(kind, name):
    return _stack(totals[kind, name])

  result = {}
  for kind in ("router", "shared_expert", "expert"):
    if (kind, "grad") in totals:
      result[kind + "_grad_rms"] = jnp.sqrt(total(kind, "grad") / total(kind, "size"))
  if ("expert", "delta") in totals:
    result["expert_update_ratio"] = jnp.sqrt(total("expert", "delta") / jnp.maximum(total("expert", "param"), 1e-30))
  return result


def reference_batch(config) -> tuple[dict[str, np.ndarray], epath.Path]:
  """Load an immutable probe and key its run-local cache by the exact input arrays."""
  with np.load(io.BytesIO(epath.Path(config.moe_reference_batch_path).read_bytes()), allow_pickle=False) as data:
    batch = {name: data[name] for name in ("inputs", "inputs_position", "inputs_segmentation")}
    subsets = {name: data[name] for name in data.files if name.startswith("mask_")}
  tokens = batch["inputs"]
  if tokens.ndim != 2 or any(x.shape != tokens.shape or x.dtype != np.int32 for x in batch.values()):
    raise ValueError("MoE probe inputs, positions and segment IDs must be matching rank-2 int32 arrays.")
  if not batch["inputs_segmentation"].any() or tokens.shape[1] > config.max_target_length:
    raise ValueError("MoE probe requires non-padding tokens and a sequence within max_target_length.")
  if tokens.min() < 0 or tokens.max() >= config.vocab_size:
    raise ValueError("MoE probe contains out-of-vocabulary tokens.")
  for name, subset in subsets.items():
    if not name.removeprefix("mask_").isidentifier() or subset.shape != tokens.shape or subset.dtype != np.bool_:
      raise ValueError(f"Expected {name} to be a named boolean mask with the same shape as inputs.")
    if not np.any(subset & (batch["inputs_segmentation"] != 0)):
      raise ValueError(f"MoE probe {name} contains no real tokens.")
    batch[name] = subset
  digest = hashlib.sha256(str(tokens.shape).encode())
  for name in sorted(batch):
    digest.update(name.encode())
    digest.update(batch[name].tobytes())
  return batch, epath.Path(config.metrics_dir) / f"moe_reference_{digest.hexdigest()}.npz"


def save_reference(cache: epath.Path, reference: dict[str, np.ndarray]) -> None:
  """Write only reduced probe outputs, never raw token IDs or training state."""
  buffer = io.BytesIO()
  np.savez(buffer, **reference)
  cache.parent.mkdir(parents=True, exist_ok=True)
  cache.write_bytes(buffer.getvalue())


def load_reference(cache: epath.Path, config, batch: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
  """Never silently reset the reference to an intermediate checkpoint after a restart."""
  if not cache.exists():
    raise ValueError(f"MoE seed reference missing on resume for this probe: {cache}")
  shape = (config.num_decoder_layers, *batch["inputs"].shape)
  with np.load(io.BytesIO(cache.read_bytes()), allow_pickle=False) as data:
    ids, probabilities = data["ids"], data["probabilities"]
  if ids.shape != (*shape, config.num_experts_per_tok) or probabilities.shape != (*shape, config.num_experts):
    raise ValueError(f"Incompatible MoE seed reference dimensions in {cache}")
  return {"ids": ids, "probabilities": probabilities}


def drift(reference: dict, current: dict, mask: jax.Array) -> dict[str, jax.Array]:
  """Compare ordered expert choices and full distributions on identical held-out positions."""
  p, q = reference["probabilities"], current["probabilities"]
  a, b = reference["ids"], current["ids"]
  k, experts = a.shape[-1], p.shape[-1]
  mean = (p + q) * 0.5

  def average(x):
    return jnp.sum(jnp.where(mask, x, 0.0), axis=(1, 2)) / jnp.maximum(mask.sum(), 1)

  def load(ids):
    return _histogram(ids, jnp.broadcast_to(mask[..., None], ids.shape).astype(jnp.float32), experts)

  js = 0.5 * (jax.scipy.special.rel_entr(p, mean) + jax.scipy.special.rel_entr(q, mean))
  overlap = jnp.any(a[..., :, None] == b[..., None, :], axis=-1).mean(-1)
  delta = jax.vmap(load)(a) - jax.vmap(load)(b)
  return {
      "top1_match_fraction": average(a[..., 0] == b[..., 0]),
      "topk_overlap": average(overlap),
      "js_divergence": average(js.sum(-1)),
      "topk_load_l1": jnp.abs(delta).sum(-1) / jnp.maximum(mask.sum() * k, 1),
  }


class Window:
  """Accumulate compact host arrays after the logger's deferred device transfer."""

  def __init__(self):
    self.totals = {}

  def expand(self, metrics: dict, flush: bool) -> None:
    """Pool additive measurements, then emit per-layer values and decoder summaries."""
    matrices = {}
    scalar = metrics["scalar"]

    def emit(name, values, *, low=False, prefix="learning"):
      key = f"{prefix}/moe_{name}"
      if values.ndim == 2:
        matrices[key + "_by_expert"] = values
        values = values.mean(axis=1)
      scalar[key] = float(values.mean())
      scalar[key + "_median"] = float(np.median(values))
      index = int(np.argmin(values) if low else np.argmax(values))
      scalar[key + "_worst"] = float(values[index])
      scalar[key + "_worst_layer"] = index
      for layer, value in enumerate(values):
        scalar[f"{key}/layer_{layer:03d}"] = float(value)

    for key, value in metrics.pop("moe_reference", {}).items():
      emit(key, value, low=key.split("/")[0] in ("top1_match_fraction", "topk_overlap"), prefix="eval")
    sample = metrics.pop("moe_sample", {})
    if "combine" in sample:
      emit("expert_combine_weight_mass", sample.pop("combine"))
      ratio = sample.pop("routed_sq") / np.maximum(sample.pop("shared_sq"), 1e-30)
      emit("routed_shared_output_rms_ratio", np.sqrt(ratio))
      for key in ("expert_grad_rms", "shared_expert_grad_rms", "router_grad_rms", "expert_update_ratio"):
        if key in sample:
          emit(key, sample.pop(key))

    for key, value in sample.items():
      self.totals[key] = self.totals.get(key, 0) + value.astype(np.float64)
    if flush and self.totals:
      stats, self.totals = self.totals, {}
      counts = stats.pop("counts")
      if np.any(counts):
        matrices["learning/moe_expert_token_counts"] = counts
        f = counts / np.maximum(counts.sum(-1, keepdims=True), 1)
        relative = f * f.shape[-1]
        emit("expert_load_cv", relative.std(-1))
        emit("expert_max_load_ratio", relative.max(-1))
        emit("inactive_expert_fraction", (counts == 0).mean(-1))
        emit("expert_load_entropy", -(f * np.log(np.maximum(f, 1e-30))).sum(-1) / np.log(f.shape[-1]), low=True)
        emit("dropped_assignment_fraction", stats.pop("drop") / stats.pop("batches"))
        tokens = stats.pop("tokens", None)
        if tokens is not None and np.all(tokens > 0):
          emit("router_logits_rms", np.sqrt(stats.pop("router_logits_ms") / tokens))
          for key, value in stats.items():
            emit(key, value / tokens, low=True)
    if matrices:
      metrics["moe_matrices"] = matrices
