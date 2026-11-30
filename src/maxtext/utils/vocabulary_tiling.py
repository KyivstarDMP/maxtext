# Copyright 2025-2026 Google LLC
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

"""Functions for vocabulary tiling (VT)"""

import functools

from flax import linen as nn, nnx

import jax
import jax.numpy as jnp
from maxtext.utils.sharding import (
    maybe_shard_with_name,
    all_gather_over_fsdp,
    create_sharding,
    get_logical_axis_rules,
    get_physical_spec_without_axes,
    FSDP_MESH_AXES,
)
from maxtext.common.common_types import ShardMode
from maxtext.utils import max_utils

# Submodule names whose params are used by logits_from_hidden_states_for_vocab_tiling:
# the final norm, the LM-head dense, and the embedding table when logits are tied.
# vocab_tiling_nnx_loss splits these out as the only params the loss differentiates.
_OUTPUT_HEAD_PATH_KEYS = ("token_embedder", "shared_embedding", "decoder_norm", "logits_dense")


def _sum_by_dataset(values: jax.Array, dataset_ids: jax.Array, num_slots: int) -> jax.Array:
  """Sum each dataset with separate per-slot reductions followed by a stack.

  In the pinned TPU compiler, the segment_sum form's all-reduce was moved out
  of the tiled loop while a partition-dependent carry reset remained inside.
  With multiple slots, this selection-and-stack form was observed to keep a
  tuple all-reduce inside the loop body, feeding the concatenated slot vector.
  This is an observed compiler behavior, not a guarantee across versions or
  shapes. Do not replace it with segment_sum or a one-hot matmul inside the
  scan without TPU re-validation; being scatter-free alone is insufficient.

  Program size and selection work grow as O(num_slots). IDs outside
  [0, num_slots) contribute to no slot, matching segment_sum's default behavior.
  """
  return jnp.stack([jnp.sum(jnp.where(dataset_ids == slot, values, 0)) for slot in range(num_slots)])


def _is_output_head_param_path(path, _value):
  """Filter for nnx.split: True when the param path belongs to the output head."""

  # JAX path entries differ by key type: DictKey uses .key, GetAttrKey uses .name
  # in newer Flax and .attr in older. Check all three so the filter survives
  # version upgrades.
  def _name(k):
    for attr in ("key", "attr", "name"):
      v = getattr(k, attr, None)
      if v is not None:
        return str(v)
    return str(k)

  keys = [_name(k) for k in path]
  return any(k in keys for k in _OUTPUT_HEAD_PATH_KEYS)


def vocab_tiling_linen_loss(
    hidden_states,
    data,
    config,
    model,
    params,
    is_train,
    *,
    return_total_correct=False,
):
  """Calculates cross-entropy loss using vocab tiling for Linen models.

  This function implements a memory-efficient approach for calculating loss when the
  vocabulary is too large to fit in memory. It works by breaking the computation
  into chunks (tiles) and processing them sequentially using `jax.lax.scan`.
  A custom VJP rule is defined to handle the backward pass efficiently.

  Args:
    hidden_states: The final hidden states from the decoder.
    data: A dictionary containing the input data, including 'targets' and 'targets_segmentation'.
    config: The model and training configuration.
    model: The Linen model instance.
    params: The model parameters.
    is_train: A boolean indicating if the model is in training mode.
    return_total_correct: Append an independently accumulated scalar correct count.
      It is None when metrics are disabled. The default returns a uniform four-tuple.
  Returns:
    A tuple of (total_loss, total_z_loss, loss_by_dataset, correct_by_dataset).
    Dataset vectors are non-differentiable and are None when metrics are disabled.
    Per-dataset loss includes z-loss, matching total_loss.
  """
  labels = data["targets"]
  segmentation = data["targets_segmentation"]
  deterministic = not config.enable_dropout if is_train else True

  param_spec = nn.get_partition_spec(params)
  hidden_spec = create_sharding(
      model.mesh,
      ("activation_embed_and_logits_batch", "activation_length", "activation_embed"),
  )
  label_spec = create_sharding(
      model.mesh,
      ("activation_embed_and_logits_batch", "activation_length"),
  )
  reshaped_hidden_spec = create_sharding(
      model.mesh,
      ("num_tile", "activation_embed_and_logits_batch_sequence", "activation_embed"),
  )
  reshaped_data_spec = create_sharding(
      model.mesh,
      ("num_tile", "activation_embed_and_logits_batch_sequence"),
  )
  chunked_hidden_spec = create_sharding(
      model.mesh,
      ("activation_embed_and_logits_batch_sequence", "activation_embed"),
  )
  chunked_data_spec = create_sharding(
      model.mesh,
      ("activation_embed_and_logits_batch_sequence",),
  )
  chunked_logits_spec = create_sharding(
      model.mesh,
      ("activation_embed_and_logits_batch_sequence", "activation_vocab"),
  )

  _maybe_shard_with_name = functools.partial(
      maybe_shard_with_name,
      shard_mode=config.shard_mode,
      debug_sharding=config.debug_sharding,
      extra_stack_level=1,
  )

  def _reshape(inputs, out_shape, out_sharding):
    reshape_out_sharding = out_sharding if config.shard_mode == ShardMode.EXPLICIT else None
    inputs = jax.lax.reshape(inputs, out_shape, out_sharding=reshape_out_sharding)
    return _maybe_shard_with_name(inputs, out_sharding)

  hidden_states = _maybe_shard_with_name(hidden_states, hidden_spec)
  labels = _maybe_shard_with_name(labels, label_spec)
  segmentation = _maybe_shard_with_name(segmentation, label_spec)
  # TODO (chengnuojin) all gather only embedding table instead of all params after NNX module is enabled
  gathered_params = all_gather_over_fsdp(params, param_spec, model.mesh, get_logical_axis_rules(), config.shard_mode)

  per_dataset = max_utils.per_dataset_metric_work_enabled(config, is_train)

  def _per_dataset_linen():
    """Forward-only tiled dataset sums and an independent scalar correct count (no grad).

    One extra forward over the tiled logits, wrapped in stop_gradient (these are metrics, not part
    of the training objective), so it stays outside the custom_vjp above. Each chunk holds full
    per-token logits, so next-token accuracy is a per-chunk argmax.

    Train batches carry ``dataset_id`` -> [num_datasets+1] per-component vectors. Eval batches
    (Option B: one pass per dataset) carry none, so everything is bucketed into slot 1 and the
    aggregate vectors are retained for the helper's return contract. The named eval caller
    consumes the independent scalar correct count, not the slot-1 vector, because the tiled
    decoder does not return full logits.
    """
    has_ids = "dataset_id" in data
    if has_ids:
      num_seg = len([n for n in config.per_dataset_names.split(",") if n]) + 1
      ids_full = data["dataset_id"]
    else:
      num_seg = 2
      ids_full = jnp.ones_like(labels)
    bsz, slen, edim = hidden_states.shape
    tile = (bsz * slen) // config.num_vocab_tiling
    rh = _reshape(hidden_states, (config.num_vocab_tiling, tile, edim), reshaped_hidden_spec)
    rl = _reshape(labels, (config.num_vocab_tiling, tile), reshaped_data_spec)
    rs = _reshape(segmentation, (config.num_vocab_tiling, tile), reshaped_data_spec)
    rd = _reshape(ids_full, (config.num_vocab_tiling, tile), reshaped_data_spec)

    def _pd_body(acc, chunk):
      xent_acc, correct_acc, total_correct_acc = acc
      h, lbl, seg, dsid = chunk
      h = _maybe_shard_with_name(h, chunked_hidden_spec)
      logits = model.apply(
          {"params": gathered_params["params"]},
          h,
          deterministic=deterministic,
          method="logits_from_hidden_states_for_vocab_tiling",
      )
      logits = _maybe_shard_with_name(logits, chunked_logits_spec)
      chunk_xent, _ = max_utils.cross_entropy_with_logits(
          logits, jax.nn.one_hot(lbl, config.vocab_size), z_loss=config.z_loss_multiplier
      )
      m = seg != 0
      xent_acc = xent_acc + _sum_by_dataset(chunk_xent * m, dsid, num_seg)
      correct = (jnp.argmax(logits, axis=-1) == lbl) & m
      correct_acc = correct_acc + _sum_by_dataset(correct.astype(jnp.int32), dsid, num_seg)
      total_correct_acc += jnp.sum(correct.astype(jnp.int32))
      return (xent_acc, correct_acc, total_correct_acc), None

    (xent_by_ds, correct_by_ds, total_correct), _ = jax.lax.scan(
        _pd_body,
        (jnp.zeros(num_seg, jnp.float32), jnp.zeros(num_seg, jnp.int32), jnp.zeros((), jnp.int32)),
        (rh, rl, rs, rd),
    )
    return tuple(jax.lax.stop_gradient(value) for value in (xent_by_ds, correct_by_ds, total_correct))

  pd_xent_by_ds, pd_correct_by_ds, total_correct = _per_dataset_linen() if per_dataset else (None, None, None)

  # Customized forward and backward maps for the embedding tiling
  @jax.custom_vjp
  def chunked_cross_entropy_loss(gathered_params, hidden_states, labels, segmentation):
    """
    Calculates the total cross-entropy loss using vocab tiling.
    """
    (total_loss, total_z_loss), _ = _chunked_cross_entropy_loss_fwd(gathered_params, hidden_states, labels, segmentation)
    return total_loss, total_z_loss

  def _chunked_cross_entropy_loss_fwd(gathered_params, hidden_states, labels, segmentation):
    batch_size, seq_len, emb_dim = hidden_states.shape
    vocab_tile_size = (batch_size * seq_len) // config.num_vocab_tiling

    reshaped_hidden_states = _reshape(
        hidden_states, (config.num_vocab_tiling, vocab_tile_size, emb_dim), reshaped_hidden_spec
    )
    reshaped_labels = _reshape(labels, (config.num_vocab_tiling, vocab_tile_size), reshaped_data_spec)
    reshaped_segmentation = _reshape(segmentation, (config.num_vocab_tiling, vocab_tile_size), reshaped_data_spec)

    # Scan body accumulates loss from each tile given chunked hidden states and labels
    def _fwd_scan_body(accumulators, chunk_data):
      loss_accumulator, z_loss_accumulator = accumulators
      hidden_chunk, label_chunk, segmentation_chunk = chunk_data
      hidden_chunk = _maybe_shard_with_name(hidden_chunk, chunked_hidden_spec)
      label_chunk = _maybe_shard_with_name(label_chunk, chunked_data_spec)
      segmentation_chunk = _maybe_shard_with_name(segmentation_chunk, chunked_data_spec)

      # Calculate logits for the current chunk
      chunk_logits = model.apply(
          {"params": gathered_params["params"]},
          hidden_chunk,
          deterministic=deterministic,
          method="logits_from_hidden_states_for_vocab_tiling",
      )
      chunk_logits = _maybe_shard_with_name(chunk_logits, chunked_logits_spec)
      one_hot_label_chunk = jax.nn.one_hot(label_chunk, config.vocab_size)
      chunk_xent, chunk_z_loss = max_utils.cross_entropy_with_logits(
          chunk_logits, one_hot_label_chunk, z_loss=config.z_loss_multiplier
      )

      masked_xent = jnp.sum(chunk_xent * (segmentation_chunk != 0))
      masked_z_loss = jnp.sum(chunk_z_loss * (segmentation_chunk != 0))

      loss_accumulator += masked_xent
      z_loss_accumulator += masked_z_loss
      return (loss_accumulator, z_loss_accumulator), None

    initial_acc = (0.0, 0.0)
    (total_loss, total_z_loss), _ = jax.lax.scan(
        _fwd_scan_body, initial_acc, (reshaped_hidden_states, reshaped_labels, reshaped_segmentation)
    )
    residuals = (
        gathered_params,
        reshaped_hidden_states,
        reshaped_labels,
        reshaped_segmentation,
        batch_size,
        seq_len,
        emb_dim,
    )

    return (total_loss, total_z_loss), residuals

  def _chunked_cross_entropy_loss_bwd(residuals, cotangents):
    # Unpack the cotangents tuple. We ignore the z_loss cotangent since the gradients
    # of the z_loss term are already factored into the loss_cotangent.
    loss_cotangent, _ = cotangents

    gathered_params, reshaped_hidden_states, reshaped_labels, reshaped_segmentation, batch_size, seq_len, emb_dim = (
        residuals
    )

    def _single_chunk_loss_fn(input_params, input_hidden_chunk, input_label_chunk, input_segmentation_chunk):
      chunk_logits = model.apply(
          {"params": input_params["params"]},
          input_hidden_chunk,
          deterministic=deterministic,
          method="logits_from_hidden_states_for_vocab_tiling",
      )
      chunk_logits = _maybe_shard_with_name(chunk_logits, chunked_logits_spec)
      one_hot_label_chunk = jax.nn.one_hot(input_label_chunk, config.vocab_size)
      xent, _ = max_utils.cross_entropy_with_logits(chunk_logits, one_hot_label_chunk, z_loss=config.z_loss_multiplier)
      return jnp.sum(xent * (input_segmentation_chunk != 0))

    def _bwd_scan_body(grad_params_acc, chunk_data):
      hidden_chunk, label_chunk, segmentation_chunk = chunk_data

      # Apply sharding constraints to the chunk data
      hidden_chunk = _maybe_shard_with_name(hidden_chunk, chunked_hidden_spec)
      label_chunk = _maybe_shard_with_name(label_chunk, chunked_data_spec)
      segmentation_chunk = _maybe_shard_with_name(segmentation_chunk, chunked_data_spec)

      # Create a loss function closure that captures the current chunk's labels and segmentation.
      # This gives `jax.vjp` a function with the required signature: `loss(params, hidden_states)`.
      # pylint: disable=unnecessary-lambda-assignment
      loss_fn_for_vjp = lambda p, h: _single_chunk_loss_fn(p, h, label_chunk, segmentation_chunk)

      # Get the vector-Jacobian product function wrt both params and hidden states
      _, vjp_fn = jax.vjp(loss_fn_for_vjp, gathered_params, hidden_chunk)

      # 1.0 since total_loss is sum of all individual chunked loss
      grad_params_update, grad_hidden_chunk = vjp_fn(1.0)
      grad_hidden_chunk = _maybe_shard_with_name(grad_hidden_chunk, chunked_hidden_spec)

      grad_params_acc = jax.tree_util.tree_map(
          lambda acc, update: acc + update,
          grad_params_acc,
          grad_params_update,
      )
      return grad_params_acc, grad_hidden_chunk

    initial_grad_params_acc = jax.tree_util.tree_map(jnp.zeros_like, gathered_params)

    # The scan now returns the total gradients for the params in the final carry
    grad_params, grad_reshaped_hidden_states = jax.lax.scan(
        _bwd_scan_body, initial_grad_params_acc, (reshaped_hidden_states, reshaped_labels, reshaped_segmentation)
    )
    grad_reshaped_hidden_states = _maybe_shard_with_name(grad_reshaped_hidden_states, reshaped_hidden_spec)
    # Chain-rule to accumulate gradients
    grad_params = jax.tree_util.tree_map(lambda g: g * loss_cotangent, grad_params)
    grad_reshaped_hidden_states *= loss_cotangent
    # Cast cotangents back to each primal's dtype; custom_vjp requires dtype match.
    grad_params = jax.tree_util.tree_map(lambda x, y: y.astype(x.dtype), gathered_params, grad_params)
    # Give back sharding constraint
    grad_reshaped_hidden_states = _reshape(grad_reshaped_hidden_states, (batch_size, seq_len, emb_dim), hidden_spec)
    return (
        grad_params,  # grad for params
        grad_reshaped_hidden_states.astype(reshaped_hidden_states.dtype),
        None,  # grad for reshaped_labels
        None,  # grad for reshaped_segmentation
    )

  chunked_cross_entropy_loss.defvjp(_chunked_cross_entropy_loss_fwd, _chunked_cross_entropy_loss_bwd)

  total_loss, total_z_loss = chunked_cross_entropy_loss(
      gathered_params,
      hidden_states,
      labels,
      segmentation,
  )

  outputs = (total_loss, total_z_loss, pd_xent_by_ds, pd_correct_by_ds)
  return outputs + (total_correct,) if return_total_correct else outputs


def vocab_tiling_nnx_loss(model, hidden_states, data, config, is_train, *, return_total_correct=False):
  """Computes cross-entropy loss with vocab tiling for NNX models.

  A `custom_vjp` runs the loss in
  vocab chunks via `jax.lax.scan` so the backward only holds one chunk's logits
  at a time, matching the Linen path's memory profile. `nnx.split` separates the
  output-head params (which the loss differentiates) from everything else; the
  rest of the model is passed through but not differentiated, so the scan's
  residuals stay small.

  Args:
    model: NNX model exposing ``logits_from_hidden_states_for_vocab_tiling``.
    hidden_states: Final hidden states from the decoder.
    data: Dict with ``targets`` and ``targets_segmentation``.
    config: Model and training config.
    is_train: Whether the model is in training mode.
    return_total_correct: Append an independently accumulated scalar correct count.
      It is None when metrics are disabled. The default returns a uniform four-tuple.

  Returns:
    A tuple ``(total_loss, total_z_loss, loss_by_dataset, correct_by_dataset)``.
    Dataset vectors are non-differentiable and are None when metrics are disabled.
    Per-dataset loss includes z-loss, matching total_loss. Without dataset IDs,
    metrics use two slots: slot 0 is empty and slot 1 contains this batch's totals.
    The custom VJP backward consumes only the scalar loss cotangent and discards
    reporting cotangents; the outer stop_gradient calls also document this contract.
  """
  labels = data["targets"]
  segmentation = data["targets_segmentation"]
  deterministic = not config.enable_dropout if is_train else True
  model_mode = "train"
  per_dataset = max_utils.per_dataset_metric_work_enabled(config, is_train)
  if per_dataset:
    if "dataset_id" in data:
      num_dataset_slots = len([name for name in config.per_dataset_names.split(",") if name]) + 1
      dataset_ids = data["dataset_id"]
    else:
      num_dataset_slots = 2
      dataset_ids = jnp.ones_like(labels)
  else:
    num_dataset_slots = 0
    dataset_ids = None

  hidden_spec = create_sharding(
      model.mesh,
      ("activation_embed_and_logits_batch", "activation_length", "activation_embed"),
  )
  label_spec = create_sharding(
      model.mesh,
      ("activation_embed_and_logits_batch", "activation_length"),
  )
  reshaped_hidden_spec = create_sharding(
      model.mesh,
      ("num_tile", "activation_embed_and_logits_batch_sequence", "activation_embed"),
  )
  reshaped_data_spec = create_sharding(
      model.mesh,
      ("num_tile", "activation_embed_and_logits_batch_sequence"),
  )
  chunked_hidden_spec = create_sharding(
      model.mesh,
      ("activation_embed_and_logits_batch_sequence", "activation_embed"),
  )
  chunked_data_spec = create_sharding(
      model.mesh,
      ("activation_embed_and_logits_batch_sequence",),
  )
  chunked_logits_spec = create_sharding(
      model.mesh,
      ("activation_embed_and_logits_batch_sequence", "activation_vocab"),
  )

  _maybe_shard_with_name = functools.partial(
      maybe_shard_with_name,
      shard_mode=config.shard_mode,
      debug_sharding=config.debug_sharding,
  )

  def _reshape(inputs, out_shape, out_sharding):
    reshape_out_sharding = out_sharding if config.shard_mode == ShardMode.EXPLICIT else None
    inputs = jax.lax.reshape(inputs, out_shape, out_sharding=reshape_out_sharding)
    return _maybe_shard_with_name(inputs, out_sharding)

  hidden_states = _maybe_shard_with_name(hidden_states, hidden_spec)
  labels = _maybe_shard_with_name(labels, label_spec)
  segmentation = _maybe_shard_with_name(segmentation, label_spec)

  # head_params is what the loss differentiates; other_params (transformer layers) and
  # rest (rngs) are passed through the custom_vjp but not differentiated. They go through
  # as primals rather than closure captures: capturing them leaks tracers across the
  # custom_vjp + lax.scan boundary, which fails for tied embeddings.
  graphdef, head_params, other_params, rest = nnx.split(model, _is_output_head_param_path, nnx.Param, ...)

  if config.vocab_tiling_ag_once:
    # all gather the output head over the embed-sharding axes; doing it before
    # the custom_vjp lets the backward reuse the gathered table instead of
    # re-gathering it for every chunk
    head_physical_spec = get_physical_spec_without_axes(
        nnx.get_partition_spec(head_params),
        model.mesh,
        FSDP_MESH_AXES + ("context", "context_usp_ulysses", "expert"),
        get_logical_axis_rules(),
    )
    head_params = maybe_shard_with_name(head_params, head_physical_spec, shard_mode=config.shard_mode)

  head_dtypes = jax.tree_util.tree_map(lambda x: x.dtype, head_params)

  def _logits_for_chunk(chunk_head_params, chunk_other_params, chunk_rest, hidden_chunk):
    local_model = nnx.merge(graphdef, chunk_head_params, chunk_other_params, chunk_rest, copy=True)
    chunk_logits = local_model.logits_from_hidden_states_for_vocab_tiling(hidden_chunk, deterministic, model_mode)
    return _maybe_shard_with_name(chunk_logits, chunked_logits_spec)

  def _prepare_chunks(hidden_states, labels, segmentation, dataset_ids):
    batch_size, seq_len, emb_dim = hidden_states.shape
    vocab_tile_size = (batch_size * seq_len) // config.num_vocab_tiling

    reshaped_hidden_states = _reshape(
        hidden_states,
        (config.num_vocab_tiling, vocab_tile_size, emb_dim),
        reshaped_hidden_spec,
    )
    reshaped_labels = _reshape(labels, (config.num_vocab_tiling, vocab_tile_size), reshaped_data_spec)
    reshaped_segmentation = _reshape(
        segmentation,
        (config.num_vocab_tiling, vocab_tile_size),
        reshaped_data_spec,
    )
    reshaped_dataset_ids = (
        _reshape(dataset_ids, (config.num_vocab_tiling, vocab_tile_size), reshaped_data_spec) if per_dataset else None
    )
    return (
        reshaped_hidden_states,
        reshaped_labels,
        reshaped_segmentation,
        reshaped_dataset_ids,
        batch_size,
        seq_len,
        emb_dim,
    )

  def _single_chunk_loss_fn(
      input_head_params,
      input_other_params,
      input_rest,
      input_hidden_chunk,
      input_label_chunk,
      input_segmentation_chunk,
      input_dataset_id_chunk,
  ):
    """Returns the chunk's summed loss and, as auxiliary values, its z-loss and reporting-only dataset sums."""
    chunk_logits = _logits_for_chunk(input_head_params, input_other_params, input_rest, input_hidden_chunk)
    one_hot_label_chunk = jax.nn.one_hot(input_label_chunk, config.vocab_size)
    chunk_xent, chunk_z_loss = max_utils.cross_entropy_with_logits(
        chunk_logits, one_hot_label_chunk, z_loss=config.z_loss_multiplier
    )
    mask = input_segmentation_chunk != 0
    masked_xent = chunk_xent * mask
    masked_z_loss = jnp.sum(chunk_z_loss * mask)

    loss_by_dataset = correct_by_dataset = total_correct = None
    if per_dataset:
      input_dataset_id_chunk = _maybe_shard_with_name(input_dataset_id_chunk, chunked_data_spec)
      loss_by_dataset = _sum_by_dataset(masked_xent, input_dataset_id_chunk, num_dataset_slots)
      correct = (jnp.argmax(chunk_logits, axis=-1) == input_label_chunk) & mask
      correct_by_dataset = _sum_by_dataset(correct.astype(jnp.int32), input_dataset_id_chunk, num_dataset_slots)
      # This reference never reads dataset IDs or grouped counts.
      total_correct = jnp.sum(correct.astype(jnp.int32))
    return jnp.sum(masked_xent), (masked_z_loss, loss_by_dataset, correct_by_dataset, total_correct)

  def _initial_losses():
    # Always accumulate in fp32 — `cross_entropy_with_logits` returns fp32 regardless of
    # logits dtype, and a bf16 carry would mismatch the body output type under lax.scan.
    return (
        jnp.zeros((), dtype=jnp.float32),
        jnp.zeros((), dtype=jnp.float32),
        jnp.zeros(num_dataset_slots, dtype=jnp.float32) if per_dataset else None,
        jnp.zeros(num_dataset_slots, dtype=jnp.int32) if per_dataset else None,
        jnp.zeros((), dtype=jnp.int32) if per_dataset else None,
    )

  def _accumulate(losses, masked_xent, chunk_aux):
    loss_accumulator, z_loss_accumulator, loss_by_dataset, correct_by_dataset, total_correct = losses
    masked_z_loss, chunk_loss_by_dataset, chunk_correct_by_dataset, chunk_total_correct = chunk_aux
    if per_dataset:
      loss_by_dataset += chunk_loss_by_dataset
      correct_by_dataset += chunk_correct_by_dataset
      total_correct += chunk_total_correct
    return (
        loss_accumulator + masked_xent,
        z_loss_accumulator + masked_z_loss,
        loss_by_dataset,
        correct_by_dataset,
        total_correct,
    )

  @jax.custom_vjp
  def chunked_cross_entropy_loss(
      chunk_head_params,
      chunk_other_params,
      chunk_rest,
      hidden_states,
      labels,
      segmentation,
      dataset_ids,
  ):
    reshaped_hidden_states, reshaped_labels, reshaped_segmentation, reshaped_dataset_ids, _, _, _ = _prepare_chunks(
        hidden_states, labels, segmentation, dataset_ids
    )

    def _fwd_scan_body(losses, chunk_data):
      hidden_chunk, label_chunk, segmentation_chunk, dataset_id_chunk = chunk_data
      hidden_chunk = _maybe_shard_with_name(hidden_chunk, chunked_hidden_spec)
      label_chunk = _maybe_shard_with_name(label_chunk, chunked_data_spec)
      segmentation_chunk = _maybe_shard_with_name(segmentation_chunk, chunked_data_spec)

      masked_xent, chunk_aux = _single_chunk_loss_fn(
          chunk_head_params,
          chunk_other_params,
          chunk_rest,
          hidden_chunk,
          label_chunk,
          segmentation_chunk,
          dataset_id_chunk,
      )
      return _accumulate(losses, masked_xent, chunk_aux), None

    outputs, _ = jax.lax.scan(
        _fwd_scan_body,
        _initial_losses(),
        (reshaped_hidden_states, reshaped_labels, reshaped_segmentation, reshaped_dataset_ids),
    )
    return outputs

  def _chunked_cross_entropy_loss_fwd(
      chunk_head_params,
      chunk_other_params,
      chunk_rest,
      hidden_states,
      labels,
      segmentation,
      dataset_ids,
  ):
    (
        reshaped_hidden_states,
        reshaped_labels,
        reshaped_segmentation,
        reshaped_dataset_ids,
        batch_size,
        seq_len,
        emb_dim,
    ) = _prepare_chunks(hidden_states, labels, segmentation, dataset_ids)

    def _fwd_and_bwd_scan_body(accumulators, chunk_data):
      losses, grad_head_acc = accumulators
      hidden_chunk, label_chunk, segmentation_chunk, dataset_id_chunk = chunk_data
      hidden_chunk = _maybe_shard_with_name(hidden_chunk, chunked_hidden_spec)
      label_chunk = _maybe_shard_with_name(label_chunk, chunked_data_spec)
      segmentation_chunk = _maybe_shard_with_name(segmentation_chunk, chunked_data_spec)

      # pylint: disable=unnecessary-lambda-assignment
      loss_fn_for_vg = lambda p, h: _single_chunk_loss_fn(
          p, chunk_other_params, chunk_rest, h, label_chunk, segmentation_chunk, dataset_id_chunk
      )
      (masked_xent, chunk_aux), (grad_head_update, grad_hidden_chunk) = jax.value_and_grad(
          loss_fn_for_vg, argnums=(0, 1), has_aux=True
      )(chunk_head_params, hidden_chunk)
      grad_hidden_chunk = _maybe_shard_with_name(grad_hidden_chunk, chunked_hidden_spec)
      grad_head_acc = jax.tree_util.tree_map(
          lambda acc, update: acc + update.astype(jnp.float32), grad_head_acc, grad_head_update
      )

      return (_accumulate(losses, masked_xent, chunk_aux), grad_head_acc), grad_hidden_chunk

    # Accumulate the losses and unnormalized head gradients in fp32 across chunks before
    # scaling by loss_cotangent (1 / total_weights) in _chunked_cross_entropy_loss_bwd.
    initial_grad_head = jax.tree_util.tree_map(lambda p: jnp.zeros_like(p, dtype=jnp.float32), chunk_head_params)
    (outputs, grad_head), grad_reshaped_hidden_states = jax.lax.scan(
        _fwd_and_bwd_scan_body,
        (_initial_losses(), initial_grad_head),
        (reshaped_hidden_states, reshaped_labels, reshaped_segmentation, reshaped_dataset_ids),
    )
    grad_reshaped_hidden_states = _maybe_shard_with_name(grad_reshaped_hidden_states, reshaped_hidden_spec)
    residuals = (
        grad_head,
        grad_reshaped_hidden_states,
        chunk_other_params,
        chunk_rest,
        batch_size,
        seq_len,
        emb_dim,
    )
    return outputs, residuals

  def _chunked_cross_entropy_loss_bwd(residuals, cotangents):
    # z_loss is folded into the xent loss inside cross_entropy_with_logits; dataset vectors are reporting-only.
    loss_cotangent, _, _, _, _ = cotangents

    (
        grad_head,
        grad_reshaped_hidden_states,
        chunk_other_params,
        chunk_rest,
        batch_size,
        seq_len,
        emb_dim,
    ) = residuals

    grad_head = jax.tree_util.tree_map(lambda g, dt: (g * loss_cotangent).astype(dt), grad_head, head_dtypes)
    grad_reshaped_hidden_states = (grad_reshaped_hidden_states.astype(jnp.float32) * loss_cotangent).astype(
        grad_reshaped_hidden_states.dtype
    )
    grad_reshaped_hidden_states = _reshape(grad_reshaped_hidden_states, (batch_size, seq_len, emb_dim), hidden_spec)

    # Return explicit zeros for other_params and rest, not None. With None, JAX builds
    # the zero cotangents with the wrong layer-axis order for scanned params, and the
    # AOT trace fails the cotangent shape check.
    grad_other = jax.tree_util.tree_map(jnp.zeros_like, chunk_other_params)
    grad_rest = jax.tree_util.tree_map(jnp.zeros_like, chunk_rest)
    return (
        grad_head,
        grad_other,
        grad_rest,
        grad_reshaped_hidden_states,
        None,
        None,
        None,
    )

  chunked_cross_entropy_loss.defvjp(_chunked_cross_entropy_loss_fwd, _chunked_cross_entropy_loss_bwd)

  total_loss, total_z_loss, loss_by_dataset, correct_by_dataset, total_correct = chunked_cross_entropy_loss(
      head_params, other_params, rest, hidden_states, labels, segmentation, dataset_ids
  )
  if per_dataset:
    loss_by_dataset = jax.lax.stop_gradient(loss_by_dataset)
    correct_by_dataset = jax.lax.stop_gradient(correct_by_dataset)
  outputs = (total_loss, total_z_loss, loss_by_dataset, correct_by_dataset)
  return outputs + (jax.lax.stop_gradient(total_correct),) if return_total_correct else outputs
