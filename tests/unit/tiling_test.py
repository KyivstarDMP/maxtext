# Copyright 2025 Google LLC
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

"""
Tests for verifying losses and gradients match using/without using tiling methods:
- Gradient accumulation (GA)
- Vocabulary tiling (VT)
"""

import unittest
from types import SimpleNamespace

import numpy as np
from absl.testing import parameterized
import pytest

from flax import linen as nn, nnx
from flax.linen import partitioning as nn_partitioning
import jax
import jax.numpy as jnp
from jax.sharding import Mesh

from maxtext.configs import pyconfig
from maxtext.common.common_types import MODEL_MODE_TRAIN, ShardMode
from maxtext.utils import max_utils
from maxtext.utils import maxtext_utils
from maxtext.utils import maxtext_utils_nnx
from maxtext.utils import model_creation_utils
from maxtext.utils.sharding import create_sharding
from maxtext.utils.vocabulary_tiling import vocab_tiling_linen_loss, vocab_tiling_nnx_loss

from tests.utils.test_helpers import get_test_config_path


class LossAndGradientCorrectnessTest(unittest.TestCase):
  """
  Unit tests for verifying loss and gradient correctness of:
  - Gradient accumulation (GA)
  - Vocabulary tiling (VT)
  """

  def setUp(self):
    """
    Set up common configurations and dummy data for the tests.
    """
    self.base_config = [
        None,
        get_test_config_path(),
        "base_emb_dim=32",
        "vocab_size=128",
    ]
    self.rng = jax.random.PRNGKey(1234)
    self.batch_size = 1
    self.seq_len = 64
    self.rtol = 1e-2
    self.atol = 1e-2

  @pytest.mark.cpu_only
  def test_vocab_tiling_nnx_loss(self):
    """
    Tests loss correctness of vocab_tiling_nnx_loss on the NNX path: the tiled loss
    should match the non-tiled cross-entropy computed from the same hidden states.
    """
    cfg = pyconfig.initialize(
        self.base_config,
        run_name="nnx_vocab_tiling_loss",
        enable_checkpointing=False,
        enable_dropout=False,
        max_target_length=self.seq_len,
        per_device_batch_size=self.batch_size,
        logits_via_embedding=False,
        base_num_decoder_layers=0,
        dtype="float32",
        matmul_precision="high",
        num_vocab_tiling=4,
        z_loss_multiplier=1e-4,
    )
    rng_model, rng_hidden, rng_targets = jax.random.split(self.rng, 3)
    rngs = maxtext_utils_nnx.create_nnx_rngs(cfg, rng_key=rng_model)
    mesh = maxtext_utils.get_mesh_from_config(cfg)
    model = model_creation_utils.from_config(cfg, mesh=mesh, rngs=rngs)

    hidden_states = jax.random.normal(rng_hidden, (self.batch_size, self.seq_len, cfg.emb_dim), dtype=jnp.float32)
    data = {
        "targets": jax.random.randint(rng_targets, (self.batch_size, self.seq_len), 0, cfg.vocab_size),
        "targets_segmentation": jnp.ones((self.batch_size, self.seq_len)),
    }

    xent_sum_tiled, _, _, _ = vocab_tiling_nnx_loss(model, hidden_states, data, cfg, is_train=True)

    # Reference: full logits with no tiling, same masking as the tiled path.
    logits = model.logits_from_hidden_states_for_vocab_tiling(hidden_states, True, MODEL_MODE_TRAIN)
    one_hot_targets = jax.nn.one_hot(data["targets"], cfg.vocab_size)
    xent_ref, _ = max_utils.cross_entropy_with_logits(logits, one_hot_targets, z_loss=cfg.z_loss_multiplier)
    xent_sum_ref = jnp.sum(xent_ref * (data["targets_segmentation"] != 0))

    assert jnp.allclose(
        xent_sum_tiled, xent_sum_ref, rtol=self.rtol, atol=self.atol
    ), f"NNX vocab tiling loss {xent_sum_tiled} does not match non-tiled reference {xent_sum_ref}."


class VocabTilingNNXTest(parameterized.TestCase):
  """Loss + gradient parity for the NNX vocab-tiling `custom_vjp` path.

  Compares two computations against the same NNX model:
    - reference: full-vocab `model.logits_from_hidden_states_for_vocab_tiling(...)` then xent over the whole vocab.
    - tiled: `vocab_tiling_nnx_loss(...)` which scans over `num_vocab_tiling` chunks
      and uses a `custom_vjp` for the backward.

  Both paths share the same params; the test checks that loss values and parameter
  gradients match within tolerance, exercising both forward and backward.
  """

  def setUp(self):
    """Initialize shared test fixtures."""
    self.base_config = [
        None,
        get_test_config_path(),
        "base_emb_dim=32",
        "vocab_size=128",
    ]
    self.rng = jax.random.PRNGKey(1234)
    # Global batch must divide fsdp axis (= jax.device_count() by default), so the
    # batch sharding constraints inside vocab_tiling_nnx_loss are satisfied.
    self.batch_size = jax.device_count()
    self.seq_len = 64
    self.rtol = 1e-2
    self.atol = 1e-2

  def _build_cfg_and_model(
      self,
      *,
      num_vocab_tiling=4,
      logits_via_embedding=False,
      z_loss_multiplier=1e-4,
      ici_context_parallelism=1,
      vocab_tiling_ag_once=False,
  ):
    """Build a pyconfig + matching NNX `Transformer` for the test."""
    cfg = pyconfig.initialize(
        self.base_config,
        run_name=f"vt_nnx_n{num_vocab_tiling}_emb{logits_via_embedding}_z{z_loss_multiplier}_cp{ici_context_parallelism}",
        enable_checkpointing=False,
        enable_dropout=False,
        max_target_length=self.seq_len,
        per_device_batch_size=1,
        logits_via_embedding=logits_via_embedding,
        base_num_decoder_layers=0,
        dtype="float32",
        matmul_precision="high",
        num_vocab_tiling=num_vocab_tiling,
        z_loss_multiplier=z_loss_multiplier,
        ici_context_parallelism=ici_context_parallelism,
        vocab_tiling_ag_once=vocab_tiling_ag_once,
    )
    mesh = maxtext_utils.get_mesh_from_config(cfg)
    rngs = maxtext_utils_nnx.create_nnx_rngs(cfg)
    with nn_partitioning.axis_rules(cfg.logical_axis_rules):
      model = model_creation_utils.from_config(cfg, mesh=mesh, rngs=rngs, model_mode=MODEL_MODE_TRAIN)
    return cfg, model

  def _make_inputs(self, cfg, *, dtype=jnp.float32, pad_half=False):
    """Synthetic hidden_states/labels/segmentation; `pad_half=True` zeros the back half of seg."""
    rng_hidden, rng_targets = jax.random.split(self.rng)
    hidden_states = jax.random.normal(rng_hidden, (self.batch_size, self.seq_len, cfg.emb_dim), dtype=dtype)
    labels = jax.random.randint(rng_targets, (self.batch_size, self.seq_len), 0, cfg.vocab_size)
    if pad_half:
      half = self.seq_len // 2
      segmentation = jnp.concatenate(
          [
              jnp.ones((self.batch_size, half), dtype=jnp.int32),
              jnp.zeros((self.batch_size, self.seq_len - half), dtype=jnp.int32),
          ],
          axis=1,
      )
    else:
      segmentation = jnp.ones((self.batch_size, self.seq_len), dtype=jnp.int32)
    return hidden_states, labels, segmentation

  def _reference_loss_fn(self, cfg, graphdef, rest, hidden_states, labels, segmentation):
    """Full-vocab xent loss closure (params, hidden_states) -> scalar loss."""

    def loss_fn(p, h):
      local_model = nnx.merge(graphdef, p, rest, copy=True)
      logits = local_model.logits_from_hidden_states_for_vocab_tiling(h, True, "train")
      one_hot = jax.nn.one_hot(labels, cfg.vocab_size)
      xent, _ = max_utils.cross_entropy_with_logits(logits, one_hot, z_loss=cfg.z_loss_multiplier)
      return jnp.sum(xent * (segmentation != 0))

    return loss_fn

  def _tiled_loss_fn(self, cfg, graphdef, rest, hidden_states, labels, segmentation):
    """vocab_tiling_nnx_loss closure (params, hidden_states) -> scalar loss."""
    # hidden_states unused at the closure boundary (it comes via h), but kept in the
    # signature so the two closures are callable interchangeably.
    del hidden_states
    data = {"targets": labels, "targets_segmentation": segmentation}

    def loss_fn(p, h):
      local_model = nnx.merge(graphdef, p, rest, copy=True)
      total_loss, _, _, _ = vocab_tiling_nnx_loss(local_model, h, data, cfg, is_train=True)
      return total_loss

    return loss_fn

  def _split_and_axes(self, cfg, model):
    """Common boilerplate: split the model and bind the logical axis rules."""
    graphdef, params, rest = nnx.split(model, nnx.Param, ...)
    return graphdef, params, rest

  def _assert_pytrees_close(self, ref, tiled, msg, *, rtol=None, atol=None):
    rtol = self.rtol if rtol is None else rtol
    atol = self.atol if atol is None else atol
    leaves_close = jax.tree_util.tree_map(lambda x, y: jnp.allclose(x, y, rtol=rtol, atol=atol), ref, tiled)
    if not all(jax.tree_util.tree_leaves(leaves_close)):
      raise AssertionError(msg)

  @staticmethod
  def _vg(fn, *, argnums=0):
    """value_and_grad wrapped in jit. Eager value_and_grad trips an IndivisibleError
    on the fsdp reshape inside vocab_tiling_nnx_loss; jit lets XLA reshard cleanly,
    which is also how train.py runs it."""
    return jax.jit(jax.value_and_grad(fn, argnums=argnums))

  @staticmethod
  def _g(fn, *, argnums=0):
    """grad wrapped in jit — see `_vg`."""
    return jax.jit(jax.grad(fn, argnums=argnums))

  def _run_parity(self, *, logits_via_embedding, ici_context_parallelism=1, vocab_tiling_ag_once=False):
    """Compare full-vocab xent loss/grads against the tiled custom_vjp path."""
    cfg, model = self._build_cfg_and_model(
        num_vocab_tiling=4,
        logits_via_embedding=logits_via_embedding,
        ici_context_parallelism=ici_context_parallelism,
        vocab_tiling_ag_once=vocab_tiling_ag_once,
    )
    hidden_states, labels, segmentation = self._make_inputs(cfg)
    graphdef, params, rest = self._split_and_axes(cfg, model)

    ref_loss_fn = self._reference_loss_fn(cfg, graphdef, rest, hidden_states, labels, segmentation)
    tile_loss_fn = self._tiled_loss_fn(cfg, graphdef, rest, hidden_states, labels, segmentation)

    with nn_partitioning.axis_rules(cfg.logical_axis_rules):
      ref_loss, ref_grads = self._vg(ref_loss_fn)(params, hidden_states)
      tile_loss, tile_grads = self._vg(tile_loss_fn)(params, hidden_states)

    assert jnp.allclose(
        ref_loss, tile_loss, rtol=self.rtol, atol=self.atol
    ), f"Losses differ: ref={ref_loss} tiled={tile_loss}"
    self._assert_pytrees_close(ref_grads, tile_grads, "Param gradients differ between full-vocab and tiled paths.")

  # ---------- Original parity tests (params gradient under both embedding modes) ----------

  @pytest.mark.tpu_only
  def test_nnx_vocab_tiling_non_tied_embedding(self):
    """custom_vjp parity for non-tied embedding (separate logits_dense)."""
    self._run_parity(logits_via_embedding=False)

  @pytest.mark.tpu_only
  def test_nnx_vocab_tiling_tied_embedding(self):
    """custom_vjp parity when logits share the input embedding table."""
    self._run_parity(logits_via_embedding=True)

  @pytest.mark.tpu_only
  def test_nnx_vocab_tiling_gradient_context_parallelism(self):
    """custom_vjp parity when the mesh shards the context axis."""
    self._run_parity(logits_via_embedding=False, ici_context_parallelism=4, vocab_tiling_ag_once=True)

  # ---------- Coverage expansion ----------

  @pytest.mark.cpu_only
  def test_nnx_vocab_tiling_total_z_loss_value_parity(self):
    """The second tuple element (total_z_loss) must match the full-vocab reference."""
    cfg, model = self._build_cfg_and_model(num_vocab_tiling=4)
    hidden_states, labels, segmentation = self._make_inputs(cfg)
    graphdef, params, rest = self._split_and_axes(cfg, model)
    data = {"targets": labels, "targets_segmentation": segmentation}

    def _ref(p, h):
      local_model = nnx.merge(graphdef, p, rest, copy=True)
      logits = local_model.logits_from_hidden_states_for_vocab_tiling(h, True, "train")
      one_hot = jax.nn.one_hot(labels, cfg.vocab_size)
      xent_ref, z_ref = max_utils.cross_entropy_with_logits(logits, one_hot, z_loss=cfg.z_loss_multiplier)
      return jnp.sum(xent_ref * (segmentation != 0)), jnp.sum(z_ref * (segmentation != 0))

    def _tile(p, h):
      local_model = nnx.merge(graphdef, p, rest, copy=True)
      return vocab_tiling_nnx_loss(local_model, h, data, cfg, is_train=True)

    with nn_partitioning.axis_rules(cfg.logical_axis_rules):
      ref_total_loss, ref_total_z_loss = jax.jit(_ref)(params, hidden_states)
      tile_total_loss, tile_total_z_loss, _, _ = jax.jit(_tile)(params, hidden_states)

    assert jnp.allclose(ref_total_loss, tile_total_loss, rtol=self.rtol, atol=self.atol)
    assert jnp.allclose(
        ref_total_z_loss, tile_total_z_loss, rtol=self.rtol, atol=self.atol
    ), f"total_z_loss differs: ref={ref_total_z_loss} tiled={tile_total_z_loss}"

  @pytest.mark.cpu_only
  def test_nnx_vocab_tiling_padded_segmentation(self):
    """Half-padded segmentation: mask actually changes the loss, and parity holds."""
    cfg, model = self._build_cfg_and_model(num_vocab_tiling=4)

    # Compare unpadded vs padded loss to confirm the mask is wired through.
    hs, labels, full_seg = self._make_inputs(cfg, pad_half=False)
    _, _, pad_seg = self._make_inputs(cfg, pad_half=True)
    graphdef, params, rest = self._split_and_axes(cfg, model)

    def _tile_loss_only(p, h, seg):
      local_model = nnx.merge(graphdef, p, rest, copy=True)
      total, _, _, _ = vocab_tiling_nnx_loss(
          local_model, h, {"targets": labels, "targets_segmentation": seg}, cfg, is_train=True
      )
      return total

    with nn_partitioning.axis_rules(cfg.logical_axis_rules):
      full_loss = jax.jit(_tile_loss_only)(params, hs, full_seg)
      pad_loss = jax.jit(_tile_loss_only)(params, hs, pad_seg)
    assert float(pad_loss) < float(
        full_loss
    ), f"Padded loss should be strictly smaller (fewer tokens contribute). full={full_loss} pad={pad_loss}"

    # Now check parity against the full-vocab reference using the padded mask.
    ref_loss_fn = self._reference_loss_fn(cfg, graphdef, rest, hs, labels, pad_seg)
    tile_loss_fn = self._tiled_loss_fn(cfg, graphdef, rest, hs, labels, pad_seg)
    with nn_partitioning.axis_rules(cfg.logical_axis_rules):
      ref_loss, ref_grads = self._vg(ref_loss_fn)(params, hs)
      tile_loss, tile_grads = self._vg(tile_loss_fn)(params, hs)
    assert jnp.allclose(ref_loss, tile_loss, rtol=self.rtol, atol=self.atol)
    self._assert_pytrees_close(ref_grads, tile_grads, "Padded-segmentation gradients differ.")

  @pytest.mark.cpu_only
  def test_nnx_vocab_tiling_grad_over_hidden_states(self):
    """Gradient w.r.t. hidden_states (argnums=1) matches the reference: exercises the
    custom_vjp's hidden_states cotangent, which the params-only tests don't reach."""
    cfg, model = self._build_cfg_and_model(num_vocab_tiling=4)
    hidden_states, labels, segmentation = self._make_inputs(cfg)
    graphdef, params, rest = self._split_and_axes(cfg, model)

    ref_loss_fn = self._reference_loss_fn(cfg, graphdef, rest, hidden_states, labels, segmentation)
    tile_loss_fn = self._tiled_loss_fn(cfg, graphdef, rest, hidden_states, labels, segmentation)
    with nn_partitioning.axis_rules(cfg.logical_axis_rules):
      ref_grad_h = self._g(ref_loss_fn, argnums=1)(params, hidden_states)
      tile_grad_h = self._g(tile_loss_fn, argnums=1)(params, hidden_states)

    assert ref_grad_h.shape == hidden_states.shape
    assert tile_grad_h.shape == hidden_states.shape
    assert ref_grad_h.dtype == hidden_states.dtype
    assert tile_grad_h.dtype == hidden_states.dtype
    assert jnp.allclose(ref_grad_h, tile_grad_h, rtol=self.rtol, atol=self.atol), "grad_hidden_states diverged"

  @pytest.mark.cpu_only
  def test_nnx_vocab_tiling_hidden_gradient_respects_outer_loss_scale(self):
    """The tiled loss's hidden-state gradient obeys the chain rule."""
    cfg, model = self._build_cfg_and_model(num_vocab_tiling=4)
    hidden_states, labels, segmentation = self._make_inputs(cfg)
    graphdef, params, rest = self._split_and_axes(cfg, model)
    tile_loss_fn = self._tiled_loss_fn(cfg, graphdef, rest, hidden_states, labels, segmentation)

    def scaled_loss(p, h, outer_loss_scale):
      return outer_loss_scale * tile_loss_fn(p, h)

    grad_with_scale = self._g(scaled_loss, argnums=1)
    with nn_partitioning.axis_rules(cfg.logical_axis_rules):
      base_grad = grad_with_scale(params, hidden_states, 1.0)
      doubled_grad = grad_with_scale(params, hidden_states, 2.0)

    assert jnp.all(jnp.isfinite(base_grad))
    assert jnp.any(base_grad != 0)
    assert jnp.allclose(doubled_grad, 2.0 * base_grad, rtol=1e-5, atol=1e-6)

  @pytest.mark.cpu_only
  def test_nnx_vocab_tiling_bf16_hidden_states(self):
    """bf16 hidden_states: loss/grad parity holds and the grad keeps the bf16 dtype."""
    cfg, model = self._build_cfg_and_model(num_vocab_tiling=4)
    hidden_states, labels, segmentation = self._make_inputs(cfg, dtype=jnp.bfloat16)
    graphdef, params, rest = self._split_and_axes(cfg, model)

    ref_loss_fn = self._reference_loss_fn(cfg, graphdef, rest, hidden_states, labels, segmentation)
    tile_loss_fn = self._tiled_loss_fn(cfg, graphdef, rest, hidden_states, labels, segmentation)
    with nn_partitioning.axis_rules(cfg.logical_axis_rules):
      ref_loss, ref_grad_h = self._vg(ref_loss_fn, argnums=1)(params, hidden_states)
      tile_loss, tile_grad_h = self._vg(tile_loss_fn, argnums=1)(params, hidden_states)

    # bf16 has ~3 decimal digits — loosen tolerance.
    assert jnp.allclose(ref_loss, tile_loss, rtol=5e-2, atol=5e-2)
    assert tile_grad_h.dtype == jnp.bfloat16, f"grad cast to primal dtype expected bf16, got {tile_grad_h.dtype}"
    assert jnp.allclose(ref_grad_h, tile_grad_h, rtol=5e-2, atol=5e-2)

  @pytest.mark.cpu_only
  def test_nnx_vocab_tiling_z_loss_zero(self):
    """z_loss=0: total_z_loss is exactly zero; loss/grad parity still holds."""
    cfg, model = self._build_cfg_and_model(num_vocab_tiling=4, z_loss_multiplier=0.0)
    hidden_states, labels, segmentation = self._make_inputs(cfg)
    graphdef, params, rest = self._split_and_axes(cfg, model)
    data = {"targets": labels, "targets_segmentation": segmentation}

    def _tile_fn(p, h):
      local_model = nnx.merge(graphdef, p, rest, copy=True)
      return vocab_tiling_nnx_loss(local_model, h, data, cfg, is_train=True)

    with nn_partitioning.axis_rules(cfg.logical_axis_rules):
      total_loss, total_z_loss, _, _ = jax.jit(_tile_fn)(params, hidden_states)
    assert float(total_z_loss) == 0.0, f"z_loss=0 but tile path returned {total_z_loss}"
    assert float(total_loss) > 0.0  # cross-entropy on random logits should be positive

    ref_loss_fn = self._reference_loss_fn(cfg, graphdef, rest, hidden_states, labels, segmentation)
    tile_loss_fn = self._tiled_loss_fn(cfg, graphdef, rest, hidden_states, labels, segmentation)
    with nn_partitioning.axis_rules(cfg.logical_axis_rules):
      ref_loss, ref_grads = self._vg(ref_loss_fn)(params, hidden_states)
      tile_loss, tile_grads = self._vg(tile_loss_fn)(params, hidden_states)
    assert jnp.allclose(ref_loss, tile_loss, rtol=self.rtol, atol=self.atol)
    self._assert_pytrees_close(ref_grads, tile_grads, "z_loss=0 gradients differ.")

  @pytest.mark.cpu_only
  def test_nnx_vocab_tiling_other_params_get_zero_grad(self):
    """Carve-out invariant: non-head params get zero grad, head params don't.

    logits_from_hidden_states_for_vocab_tiling only uses the output-head params, so
    the loss gradient for every other param must be exactly zero. The "at least one
    head grad is non-zero" check guards against a bug that just zeros everything.
    """
    cfg, model = self._build_cfg_and_model(num_vocab_tiling=4)
    hidden_states, labels, segmentation = self._make_inputs(cfg)
    graphdef, params, rest = self._split_and_axes(cfg, model)

    tile_loss_fn = self._tiled_loss_fn(cfg, graphdef, rest, hidden_states, labels, segmentation)
    with nn_partitioning.axis_rules(cfg.logical_axis_rules):
      _, tile_grads = self._vg(tile_loss_fn)(params, hidden_states)

    head_keywords = ("token_embedder", "shared_embedding", "decoder_norm", "logits_dense")
    head_nonzero_seen = False
    for path, leaf in jax.tree_util.tree_leaves_with_path(tile_grads):
      path_str = jax.tree_util.keystr(path)
      is_head = any(kw in path_str for kw in head_keywords)
      if is_head:
        if jnp.any(leaf != 0):
          head_nonzero_seen = True
      else:
        assert jnp.all(leaf == 0), f"non-head leaf {path_str} has non-zero grad — carve-out is wrong"
    assert head_nonzero_seen, "expected at least one head leaf with non-zero grad; got all zeros"

  @pytest.mark.cpu_only
  def test_nnx_vocab_tiling_num_vocab_tiling_variants(self):
    """Different num_vocab_tiling values (2, 4, 8) all produce identical loss + grads."""
    losses = []
    grads_list = []
    for n in (2, 4, 8):
      cfg, model = self._build_cfg_and_model(num_vocab_tiling=n)
      hidden_states, labels, segmentation = self._make_inputs(cfg)
      graphdef, params, rest = self._split_and_axes(cfg, model)
      tile_loss_fn = self._tiled_loss_fn(cfg, graphdef, rest, hidden_states, labels, segmentation)
      with nn_partitioning.axis_rules(cfg.logical_axis_rules):
        loss, grads = self._vg(tile_loss_fn)(params, hidden_states)
      losses.append(loss)
      grads_list.append(grads)

    base_loss = losses[0]
    base_grads = grads_list[0]
    for n, loss, grads in zip((2, 4, 8), losses, grads_list):
      assert jnp.allclose(
          loss, base_loss, rtol=self.rtol, atol=self.atol
      ), f"num_vocab_tiling={n}: loss diverges from n=2 baseline ({loss} vs {base_loss})"
      self._assert_pytrees_close(base_grads, grads, f"num_vocab_tiling={n}: grads diverge from n=2 baseline.")

  def test_nnx_vocab_tiling_single_scan_in_hlo(self):
    """Verify forward + backward of vocab_tiling_nnx_loss compiles to a SINGLE while loop (scan)."""
    cfg, model = self._build_cfg_and_model(num_vocab_tiling=4)
    hidden_states, labels, segmentation = self._make_inputs(cfg)
    graphdef, params, rest = self._split_and_axes(cfg, model)
    tile_loss_fn = self._tiled_loss_fn(cfg, graphdef, rest, hidden_states, labels, segmentation)

    with nn_partitioning.axis_rules(cfg.logical_axis_rules):
      vg_fn = self._vg(tile_loss_fn)
      compiled = vg_fn.lower(params, hidden_states).compile()
      hlo_text = compiled.as_text()

    while_count = hlo_text.count(" while(")
    self.assertEqual(
        while_count,
        1,
        f"Expected exactly 1 while loop (merged fwd+bwd scan) in compiled HLO, found {while_count}.",
    )

  def test_nnx_vocab_tiling_bf16_weights_and_mixed_precision(self):
    """Verify loss + grad parity when weight_dtype=bfloat16 and mixed precision."""
    num_tokens = float(self.batch_size * self.seq_len)
    for weight_dtype in ("bfloat16", "float32"):
      cfg = pyconfig.initialize(
          self.base_config,
          run_name=f"vt_nnx_bf16_w_{weight_dtype}",
          enable_checkpointing=False,
          enable_dropout=False,
          max_target_length=self.seq_len,
          per_device_batch_size=1,
          logits_via_embedding=False,
          base_num_decoder_layers=0,
          dtype="bfloat16",
          weight_dtype=weight_dtype,
          matmul_precision="high",
          num_vocab_tiling=4,
          z_loss_multiplier=1e-4,
      )
      mesh = maxtext_utils.get_mesh_from_config(cfg)
      rngs = maxtext_utils_nnx.create_nnx_rngs(cfg)
      with nn_partitioning.axis_rules(cfg.logical_axis_rules):
        model = model_creation_utils.from_config(cfg, mesh=mesh, rngs=rngs, model_mode=MODEL_MODE_TRAIN)
      hidden_states, labels, segmentation = self._make_inputs(cfg, dtype=jnp.bfloat16)
      graphdef, params, rest = self._split_and_axes(cfg, model)

      raw_ref_fn = self._reference_loss_fn(cfg, graphdef, rest, hidden_states, labels, segmentation)
      raw_tile_fn = self._tiled_loss_fn(cfg, graphdef, rest, hidden_states, labels, segmentation)

      def ref_loss_fn(p, h, fn=raw_ref_fn):
        return fn(p, h) / num_tokens

      def tile_loss_fn(p, h, fn=raw_tile_fn):
        return fn(p, h) / num_tokens

      with nn_partitioning.axis_rules(cfg.logical_axis_rules):
        ref_loss, ref_grads = self._vg(ref_loss_fn)(params, hidden_states)
        tile_loss, tile_grads = self._vg(tile_loss_fn)(params, hidden_states)
      assert jnp.allclose(ref_loss, tile_loss, rtol=5e-2, atol=5e-2)
      self._assert_pytrees_close(
          ref_grads,
          tile_grads,
          f"bf16 weight_dtype={weight_dtype} gradients differ.",
          rtol=5e-2,
          atol=5e-2,
      )

  @pytest.mark.cpu_only
  def test_nnx_vocab_tiling_fallback_when_seq_not_divisible(self):
    """Fallback reshape path when (B * S) % T == 0 but S % T != 0 preserves loss/grad parity."""
    seq_len = 10
    per_device_bs = 4
    cfg = pyconfig.initialize(
        self.base_config,
        run_name="vt_nnx_seq_fallback",
        enable_checkpointing=False,
        enable_dropout=False,
        max_target_length=seq_len,
        per_device_batch_size=per_device_bs,
        logits_via_embedding=False,
        base_num_decoder_layers=0,
        dtype="float32",
        matmul_precision="high",
        num_vocab_tiling=4,
        z_loss_multiplier=1e-4,
    )
    mesh = maxtext_utils.get_mesh_from_config(cfg)
    rngs = maxtext_utils_nnx.create_nnx_rngs(cfg)
    with nn_partitioning.axis_rules(cfg.logical_axis_rules):
      model = model_creation_utils.from_config(cfg, mesh=mesh, rngs=rngs, model_mode=MODEL_MODE_TRAIN)
    global_bs = per_device_bs * jax.device_count()
    rng_h, rng_t = jax.random.split(self.rng)
    hidden_states = jax.random.normal(rng_h, (global_bs, seq_len, cfg.emb_dim), dtype=jnp.float32)
    labels = jax.random.randint(rng_t, (global_bs, seq_len), 0, cfg.vocab_size)
    segmentation = jnp.ones((global_bs, seq_len), dtype=jnp.int32)
    graphdef, params, rest = self._split_and_axes(cfg, model)

    ref_loss_fn = self._reference_loss_fn(cfg, graphdef, rest, hidden_states, labels, segmentation)
    tile_loss_fn = self._tiled_loss_fn(cfg, graphdef, rest, hidden_states, labels, segmentation)
    with nn_partitioning.axis_rules(cfg.logical_axis_rules):
      ref_loss, (ref_p_grad, ref_h_grad) = self._vg(ref_loss_fn, argnums=(0, 1))(params, hidden_states)
      tile_loss, (tile_p_grad, tile_h_grad) = self._vg(tile_loss_fn, argnums=(0, 1))(params, hidden_states)

    assert jnp.allclose(ref_loss, tile_loss, rtol=self.rtol, atol=self.atol)
    assert jnp.allclose(ref_h_grad, tile_h_grad, rtol=self.rtol, atol=self.atol)
    self._assert_pytrees_close(ref_p_grad, tile_p_grad, "Fallback-path param gradients differ.")

  @pytest.mark.cpu_only
  def test_nnx_vocab_tiling_no_hidden_all_gather_under_2d_data_fsdp(self):
    """Under 2D (data, fsdp) sharding, sequence-axis tiling must avoid full-batch hidden_states collectives."""
    if jax.device_count() < 4:
      self.skipTest("Requires >= 4 devices for 2D (data=2, fsdp=2) mesh.")
    cfg = pyconfig.initialize(
        self.base_config,
        run_name="vt_nnx_2d_data_fsdp",
        enable_checkpointing=False,
        enable_dropout=False,
        max_target_length=self.seq_len,
        per_device_batch_size=2,
        logits_via_embedding=False,
        base_num_decoder_layers=0,
        dtype="float32",
        matmul_precision="high",
        num_vocab_tiling=4,
        z_loss_multiplier=1e-4,
        ici_data_parallelism=2,
        ici_fsdp_parallelism=jax.device_count() // 2,
    )
    mesh = maxtext_utils.get_mesh_from_config(cfg)
    rngs = maxtext_utils_nnx.create_nnx_rngs(cfg)
    with nn_partitioning.axis_rules(cfg.logical_axis_rules):
      model = model_creation_utils.from_config(cfg, mesh=mesh, rngs=rngs, model_mode=MODEL_MODE_TRAIN)
    global_bs = 2 * jax.device_count()
    rng_h, rng_t = jax.random.split(self.rng)
    hidden_states = jax.random.normal(rng_h, (global_bs, self.seq_len, cfg.emb_dim), dtype=jnp.float32)
    labels = jax.random.randint(rng_t, (global_bs, self.seq_len), 0, cfg.vocab_size)
    segmentation = jnp.ones((global_bs, self.seq_len), dtype=jnp.int32)
    graphdef, params, rest = self._split_and_axes(cfg, model)

    ref_loss_fn = self._reference_loss_fn(cfg, graphdef, rest, hidden_states, labels, segmentation)
    tile_loss_fn = self._tiled_loss_fn(cfg, graphdef, rest, hidden_states, labels, segmentation)
    with nn_partitioning.axis_rules(cfg.logical_axis_rules):
      vg_tile = self._vg(tile_loss_fn, argnums=(0, 1))
      hlo_text = vg_tile.lower(params, hidden_states).compile().as_text()
      ref_loss, (ref_p_grad, ref_h_grad) = self._vg(ref_loss_fn, argnums=(0, 1))(params, hidden_states)
      tile_loss, (tile_p_grad, tile_h_grad) = vg_tile(params, hidden_states)

    assert jnp.allclose(ref_loss, tile_loss, rtol=self.rtol, atol=self.atol)
    assert jnp.allclose(ref_h_grad, tile_h_grad, rtol=self.rtol, atol=self.atol)
    self._assert_pytrees_close(ref_p_grad, tile_p_grad, "2D (data, fsdp) param gradients differ.")
    # Verify zero hidden/label/segmentation collectives across the compiled HLO
    # (the unfixed reshape path emits 4 cross-shard all-to-all ops here).
    coll_ops = ("all-gather(", "all-gather-start(", "all-to-all(", "all-to-all-start(", "collective-permute")
    unexpected = [line.strip() for line in hlo_text.splitlines() if any(op in line for op in coll_ops)]
    assert not unexpected, "Unexpected collectives under 2D (data, fsdp) vocab tiling:\n" + "\n".join(unexpected)

  @parameterized.named_parameters(
      ("cp4_auto", "auto", 4, 1),
      ("cp4_explicit", "explicit", 4, 1),
      ("ep2_cp2_auto", "auto", 2, 2),
      ("ep2_cp2_explicit", "explicit", 2, 2),
  )
  @pytest.mark.cpu_only
  def test_nnx_vocab_tiling_context_parallelism_and_explicit_sharding(self, shard_mode, cp, ep):
    """Sequence-axis tiling preserves loss/grad parity under CP=4 and EP=2+CP=2 in auto & explicit modes."""
    if jax.device_count() < 4:
      self.skipTest("Requires >= 4 devices for CP/EP sharding tests.")
    cfg = pyconfig.initialize(
        self.base_config,
        run_name=f"vt_nnx_cp{cp}_ep{ep}_{shard_mode}",
        enable_checkpointing=False,
        enable_dropout=False,
        max_target_length=self.seq_len,
        per_device_batch_size=1,
        logits_via_embedding=False,
        base_num_decoder_layers=0,
        dtype="float32",
        matmul_precision="high",
        num_vocab_tiling=4,
        z_loss_multiplier=1e-4,
        ici_context_parallelism=cp,
        ici_expert_parallelism=ep,
        ici_fsdp_parallelism=jax.device_count() // 4,
        shard_mode=shard_mode,
    )
    mesh = maxtext_utils.get_mesh_from_config(cfg)
    rngs = maxtext_utils_nnx.create_nnx_rngs(cfg)
    with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):
      model = model_creation_utils.from_config(cfg, mesh=mesh, rngs=rngs, model_mode=MODEL_MODE_TRAIN)
      hidden_states, labels, segmentation = self._make_inputs(cfg)
      if shard_mode == "explicit":
        h_sharding = create_sharding(mesh, ("activation_embed_and_logits_batch", "activation_length", "activation_embed"))
        d_sharding = create_sharding(mesh, ("activation_embed_and_logits_batch", "activation_length"))
        hidden_states = jax.device_put(hidden_states, h_sharding)
        labels = jax.device_put(labels, d_sharding)
        segmentation = jax.device_put(segmentation, d_sharding)
      graphdef, params, rest = self._split_and_axes(cfg, model)
      ref_loss_fn = self._reference_loss_fn(cfg, graphdef, rest, hidden_states, labels, segmentation)
      tile_loss_fn = self._tiled_loss_fn(cfg, graphdef, rest, hidden_states, labels, segmentation)
      ref_loss, (ref_p_grad, ref_h_grad) = self._vg(ref_loss_fn, argnums=(0, 1))(params, hidden_states)
      tile_loss, (tile_p_grad, tile_h_grad) = self._vg(tile_loss_fn, argnums=(0, 1))(params, hidden_states)
    assert jnp.allclose(ref_loss, tile_loss, rtol=self.rtol, atol=self.atol)
    assert jnp.allclose(ref_h_grad, tile_h_grad, rtol=self.rtol, atol=self.atol)
    self._assert_pytrees_close(ref_p_grad, tile_p_grad, "CP/EP param gradients differ.")

  @parameterized.named_parameters(
      ("cp4_bs4", 1, 4, 1.0),
      ("cp4_bs2", 1, 4, 0.5),
      ("fsdp2_cp2_bs4", 2, 2, 1.0),
  )
  @pytest.mark.cpu_only
  def test_nnx_vocab_tiling_no_collectives_under_cp_multi_local_batch(self, fsdp, cp, per_device_bs):
    """Grouping (batch_shards, seq_shards) outermost keeps CP > 1 with B_local > 1 at zero collectives."""
    if jax.device_count() != 4:
      self.skipTest("Requires 4 devices for CP multi-batch collective tests.")
    cfg = pyconfig.initialize(
        self.base_config,
        run_name=f"vt_nnx_fsdp{fsdp}_cp{cp}_bs{per_device_bs}",
        enable_checkpointing=False,
        enable_dropout=False,
        max_target_length=self.seq_len,
        per_device_batch_size=per_device_bs,
        logits_via_embedding=False,
        base_num_decoder_layers=0,
        dtype="float32",
        matmul_precision="high",
        num_vocab_tiling=4,
        z_loss_multiplier=1e-4,
        ici_fsdp_parallelism=fsdp,
        ici_context_parallelism=cp,
    )
    mesh = maxtext_utils.get_mesh_from_config(cfg)
    rngs = maxtext_utils_nnx.create_nnx_rngs(cfg)
    with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):
      model = model_creation_utils.from_config(cfg, mesh=mesh, rngs=rngs, model_mode=MODEL_MODE_TRAIN)
      global_bs = int(round(per_device_bs * jax.device_count()))
      rng_h, rng_t = jax.random.split(self.rng)
      hidden_states = jax.random.normal(rng_h, (global_bs, self.seq_len, cfg.emb_dim), dtype=jnp.float32)
      labels = jax.random.randint(rng_t, (global_bs, self.seq_len), 0, cfg.vocab_size)
      segmentation = jnp.ones((global_bs, self.seq_len), dtype=jnp.int32)
      graphdef, params, rest = self._split_and_axes(cfg, model)
      ref_loss_fn = self._reference_loss_fn(cfg, graphdef, rest, hidden_states, labels, segmentation)
      tile_loss_fn = self._tiled_loss_fn(cfg, graphdef, rest, hidden_states, labels, segmentation)
      vg_tile = self._vg(tile_loss_fn, argnums=(0, 1))
      hlo_text = vg_tile.lower(params, hidden_states).compile().as_text()
      ref_loss, (ref_p_grad, ref_h_grad) = self._vg(ref_loss_fn, argnums=(0, 1))(params, hidden_states)
      tile_loss, (tile_p_grad, tile_h_grad) = vg_tile(params, hidden_states)

    assert jnp.allclose(ref_loss, tile_loss, rtol=self.rtol, atol=self.atol)
    assert jnp.allclose(ref_h_grad, tile_h_grad, rtol=self.rtol, atol=self.atol)
    self._assert_pytrees_close(ref_p_grad, tile_p_grad, "CP multi-batch param gradients differ.")
    coll_ops = ("all-gather(", "all-gather-start(", "all-to-all(", "all-to-all-start(", "collective-permute")
    unexpected = [line.strip() for line in hlo_text.splitlines() if any(op in line for op in coll_ops)]
    assert not unexpected, f"Unexpected collectives under fsdp={fsdp}, cp={cp}, pbs={per_device_bs}:\n" + "\n".join(
        unexpected
    )


def _metrics_kernel_init(_key, shape, dtype=jnp.float32):
  return 1.5 * jnp.eye(shape[0], shape[1], dtype=dtype)


class _MetricsLinenHead(nn.Module):
  mesh: Mesh

  @nn.compact
  def __call__(self, hidden, deterministic=True):
    del deterministic
    return nn.Dense(4, use_bias=False, kernel_init=_metrics_kernel_init, name="logits_dense")(hidden)

  def logits_from_hidden_states_for_vocab_tiling(self, hidden, deterministic):
    return self(hidden, deterministic)


class _MetricsNNXHead(nnx.Module):

  def __init__(self, mesh):
    self.mesh = mesh
    self.logits_dense = nnx.Linear(4, 4, use_bias=False, kernel_init=_metrics_kernel_init, rngs=nnx.Rngs(0))
    self.unused_backbone = nnx.Param(jnp.array(2.0))

  def logits_from_hidden_states_for_vocab_tiling(self, hidden, deterministic, model_mode):
    del deterministic, model_mode
    return self.logits_dense(hidden)


def _per_dataset_tiling_fixture(
    backend,
    *,
    with_ids=True,
    metrics=True,
    names="a,b,absent",
    tiles=4,
    is_train=True,
    return_total_correct=False,
    train_metrics=True,
):
  """Real output heads and sharding; dropout is off, so this fixture does not test it."""
  cfg = SimpleNamespace(
      per_dataset_metrics=metrics,
      per_dataset_train_metrics=train_metrics,
      per_dataset_names=names,
      num_vocab_tiling=tiles,
      vocab_size=4,
      z_loss_multiplier=0.1,
      enable_dropout=False,
      shard_mode=ShardMode.AUTO,
      debug_sharding=False,
      vocab_tiling_ag_once=False,
  )
  mesh = jax.make_mesh(
      (1, 1, 1, 1, 1), ("data", "fsdp", "fsdp_transpose", "expert", "context"), devices=jax.devices()[:1]
  )
  hidden = jnp.asarray(np.random.default_rng(123).normal(size=(2, 8, 4)), dtype=jnp.float32)
  ids = jnp.array([[1, 2, 1, 1, 2, 1, 1, 0], [2, 1, 2, 1, 1, 2, 0, 0]], dtype=jnp.int32)
  mask = (ids != 0).at[:, 3].set(False)
  predicted = jnp.argmax(hidden, axis=-1)
  labels = jnp.where(ids == 2, (predicted + 1) % cfg.vocab_size, predicted).astype(jnp.int32)
  data = {"targets": labels, "targets_segmentation": mask.astype(jnp.int32)}
  if with_ids:
    data["dataset_id"] = ids

  if backend == "nnx":
    model = _MetricsNNXHead(mesh)
    graphdef, params, rest = nnx.split(model, nnx.Param, ...)

    def tiled(p, h):
      return vocab_tiling_nnx_loss(
          nnx.merge(graphdef, p, rest, copy=True), h, data, cfg, is_train, return_total_correct=return_total_correct
      )

    def logits(p, h):
      return nnx.merge(graphdef, p, rest, copy=True).logits_from_hidden_states_for_vocab_tiling(h, True, "train")

  else:
    model = _MetricsLinenHead(mesh)
    params = model.init(jax.random.key(0), hidden)

    def tiled(p, h):
      return vocab_tiling_linen_loss(h, data, cfg, model, p, is_train, return_total_correct=return_total_correct)

    def logits(p, h):
      return model.apply(p, h)

  return cfg, data, params, hidden, tiled, logits


def _independent_loss(logits, data, z_loss):
  """Reference objective independent of MaxText's custom cross-entropy/VJP helper."""
  log_z = jax.scipy.special.logsumexp(logits.astype(jnp.float32), axis=-1)
  gold = jnp.take_along_axis(logits, data["targets"][..., None], axis=-1)[..., 0]
  per_token = log_z - gold + z_loss * log_z**2
  return jnp.sum(per_token * (data["targets_segmentation"] != 0))


def _independent_dataset_sums(logits, data, cfg):
  """CPU NumPy reference with explicit per-dataset selection instead of segment_sum."""
  logits = np.asarray(logits, dtype=np.float64)
  labels = np.asarray(data["targets"])
  mask = np.asarray(data["targets_segmentation"]) != 0
  shift = logits.max(axis=-1)
  log_z = shift + np.log(np.exp(logits - shift[..., None]).sum(axis=-1))
  xent = log_z - np.take_along_axis(logits, labels[..., None], axis=-1)[..., 0] + cfg.z_loss_multiplier * log_z**2
  ids = np.asarray(data.get("dataset_id", np.ones_like(labels)))
  slots = len([name for name in cfg.per_dataset_names.split(",") if name]) + 1 if "dataset_id" in data else 2
  losses, correct, tokens = [], [], []
  for dataset_id in range(slots):
    selected = (ids == dataset_id) & mask
    losses.append(xent[selected].sum())
    correct.append(((logits.argmax(axis=-1) == labels) & selected).sum())
    tokens.append(selected.sum())
  return np.asarray(losses), np.asarray(correct), np.asarray(tokens), (cfg.z_loss_multiplier * log_z[mask] ** 2).sum()


@pytest.mark.cpu_only
@pytest.mark.parametrize("backend", ["linen", "nnx"])
@pytest.mark.parametrize("tiles", [2, 4])
def test_per_dataset_tiling_known_answers_and_z_loss(backend, tiles):
  cfg, data, params, hidden, tiled, logits = _per_dataset_tiling_fixture(backend, tiles=tiles)
  total, z_loss, losses, correct = jax.jit(tiled)(params, hidden)
  expected_loss, expected_correct, tokens, expected_z = _independent_dataset_sums(logits(params, hidden), data, cfg)
  np.testing.assert_allclose(losses, expected_loss, rtol=2e-5, atol=2e-6)
  np.testing.assert_array_equal(correct, expected_correct)
  np.testing.assert_allclose(total, expected_loss.sum(), rtol=2e-5, atol=2e-6)
  np.testing.assert_allclose(z_loss, expected_z, rtol=2e-5, atol=2e-6)
  assert float(z_loss) > 0
  assert int(correct[1]) == int(tokens[1]) > 0
  assert int(correct[2]) == 0 and tokens[2] > 0
  assert losses[0] == losses[3] == correct[0] == correct[3] == 0


@pytest.mark.cpu_only
@pytest.mark.parametrize("backend", ["linen", "nnx"])
@pytest.mark.parametrize("names", ["", "a,b,absent"])
def test_per_dataset_tiling_no_id_eval_uses_two_slots(backend, names):
  cfg, data, params, hidden, tiled, logits = _per_dataset_tiling_fixture(
      backend, with_ids=False, names=names, is_train=False
  )
  total, _, losses, correct = jax.jit(tiled)(params, hidden)
  expected_loss, expected_correct, _, _ = _independent_dataset_sums(logits(params, hidden), data, cfg)
  assert losses.shape == correct.shape == (2,)
  np.testing.assert_allclose(losses, expected_loss, rtol=2e-5, atol=2e-6)
  np.testing.assert_array_equal(correct, expected_correct)
  np.testing.assert_allclose(losses[1], total, rtol=2e-5, atol=2e-6)
  assert losses[0] == correct[0] == 0


@pytest.mark.cpu_only
@pytest.mark.parametrize("backend", ["linen", "nnx"])
@pytest.mark.parametrize("with_ids", [False, True])
def test_per_dataset_tiling_disabled_returns_none(backend, with_ids):
  cfg, data, params, hidden, tiled, logits = _per_dataset_tiling_fixture(backend, with_ids=with_ids, metrics=False)
  total, _, losses, correct = jax.jit(tiled)(params, hidden)
  assert losses is None and correct is None
  np.testing.assert_allclose(total, _independent_loss(logits(params, hidden), data, cfg.z_loss_multiplier), rtol=2e-5)
  assert "argmax[" not in str(jax.make_jaxpr(tiled)(params, hidden))


@pytest.mark.cpu_only
@pytest.mark.parametrize("backend", ["linen", "nnx"])
def test_eval_only_metrics_skip_training_work_and_keep_eval_accuracy(backend):
  """per_dataset_train_metrics=false: no metric work on training batches, accuracy on eval batches."""
  cfg, data, params, hidden, tiled, logits = _per_dataset_tiling_fixture(
      backend, with_ids=False, train_metrics=False, is_train=True, return_total_correct=True
  )
  total, _, losses, correct, total_correct = jax.jit(tiled)(params, hidden)
  assert losses is None and correct is None and total_correct is None
  np.testing.assert_allclose(total, _independent_loss(logits(params, hidden), data, cfg.z_loss_multiplier), rtol=2e-5)
  assert "argmax[" not in str(jax.make_jaxpr(tiled)(params, hidden))

  cfg, data, params, hidden, tiled, logits = _per_dataset_tiling_fixture(
      backend, with_ids=False, train_metrics=False, is_train=False, return_total_correct=True
  )
  total, _, losses, correct, total_correct = jax.jit(tiled)(params, hidden)
  _, expected_correct, _, _ = _independent_dataset_sums(logits(params, hidden), data, cfg)
  assert int(total_correct) == int(expected_correct.sum()) > 0
  np.testing.assert_allclose(losses[1], total, rtol=2e-5, atol=2e-6)


@pytest.mark.cpu_only
@pytest.mark.parametrize("backend", ["linen", "nnx"])
def test_per_dataset_tiling_gradients_match_normalized_reference(backend):
  cfg, data, params, hidden, tiled, logits = _per_dataset_tiling_fixture(backend)
  _, _, off_params, _, tiled_off, _ = _per_dataset_tiling_fixture(backend, metrics=False)
  scale = 1.0 / jnp.sum(data["targets_segmentation"] != 0)

  def reference(p, h):
    return scale * _independent_loss(logits(p, h), data, cfg.z_loss_multiplier)

  def with_metrics(p, h):
    total, _, losses, _ = tiled(p, h)
    # Reporting vectors must not contribute gradients, even if accidentally used in an objective.
    return scale * total + 7.0 * jnp.sum(losses)

  reference_grad = jax.jit(jax.grad(reference, argnums=(0, 1)))(params, hidden)
  actual_grad = jax.jit(jax.grad(with_metrics, argnums=(0, 1)))(params, hidden)
  disabled_grad = jax.jit(jax.grad(lambda p, h: scale * tiled_off(p, h)[0], argnums=(0, 1)))(off_params, hidden)
  for expected, actual, disabled in zip(
      jax.tree_util.tree_leaves(reference_grad),
      jax.tree_util.tree_leaves(actual_grad),
      jax.tree_util.tree_leaves(disabled_grad),
      strict=True,
  ):
    np.testing.assert_allclose(actual, expected, rtol=3e-5, atol=2e-6)
    np.testing.assert_allclose(disabled, expected, rtol=3e-5, atol=2e-6)
  assert np.any(np.asarray(reference_grad[1]) != 0)


@pytest.mark.cpu_only
@pytest.mark.parametrize("backend", ["linen", "nnx"])
def test_per_dataset_reporting_outputs_have_zero_gradients(backend):
  """Pin reporting-only derivatives independently of the scalar loss gradient."""
  _, _, params, hidden, tiled, _ = _per_dataset_tiling_fixture(backend)
  reporting_grad = jax.jit(jax.grad(lambda p, h: jnp.sum(tiled(p, h)[2]), argnums=(0, 1)))(params, hidden)
  for leaf in jax.tree_util.tree_leaves(reporting_grad):
    np.testing.assert_array_equal(leaf, np.zeros_like(leaf))


def _small_metrics_transformer_config(tiles, metrics, tied):
  return pyconfig.initialize(
      [None, get_test_config_path()],
      run_name="cpu_dataset_metrics",
      enable_checkpointing=False,
      enable_dropout=False,
      max_target_length=8,
      per_device_batch_size=2,
      base_emb_dim=8,
      base_num_query_heads=2,
      base_num_kv_heads=2,
      head_dim=4,
      base_mlp_dim=16,
      base_num_decoder_layers=1,
      scan_layers=False,
      attention="dot_product",
      vocab_size=8,
      dtype="float32",
      matmul_precision="high",
      num_vocab_tiling=tiles,
      per_dataset_metrics=metrics,
      per_dataset_names="a,b,absent",
      z_loss_multiplier=0.1,
      logits_via_embedding=tied,
  )


@pytest.mark.cpu_only
@pytest.mark.parametrize("tied", [False, True])
@pytest.mark.parametrize("with_ids", [False, True])
@pytest.mark.parametrize("is_train", [False, True])
def test_per_dataset_tiling_nnx_trainer_loss_and_gradients(tied, with_ids, is_train):
  """Exercise real NNX embedding/head parameters through the full trainer loss_fn."""
  from maxtext.trainers.pre_train import train  # pylint: disable=import-outside-toplevel

  mask = jnp.array([[1, 1, 1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 1, 1, 0]], dtype=jnp.int32)
  data = {
      "inputs": jnp.arange(16, dtype=jnp.int32).reshape(2, 8) % 8,
      "inputs_position": jnp.broadcast_to(jnp.arange(8, dtype=jnp.int32), (2, 8)),
      "inputs_segmentation": jnp.ones((2, 8), dtype=jnp.int32),
      "targets": (jnp.arange(16, dtype=jnp.int32).reshape(2, 8) + 1) % 8,
      "targets_segmentation": mask,
  }
  if with_ids:
    data["dataset_id"] = jnp.where(mask, jnp.array([[1], [2]], dtype=jnp.int32), 0)
  results = []
  parameter_snapshots = []
  for tiles, metrics in ((1, True), (4, True), (4, False)):
    cfg = _small_metrics_transformer_config(tiles, metrics, tied)
    mesh = maxtext_utils.get_mesh_from_config(cfg)
    rngs = maxtext_utils_nnx.create_nnx_rngs(cfg, rng_key=jax.random.key(17))
    with nn_partitioning.axis_rules(cfg.logical_axis_rules):
      model = model_creation_utils.from_config(cfg, mesh=mesh, rngs=rngs, model_mode=MODEL_MODE_TRAIN)
    graphdef, params, rest = nnx.split(model, nnx.Param, ...)
    parameter_snapshots.append(params)

    def objective(p, graphdef=graphdef, rest=rest, cfg=cfg):
      local = nnx.merge(graphdef, p, rest, copy=True)
      return train.loss_fn(local, cfg, dict(data), None, None, is_train=is_train)

    with nn_partitioning.axis_rules(cfg.logical_axis_rules):
      loss_and_grad = jax.jit(jax.value_and_grad(objective, has_aux=True))
      if is_train and not with_ids and metrics:
        with pytest.raises(ValueError, match="token-aligned dataset_id"):
          loss_and_grad(params)
      else:
        results.append(loss_and_grad(params))
  for first, second, third in zip(*(jax.tree_util.tree_leaves(p) for p in parameter_snapshots), strict=True):
    np.testing.assert_array_equal(first, second)
    np.testing.assert_array_equal(first, third)
  if is_train and not with_ids:
    # Both metrics-enabled paths reject missing IDs; metrics-off training works.
    assert len(results) == 1
    (loss, aux), grads = results[0]
    assert np.isfinite(loss)
    assert int(aux["total_weights"]) == int(mask.sum())
    assert "per_dataset" not in aux
    assert all(np.isfinite(leaf).all() for leaf in jax.tree_util.tree_leaves(grads))
    return
  (reference_loss, reference_aux), reference_grads = results[0]
  for (loss, aux), grads in results[1:]:
    np.testing.assert_allclose(loss, reference_loss, rtol=3e-5, atol=2e-6)
    for (path, actual), expected in zip(
        jax.tree_util.tree_leaves_with_path(grads), jax.tree_util.tree_leaves(reference_grads), strict=True
    ):
      if tied and "token_embedder" in jax.tree_util.keystr(path):
        # attend_on_embedding casts its table to bf16 even with dtype=float32.
        # Tiling rounds each chunk's table gradient before summation; the full
        # projection rounds once. Restrict that allowance to this table only.
        np.testing.assert_allclose(actual, expected, rtol=1e-2, atol=1e-3)
        assert np.linalg.norm(np.asarray(actual - expected)) <= 0.01 * np.linalg.norm(np.asarray(expected))
      else:
        np.testing.assert_allclose(actual, expected, rtol=4e-5, atol=3e-6)
    assert int(aux["total_weights"]) == int(mask.sum())
  for enabled, disabled in zip(
      jax.tree_util.tree_leaves(results[1][1]), jax.tree_util.tree_leaves(results[2][1]), strict=True
  ):
    np.testing.assert_allclose(enabled, disabled, rtol=4e-5, atol=3e-6)
  tiled_aux = results[1][0][1]
  np.testing.assert_array_equal(tiled_aux["total_correct"], reference_aux["total_correct"])
  assert "total_correct" not in results[2][0][1]
  assert "per_dataset" not in results[2][0][1]
  if with_ids:
    for name in ("xent_sum_by_ds", "correct_by_ds", "token_count_by_ds"):
      np.testing.assert_allclose(tiled_aux["per_dataset"][name], reference_aux["per_dataset"][name], rtol=3e-5, atol=2e-6)
    assert np.all(np.asarray(tiled_aux["per_dataset"]["xent_sum_by_ds"])[1:3] > 0)
    assert int(tiled_aux["per_dataset"]["token_count_by_ds"].sum()) == int(mask.sum())
    np.testing.assert_allclose(tiled_aux["per_dataset"]["xent_sum_by_ds"].sum(), tiled_aux["xent_sum"], rtol=3e-5)
  else:
    assert "per_dataset" not in tiled_aux


@pytest.mark.cpu_only
@pytest.mark.parametrize("backend", ["linen", "nnx"])
@pytest.mark.parametrize("with_ids", [False, True])
@pytest.mark.parametrize("corrupt", [False, True])
def test_per_dataset_tiling_independent_accuracy(backend, with_ids, corrupt, monkeypatch):
  """Known-answer scalar survives a deliberately broken grouped integer reduction."""
  from maxtext.utils import vocabulary_tiling  # pylint: disable=import-outside-toplevel

  original = vocabulary_tiling._sum_by_dataset  # pylint: disable=protected-access
  if corrupt:

    def drop_correct_counts(values, ids, slots):
      result = original(values, ids, slots)
      return jnp.zeros_like(result) if jnp.issubdtype(values.dtype, jnp.integer) else result

    monkeypatch.setattr(vocabulary_tiling, "_sum_by_dataset", drop_correct_counts)
  cfg, data, params, hidden, tiled, logits = _per_dataset_tiling_fixture(
      backend, with_ids=with_ids, is_train=with_ids, return_total_correct=True
  )
  total, _, grouped_loss, grouped_correct, correct_scalar = jax.jit(tiled)(params, hidden)
  expected_loss, expected_correct, _, _ = _independent_dataset_sums(logits(params, hidden), data, cfg)
  assert int(correct_scalar) == int(expected_correct.sum()) > 0
  np.testing.assert_allclose(grouped_loss, expected_loss, rtol=2e-5, atol=2e-6)
  np.testing.assert_allclose(total, expected_loss.sum(), rtol=2e-5, atol=2e-6)
  if corrupt:
    assert int(grouped_correct.sum()) == 0
    assert int(grouped_correct.sum()) != int(correct_scalar)
  else:
    assert int(grouped_correct.sum()) == int(correct_scalar)


@pytest.mark.cpu_only
@pytest.mark.parametrize("backend", ["linen", "nnx"])
def test_per_dataset_tiling_independent_accuracy_disabled(backend):
  _, _, params, hidden, tiled, _ = _per_dataset_tiling_fixture(backend, metrics=False, return_total_correct=True)
  outputs = jax.jit(tiled)(params, hidden)
  assert len(outputs) == 5 and outputs[2:] == (None, None, None)
  assert "argmax[" not in str(jax.make_jaxpr(tiled)(params, hidden))
