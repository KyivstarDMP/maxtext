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

"""Tests for `scale_embedding_at_lookup` (Gemma): converters, forward equivalence, optimizer step, guard, migration."""

import math
import os
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

from flax import nnx
import jax
import jax.numpy as jnp
from jax.sharding import Mesh
import numpy as np
import optax
import pytest

from maxtext.checkpoint_conversion import rescale_gemma_embedding
from maxtext.checkpoint_conversion.utils import param_mapping
from maxtext.common.common_types import MODEL_MODE_TRAIN
from maxtext.configs import pyconfig
from maxtext.layers import embeddings
from maxtext.models import models
from maxtext.utils import embedding_scale_check
from maxtext.utils.globals import MAXTEXT_CONFIGS_DIR

pytestmark = [pytest.mark.decoupled_target]

HIDDEN = 64
VOCAB_HF = 100
VOCAB_MT = 128  # MaxText pads the vocabulary


def _hf_configs():
  return {
      "gemma2": (
          param_mapping.GEMMA2_MAXTEXT_TO_HF_PARAM_HOOK_FN,
          {"num_hidden_layers": 2, "hidden_size": HIDDEN},
      ),
      "gemma3": (
          param_mapping.GEMMA3_MAXTEXT_TO_HF_PARAM_HOOK_FN,
          {"text_config": {"num_hidden_layers": 2, "hidden_size": HIDDEN}, "vision_config": {}},
      ),
      "gemma4_small": (
          param_mapping.GEMMA4_SMALL_MAXTEXT_TO_HF_PARAM_HOOK_FN,
          {"num_hidden_layers": 2, "hidden_size": HIDDEN, "hidden_size_per_layer_input": 0},
      ),
      "gemma4": (
          param_mapping.GEMMA4_MAXTEXT_TO_HF_PARAM_HOOK_FN,
          {"num_hidden_layers": 2, "hidden_size": HIDDEN},
      ),
  }


class ConverterHooksTest(unittest.TestCase):
  """HF -> MaxText -> HF round trip of the token embedding for every Gemma converter."""

  def _hooks(self, name, flag, saving_to_hf):
    fn, hf_cfg = _hf_configs()[name]
    mt_cfg = mock.MagicMock()
    mt_cfg.scale_embedding_at_lookup = flag
    return fn(hf_cfg, mt_cfg, scan_layers=False, saving_to_hf=saving_to_hf)["params-token_embedder-embedding"]

  def test_round_trip_and_stored_table(self):
    rng = np.random.default_rng(0)
    hf = (rng.standard_normal((VOCAB_HF, HIDDEN)) * 0.03).astype(np.float32)
    for name in _hf_configs():
      with self.subTest(name=name, flag=True):
        to_mt = self._hooks(name, True, saving_to_hf=False)(hf, (VOCAB_MT, HIDDEN))
        to_hf = self._hooks(name, True, saving_to_hf=True)(np.asarray(to_mt), (VOCAB_HF, HIDDEN))
        # The stored table is the HF table (padded), and the round trip is bit-exact.
        np.testing.assert_array_equal(np.asarray(to_mt)[:VOCAB_HF], hf)
        np.testing.assert_array_equal(np.asarray(to_mt)[VOCAB_HF:], 0)
        np.testing.assert_array_equal(np.asarray(to_hf), hf)
      with self.subTest(name=name, flag=False):
        to_mt = self._hooks(name, False, saving_to_hf=False)(hf, (VOCAB_MT, HIDDEN))
        to_hf = self._hooks(name, False, saving_to_hf=True)(np.asarray(to_mt), (VOCAB_HF, HIDDEN))
        # Legacy convention: stored table is sqrt(d) * W_hf.
        np.testing.assert_allclose(np.asarray(to_mt)[:VOCAB_HF], hf * math.sqrt(HIDDEN), rtol=1e-2)
        np.testing.assert_allclose(np.asarray(to_hf), hf, rtol=1e-2)

  def test_round_trip_bfloat16_bit_exact_with_flag(self):
    hf = np.asarray(jax.random.normal(jax.random.key(0), (VOCAB_HF, HIDDEN)) * 0.03, dtype=jnp.bfloat16)
    for name in _hf_configs():
      with self.subTest(name=name):
        to_mt = self._hooks(name, True, saving_to_hf=False)(hf, (VOCAB_MT, HIDDEN))
        to_hf = self._hooks(name, True, saving_to_hf=True)(np.asarray(to_mt), (VOCAB_HF, HIDDEN))
        np.testing.assert_array_equal(np.asarray(to_hf).astype(np.float32), hf.astype(np.float32))


def _tiny_config(scale_at_lookup, **overrides):
  kwargs = dict(
      model_name="gemma2-2b",
      override_model_config=True,
      scan_layers=False,
      base_num_decoder_layers=2,
      base_num_query_heads=2,
      base_num_kv_heads=1,
      head_dim=16,
      base_emb_dim=HIDDEN,
      base_mlp_dim=128,
      vocab_size=VOCAB_MT,
      max_target_length=16,
      max_prefill_predict_length=8,
      per_device_batch_size=1,
      attention="dot_product",
      dtype="float32",
      weight_dtype="float32",
      matmul_precision="highest",
      enable_checkpointing=False,
      run_name="gemma_embedding_scale_test",
      dropout_rate=0.0,
      scale_embedding_at_lookup=scale_at_lookup,
  )
  kwargs.update(overrides)
  return pyconfig.initialize(["", os.path.join(MAXTEXT_CONFIGS_DIR, "base.yml")], **kwargs)


def _build(cfg):
  mesh = Mesh(np.array(jax.devices()[:1]), axis_names=("x",))
  mesh = Mesh(np.array(jax.devices()).reshape(-1), axis_names=("fsdp",))
  return models.Transformer(cfg, mesh, quant=None, model_mode=MODEL_MODE_TRAIN, rngs=nnx.Rngs(params=0, dropout=1))


def _forward(model, tokens):
  positions = jnp.broadcast_to(jnp.arange(tokens.shape[1]), tokens.shape)
  return model(tokens, positions, enable_dropout=False, model_mode=MODEL_MODE_TRAIN)


class ForwardAndOptimizerTest(unittest.TestCase):
  """Old convention (stored sqrt(d) * W, head / sqrt(d)) vs new convention (stored W, lookup * sqrt(d))."""

  def setUp(self):
    super().setUp()
    self.scale = math.sqrt(HIDDEN)
    self.tokens = jax.random.randint(jax.random.key(3), (2, 8), 1, VOCAB_HF)
    self.new = _build(_tiny_config(True))
    self.old = _build(_tiny_config(False))
    # Same weights; only the embedding differs by the storage convention.
    nnx.update(self.old, nnx.state(self.new))
    hf_table = self.new.token_embedder.embedding.get_value()
    self.hf_table = hf_table * 0.03  # HF-like scale (init is N(0, 1))
    self.new.token_embedder.embedding.set_value(self.hf_table)
    self.old.token_embedder.embedding.set_value(self.hf_table * self.scale)

  def test_logits_identical(self):
    logits_new = _forward(self.new, self.tokens)
    logits_old = _forward(self.old, self.tokens)
    self.assertGreater(float(jnp.abs(logits_new).max()), 1e-3)
    np.testing.assert_allclose(np.asarray(logits_new), np.asarray(logits_old), rtol=1e-4, atol=1e-4)

  def test_lookup_scale_cast_to_compute_dtype(self):
    cfg = _tiny_config(True, dtype="bfloat16", weight_dtype="bfloat16")
    embed = embeddings.Embed(
        num_embeddings=VOCAB_MT,
        num_features=HIDDEN,
        dtype=jnp.bfloat16,
        scale_at_lookup=True,
        config=cfg,
        mesh=Mesh(np.array(jax.devices()).reshape(-1), axis_names=("fsdp",)),
        rngs=nnx.Rngs(params=0),
    )
    table = embed.embedding.get_value().astype(jnp.bfloat16)
    out = embed(self.tokens)
    expected = table[self.tokens] * jnp.asarray(HIDDEN**0.5, jnp.bfloat16)
    np.testing.assert_array_equal(np.asarray(out, np.float32), np.asarray(expected, np.float32))
    np.testing.assert_array_equal(
        np.asarray(embed.embed_single_token(5), np.float32), np.asarray(table[5] * jnp.asarray(HIDDEN**0.5, jnp.bfloat16), np.float32)
    )

  def _embedding_relative_update(self, model):
    def loss_fn(m):
      logits = _forward(m, self.tokens)
      onehot = jax.nn.one_hot(self.tokens, logits.shape[-1])
      return -jnp.mean(jnp.sum(jax.nn.log_softmax(logits) * onehot, axis=-1))

    grads = nnx.grad(loss_fn)(model)
    w = model.token_embedder.embedding.get_value()
    g = grads.token_embedder.embedding.get_value()
    lr = 1e-3
    tx = optax.adamw(lr, b1=0.9, b2=0.95, eps=1e-30, weight_decay=0.0)
    updates, _ = tx.update(g, tx.init(w), w)
    return float(jnp.linalg.norm(updates) / jnp.linalg.norm(w)), float(g.__abs__().max()), lr

  def test_adamw_relative_update(self):
    rel_new, _, lr = self._embedding_relative_update(self.new)
    rel_old, _, _ = self._embedding_relative_update(self.old)
    # First AdamW step is ~lr * sign(g) per touched element, so rel. update ~ lr * sqrt(#touched) / ||W||.
    # The new convention stores W_hf, the old one sqrt(d) * W_hf, so the relative updates differ by sqrt(d).
    self.assertAlmostEqual(rel_new / rel_old, self.scale, delta=0.02 * self.scale)
    # HF-style reference: the tied head gives every row a gradient, so each element moves ~lr on the first AdamW step
    # and the relative update of an HF-scale table is lr / RMS(W).
    expected = lr / float(jnp.sqrt(jnp.mean(jnp.square(self.hf_table))))
    self.assertAlmostEqual(rel_new, expected, delta=0.1 * expected)


class GuardTest(unittest.TestCase):

  def _cfg(self, flag, skip=False, block="gemma3"):
    return SimpleNamespace(scale_embedding_at_lookup=flag, skip_embedding_scale_check=skip, decoder_block=SimpleNamespace(value=block))

  def _params(self, rms):
    table = np.random.default_rng(0).standard_normal((32, 16)).astype(np.float32)
    table = table / table.std() * rms
    return {"params": {"token_embedder": {"embedding": jnp.asarray(table)}, "decoder": {}}}

  def test_consistent_passes(self):
    embedding_scale_check.check_embedding_scale_convention(self._params(0.03), self._cfg(True))
    embedding_scale_check.check_embedding_scale_convention(self._params(1.5), self._cfg(False))

  def test_inconsistent_raises(self):
    with self.assertRaisesRegex(ValueError, "legacy convention"):
      embedding_scale_check.check_embedding_scale_convention(self._params(1.5), self._cfg(True))
    with self.assertRaisesRegex(ValueError, "stored unscaled"):
      embedding_scale_check.check_embedding_scale_convention(self._params(0.03), self._cfg(False))

  def test_override_and_non_gemma(self):
    embedding_scale_check.check_embedding_scale_convention(self._params(1.5), self._cfg(True, skip=True))
    embedding_scale_check.check_embedding_scale_convention(self._params(1.5), self._cfg(True, block="llama2"))
    embedding_scale_check.check_embedding_scale_convention(self._params(0.03), self._cfg(False, block="gemma"))

  def test_train_state_reads_model_not_optimizer_moments(self):
    # A restored train state also holds Adam moments under the same token_embedder/embedding path; only the model
    # weights decide. The moments here would look "pre-scaled" if they were read.
    weights = self._params(0.03)["params"]
    moments = {"mu": {"token_embedder": {"embedding": jnp.full((32, 16), 5.0)}}}
    state = {"model": weights, "optimizer": {"opt_state": moments}}
    embedding_scale_check.check_embedding_scale_convention(state, self._cfg(True))
    with self.assertRaisesRegex(ValueError, "stored unscaled"):
      embedding_scale_check.check_embedding_scale_convention(state, self._cfg(False))


class ConfigDefaultsTest(unittest.TestCase):
  """The HF convention is the default for Gemma 2/3/4 only; the legacy value stays selectable; elsewhere true is rejected."""

  def _load(self, model_name, **kw):
    return pyconfig.initialize(
        ["", os.path.join(MAXTEXT_CONFIGS_DIR, "base.yml")],
        model_name=model_name,
        run_name="gemma_embedding_scale_defaults_test",
        enable_checkpointing=False,
        skip_jax_distributed_system=True,
        scan_layers=False,
        **kw,
    )

  def test_gemma_model_configs_default_true(self):
    for name in ("gemma2-2b", "gemma3-4b", "gemma4-e2b", "gemma4-26b"):  # one per decoder block
      with self.subTest(model=name):
        self.assertTrue(self._load(name).scale_embedding_at_lookup)

  def test_legacy_value_still_selectable(self):
    # A plain override, no override_model_config needed: this is what users of pre-existing checkpoints set.
    for name in ("gemma2-2b", "gemma4-e2b"):
      with self.subTest(model=name):
        self.assertFalse(self._load(name, scale_embedding_at_lookup=False).scale_embedding_at_lookup)

  def test_base_default_false_and_rejected_for_other_models(self):
    self.assertFalse(self._load("default").scale_embedding_at_lookup)
    with self.assertRaisesRegex(ValueError, "only supported for Gemma 2/3/4"):
      self._load("default", scale_embedding_at_lookup=True)


class MigrationTest(unittest.TestCase):

  def test_rescale_tree(self):
    d = 64
    table = np.random.default_rng(0).standard_normal((10, d)).astype(np.float32)
    tree = {
        "params": {"params": {"token_embedder": {"embedding": table}, "other": {"kernel": table.copy()}}},
        "opt_state": {"mu": {"token_embedder": {"embedding": table}}, "nu": {"token_embedder": {"embedding": table}}},
    }
    new, done = rescale_gemma_embedding.rescale_embedding_tree(tree)
    self.assertEqual(len(done), 1)
    np.testing.assert_allclose(new["params"]["params"]["token_embedder"]["embedding"], table / 8.0, rtol=1e-6)
    np.testing.assert_array_equal(new["params"]["params"]["other"]["kernel"], table)
    np.testing.assert_array_equal(new["opt_state"]["mu"]["token_embedder"]["embedding"], table)
    new, done = rescale_gemma_embedding.rescale_embedding_tree(tree, full_state=True)
    self.assertEqual(len(done), 3)
    np.testing.assert_allclose(new["opt_state"]["mu"]["token_embedder"]["embedding"], table * 8.0, rtol=1e-6)
    np.testing.assert_allclose(new["opt_state"]["nu"]["token_embedder"]["embedding"], table * 64.0, rtol=1e-6)

  def test_restore_checkpoint_saved_on_other_device_count(self):
    save_script = (
        "import os,sys;os.environ['XLA_FLAGS']='--xla_force_host_platform_device_count=4';os.environ['JAX_PLATFORMS']='cpu';"
        "import numpy as np,jax,orbax.checkpoint as ocp;from jax.sharding import Mesh,NamedSharding,PartitionSpec as P;"
        "m=Mesh(np.array(jax.devices()),('x',));sh=NamedSharding(m,P('x',None));"
        "e=jax.device_put(np.arange(32*16,dtype=np.float32).reshape(32,16),sh);"
        "t={'params':{'params':{'token_embedder':{'embedding':e}}},'step':np.int32(3)};"
        "ocp.PyTreeCheckpointer().save(sys.argv[1],t)"
    )
    import orbax.checkpoint as ocp  # pylint: disable=import-outside-toplevel

    with tempfile.TemporaryDirectory() as tmp:
      src = os.path.join(tmp, "0", "items")
      subprocess.run([sys.executable, "-c", save_script, src], check=True, capture_output=True)
      self.assertEqual(jax.device_count(), 1)  # restore topology differs from the 4 saving devices
      tree = rescale_gemma_embedding.restore_to_host(ocp.PyTreeCheckpointer(), src)
      new, done = rescale_gemma_embedding.rescale_embedding_tree(tree)
      self.assertEqual(len(done), 1)
      expected = np.arange(32 * 16, dtype=np.float32).reshape(32, 16) / 4.0
      np.testing.assert_allclose(new["params"]["params"]["token_embedder"]["embedding"], expected, rtol=1e-6)
      out = os.path.join(tmp, "out", "0", "items")
      ocp.PyTreeCheckpointer().save(out, new)
      again = rescale_gemma_embedding.restore_to_host(ocp.PyTreeCheckpointer(), out)
      np.testing.assert_allclose(again["params"]["params"]["token_embedder"]["embedding"], expected, rtol=1e-6)


if __name__ == "__main__":
  unittest.main()
