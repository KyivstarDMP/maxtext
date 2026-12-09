# Copyright 2023–2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Load-time guard for the `scale_embedding_at_lookup` embedding convention (Gemma).

With `scale_embedding_at_lookup: false` the checkpoint stores `sqrt(emb_dim) * W_hf`; with `true` it stores `W_hf`.
Loading a checkpoint written for the other convention does not fail, it silently scales every embedding by
sqrt(emb_dim) (or its inverse). HF Gemma tables have an element RMS of a few 1e-2, so the two conventions are
separated by more than an order of magnitude and one reduction over the table tells them apart.
"""

import jax
import jax.numpy as jnp

# Element RMS above which a table cannot be an unscaled HF Gemma table / below which it cannot be a pre-scaled one.
MAX_RMS_UNSCALED = 0.3
MIN_RMS_SCALED = 0.1

_GEMMA_BLOCKS = ("gemma", "gemma2", "gemma3", "gemma4", "gemma4_small")


def embedding_rms(params) -> float | None:
  """Returns the element RMS of `token_embedder.embedding` found anywhere in the `params` pytree (None if absent)."""
  leaves, _ = jax.tree_util.tree_flatten_with_path(params)
  for path, leaf in leaves:
    names = [str(getattr(k, "key", getattr(k, "name", k))) for k in path]
    if "token_embedder" in names and "embedding" in names:
      table = leaf.value if hasattr(leaf, "value") else leaf
      return float(jnp.sqrt(jnp.mean(jnp.square(jnp.asarray(table, jnp.float32)))))
  return None


def check_embedding_scale_convention(params, config) -> None:
  """Raises ValueError when the loaded embedding table does not match `config.scale_embedding_at_lookup`.

  Call once after a checkpoint was loaded (not for random init, whose table has RMS 1). No-op for non-Gemma models
  or when `skip_embedding_scale_check` is set.
  """
  if getattr(config, "skip_embedding_scale_check", False):
    return
  block = getattr(getattr(config, "decoder_block", None), "value", getattr(config, "decoder_block", None))
  if str(block) not in _GEMMA_BLOCKS:
    return
  rms = embedding_rms(params)
  if rms is None:
    return
  at_lookup = bool(getattr(config, "scale_embedding_at_lookup", False))
  if at_lookup and rms > MAX_RMS_UNSCALED:
    raise ValueError(
        f"scale_embedding_at_lookup=True but the loaded token embedding has element RMS {rms:.3g} (> {MAX_RMS_UNSCALED}), "
        "which looks like a pre-scaled (sqrt(emb_dim) * W_hf) table. Forward would scale it by sqrt(emb_dim) again. "
        "Migrate the checkpoint with `python -m maxtext.checkpoint_conversion.rescale_gemma_embedding`, re-convert from HF "
        "with this flag, or set skip_embedding_scale_check=true to override."
    )
  if not at_lookup and rms < MIN_RMS_SCALED:
    raise ValueError(
        f"scale_embedding_at_lookup=False but the loaded token embedding has element RMS {rms:.3g} (< {MIN_RMS_SCALED}), "
        "which looks like an unscaled HF-convention table. Set scale_embedding_at_lookup=true for this checkpoint, or "
        "set skip_embedding_scale_check=true to override."
    )
