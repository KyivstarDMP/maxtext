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

_GEMMA_BLOCKS = ("gemma2", "gemma3", "gemma4", "gemma4_small")


def _model_part(tree):
  """Returns the model weights of a restored train state (skips optimizer moments, which hold same-named leaves)."""
  for key in ("model", "params"):
    try:
      if key in tree:
        return tree[key]
    except TypeError:
      pass
    if hasattr(tree, key) and not callable(getattr(tree, key)):
      return getattr(tree, key)
  return tree


def embedding_rms(params) -> float | None:
  """Returns the element RMS of `token_embedder.embedding` found in the model part of `params` (None if absent)."""
  leaves, _ = jax.tree_util.tree_flatten_with_path(_model_part(params))
  for path, leaf in leaves:
    names = [str(getattr(k, "key", getattr(k, "name", k))) for k in path]
    if "token_embedder" in names and "embedding" in names and not any(n in ("mu", "nu", "opt_state") for n in names):
      table = leaf.value if hasattr(leaf, "value") else leaf
      if isinstance(table, jax.ShapeDtypeStruct):
        return None
      return float(jnp.sqrt(jnp.mean(jnp.square(jnp.asarray(table, jnp.float32)))))
  return None


def check_embedding_scale_convention(params, config) -> None:
  """Raises ValueError when a loaded Gemma 2/3/4 embedding table does not match `config.scale_embedding_at_lookup`.

  Call after every checkpoint load (training restore and resume, params-only load, decode, export), not after random
  init. Accepts a params pytree or a whole train state. No-op for other models or with `skip_embedding_scale_check`.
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
  migrate = (
      "python -m maxtext.checkpoint_conversion.rescale_gemma_embedding --input <old_ckpt>/<step>/items "
      "--output <new_ckpt>/<step>/items  (add --full-state for a full training state)"
  )
  if at_lookup and rms > MAX_RMS_UNSCALED:
    raise ValueError(
        f"Gemma embedding convention mismatch: scale_embedding_at_lookup=true, but the loaded token embedding has "
        f"element RMS {rms:.3g} (> {MAX_RMS_UNSCALED}), i.e. it was written in the legacy convention "
        "(sqrt(emb_dim) * W_hf, made before scale_embedding_at_lookup became the Gemma default). Loading it would scale "
        "every embedding by sqrt(emb_dim) twice. Either keep using it as is with scale_embedding_at_lookup=false, or "
        f"migrate it once: {migrate}. See docs/guides/checkpointing_solutions/gemma_embedding_convention.md."
    )
  if not at_lookup and rms < MIN_RMS_SCALED:
    raise ValueError(
        f"Gemma embedding convention mismatch: scale_embedding_at_lookup=false, but the loaded token embedding has "
        f"element RMS {rms:.3g} (< {MIN_RMS_SCALED}), i.e. it is stored unscaled (HF convention). Loading it would "
        "drop the sqrt(emb_dim) factor. Set scale_embedding_at_lookup=true (the Gemma 2/3/4 default). "
        "See docs/guides/checkpointing_solutions/gemma_embedding_convention.md."
    )
