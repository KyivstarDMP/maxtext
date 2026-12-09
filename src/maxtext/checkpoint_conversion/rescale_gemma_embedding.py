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

"""Migrates a MaxText Gemma checkpoint from the pre-scaled to the unscaled embedding convention.

Old convention (`scale_embedding_at_lookup: false`): `token_embedder.embedding = sqrt(hidden_size) * W_hf`.
New convention (`scale_embedding_at_lookup: true`):  `token_embedder.embedding = W_hf`, sqrt(hidden_size) is applied
at lookup in the forward pass.

This script divides the table by s = sqrt(hidden_size) (hidden_size is read from the table's last axis) and writes a
new checkpoint. With `--full-state` it also converts the Adam moments of that tensor into the units of the new variable
w' = w / s. By the chain rule the gradient of w' is g' = s * g, so the moments carried over are
  mu' = s * mu,  nu' = s**2 * nu   (nu' = d * nu with d = hidden_size).
This keeps the update mu / (sqrt(nu) + eps) continuous across the migration and in the same units as the gradients that
the new convention produces from the next step on. (Dividing the moments instead, mu / s and nu / d, would leave them
s times too small relative to the new gradients and make the first updates after resuming spike.) Weight decay is
relative and needs no change.

Usage (CPU, single host):
  python -m maxtext.checkpoint_conversion.rescale_gemma_embedding \
      --input <ckpt_dir>/<step>/items --output <out_dir>/<step>/items [--full-state] [--dry-run]

Reading an Orbax checkpoint with `PyTreeCheckpointer` restores every array to host memory, so run it on a machine with
RAM for the full checkpoint. bf16 tables are rescaled in float32 and rounded back to bf16; when the HF source is
available, re-converting from HF with `scale_embedding_at_lookup=true` is exact and preferred.
"""

import argparse
import math
import os
from typing import Any

import numpy as np


def _is_embedding_path(path: tuple[str, ...]) -> bool:
  return "token_embedder" in path and path[-1] == "embedding"


def _kind(path: tuple[str, ...]) -> str:
  """Returns 'mu', 'nu' or 'param' for a leaf path of a (possibly full) training state."""
  for key in path:
    if key == "mu":
      return "mu"
    if key == "nu":
      return "nu"
  return "param"


def rescale_embedding_tree(tree: Any, full_state: bool = False, _path: tuple[str, ...] = ()) -> tuple[Any, list[str]]:
  """Returns (new_tree, rescaled_paths) with `token_embedder.embedding` (and optionally its Adam moments) rescaled.

  Params: / sqrt(d). Adam mu: * sqrt(d). Adam nu: * d. d is the table's last-axis size. Other leaves are untouched.
  Moments are only touched with `full_state=True`.
  """
  if isinstance(tree, dict):
    out, done = {}, []
    for key, value in tree.items():
      out[key], sub = rescale_embedding_tree(value, full_state, _path + (str(key),))
      done += sub
    return out, done
  if isinstance(tree, (list, tuple)):
    out, done = [], []
    for i, value in enumerate(tree):
      new, sub = rescale_embedding_tree(value, full_state, _path + (str(i),))
      out.append(new)
      done += sub
    return type(tree)(out), done
  if not (_is_embedding_path(_path) and hasattr(tree, "shape") and len(tree.shape) == 2):
    return tree, []
  kind = _kind(_path)
  if kind != "param" and not full_state:
    return tree, []
  scale = math.sqrt(tree.shape[-1])
  factor = {"param": 1.0 / scale, "mu": scale, "nu": scale * scale}[kind]
  arr = np.asarray(tree)
  new = (arr.astype(np.float32) * np.float32(factor)).astype(arr.dtype)
  return new, ["/".join(_path) + f" [{kind}] * {factor:.6g}"]


def restore_to_host(checkpointer, path: str):
  """Restores every array of the checkpoint at `path` onto this process's first device, whatever topology saved it.

  Without explicit restore args Orbax reuses the saved sharding, which fails when the checkpoint was written on another
  device count (e.g. 16 devices vs 1 CPU). The tree structure and shapes come from the checkpoint metadata.
  """
  import jax  # pylint: disable=import-outside-toplevel
  import orbax.checkpoint as ocp  # pylint: disable=import-outside-toplevel

  sharding = jax.sharding.SingleDeviceSharding(jax.devices()[0])
  metadata = checkpointer.metadata(path)
  tree = getattr(metadata, "item_metadata", metadata)
  tree = getattr(tree, "tree", tree)

  def _args(leaf):
    if hasattr(leaf, "shape") and hasattr(leaf, "dtype") and leaf.shape is not None:
      return ocp.ArrayRestoreArgs(restore_type=jax.Array, sharding=sharding)
    return ocp.RestoreArgs()

  restore_args = jax.tree.map(_args, tree)
  return checkpointer.restore(path, args=ocp.args.PyTreeRestore(restore_args=restore_args))


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument("--input", required=True, help="Orbax checkpoint item directory (…/<step>/items).")
  parser.add_argument("--output", required=True, help="Directory for the migrated checkpoint item (must not exist).")
  parser.add_argument("--full-state", action="store_true", help="Also convert Adam mu (*sqrt(d)) and nu (*d).")
  parser.add_argument("--dry-run", action="store_true", help="Restore and report what would change; write nothing.")
  args = parser.parse_args()

  # Imported lazily so that the pure rescaling function stays importable without Orbax.
  import orbax.checkpoint as ocp  # pylint: disable=import-outside-toplevel

  def _abs(path):  # Orbax requires absolute paths; leave URIs (gs://) untouched.
    return path if "://" in path else os.path.abspath(path)

  output = _abs(args.output)
  step_dir = os.path.dirname(output)
  if not args.dry_run and "://" not in output and os.path.exists(step_dir):
    # Orbax treats an existing step directory as an already-saved step and silently skips the save.
    raise SystemExit(f"Output step directory already exists: {step_dir}. Remove it or pick a new --output.")

  checkpointer = ocp.PyTreeCheckpointer()
  tree = restore_to_host(checkpointer, _abs(args.input))
  new_tree, rescaled = rescale_embedding_tree(tree, full_state=args.full_state)
  if not rescaled:
    raise SystemExit("No token_embedder.embedding tensor found; nothing to migrate.")
  for line in rescaled:
    print("rescaled", line)
  if args.dry_run:
    return
  if not args.full_state and output.endswith("/0/items") and "params" in new_tree:
    # Params-only: write through the same path as the HF converters (Orbax CheckpointManager, <base>/0/items), the
    # layout MaxText's `load_parameters_path` loader (Orbax v1, by item name) is known to read.
    from flax.training import train_state  # pylint: disable=import-outside-toplevel
    from maxtext.common import checkpointing  # pylint: disable=import-outside-toplevel

    manager = checkpointing.create_orbax_checkpoint_manager(
        output.removesuffix("/0/items"), True, False, 1, use_ocdbt=True, use_zarr3=True
    )
    if manager is None:
      raise RuntimeError("Failed to create Orbax checkpoint manager.")
    # `new_tree["params"]` is already the Flax collection {"params": weights}, which TrainState.params expects.
    state = train_state.TrainState(step=0, apply_fn=None, params=new_tree["params"], tx=None, opt_state={})  # type: ignore
    if not checkpointing.save_checkpoint(manager, 0, state, force=True):
      raise RuntimeError("Checkpoint was not saved.")
    checkpointing.wait_until_finished(manager)
  else:
    checkpointer.save(output, new_tree)
  print(f"Wrote {args.output}. Train/load it with scale_embedding_at_lookup=true.")


if __name__ == "__main__":
  main()
