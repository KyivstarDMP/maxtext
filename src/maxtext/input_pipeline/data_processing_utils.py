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

"""Utility functions for data processing pipelines."""

import functools

import jax
from grain.experimental import BestFitPackIterDataset, pick_performance_config
import grain.python as grain

from maxtext.input_pipeline import input_pipeline_utils
from maxtext.input_pipeline import tokenizer
from maxtext.utils import elastic_utils


TOOLS_COLUMN = "tools"
REQUIRES_ASSISTANT_MASK_TEMPLATE_CAPABILITY = "maxtext-template-capability: requires-assistant-mask"


def validate_sft_chat_template_capabilities(chat_template: str | None, chat_template_mode: str) -> None:
  """Reject SFT modes that violate capabilities declared by a chat template.

  Capability markers travel with the template source, including when the file
  is copied or renamed. They are deliberately separate from Jinja
  ``{% generation %}`` blocks: generation blocks may be harmless in segmented
  rendering, whereas this marker declares that segmented rendering changes the
  template's intended training semantics.
  """
  if not isinstance(chat_template, str):
    return
  if REQUIRES_ASSISTANT_MASK_TEMPLATE_CAPABILITY in chat_template and chat_template_mode != "assistant_mask":
    raise ValueError(
        "The active SFT chat template declares "
        f"{REQUIRES_ASSISTANT_MASK_TEMPLATE_CAPABILITY!r} and cannot be used with "
        f"sft_chat_template_mode={chat_template_mode!r}. Set "
        "sft_chat_template_mode='assistant_mask' and use the Grain SFT pipeline."
    )


def parse_and_keep_features(dataset, config, data_columns, tokenize, scalar_bool_columns=()):
  """Parse serialized (arrayrecord / tfrecord) features, or keep the specified columns of already-decoded rows."""
  # Synthetic rows are generated decoded; `grain_file_type` describes files and does not apply to them.
  serialized = config.dataset_type != "synthetic" and config.grain_file_type in ("arrayrecord", "tfrecord")
  if serialized:
    dataset = dataset.map(input_pipeline_utils.ParseFeatures(data_columns, tokenize))
    dataset = dataset.map(
        input_pipeline_utils.NormalizeFeatures(data_columns, tokenize, scalar_bool_columns=scalar_bool_columns)
    )
  else:
    dataset = dataset.map(
        input_pipeline_utils.KeepFeatures(
            feature_names=data_columns,
            tokenize=tokenize,
            scalar_bool_columns=scalar_bool_columns,
        )
    )
  return dataset


@functools.lru_cache(maxsize=None)
def _build_tokenizer_cached(
    tokenizer_path,
    tokenizer_type,
    add_bos,
    add_eos,
    hf_access_token,
    tokenizer_revision=None,
    trust_remote_code=False,
):
  """Build a tokenizer once per distinct configuration, then reuse it.

  Each preprocessing pipeline constructs its own tokenizer. That was fine with one train and one
  eval iterator, but per-dataset eval (Option B) builds one pipeline per dataset (~59), on every
  data-loading host. For a remote HF id every construction is a Hub API call
  (AutoTokenizer.from_pretrained -> is_base_mistral -> model_info), so a large slice issues
  hosts x datasets calls in one startup burst and trips the Hub rate limit (429). Caching also
  saves the redundant load time and memory. Args are the plain hashable tokenizer identity.
  """
  return tokenizer.build_tokenizer(
      tokenizer_path,
      tokenizer_type,
      add_bos,
      add_eos,
      hf_access_token,
      tokenizer_revision,
      trust_remote_code=trust_remote_code,
  )


def get_tokenizer_and_pad_id(
    config, add_bos: bool | None = None, add_eos: bool | None = None, *, tokenizer_type: str | None = None
):
  """Builds tokenizer and extracts pad_id safely."""
  bos = config.add_bos if add_bos is None else add_bos
  eos = config.add_eos if add_eos is None else add_eos
  tokenizer_model = _build_tokenizer_cached(
      config.tokenizer_path,
      config.tokenizer_type if tokenizer_type is None else tokenizer_type,
      bos,
      eos,
      config.hf_access_token,
      getattr(config, "tokenizer_revision", "") or None,
      trust_remote_code=getattr(config, "tokenizer_trust_remote_code", False),
  )
  if tokenizer_model.pad_id is not None:
    pad_id = tokenizer_model.pad_id
  elif tokenizer_model.unk_id is not None:
    pad_id = tokenizer_model.unk_id
  else:
    pad_id = 0
  return tokenizer_model, pad_id


def validate_and_configure_sft_columns(data_columns, tokenizer_model, chat_template=None, metadata_columns=()):
  """Validates SFT data columns and configures the tokenizer chat template."""
  if chat_template and hasattr(tokenizer_model, "chat_template"):
    tokenizer_model.chat_template = chat_template

  metadata_columns = set(metadata_columns)
  conversational_columns = [column for column in data_columns if column not in metadata_columns]
  supported_columns = [["prompt", "completion"], ["messages"], ["messages", TOOLS_COLUMN], ["question", "answer"]]
  assert any(set(conversational_columns) == set(supported) for supported in supported_columns), (
      f"Dataset column names mismatch after removing SFT metadata columns {sorted(metadata_columns)}. "
      f"Expected columns to match one of {supported_columns}, but got {data_columns}"
  )


def get_local_batch_size(config, *, is_eval: bool = False) -> int:
  """Computes local batch size based on process count and expansion factor."""
  if config.elastic_enabled:
    batch_size = elastic_utils.get_local_batch_size(config, is_eval=is_eval)
  else:
    global_batch_size = config.global_batch_size_to_load_eval if is_eval else config.global_batch_size_to_load
    batch_size = global_batch_size // jax.process_count()
  if config.expansion_factor_real_data > 1:
    # global_batch_size_to_load has been expanded in pyconfig.py when expansion_factor_real_data > 1.
    # But when using Grain, we want to keep the batch_size consistent with that in the checkpoint.
    # We revert the batch_size expansion here, but load multiple batches per step in multihost_dataloading.py.
    batch_size = int(batch_size // config.expansion_factor_real_data)
  return int(batch_size)


def format_and_batch(
    dataset, config, batch_size, pad_id, data_columns, tokenizer_model, shift=True, elastic: bool = False
):
  """Packs or pads the dataset, batches it, and optionally shifts tokens for next-token prediction.

  When `elastic` is True, batching is skipped
  (ElasticIterator performs it internally) and, if `shift=True`, the shift is
  applied pre-batch on axis 0, which is equivalent to a post-batch axis=1 shift.

  `shift` should be False for pipelines that don't do next-token prediction
  (e.g. DPO, which scores full sequences).
  """
  if config.packing:
    length_struct = {col: config.max_target_length for col in data_columns}
    max_segments = config.max_segments_per_seq
    if max_segments is not None and max_segments <= 0:
      max_segments = None
    if config.grain_packing_type == "first_fit":
      dataset = grain.experimental.FirstFitPackIterDataset(
          dataset,
          length_struct=length_struct,
          num_packing_bins=batch_size,
          max_sequences_per_bin=max_segments,
      )
    elif config.grain_packing_type == "best_fit":
      dataset = BestFitPackIterDataset(dataset, length_struct=length_struct, num_packing_bins=batch_size)
    elif config.grain_packing_type == "concat_then_split":
      if config.add_bos and hasattr(tokenizer_model, "bos_id"):
        dataset = grain.experimental.ConcatThenSplitIterDataset(
            dataset,
            length_struct=length_struct,
            bos_handling=grain.experimental.BOSHandling.REPLACE_FIRST_TOKEN_WITH_BOS,
            bos_token_id=tokenizer_model.bos_id,
        )
      else:
        dataset = grain.experimental.ConcatThenSplitIterDataset(dataset, length_struct=length_struct)
    else:
      raise ValueError(f"Unknown packing type: {config.packing}")

    rekey_dict = {
        "targets_segmentation": "targets_segment_ids",
        "inputs_segmentation": "inputs_segment_ids",
        "targets_position": "targets_positions",
        "inputs_position": "inputs_positions",
    }
    dataset = dataset.map(input_pipeline_utils.Rekey(rekey_dict))
    if "dataset_id" in data_columns:
      # grain's packer emits junk dataset_id_segment_ids/_positions; keep only the token-aligned id.
      # Gated on the actual column set (not per_dataset_metrics) so the eval pipeline — which is
      # never stamped — doesn't get a pointless no-op map.
      dataset = dataset.map(
          input_pipeline_utils.DropKeys(
              ("dataset_id_segment_ids", "dataset_id_positions", "dataset_id_segmentation", "dataset_id_position")
          )
      )
  else:
    dataset = dataset.map(input_pipeline_utils.PadOrTrimToMaxLength(config.max_target_length, pad_id))

  if elastic:
    # ElasticIterator batches internally, so return the pre-batch dataset.
    if shift:
      dataset = dataset.map(input_pipeline_utils.ShiftData(ignored_ids=[pad_id], axis=0))
    return dataset

  batch_fn = functools.partial(grain.experimental.batch_and_pad, batch_size=batch_size, pad_value=pad_id)
  dataset = dataset.batch(batch_size, batch_fn=batch_fn)
  if shift:
    dataset = dataset.map(input_pipeline_utils.ShiftData(ignored_ids=[pad_id], axis=1))
  return dataset


def apply_multiprocessing_and_prefetch(
    dataset, config, grain_worker_count, grain_per_worker_buffer_size, elastic: bool = False
):
  """Applies multiprocessing and prefetching configurations to the dataset."""
  if elastic:
    # ElasticIterator applies multiprocessing itself.
    return dataset
  multiprocessing_options = (
      pick_performance_config(
          ds=dataset,
          ram_budget_mb=config.grain_ram_budget_mb,
          max_workers=None,
          max_buffer_size=None,
      ).multiprocessing_options
      if grain_worker_count == -1
      else grain.MultiprocessingOptions(
          num_workers=grain_worker_count,
          per_worker_buffer_size=grain_per_worker_buffer_size,
      )
  )
  return dataset.mp_prefetch(multiprocessing_options)
