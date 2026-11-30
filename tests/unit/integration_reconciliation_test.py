# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Behavioral checks at the upstream/input/metrics integration boundaries."""

import json
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest

from maxtext.input_pipeline import (
    data_processing_utils,
    grain_data_processing,
    input_pipeline_interface,
    input_pipeline_utils,
)
from maxtext.input_pipeline.protos import example_pb2


def test_tokenizer_cache_distinguishes_effective_bos_eos_and_revision():
  config = SimpleNamespace(
      tokenizer_path="example/tokenizer",
      tokenizer_type="huggingface",
      add_bos=True,
      add_eos=False,
      hf_access_token=None,
      tokenizer_revision="revision-a",
  )
  data_processing_utils._build_tokenizer_cached.cache_clear()  # pylint: disable=protected-access
  try:
    with mock.patch.object(data_processing_utils.tokenizer, "build_tokenizer") as build:
      build.side_effect = lambda *args, **kwargs: SimpleNamespace(pad_id=0, identity=args)
      first, _ = data_processing_utils.get_tokenizer_and_pad_id(config)
      repeated, _ = data_processing_utils.get_tokenizer_and_pad_id(config, add_bos=True, add_eos=False)
      changed, _ = data_processing_utils.get_tokenizer_and_pad_id(config, add_bos=False, add_eos=True)
      config.tokenizer_revision = "revision-b"
      revised, _ = data_processing_utils.get_tokenizer_and_pad_id(config)
    assert first is repeated
    assert changed is not first and revised is not first
    assert build.call_count == 3
    assert changed.identity[2:4] == (False, True)
    assert first.identity[-1] == "revision-a"
    assert revised.identity[-1] == "revision-b"
  finally:
    data_processing_utils._build_tokenizer_cached.cache_clear()  # pylint: disable=protected-access


def test_record_alias_optional_tools_boolean_and_dataset_identity():
  record = example_pb2.Example()
  record.features.feature["text"].bytes_list.value.append(b'[{"role":"user","content":"Question"}]')
  record.features.feature["thinking"].int64_list.value.append(1)
  columns = ["messages", "tools", "thinking"]
  parsed = input_pipeline_utils.ParseFeatures(columns, tokenize=True).map(
      {"raw": record.SerializeToString(), "dataset_id": 2}
  )
  normalized = input_pipeline_utils.NormalizeFeatures(columns, True, scalar_bool_columns=("thinking",)).map(parsed)
  assert normalized["messages"].startswith('[{"role":"user"')
  assert normalized["thinking"] is True
  assert normalized["dataset_id"] == 2
  assert "tools" not in normalized
  with pytest.raises(ValueError, match="required"):
    input_pipeline_utils.ParseFeatures(["required", "tools"], True).map(record.SerializeToString())


def test_numeric_record_carriers_remain_numeric():
  record = example_pb2.Example()
  record.features.feature["inputs"].int64_list.value.extend([1, 2])
  record.features.feature["weights"].float_list.value.extend([0.25, 0.75])
  parsed = input_pipeline_utils.ParseFeatures(["inputs", "weights"], tokenize=False).map(record.SerializeToString())
  np.testing.assert_array_equal(parsed["inputs"], [1, 2])
  np.testing.assert_allclose(parsed["weights"], [0.25, 0.75])


@pytest.mark.parametrize("file_type", ["parquet", "tfrecord", "mmap", "mmap_npy"])
def test_metrics_reject_sources_that_do_not_stamp_dataset_ids(file_type):
  config = SimpleNamespace(
      global_batch_size_to_load=1,
      per_dataset_metrics=True,
      use_multimodal=False,
      grain_file_type=file_type,
  )
  with pytest.raises(ValueError, match="stamps source dataset IDs"):
    grain_data_processing.make_grain_train_iterator(config, SimpleNamespace(size=1), [0])


@pytest.mark.parametrize(
    "overrides,diagnostic",
    [
        ({"dataset_type": "hf"}, "Grain ArrayRecord"),
        ({"use_multimodal": True}, "multimodal"),
        ({"use_dpo": True}, "DPO"),
        ({"is_offline_distillation": True}, "offline distillation"),
        ({"training_objective": "block_diffusion"}, "block diffusion"),
        ({"use_indexer": True, "indexer_sparse_training": False}, "indexer warm-up"),
        ({"packing": False}, "packing=true"),
        ({"expansion_factor_real_data": 2}, "placeholder hosts"),
    ],
)
@pytest.mark.parametrize("use_sft", [False, True])
def test_unsupported_dataset_metric_routes_fail_before_data_loading(overrides, diagnostic, use_sft):
  config = _dataset_metrics_config(use_sft=use_sft, **overrides)
  with (
      mock.patch.object(input_pipeline_interface, "make_grain_train_iterator") as train_data,
      mock.patch.object(input_pipeline_interface, "make_grain_eval_iterator") as eval_data,
  ):
    with pytest.raises(ValueError, match=diagnostic):
      input_pipeline_interface.create_data_iterator(config, object())
  train_data.assert_not_called()
  eval_data.assert_not_called()


def _create_iterators(config):
  with (
      mock.patch.object(input_pipeline_interface, "get_process_loading_real_data", return_value=[0]),
      mock.patch.object(input_pipeline_interface.jax, "process_index", return_value=0),
      mock.patch.object(input_pipeline_interface, "make_grain_train_iterator") as train_data,
      mock.patch.object(input_pipeline_interface, "make_grain_eval_iterator") as eval_data,
  ):
    train_iterator, eval_iterator = input_pipeline_interface.create_data_iterator(config, object())
  return train_iterator, eval_iterator, train_data, eval_data


@pytest.mark.parametrize("train_metrics", [True, False])
def test_pretraining_accepts_dataset_metrics_with_named_eval(train_metrics):
  config = _dataset_metrics_config(
      use_sft=False,
      per_dataset_train_metrics=train_metrics,
      per_dataset_eval_names="eval_uk,eval_en",
      per_dataset_eval_files="uk*;en*",
  )
  _, eval_iterators, train_data, eval_data = _create_iterators(config)
  train_data.assert_called_once()
  assert list(eval_iterators) == ["eval_uk", "eval_en"]
  assert eval_data.call_count == 2


def test_eval_only_metrics_do_not_require_training_names():
  config = _dataset_metrics_config(
      use_sft=False,
      per_dataset_train_metrics=False,
      per_dataset_names="",
      per_dataset_eval_names="eval_uk",
      per_dataset_eval_files="uk*",
  )
  _, eval_iterators, train_data, _ = _create_iterators(config)
  train_data.assert_called_once()
  assert list(eval_iterators) == ["eval_uk"]


@pytest.mark.parametrize(
    "overrides,diagnostic",
    [
        # Named eval requested without the umbrella flag would be silently ignored.
        ({"per_dataset_metrics": False, "per_dataset_eval_names": "e", "per_dataset_eval_files": "e*"}, "require"),
        ({"per_dataset_metrics": False, "per_dataset_eval_files": "e*"}, "require"),
        # Eval-only mode must enable something.
        ({"per_dataset_train_metrics": False}, "leaves only named evaluation"),
        (
            {
                "per_dataset_train_metrics": False,
                "per_dataset_eval_names": "e",
                "per_dataset_eval_files": "e*",
                "eval_interval": 0,
            },
            "eval_interval > 0",
        ),
        (
            {
                "per_dataset_train_metrics": False,
                "per_dataset_eval_names": "e",
                "per_dataset_eval_files": "e*",
                "eval_steps": -1,
            },
            "eval_steps > 0",
        ),
        (
            {
                "per_dataset_train_metrics": False,
                "per_dataset_eval_names": "e",
                "per_dataset_eval_files": "e*",
                "target_eval_loss": 1.0,
            },
            "target_eval_loss",
        ),
        # Supplied training labels are validated even when training attribution is off.
        (
            {
                "per_dataset_train_metrics": False,
                "per_dataset_names": "first,first",
                "per_dataset_eval_names": "e",
                "per_dataset_eval_files": "e*",
            },
            "unique",
        ),
        (
            {"per_dataset_train_metrics": False, "per_dataset_eval_names": "e", "per_dataset_eval_files": "e*;f*"},
            "one-to-one",
        ),
    ],
)
@pytest.mark.parametrize("use_sft", [False, True])
def test_ineffective_or_ignored_metric_settings_fail_before_loading(overrides, diagnostic, use_sft):
  config = _dataset_metrics_config(use_sft=use_sft, **overrides)
  with (
      mock.patch.object(input_pipeline_interface, "make_grain_train_iterator") as train_data,
      mock.patch.object(input_pipeline_interface, "make_grain_eval_iterator") as eval_data,
  ):
    with pytest.raises(ValueError, match=diagnostic):
      input_pipeline_interface.create_data_iterator(config, object())
  train_data.assert_not_called()
  eval_data.assert_not_called()


def test_default_train_metrics_switch_is_inert_without_umbrella_and_for_tunix():
  config = _dataset_metrics_config(per_dataset_metrics=False, per_dataset_train_metrics=True, use_sft=False)
  _, eval_iterator, train_data, _ = _create_iterators(config)
  train_data.assert_called_once()
  assert not isinstance(eval_iterator, dict)
  tunix_defaults = SimpleNamespace(
      per_dataset_metrics=False, per_dataset_train_metrics=True, per_dataset_eval_names="", per_dataset_eval_files=""
  )
  input_pipeline_interface.validate_post_train_data_options(tunix_defaults)


@pytest.mark.parametrize("train_metrics,stamped", [(True, True), (False, False)])
def test_training_stamps_sources_only_when_training_metrics_are_on(train_metrics, stamped):
  from maxtext.utils import max_utils  # pylint: disable=import-outside-toplevel

  config = SimpleNamespace(per_dataset_metrics=True, per_dataset_train_metrics=train_metrics)
  assert max_utils.per_dataset_train_metrics_enabled(config) is stamped
  assert max_utils.per_dataset_metric_work_enabled(config, is_train=True) is stamped
  assert max_utils.per_dataset_metric_work_enabled(config, is_train=False) is True
  off = SimpleNamespace(per_dataset_metrics=False, per_dataset_train_metrics=True)
  assert not max_utils.per_dataset_train_metrics_enabled(off)
  assert not max_utils.per_dataset_metric_work_enabled(off, is_train=False)


def test_pretraining_without_dataset_metrics_still_creates_iterator():
  config = SimpleNamespace(
      per_dataset_metrics=False,
      dataset_type="grain",
      use_sft=False,
      data_sharding=["data"],
      global_batch_size_to_load=1,
      global_batch_size_to_train_on=1,
      max_target_length=8,
      expansion_factor_real_data=1,
      eval_interval=0,
  )
  with (
      mock.patch.object(input_pipeline_interface, "get_process_loading_real_data", return_value=[0]),
      mock.patch.object(input_pipeline_interface.jax, "process_index", return_value=0),
      mock.patch.object(input_pipeline_interface, "make_grain_train_iterator") as load_data,
  ):
    mesh = object()
    train_iterator, eval_iterator = input_pipeline_interface.create_data_iterator(config, mesh)
  load_data.assert_called_once_with(config, mesh, [0])
  assert train_iterator is load_data.return_value
  assert eval_iterator is None


def _dataset_metrics_config(**overrides):
  """Build a two-source configuration for input validation checks."""
  values = {
      "per_dataset_metrics": True,
      "dataset_type": "grain",
      "use_sft": True,
      "packing": True,
      "per_dataset_names": "first,second",
      "grain_train_files": "first/*.array_record,0.5;second/*.array_record,0.5",
      "grain_train_mixture_config_path": "",
      "per_dataset_eval_names": "",
      "per_dataset_eval_files": "",
      "data_sharding": ["data"],
      "global_batch_size_to_load": 1,
      "global_batch_size_to_train_on": 1,
      "global_batch_size_to_load_eval": 1,
      "global_batch_size_to_eval_on": 1,
      "max_target_length": 8,
      "expansion_factor_real_data": 1,
      "eval_interval": 1,
      "eval_steps": 1,
      "target_eval_loss": 0.0,
  }
  values.update(overrides)
  return SimpleNamespace(**values)


@pytest.mark.parametrize(
    "overrides,diagnostic",
    [
        ({"per_dataset_names": ""}, "nonempty"),
        ({"per_dataset_names": "  "}, "nonempty"),
        ({"per_dataset_names": "first,,second"}, "nonempty"),
        ({"per_dataset_names": "first,second,"}, "nonempty"),
        ({"per_dataset_names": "first, second"}, "whitespace"),
        ({"per_dataset_names": "first,first"}, "unique"),
        ({"per_dataset_names": "first"}, "one name per training mixture component"),
        ({"per_dataset_names": "first,second,third"}, "one name per training mixture component"),
        ({"grain_train_files": ""}, "nonempty grain_train_files"),
        ({"grain_train_files": "first,1;"}, "nonempty grain_train_files"),
        ({"per_dataset_eval_names": "eval,eval", "per_dataset_eval_files": "a*;b*"}, "unique"),
        ({"per_dataset_eval_names": "eval,", "per_dataset_eval_files": "a*;b*"}, "nonempty"),
        ({"per_dataset_eval_names": " eval", "per_dataset_eval_files": "a*"}, "whitespace"),
        ({"per_dataset_eval_names": "eval", "per_dataset_eval_files": "a*;b*"}, "one-to-one"),
        ({"per_dataset_eval_names": "eval"}, "nonempty file patterns"),
        ({"per_dataset_eval_files": "a*"}, "nonempty names"),
        ({"per_dataset_eval_names": "a,b", "per_dataset_eval_files": "a*;"}, "nonempty file patterns"),
    ],
)
def test_invalid_dataset_labels_fail_before_train_or_eval_loading(overrides, diagnostic):
  with (
      mock.patch.object(input_pipeline_interface, "make_grain_train_iterator") as train_data,
      mock.patch.object(input_pipeline_interface, "make_grain_eval_iterator") as eval_data,
  ):
    with pytest.raises(ValueError, match=diagnostic):
      input_pipeline_interface.create_data_iterator(_dataset_metrics_config(**overrides), object())
  train_data.assert_not_called()
  eval_data.assert_not_called()


@pytest.mark.parametrize("field", ["per_dataset_names", "per_dataset_eval_names"])
@pytest.mark.parametrize(
    "name,valid",
    [
        ("a/b", False),
        ("a b", False),
        ("a\tb", False),
        ("_a", False),
        (".a", False),
        ("-a", False),
        ("a:b", False),
        ("é", False),
        ("A0-v1.2_test", True),
        ("0", True),
    ],
)
def test_dataset_name_characters_are_validated_before_loading(field, name, valid):
  config = _dataset_metrics_config(
      grain_train_files="first*", per_dataset_names="first", per_dataset_eval_names="eval", per_dataset_eval_files="eval*"
  )
  setattr(config, field, name)
  with (
      mock.patch.object(input_pipeline_interface, "get_process_loading_real_data", return_value=[0]),
      mock.patch.object(input_pipeline_interface.jax, "process_index", return_value=0),
      mock.patch.object(input_pipeline_interface, "make_grain_train_iterator") as train_data,
      mock.patch.object(input_pipeline_interface, "make_grain_eval_iterator") as eval_data,
  ):
    if valid:
      input_pipeline_interface.create_data_iterator(config, object())
      train_data.assert_called_once()
      eval_data.assert_called_once()
    else:
      with pytest.raises(ValueError, match=f"{field} names must match"):
        input_pipeline_interface.create_data_iterator(config, object())
      train_data.assert_not_called()
      eval_data.assert_not_called()


@pytest.mark.parametrize("mixture", [{"second": {}, "first": {}}, {"first": {}}, {}, []])
def test_dataset_labels_reject_mismatched_json_mixture_order(tmp_path, mixture):
  path = tmp_path / "mixture.json"
  path.write_text(json.dumps(mixture), encoding="utf-8")
  config = _dataset_metrics_config(grain_train_mixture_config_path=str(path))
  with mock.patch.object(input_pipeline_interface, "make_grain_train_iterator") as load_data:
    with pytest.raises(ValueError, match="JSON"):
      input_pipeline_interface.create_data_iterator(config, object())
  load_data.assert_not_called()


@pytest.mark.parametrize("source_kind", ["single", "weighted", "json"])
def test_valid_dataset_mapping_preserves_training_and_eval_order(tmp_path, source_kind):
  config = _dataset_metrics_config(per_dataset_eval_names="second,first", per_dataset_eval_files="second*;first*")
  if source_kind == "single":
    config.per_dataset_names = "first"
    config.grain_train_files = "first/*.array_record"
  elif source_kind == "json":
    path = tmp_path / "mixture.json"
    path.write_text(
        json.dumps({"first": {"path": "first*", "weight": 0.5}, "second": {"path": "second*", "weight": 0.5}}),
        encoding="utf-8",
    )
    config.grain_train_mixture_config_path = str(path)
    config.grain_train_files = ""  # The JSON mixture takes precedence.
  with (
      mock.patch.object(input_pipeline_interface, "get_process_loading_real_data", return_value=[0]),
      mock.patch.object(input_pipeline_interface.jax, "process_index", return_value=0),
      mock.patch.object(input_pipeline_interface, "make_grain_train_iterator") as train_data,
      mock.patch.object(input_pipeline_interface, "make_grain_eval_iterator") as eval_data,
  ):
    mesh = object()
    train_iterator, eval_iterators = input_pipeline_interface.create_data_iterator(config, mesh)
  train_data.assert_called_once_with(config, mesh, [0])
  assert train_iterator is train_data.return_value
  assert list(eval_iterators) == ["second", "first"]
  assert eval_data.call_args_list == [
      mock.call(config, mesh, [0], eval_files_override="second*", force_padding_batch=True),
      mock.call(config, mesh, [0], eval_files_override="first*", force_padding_batch=True),
  ]


@pytest.mark.parametrize(
    "objective,indexer,tiling,diagnostic",
    [
        ("block_diffusion", False, 1, "block diffusion"),
        ("causal_lm", True, 1, "indexer warm-up"),
    ],
)
def test_unsupported_metrics_fail_before_forward(objective, indexer, tiling, diagnostic):
  from maxtext.trainers.pre_train import train  # pylint: disable=import-outside-toplevel

  config = SimpleNamespace(
      training_objective=objective,
      per_dataset_metrics=True,
      use_indexer=indexer,
      indexer_sparse_training=False,
      num_vocab_tiling=tiling,
  )
  with pytest.raises(ValueError, match=diagnostic):
    train.loss_fn(object(), config, {}, None, None)


@pytest.mark.parametrize("missing", ["loss", "correct", "both"])
def test_missing_metric_numerators_do_not_become_successful_zeros(missing):
  from maxtext.trainers.pre_train import train  # pylint: disable=import-outside-toplevel

  config = SimpleNamespace(per_dataset_metrics=True, per_dataset_names="a,b")
  data = {"dataset_id": np.array([[1, 2]]), "targets_segmentation": np.array([[1, 1]])}
  loss = None if missing in ("loss", "both") else np.array([0.0, 1.0, 2.0])
  correct = None if missing in ("correct", "both") else np.array([0, 1, 0])
  with pytest.raises(ValueError, match="loss and correct-token sums"):
    train._assemble_per_dataset_aux(config, data, loss, correct)  # pylint: disable=protected-access


@pytest.mark.parametrize("period", [2, 0, -1])
def test_dataset_logger_uses_token_weighted_sums_and_omits_absent_values(period):
  from maxtext.common.metric_logger import MetricLogger  # pylint: disable=import-outside-toplevel

  logger = MetricLogger.__new__(MetricLogger)
  logger.config = SimpleNamespace(per_dataset_log_period=period, log_period=2, steps=3, per_dataset_names="a,b,absent")
  logger._per_dataset_accum = None  # pylint: disable=protected-access
  first = {
      "scalar": {},
      "per_dataset": {
          "xent_sum_by_ds": np.array([0.0, 2.0, 9.0, 0.0]),
          "correct_by_ds": np.array([0, 1, 0, 0]),
          "token_count_by_ds": np.array([0, 1, 3, 0]),
      },
  }
  second = {
      "scalar": {},
      "per_dataset": {
          "xent_sum_by_ds": np.array([0.0, 18.0, 3.0, 0.0]),
          "correct_by_ds": np.array([0, 1, 0, 0]),
          "token_count_by_ds": np.array([0, 3, 1, 0]),
      },
  }
  logger._expand_per_dataset_train(first, 0)  # pylint: disable=protected-access
  assert not first["scalar"]
  logger._expand_per_dataset_train(second, 1)  # pylint: disable=protected-access
  assert second["scalar"] == {
      "per_dataset_train_tokens/a": 4.0,
      "per_dataset_train_loss/a": 5.0,
      "per_dataset_train_accuracy/a": 0.5,
      "per_dataset_train_tokens/b": 4.0,
      "per_dataset_train_loss/b": 3.0,
      "per_dataset_train_accuracy/b": 0.0,
      "per_dataset_train_tokens/absent": 0.0,
  }
  assert logger._per_dataset_accum is None  # pylint: disable=protected-access
  final = {
      "scalar": {},
      "per_dataset": {
          "xent_sum_by_ds": np.array([999.0, 14.0, 0.0, 0.0]),
          "correct_by_ds": np.array([999, 1, 0, 0]),
          "token_count_by_ds": np.array([999, 2, 0, 0]),
      },
  }
  logger._expand_per_dataset_train(final, 2)  # pylint: disable=protected-access
  assert final["scalar"] == {
      "per_dataset_train_tokens/a": 2.0,
      "per_dataset_train_loss/a": 7.0,
      "per_dataset_train_accuracy/a": 0.5,
      "per_dataset_train_tokens/b": 0.0,
      "per_dataset_train_tokens/absent": 0.0,
  }
  assert logger._per_dataset_accum is None  # pylint: disable=protected-access


def test_named_eval_reports_literal_loss_accuracy_and_perplexity():
  from maxtext.common.metric_logger import MetricLogger  # pylint: disable=import-outside-toplevel

  logger = MetricLogger.__new__(MetricLogger)
  logger.config = SimpleNamespace(enable_tensorboard=True, metrics_file="", gcs_metrics=False)
  with mock.patch.object(logger, "write_metrics_to_tensorboard") as write:
    logger.write_per_dataset_eval({"first": (6.0, 3, 2), "absent": (0.0, 0, 0), "no_accuracy": (3.0, 2, None)}, 9)
  write.assert_called_once()
  assert write.call_args.args[1:] == (9, "eval")
  assert write.call_args.args[0]["scalar"] == pytest.approx(
      {
          "per_dataset_eval_tokens/first": 3.0,
          "per_dataset_eval_loss/first": 2.0,
          "per_dataset_eval_accuracy/first": 0.6666666666666666,
          "per_dataset_eval_perplexity/first": 7.38905609893065,
          "per_dataset_eval_tokens/absent": 0.0,
          "per_dataset_eval_tokens/no_accuracy": 2.0,
          "per_dataset_eval_loss/no_accuracy": 1.5,
          "per_dataset_eval_perplexity/no_accuracy": 4.4816890703380645,
      }
  )


def test_sft_masking_preserves_upstream_completion_mask_and_source_id():
  transform = input_pipeline_utils.SFTPromptMasking("text", True, 8, training_objective="block_diffusion")
  output = transform.map({"text": [[10, 11], [12, 13]], "is_prompt": [True, False], "dataset_id": 2})
  np.testing.assert_array_equal(output["targets"], [10, 11, 12, 13])
  np.testing.assert_array_equal(output["completion_mask"], [0, 0, 1, 1])
  np.testing.assert_array_equal(output["dataset_id"], [2, 2, 2, 2])


def test_named_eval_placeholder_hosts_use_evaluation_batch_shape():
  config = _dataset_metrics_config(
      use_sft=False,
      per_dataset_eval_names="eval_uk,eval_en",
      per_dataset_eval_files="uk*;en*",
  )
  with (
      mock.patch.object(input_pipeline_interface, "get_process_loading_real_data", return_value=[0]),
      mock.patch.object(input_pipeline_interface.jax, "process_index", return_value=1),
      mock.patch.object(input_pipeline_interface, "PlaceHolderDataIterator") as placeholder,
  ):
    _, evaluation = input_pipeline_interface.create_data_iterator(config, object())
  assert list(evaluation) == ["eval_uk", "eval_en"]
  assert [call.kwargs["is_training"] for call in placeholder.call_args_list] == [True, False, False]
