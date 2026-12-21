# Copyright 2023–2025 Google LLC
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

# pylint: disable=bare-except, consider-using-generator
# pytype: disable=attribute-error
"""Logger that saves metrics to a local file, GCS and TensorBoard."""

import json
import os
import sys
import queue
import enum
import datetime

import numpy as np

import jax
from jax.experimental import multihost_utils
from maxtext.common import moe_metrics
from maxtext.utils.globals import EPS
from maxtext.common.gcloud_stub import mldiagnostics_modules
from maxtext.common.gcloud_stub import workload_monitor
from maxtext.common.managed_mldiagnostics import ManagedMLDiagnostics
from maxtext.utils import exceptions
from maxtext.utils import mllog_utils
from maxtext.utils import gcs_utils
from maxtext.utils import max_logging
from maxtext.utils import max_utils
from maxtext.utils import maxtext_utils
from maxtext.utils import elastic_utils
from collections import defaultdict

mldiag, _ = mldiagnostics_modules()
GCPWorkloadMonitor, _monitor_is_stub = workload_monitor()

# Mapping MaxText metrics to managed profiler metrics
_METRICS_TO_MANAGED = {
    "learning/current_learning_rate": "learning_rate",
    "learning/loss": "loss",
    "learning/grad_norm": "gradient_norm",
    "learning/total_weights": "total_weights",
    "perf/step_time_seconds": "step_time",
    "perf/per_device_tokens_per_sec": "throughput",
    "perf/per_device_tflops_per_sec": "tflops",
    # There are no mappings to the following metrics yet:
    # "latency", "mfu"
}


STEP_DIAGNOSTICS_KEYS = (
    ("raw_grad_norm", "learning/raw_grad_norm"),
    ("grad_norm", "learning/grad_norm"),
    ("param_norm", "learning/param_norm"),
    ("max_abs_grad", "diag/max_abs_grad"),
    ("moe_bias_checksum", "diag/moe_bias_checksum"),
    ("moe_bias_update_nonzero", "diag/moe_bias_update_nonzero"),
    ("moe_overflow", "diag/moe_overflow"),
)


def step_diagnostics_text(scalars):
  """The log_step_diagnostics part of the step line: 'diag: raw_grad_norm=... grad_norm=... ...' (%.9e; n/a if absent)."""
  parts = []
  for name, key in STEP_DIAGNOSTICS_KEYS:
    parts.append(f"{name}={float(scalars[key]):.9e}" if key in scalars else f"{name}=n/a")
  return "diag: " + " ".join(parts)


def _prepare_metrics_for_json(metrics, step, run_name):
  """Converts metric dictionary into json supported types (e.g. float)"""
  metrics_dict = {val: float(metrics["scalar"][val]) for val in metrics["scalar"]}
  for name, matrix in metrics.get("moe_matrices", {}).items():
    metrics_dict[name] = matrix.tolist()
  metrics_dict["step"] = float(step)
  metrics_dict["run_name"] = run_name
  return metrics_dict


def _is_concrete_jax_array(val):
  return isinstance(val, jax.Array) and not isinstance(val, jax.core.Tracer)


def _materialize_metric_scalars(metrics):
  """Batches local metric transfers and gathers distributed MoE summaries.

  On Pathways and multi-host setups, reading individual metric keys via float()
  or .item() triggers sequential device-to-host RPC round trips. Batching all
  concrete JAX array leaves into one jax.device_get() call issues the transfers
  concurrently so their latencies overlap while preserving dtypes and .item()
  compatibility.

  Args:
    metrics: Metric dictionary with optional scalar groups and compact MoE diagnostics.
  """
  if not metrics:
    return
  scalar_targets = []
  jax_values = []

  scalar_dict = metrics.get("scalar")
  if isinstance(scalar_dict, dict):
    for key, val in scalar_dict.items():
      if _is_concrete_jax_array(val):
        scalar_targets.append((scalar_dict, key))
        jax_values.append(val)

  scalars_dict = metrics.get("scalars")
  if isinstance(scalars_dict, dict):
    for group_val in scalars_dict.values():
      if isinstance(group_val, dict):
        for subkey, subval in group_val.items():
          if _is_concrete_jax_array(subval):
            scalar_targets.append((group_val, subkey))
            jax_values.append(subval)

  for group in ("moe_sample", "moe_reference"):
    # All hosts must issue collectives in the same order, before process-zero logging.
    for key in sorted(metrics.get(group, {})):
      val = metrics[group][key]
      if not _is_concrete_jax_array(val):
        continue
      if not val.is_fully_addressable and not val.is_fully_replicated:
        # Expert columns can remain FSDP-sharded. Gather only the reduced summary,
        # preserving its global shape rather than stacking one copy per process.
        metrics[group][key] = multihost_utils.process_allgather(val, tiled=True)
      else:
        scalar_targets.append((metrics[group], key))
        jax_values.append(val)
  if not jax_values:
    return

  host_values = jax.device_get(jax_values)
  for (target_dict, key), host_val in zip(scalar_targets, host_values):
    target_dict[key] = host_val


def record_activation_metrics(output_metrics, intermediate_outputs, config):
  """Adds the activation metrics to the metrics dict.

  Collects each metric by path suffix rather than a hardcoded path, so it works for
  both the Linen ("intermediates"-prefixed) and NNX (model-rooted) layouts and for
  both scanned (one stacked leaf) and unscanned (one leaf per layer) decoders.
  """
  for label, key in (
      ("activ_fraction_zero", "activation_fraction_zero"),
      ("activ_mean", "activation_mean"),
      ("activ_stdev", "activation_stdev"),
  ):
    vals = maxtext_utils.collect_intermediates_by_suffix(intermediate_outputs, key)
    if not vals:
      continue
    per_layer = jax.numpy.concatenate(vals)
    for layer_num in range(config.num_decoder_layers):
      output_metrics["scalar"][f"{label}/layer_{layer_num:03d}"] = per_layer[layer_num]


class MetadataKey(enum.Enum):
  PER_DEVICE_TFLOPS = "per_device_tflops"
  PER_DEVICE_TOKENS = "per_device_tokens"


_UNSET = object()


class MetricLogger:
  """
  Logger for saving metrics to a local file, GCS and TensorBoard.
  """

  # Lazily resolved local CPU device for host-side LR schedule evaluation
  # (_UNSET: not yet queried; None: unavailable or disabled after fallback).
  _host_cpu_device = _UNSET
  _moe_window: moe_metrics.Window | None = None

  def __init__(self, config, learning_rate_schedule, start_step=0):
    self.writer = max_utils.initialize_summary_writer(config.tensorboard_dir, config.run_name, config.enable_tensorboard)
    self.config = config
    self.metadata = {}
    self.running_gcs_metrics = [] if config.gcs_metrics else None
    self.performance_metric_queue = self.get_performance_metric_queue(config)
    self.learning_rate_schedule = learning_rate_schedule
    self.start_step = start_step
    self.cumulative_eval_metrics = {"scalar": defaultdict(float)}
    # Running [xent_sum, token_count, correct] per dataset, summed across the current log_period
    # window; flushed as one token-weighted point per window by _expand_per_dataset_train.
    self._per_dataset_accum = None
    # self.buffered_metrics is a mixed-type deferred-write queue. Entries are one of:
    #   ("train", train_step, metrics, step_time_delta)
    #   ("eval", eval_step, metrics, step_time_delta)
    self.buffered_metrics = []
    # Number of eval steps accumulated since the last reset_eval_metrics(). Used by
    # buffer_and_write_metrics to detect the eval→train transition and trigger finalization.
    self._pending_eval_step_count = 0
    # Wall-clock start of the in-flight eval loop, set by mark_eval_loop_start(). Used to emit
    # the mllog validation_time from _finalize_eval_metrics, where the eval metrics are already
    # being materialized, so measuring it costs no extra device synchronization.
    self._eval_loop_start = None
    self.enable_wandb = bool(self.config.enable_wandb and jax.process_index() == 0)
    self.wandb_run = None
    if self.config.managed_mldiagnostics:
      ManagedMLDiagnostics(config)  # Initialize the MLRun instance.

    if self.enable_wandb:
      import wandb  # pylint: disable=import-outside-toplevel # pytype: disable=import-error # lazy import: wandb is an optional dependency

      self.wandb_run = wandb.init(
          project=config.wandb_project_name,
          name=config.wandb_run_name or None,
          resume="allow",
      )  # Initialize wandb logger.

  def mark_eval_loop_start(self):
    """Records the wall-clock start of an eval loop for the mllog validation_time event."""
    self._eval_loop_start = datetime.datetime.now()

  def reset_eval_metrics(self):
    """Resets the cumulative metrics dictionary for a new evaluation run."""
    self.cumulative_eval_metrics = {"scalar": defaultdict(float)}
    self._pending_eval_step_count = 0

  def write_metrics(self, metrics, step, metric_type="train", wandb_commit=None):
    """Write metrics to configured sinks; ``wandb_commit`` controls same-step W&B aggregation."""
    if metrics:
      if metric_type == "train" and "per_dataset" in metrics:
        self._expand_per_dataset_train(metrics, step)
      _materialize_metric_scalars(metrics)
      if metric_type == "train" and ("moe_sample" in metrics or "moe_reference" in metrics):
        if self._moe_window is None:
          self._moe_window = moe_metrics.Window()
      if metric_type == "train" and self._moe_window is not None:
        flush = (step + 1) % self.config.moe_metrics_log_interval == 0 or step + 1 == self.config.steps
        self._moe_window.expand(metrics, flush)
      self.log_metrics(metrics, step, metric_type)

      if self.config.enable_tensorboard and metric_type != "running_eval":
        self.write_metrics_to_tensorboard(metrics, step, metric_type)

      if self.config.metrics_file:
        self.write_metrics_locally(metrics, step)

      if self.config.gcs_metrics and jax.process_index() == 0:
        self.write_metrics_for_gcs(metrics, step, metric_type)

      if self.config.managed_mldiagnostics:
        self.write_metrics_to_managed_mldiagnostics(metrics, step)

      # running_eval uses an eval-local counter, not the monotonically increasing train step.
      # Its console snapshot is intentionally excluded from W&B; the finalized eval aggregate is
      # logged at the matching train step instead.
      if self.enable_wandb and metric_type != "running_eval":
        self.write_metrics_to_wandb(metrics, step, commit=wandb_commit)

      if metric_type == "train":
        self._maybe_abort_after_write_metrics(metrics)

  def _expand_per_dataset_train(self, metrics, step):
    """Accumulate per-dataset train metrics and emit one aggregate point per window.

    Window length is `per_dataset_log_period` steps, or `log_period` when that is <= 0.

    A single packed batch covers only a handful of the mixture's components, so a per-step
    per-dataset curve is extremely noisy (a few sequences per dataset per step) and costs one
    scalar write per dataset per step. Instead we sum the raw [num_datasets+1] vectors across the
    window and emit a single token-weighted point when it closes:

        loss     = sum(xent)    / sum(tokens)      over the window
        accuracy = sum(correct) / sum(tokens)      over the window
        tokens   = sum(tokens)                     over the window (coverage)

    Summing first and dividing once is a ratio-of-sums, i.e. exactly the token-weighted mean —
    never a mean-of-ratios — so it stays consistent with the aggregate `learning/lm_loss`.

    Slot 0 (pad/unknown) is dropped; index i (1-based) maps to per_dataset_names[i-1]. Datasets
    with no tokens in the whole window report only `tokens = 0`; their loss/accuracy keys are
    omitted rather than written as NaN (writing NaN makes the summary writer log
    "NaN or Inf found in input tensor" once per absent dataset).
    """
    pd = metrics.pop("per_dataset")
    xs = np.asarray(pd["xent_sum_by_ds"], dtype=np.float64)
    tk = np.asarray(pd["token_count_by_ds"], dtype=np.float64)
    ok = np.asarray(pd["correct_by_ds"], dtype=np.float64)
    if self._per_dataset_accum is None:
      self._per_dataset_accum = [xs.copy(), tk.copy(), ok.copy()]
    else:
      self._per_dataset_accum[0] += xs
      self._per_dataset_accum[1] += tk
      self._per_dataset_accum[2] += ok

    # Window length: per_dataset_log_period when set, else fall back to the general log_period.
    period = int(self.config.per_dataset_log_period)
    if period <= 0:
      period = int(self.config.log_period)
    period = max(1, period)
    if (step + 1) % period != 0 and step != self.config.steps - 1:
      return  # window still open — nothing written this step

    xs_w, tk_w, ok_w = self._per_dataset_accum
    self._per_dataset_accum = None
    names = [n for n in self.config.per_dataset_names.split(",") if n]
    scalar = metrics["scalar"]
    # Key layout is `per_dataset_train_<type>/<name>`: W&B groups panels into sections by the FIRST '/'
    # segment (default "group by first prefix"), so putting the metric type in that segment gives one
    # section per (split, type) — per_dataset_train_loss / _accuracy / _tokens — each holding one panel
    # per dataset. TensorBoard groups on the same prefix.
    for i, name in enumerate(names, start=1):
      t = float(tk_w[i])
      scalar[f"per_dataset_train_tokens/{name}"] = t
      if t > 0:
        scalar[f"per_dataset_train_loss/{name}"] = float(xs_w[i]) / t
        scalar[f"per_dataset_train_accuracy/{name}"] = float(ok_w[i]) / t

  def write_per_dataset_eval(self, per_dataset_eval, step):
    """Write per-dataset eval metrics (Option B): {name: (xent_sum, tokens, correct)} -> named scalars.

    Each dataset's aggregate over its own eval pass becomes
    per_dataset_eval_{loss,perplexity,accuracy,tokens}/<name>. Written straight to the TB/JSON/GCS
    sinks (bypassing the eval-aggregation path, which is keyed on the single-pass evaluation/* keys).

    The metric type is the FIRST '/' segment (`per_dataset_eval_loss/<name>`, not
    `per_dataset_eval/loss/<name>`) so W&B — which groups panels into sections by the first prefix —
    puts one section per (split, type), each holding one panel per dataset.
    """
    scalar = {}
    for name, (xent_sum, tokens, correct) in per_dataset_eval.items():
      if tokens > 0:
        loss = xent_sum / tokens
        scalar[f"per_dataset_eval_loss/{name}"] = loss
        scalar[f"per_dataset_eval_perplexity/{name}"] = float(np.exp(loss))
        if correct is not None:  # accuracy is optional (see the eval loop)
          scalar[f"per_dataset_eval_accuracy/{name}"] = correct / tokens
      scalar[f"per_dataset_eval_tokens/{name}"] = tokens
    metrics = {"scalar": scalar, "scalars": {}}
    if self.config.enable_tensorboard:
      self.write_metrics_to_tensorboard(metrics, step, "eval")
    if self.config.metrics_file:
      self.write_metrics_locally(metrics, step)
    if self.config.gcs_metrics and jax.process_index() == 0:
      self.write_metrics_for_gcs(metrics, step, "eval", producer="per_dataset")
    # This method runs before the matching train step's buffered flush. Defer W&B emission until the
    # previous train point is flushed, then accumulate these scalars at the current train step with
    # commit=False; the train metrics commit the combined W&B history row. TB/local/GCS are
    # order-independent, so they stay here.
    if scalar:
      self._pending_per_dataset_eval_wandb = (dict(scalar), step)

  def _flush_pending_per_dataset_eval_wandb(self):
    """Emit any deferred per-dataset eval scalars to W&B at their eval step.

    Called from buffer_and_write_metrics (train) after the previous train step has been flushed, so the
    eval step is >= the last W&B step and nothing is dropped. The write stays uncommitted so the matching
    train metrics can be merged into the same W&B history row.
    """
    pending = getattr(self, "_pending_per_dataset_eval_wandb", None)
    if pending is None:
      return
    scalar, eval_step = pending
    self._pending_per_dataset_eval_wandb = None
    if self.enable_wandb:
      self.write_metrics_to_wandb({"scalar": scalar, "scalars": {}}, eval_step, commit=False)

  def log_metrics(self, metrics, step, metric_type):
    """Logs metrics via max_logging."""
    if metric_type == "train":
      self._log_training_metrics(metrics, step)
    elif metric_type == "running_eval":
      self._log_running_eval_metrics(metrics, step)
    else:
      self._log_eval_metrics(metrics, step)

  def _log_training_metrics(self, metrics, step):
    """Handles training-specific metric logging."""
    # Skip logging if in profiler activation/deactivation steps
    # TODO(b/456828037): Switch to subprocess profiling to avoid timing artifacts at boundary steps.
    scalars = metrics["scalar"]
    loss = scalars["learning/loss"]
    is_rampup = step < self.config.rampup_end_step
    is_metric_hidden_step = self.config.hide_profiler_step_metric and self._is_profiler_boundary_step(step)

    # Start building the log parts
    log_parts = []
    if is_rampup:
      log_parts.append("[Rampup Batch Size Phase]")

    if is_metric_hidden_step:
      log_parts.append(
          f"completed profiler activation/deactivation step: {step}",
      )
    else:
      log_parts.extend(
          [
              f"completed step: {step}",
              f"seconds: {scalars['perf/step_time_seconds']:.3f}",
          ]
      )
      if elastic_utils.elastic_enabled(self.config):
        log_parts.extend(
            [
                f"live slice count: {len(elastic_utils.live_slice_indices(self.config))}",
            ]
        )

    # Add performance metrics only if strictly NOT in rampup phase
    # TODO(b/452468482): Enable performance metric (TFLOPs, Tokens/s) tracking during batch size rampup.
    if not is_rampup and not is_metric_hidden_step:
      log_parts.extend(
          [
              f"TFLOP/s/device: {scalars['perf/per_device_tflops_per_sec']:.3f}",
              f"Tokens/s/device: {scalars['perf/per_device_tokens_per_sec']:.3f}",
          ]
      )

    lm_loss = scalars.get("learning/lm_loss", 0.0)
    perplexity = scalars.get("learning/perplexity", 0.0)
    log_parts.extend(
        [
            f"total_weights: {scalars['learning/total_weights']}",
            f"loss: {loss:.3f}",
            f"lm_loss: {lm_loss:.3f}",
            f"perplexity: {perplexity:.3f}",
        ]
    )
    if "learning/dpo_loss" in scalars:
      log_parts.append(f"dpo_loss: {scalars['learning/dpo_loss']:.3f}")
    if "learning/reward_accuracy" in scalars:
      log_parts.append(f"reward_accuracy: {scalars['learning/reward_accuracy']:.3f}")

    if self.config.num_experts > 1:
      moe_lb_loss = scalars.get("learning/moe_lb_loss", 0.0)
      log_parts.append(f"moe_lb_loss: {moe_lb_loss:.6f}")
      if "learning/moe_max_load_ratio" in scalars:
        log_parts.append(f"moe_max_load_ratio: {scalars['learning/moe_max_load_ratio']:.4f}")
        log_parts.append(f"moe_max_load_ratio_mean: {scalars['learning/moe_max_load_ratio_mean']:.4f}")

    if getattr(self.config, "mtp_num_layers", 0) > 0:
      mtp_loss = scalars.get("learning/mtp_loss", 0.0)
      log_parts.append(f"main_model_loss: {loss - mtp_loss:.3f}")
      log_parts.append(f"mtp_loss: {mtp_loss:.3f}")

    if getattr(self.config, "use_indexer", False):
      indexer_l = scalars.get("learning/indexer_loss", 0.0)
      log_parts.append(f"indexer_loss: {float(indexer_l)}")

    if getattr(self.config, "log_step_diagnostics", False):
      log_parts.append(step_diagnostics_text(scalars))

    max_logging.log(", ".join(log_parts))

    # Logged here rather than in the train loop: metrics are flushed one step late, so reading
    # the flag does not add a per-step host sync (which the in-layer fallback exists to avoid).
    fallback_layers = scalars.get("learning/moe_dropless_fallback_layers")
    if fallback_layers is not None and int(fallback_layers) > 0:
      max_logging.log(
          f"Step {step}: MoE ragged buffer overflow detected in {int(fallback_layers)} layer(s); "
          f"in-layer dropless fallback was used (no tokens dropped)."
      )

  def _log_eval_metrics(self, metrics, step):
    """Logs the final accumulated eval summary at the end of an eval run."""
    scalars = metrics["scalar"]
    log_parts = [
        f"Completed eval after train step {step}",
        f"loss={scalars['eval/avg_loss']:.3f}",
        f"perplexity={scalars['eval/avg_perplexity']:.3f}",
        f"total_weights={scalars['eval/total_weights']}",
        f"avg_z_loss={scalars.get('eval/avg_z_loss', 0.0):.3f}",
    ]
    # Post-training eval (trainers/post_train/hooks.py) does not compute the MoE or MTP eval losses.
    if self.config.num_experts > 1 and "eval/avg_moe_lb_loss" in scalars:
      log_parts.append(f"avg_moe_lb_loss={scalars['eval/avg_moe_lb_loss']:.3f}")
    if getattr(self.config, "mtp_num_layers", 0) > 0 and "eval/avg_mtp_loss" in scalars:
      log_parts.extend(
          [
              f"avg_mtp_loss={scalars['eval/avg_mtp_loss']:.3f}",
              f"avg_mtp_acceptance_rate={scalars['eval/avg_mtp_acceptance_rate_percent']:.2f}%",
          ]
      )
    if "eval/avg_dpo_reward_accuracy" in scalars:
      log_parts.append(f"dpo_reward_accuracy={scalars['eval/avg_dpo_reward_accuracy']:.3f}")

    if getattr(self.config, "use_indexer", False):
      indexer_l = scalars.get("eval/avg_indexer_loss", 0.0)
      log_parts.append(f"avg_indexer_loss={indexer_l:.3f}")

    max_logging.log(", ".join(log_parts))

    fallback_layers = int(scalars.get("eval/moe_dropless_fallback_layers", 0))
    if fallback_layers > 0:
      max_logging.log(
          f"Eval after train step {step}: MoE ragged buffer overflow detected in {fallback_layers} layer(s) "
          f"summed over eval steps; in-layer dropless fallback was used (no tokens dropped)."
      )

  def _log_running_eval_metrics(self, metrics, step):
    """Logs a per-eval-step running average (deferred by one eval step)."""
    scalars = metrics["scalar"]
    log_parts = [
        f"Completed eval step: {step}",
        f"seconds: {scalars['eval/step_time_seconds']:.3f}",
        f"running loss={scalars['eval/avg_loss']:.3f}",
        f"running perplexity={scalars['eval/avg_perplexity']:.3f}",
        f"running total_weights={scalars['eval/total_weights']}",
    ]
    if getattr(self.config, "mtp_num_layers", 0) > 0:
      log_parts.extend(
          [
              f"running mtp_loss={scalars['eval/avg_mtp_loss']:.3f}",
              f"running mtp_acceptance_rate={scalars['eval/avg_mtp_acceptance_rate_percent']:.2f}%",
          ]
      )
    max_logging.log(", ".join(log_parts))

  def _is_profiler_boundary_step(self, step):
    """Determines if the current step is a profiler start/stop boundary that should be hidden."""
    if len(self.config.profiler) == 0:
      return False
    skip_steps = self.config.skip_first_n_steps_for_profiler
    profiler_steps = self.config.profiler_steps
    # Steps immediately before/at start, and at/immediately after end of profiling
    boundary_steps = {
        skip_steps,
        skip_steps + 1,
        skip_steps + profiler_steps,
        skip_steps + profiler_steps + 1,
    }
    return step in boundary_steps

  def _maybe_abort_after_write_metrics(self, metrics):
    """This function checks whether we have nan or inf values in training"""
    loss = metrics["scalar"].get("learning/loss")
    if self.config.abort_on_nan_loss and np.isnan(loss):
      max_logging.log("Aborting training due to NaN loss.")
      sys.exit(1)
    if self.config.abort_on_inf_loss and np.isinf(loss):
      max_logging.log("Aborting training due to Inf loss.")
      sys.exit(1)

  def write_metrics_locally(self, metrics, step):
    """Writes metrics locally for testing."""
    with open(self.config.metrics_file, "a", encoding="utf8") as local_metrics_file:
      if step == 0:
        local_metrics_file.truncate(0)

      metrics_dict = _prepare_metrics_for_json(metrics, step, self.config.run_name)
      local_metrics_file.write(str(json.dumps(metrics_dict)) + "\n")

  def write_metrics_for_gcs(self, metrics, step, metric_type, *, producer="aggregate"):
    """Writes metrics to GCS."""
    metrics_dict_step = _prepare_metrics_for_json(metrics, step, self.config.run_name)
    if metric_type == "eval":
      # Finalized eval may precede or follow the matching train flush. Give it its
      # own object and leave the pending training window intact. Stable names
      # overwrite a replayed step after restart and distinguish producers if
      # both are ever used at the same step (today they are mutually exclusive).
      metrics_filename = f"metrics_eval_step_{step:06}_{producer}.txt"
      metrics_to_write = [metrics_dict_step]
    else:
      self.running_gcs_metrics.append(metrics_dict_step)
      if metric_type != "train" or not ((step + 1) % self.config.log_period == 0 or step == self.config.steps - 1):
        return
      start_step = (step // self.config.log_period) * self.config.log_period
      metrics_filename = f"metrics_step_{start_step:06}_to_step_{step:06}.txt"
      metrics_to_write = self.running_gcs_metrics

    with open(metrics_filename, "wt", encoding="utf8") as metrics_for_gcs:
      for metrics_step in metrics_to_write:
        metrics_for_gcs.write(str(json.dumps(metrics_step)) + "\n")

    gcs_filename = os.path.join(self.config.metrics_dir, metrics_filename)
    max_logging.log(f"Moving file {metrics_filename} to GCS...")
    gcs_utils.upload_blob(gcs_filename, metrics_filename)
    max_logging.log(f"File {metrics_filename} moved successfully!")
    if metric_type == "train":
      self.running_gcs_metrics = []  # reset running_metrics to empty list

  def write_metrics_to_tensorboard(self, metrics, step, metric_type):
    """Writes metrics to TensorBoard."""
    if jax.process_index() == 0:
      for metric_name in metrics.get("scalar", []):
        self.writer.add_scalar(metric_name, np.array(metrics["scalar"][metric_name]), step)
      for metric_name in metrics.get("scalars", []):
        self.writer.add_scalars(metric_name, metrics["scalars"][metric_name], step)
      for name, matrix in metrics.get("moe_matrices", {}).items():
        image = matrix / max(float(matrix.max()), 1e-30)
        self.writer.add_image(name, image.astype(np.float32), step, dataformats="HW")

    if metric_type == "train":
      full_log = step % self.config.log_period == 0

      if full_log and jax.process_index() == 0:
        max_logging.log(f"To see full metrics 'tensorboard --logdir={self.config.tensorboard_dir}'")
        self.writer.flush()

  def write_metrics_to_managed_mldiagnostics(self, metrics, step):
    """Write metrics to managed profiler."""
    if (step + 1) % self.config.log_period == 0 or step == self.config.steps - 1:
      for metric_name in metrics.get("scalar", []):
        value = metrics["scalar"][metric_name]
        # For NumPy/JAX array objects (including single-element arrays), use .item()
        # to extract the native Python scalar.
        if hasattr(value, "item"):
          value = value.item()
        mapped_metric_name = _METRICS_TO_MANAGED.get(metric_name, metric_name)
        mldiag.metrics.record(mapped_metric_name, value, step=int(step))

  def write_metrics_to_wandb(self, metrics, step, commit=None):
    """Write metrics to weights and biases (wandb)."""
    flat_metrics = {}
    if metrics.get("moe_matrices"):
      import wandb  # pylint: disable=import-outside-toplevel

      for name, matrix in metrics["moe_matrices"].items():
        flat_metrics[name] = wandb.Image(matrix.astype(np.float32))
    for key, val in metrics.get("scalar", {}).items():
      flat_metrics[key] = float(val)
    for key, val in metrics.get("scalars", {}).items():
      for subkey, subval in val.items():
        flat_metrics[f"{key}/{subkey}"] = float(subval)
    log_kwargs = {"step": step}
    if commit is not None:
      log_kwargs["commit"] = commit
    self.wandb_run.log(flat_metrics, **log_kwargs)

  def write_setup_info_to_tensorboard(self, params):
    """Writes setup information like train config params, num model params, and XLA flags to TensorBoard."""
    num_model_parameters = max_utils.calculate_num_params_from_pytree(params)
    self.metadata[MetadataKey.PER_DEVICE_TFLOPS], _, _ = maxtext_utils.calculate_tflops_training_per_device(self.config)
    self.metadata[MetadataKey.PER_DEVICE_TOKENS] = maxtext_utils.calculate_tokens_training_per_device(self.config)
    max_logging.log(f"number parameters: {num_model_parameters/1e9:.3f} billion")
    if not self.config.enable_tensorboard:
      return
    max_utils.add_text_to_summary_writer("num_model_parameters", str(num_model_parameters), self.writer)
    max_utils.add_text_to_summary_writer("libtpu_init_args", os.getenv("LIBTPU_INIT_ARGS", ""), self.writer)
    maxtext_utils.add_config_to_summary_writer(self.config, self.writer)

  def get_performance_metric_queue(self, config):
    """Records heartbeat metrics and performance metrics to GCP."""
    performance_metric_queue = None

    # Early return if monitoring is stubbed
    if _monitor_is_stub:
      if config.report_heartbeat_metric_for_gcp_monitoring or config.report_performance_metric_for_gcp_monitoring:
        max_logging.log("[DECOUPLED NO-OP] skipping GCP workload monitoring threads.")
      return performance_metric_queue

    if config.report_heartbeat_metric_for_gcp_monitoring or config.report_performance_metric_for_gcp_monitoring:
      gcp_workload_monitor = GCPWorkloadMonitor(config.run_name)
      if config.report_heartbeat_metric_for_gcp_monitoring:
        gcp_workload_monitor.start_heartbeat_reporting_thread(config.heartbeat_reporting_interval_in_seconds)
      if config.report_performance_metric_for_gcp_monitoring:
        performance_metric_queue = queue.Queue()
        gcp_workload_monitor.start_performance_reporting_thread(performance_metric_queue)
    return performance_metric_queue

  def buffer_and_write_metrics(self, metrics, step, step_time_delta=None, is_training=True):
    """Per-step entry point for both train and eval metrics.

    Flushes the single deferred entry from the previous call, then queues this
    step's metrics. The buffer is a queue of length 1: a new call means the
    previous dispatch is already submitted, so its result is safe to
    materialize in a single batched jax.device_get() transfer.

    For train, record_train_metrics runs eagerly on the current step and
    evaluates self.learning_rate_schedule(step) on a local host CPU device when
    available so no accelerator op is enqueued behind p_train_step (avoiding
    device-queue stalls and extra Pathways proxy round trips).

    For eval, _accumulate_eval_metrics stays deferred to
    _flush_one_buffered_entry and batches device-to-host scalar transfers so
    the eval dispatch loop is not serialized.
    """
    if self.buffered_metrics:
      self._flush_one_buffered_entry(self.buffered_metrics.pop(0))
    if is_training:
      self.record_train_metrics(metrics, step, step_time_delta.total_seconds())
      self.buffered_metrics.append(("train", step, metrics, step_time_delta))
      if self._pending_eval_step_count > 0 or getattr(self.config, "enable_mllog", False):
        # Under enable_mllog, flush this step's entry now so tracked_stats stays ahead of
        # eval_stop/run_stop, and on steps without an eval also lands inside the step's own
        # block_start/block_stop pair. The .item() in the flush is the only synchronization
        # this adds, and the device is already the bottleneck, so it costs no step time.
        # On eval steps train.py has already emitted block_stop/eval_start, so tracked_stats
        # falls inside the eval interval instead; the 6.1 checker does not constrain it there.
        self._flush_one_buffered_entry(self.buffered_metrics.pop(0))
      if self._pending_eval_step_count > 0:
        self._finalize_eval_metrics(step)
      # Emit deferred per-dataset eval scalars now: the previous train step was flushed above, so the
      # eval step is monotonically safe for W&B (see write_per_dataset_eval).
      self._flush_pending_per_dataset_eval_wandb()
    else:
      self._pending_eval_step_count += 1
      self.buffered_metrics.append(("eval", step, metrics, step_time_delta))

  def _flush_one_buffered_entry(self, entry):
    """Dispatches a single buffered entry to the writer."""
    kind = entry[0]
    if kind == "train":
      _, step, metrics, step_time_delta = entry
      self.write_metrics(metrics, step, wandb_commit=True)
      # tracked_stats calls .item() on learning/loss. Deferring it to here means the step it
      # belongs to has already completed, so the materialization does not block the train loop.
      mllog_utils.tracked_stats(
          self.config,
          step + 1,
          step_time_delta.total_seconds(),
          metrics["scalar"]["learning/loss"],
          start_step=self.start_step,
      )
    elif kind == "eval":
      _, eval_step, raw_metrics, step_time_delta = entry
      # _accumulate_eval_metrics calls float() that materialize the metrics, deferred to here
      self._accumulate_eval_metrics(raw_metrics)
      running_count = eval_step + 1  # eval_step is 0-indexed
      cumulative = self.cumulative_eval_metrics["scalar"]
      running_avg_loss = cumulative["eval/total_loss"] / (cumulative["eval/total_weights"] + EPS)
      snapshot = {
          "scalar": {
              "eval/avg_loss": running_avg_loss,
              "eval/avg_perplexity": np.exp(running_avg_loss),
              "eval/total_weights": cumulative["eval/total_weights"],
              "eval/avg_mtp_loss": cumulative["eval/mtp_loss"] / running_count,
              "eval/avg_mtp_acceptance_rate_percent": (cumulative["eval/mtp_acceptance_rate_percent"] / running_count),
              "eval/step_time_seconds": step_time_delta.total_seconds(),
          }
      }
      self.write_metrics(snapshot, eval_step, metric_type="running_eval")

  def _accumulate_eval_metrics(self, metrics):
    """Accumulates one eval step's raw metrics into cumulative_eval_metrics."""
    _materialize_metric_scalars(metrics)
    scalar = metrics.get("scalar", {})
    self.cumulative_eval_metrics["scalar"]["eval/total_loss"] += float(scalar.get("evaluation/total_loss", 0.0))
    self.cumulative_eval_metrics["scalar"]["eval/total_weights"] += float(scalar.get("evaluation/total_weights", 0.0))
    self.cumulative_eval_metrics["scalar"]["eval/moe_lb_loss"] += float(scalar.get("evaluation/moe_lb_loss", 0.0))
    self.cumulative_eval_metrics["scalar"]["eval/indexer_loss"] += float(scalar.get("evaluation/indexer_loss", 0.0))
    self.cumulative_eval_metrics["scalar"]["eval/mtp_loss"] += float(scalar.get("evaluation/mtp_loss", 0.0))
    self.cumulative_eval_metrics["scalar"]["eval/mtp_acceptance_rate_percent"] += float(
        scalar.get("evaluation/mtp_acceptance_rate_percent", 0.0)
    )
    self.cumulative_eval_metrics["scalar"]["eval/z_loss"] += float(scalar.get("evaluation/z_loss", 0.0))
    if "evaluation/moe_dropless_fallback_layers" in scalar:
      self.cumulative_eval_metrics["scalar"]["eval/moe_dropless_fallback_layers"] += float(
          scalar["evaluation/moe_dropless_fallback_layers"]
      )

  def _get_tokenizer(self):
    """Lazily build and cache the tokenizer used to decode text samples."""
    if not hasattr(self, "_text_tokenizer"):
      from maxtext.input_pipeline import data_processing_utils  # pylint: disable=import-outside-toplevel

      # Cache failure as None so an unavailable tokenizer is reported once.
      self._text_tokenizer = None
      if getattr(self.config, "dataset_type", "") == "hf":
        # The HF input pipeline always selects AutoTokenizer, including configs
        # whose tokenizer_type still has the SentencePiece default.
        overrides = {"tokenizer_type": "huggingface"}
        if getattr(self.config, "use_sft", False):
          overrides.update(add_bos=False, add_eos=False)
        self._text_tokenizer, _ = data_processing_utils.get_tokenizer_and_pad_id(self.config, **overrides)
      else:
        self._text_tokenizer, _ = data_processing_utils.get_tokenizer_and_pad_id(self.config)
    return self._text_tokenizer

  @staticmethod
  def _format_token_view(tokens, num_tokens):
    """Format token IDs, optionally retaining only the head and tail."""
    total = len(tokens)
    if num_tokens < 0 or total <= 2 * num_tokens:
      return f"[{', '.join(str(token) for token in tokens)}]", str(total)
    if num_tokens == 0:
      return "[]", f"{total}, hidden"
    parts = [str(token) for token in tokens[:num_tokens]]
    parts.extend(["...", *(str(token) for token in tokens[-num_tokens:])])
    return f"[{', '.join(parts)}]", f"{total}, first {num_tokens} + last {num_tokens}"

  @staticmethod
  def _decode_trimmed(tokenizer, tokens, num_tokens):
    """Decode tokens, optionally retaining only the head and tail."""
    if num_tokens < 0 or len(tokens) <= 2 * num_tokens:
      return tokenizer.decode(tokens)
    if num_tokens == 0:
      return ""
    return f"{tokenizer.decode(tokens[:num_tokens])} ... {tokenizer.decode(tokens[-num_tokens:])}"

  def maybe_log_text_samples(self, batch, step):
    """Decode selected training rows to console and TensorBoard without interrupting training."""
    if self.config.log_text_period <= 0:
      return
    if step != 0 and step % self.config.log_text_period != 0:
      return
    if jax.process_index() != 0:
      return

    try:
      tokenizer = self._get_tokenizer()
      if tokenizer is None:
        return
      max_logging.log(f"[TextSample] Logging text samples at step {step} (period={self.config.log_text_period})...")
      num_tokens = self.config.log_text_num_tokens

      def _to_numpy(array):
        try:
          return np.asarray(array)
        except RuntimeError:
          # A multi-host jax.Array is not fully addressable. Text logging needs only one local row,
          # so use the first addressable device shard instead of gathering the global batch.
          return np.asarray(array.addressable_shards[0].data)

      inputs = _to_numpy(batch["inputs"])
      targets = _to_numpy(batch["targets"])
      inputs_segmentation = _to_numpy(batch["inputs_segmentation"])
      targets_segmentation = _to_numpy(batch["targets_segmentation"])
      local_length = inputs.shape[-1]
      global_length = batch["inputs"].shape[-1]
      fragment = local_length < global_length
      num_samples = min(self.config.log_text_num_samples, inputs.shape[0])
      tensorboard_parts = []

      for sample_index in range(num_samples):
        input_segment_ids = {int(segment_id) for segment_id in inputs_segmentation[sample_index] if segment_id > 0}
        target_segment_ids = {int(segment_id) for segment_id in targets_segmentation[sample_index] if segment_id > 0}
        segment_ids = sorted(input_segment_ids | target_segment_ids)
        total_documents = len(segment_ids)
        if self.config.log_text_num_docs >= 0:
          segment_ids = segment_ids[: self.config.log_text_num_docs]
        is_packed = total_documents > 1

        for document_index, segment_id in enumerate(segment_ids):
          input_tokens = inputs[sample_index][inputs_segmentation[sample_index] == segment_id].tolist()
          target_tokens = targets[sample_index][targets_segmentation[sample_index] == segment_id].tolist()
          if is_packed:
            label = f"Step {step} | sample {sample_index} | doc {document_index + 1}/{total_documents}"
            heading = f"### Sample {sample_index} | Doc {document_index + 1}/{total_documents}"
          else:
            label = f"Step {step} | sample {sample_index}"
            heading = f"### Sample {sample_index}"
          if fragment:
            scope = f"local sequence fragment ({local_length} of {global_length} sequence positions)"
            label += f" | {scope}"
            heading += f" | {scope}"

          input_token_view, input_token_description = self._format_token_view(input_tokens, num_tokens)
          target_token_view, target_token_description = self._format_token_view(target_tokens, num_tokens)
          input_text = self._decode_trimmed(tokenizer, input_tokens, num_tokens) if input_tokens else ""
          target_text = self._decode_trimmed(tokenizer, target_tokens, num_tokens) if target_tokens else ""

          max_logging.log(f"[TextSample] {label}")
          max_logging.log(f"  input tokens ({input_token_description}): {input_token_view}")
          max_logging.log(f"  input text: {input_text}")
          max_logging.log(f"  target tokens ({target_token_description}): {target_token_view}")
          max_logging.log(f"  target text: {target_text}")

          tensorboard_parts.extend(
              [
                  heading,
                  f"**Input tokens** ({input_token_description}): `{input_token_view}`  ",
                  f"**Input text**: {input_text}  ",
                  f"**Target tokens** ({target_token_description}): `{target_token_view}`  ",
                  f"**Target text**: {target_text}  ",
                  "",
              ]
          )

      if self.config.enable_tensorboard and self.writer is not None and tensorboard_parts:
        self.writer.add_text("text_samples", "\n".join(tensorboard_parts), step)
    except Exception as error:  # pylint: disable=broad-exception-caught
      # Observability must not terminate an expensive training job. The warning remains visible in
      # the same console stream (and any experiment tracker that captures stdout/stderr).
      max_logging.log(f"[TextSample] WARNING: Failed to log text samples at step {step}: {error}")

  def _evaluate_learning_rate_on_host(self, step):
    """Evaluates learning_rate_schedule on local host CPU when available.

    Requires a registered local CPU JAX backend (for example,
    `JAX_PLATFORMS=proxy,cpu` or `pathways,cpu` under Pathways). The CPU
    device lookup is cached per logger instance; if no CPU backend is
    available or host-CPU evaluation raises a device/runtime error, this logs
    once, falls back to direct evaluation, and disables further host-CPU
    attempts for this logger.

    Args:
      step: Current integer training step.

    Returns:
      The learning rate value as a host NumPy scalar/array when produced on
      CPU, or the schedule's native return value otherwise.
    """
    if self._host_cpu_device is _UNSET:
      try:
        cpu_devices = jax.local_devices(backend="cpu")
        self._host_cpu_device = cpu_devices[0] if cpu_devices else None
      except RuntimeError:
        self._host_cpu_device = None
      if self._host_cpu_device is None:
        max_logging.log(
            "No local CPU JAX backend available; learning_rate_schedule will"
            " run on the default device. Add `cpu` to JAX_PLATFORMS (e.g."
            " `proxy,cpu`) to evaluate it on the host."
        )

    if self._host_cpu_device is not None:
      try:
        with jax.default_device(self._host_cpu_device):
          lr = self.learning_rate_schedule(step)
      except (RuntimeError, ValueError) as err:
        prefix = "Host-CPU learning_rate_schedule evaluation failed"
        max_logging.log(f"{prefix} ({err}); falling back to default device.")
        self._host_cpu_device = None
      else:
        if _is_concrete_jax_array(lr):
          sharding = getattr(lr, "sharding", None)
          devices = getattr(sharding, "device_set", None)
          if devices and all(d.platform == "cpu" for d in devices):
            return np.asarray(lr)
        return lr

    return self.learning_rate_schedule(step)

  def record_train_metrics(self, metrics, step, step_time):
    """Records training metrics for the current step."""
    metrics["scalar"].update({"perf/step_time_seconds": step_time})
    lr = self._evaluate_learning_rate_on_host(step)
    metrics["scalar"].update({"learning/current_learning_rate": lr})
    if step >= self.config.rampup_end_step:
      metrics["scalar"].update({"perf/per_device_tflops": self.metadata[MetadataKey.PER_DEVICE_TFLOPS]})
      metrics["scalar"].update(
          {"perf/per_device_tflops_per_sec": (self.metadata[MetadataKey.PER_DEVICE_TFLOPS] / step_time)}
      )
      metrics["scalar"].update({"perf/per_device_tokens": self.metadata[MetadataKey.PER_DEVICE_TOKENS]})
      metrics["scalar"].update(
          {"perf/per_device_tokens_per_sec": (self.metadata[MetadataKey.PER_DEVICE_TOKENS] / step_time)}
      )
    if self.performance_metric_queue:
      self.performance_metric_queue.put(step_time)

  def _finalize_eval_metrics(self, train_step):
    """Computes final averaged eval metrics and writes them at train_step."""
    eval_step_count = self._pending_eval_step_count
    cumulative = self.cumulative_eval_metrics["scalar"]
    eval_loss = cumulative["eval/total_loss"] / (cumulative["eval/total_weights"] + EPS)
    cumulative["eval/avg_loss"] = eval_loss
    cumulative["eval/avg_perplexity"] = np.exp(eval_loss)
    cumulative["eval/avg_moe_lb_loss"] = cumulative["eval/moe_lb_loss"] / eval_step_count
    cumulative["eval/avg_indexer_loss"] = cumulative["eval/indexer_loss"] / eval_step_count
    cumulative["eval/avg_mtp_loss"] = cumulative["eval/mtp_loss"] / eval_step_count
    cumulative["eval/avg_mtp_acceptance_rate_percent"] = cumulative["eval/mtp_acceptance_rate_percent"] / eval_step_count
    cumulative["eval/avg_z_loss"] = cumulative["eval/z_loss"] / eval_step_count

    self.write_metrics(
        self.cumulative_eval_metrics,
        train_step,
        metric_type="eval",
        wandb_commit=False,
    )
    self._pending_eval_step_count = 0
    # Emitted here rather than at the end of the eval loop in train.py: reaching this point
    # required materializing every eval metric, so the elapsed time already covers the eval
    # device work without a dedicated jax.block_until_ready() draining the pipeline. Must stay
    # ahead of eval_stop, which may emit the terminal run_stop.
    if self._eval_loop_start is not None:
      mllog_utils.validation_time(train_step + 1, (datetime.datetime.now() - self._eval_loop_start).total_seconds())
      self._eval_loop_start = None
    mllog_utils.eval_stop(self.config, train_step + 1, eval_loss, self.start_step)
    if self.config.target_eval_loss and eval_loss <= self.config.target_eval_loss:
      raise exceptions.StopTraining(f"Target loss {self.config.target_eval_loss=} is achieved.")

  def flush_metrics_and_cleanup(self):
    """
    This is a terminal operation that uploads any buffered metrics to GCS
    and/or TensorBoard before closing the writer objects. Once called, the
    logger instance should not be used to add or write more metrics as the
    underlying writer objects (e.g., TensorBoard SummaryWriter) will be closed.
    """
    try:
      for entry in self.buffered_metrics:
        self._flush_one_buffered_entry(entry)
      self.buffered_metrics = []
      # Safety net for the rare case where eval fires on the final step and no train flush follows.
      self._flush_pending_per_dataset_eval_wandb()
    finally:
      try:
        mllog_utils.sync_log(force=True)
      finally:
        try:
          max_utils.close_summary_writer(self.writer)
        finally:
          if self.wandb_run is not None:
            self.wandb_run.finish()
            self.wandb_run = None
