<!--
 Copyright 2024 Google LLC

 Licensed under the Apache License, Version 2.0 (the "License");
 you may not use this file except in compliance with the License.
 You may obtain a copy of the License at

      https://www.apache.org/licenses/LICENSE-2.0

 Unless required by applicable law or agreed to in writing, software
 distributed under the License is distributed on an "AS IS" BASIS,
 WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 See the License for the specific language governing permissions and
 limitations under the License.
 -->

# Features and diagnostics

## Gemma 4 MoE diagnostics during continued pretraining

The NNX pretraining loop exposes three independent metric groups for `gemma4-26b`. All are off by default. To enable all three, add these overrides to your training command and supply the fixed probe described below.

```sh
moe_routing_metrics=true moe_metrics_log_interval=100 \
moe_routing_metrics_interval=100 \
moe_gradient_metrics=true moe_gradient_metrics_interval=100 \
moe_reference_metrics=true moe_reference_metrics_interval=1000 \
moe_reference_batch_path=gs://YOUR_BUCKET/probes/held_out.npz
```

Intervals count completed training steps. For example, the first 100-step window ends at zero-based step 99. The logger reports the mean over decoder layers, the median, the worst value and its zero-based layer index, and individual values under `/layer_000`, `/layer_001` and so on. For agreement, entropy, probability mass and margin, the worst value is the minimum. Other metrics use the maximum. TensorBoard and W&B show layer-by-expert matrices as images. JSON metrics retain the numeric matrices.

### P0 · Routing and dispatch

With `moe_routing_metrics=true`, MaxText counts valid, pre-capacity assignments at every step, excluding padding. It reuses the deterministic routing rule on detached gate scores before dispatch can replicate tokens. Counts sum across microbatches and steps before the logger computes utilization. A restart starts a new window. A final short window is flushed at the configured last step.

- `learning/moe_expert_token_counts` records one assignment per selected expert. With ordinary top-8 routing, each row sums to eight times the number of real input tokens.
- `learning/moe_expert_load_cv`, `learning/moe_expert_max_load_ratio`, `learning/moe_expert_load_entropy` and `learning/moe_inactive_expert_fraction` report population standard deviation divided by mean load, maximum divided by mean, entropy divided by log expert count, and the fraction with zero assignments.
- `learning/moe_dropped_assignment_fraction` measures physical dispatch loss. It averages the dispatch fractions across chunks, microbatches and steps. Padding can consume capacity when training routes it. A successful dropless replay replaces the failed attempt.
- Every `moe_routing_metrics_interval` steps, the logger samples `learning/moe_router_entropy` (normalized), `learning/moe_topk_probability_mass` (before renormalization), `learning/moe_topk_margin` (the gap between the kth and next **logits**) and `learning/moe_router_logits_rms`. These use real input positions from sampled batches only. A window without a sample omits these fields.

The existing `learning/moe_lb_loss` remains the weighted contribution to training loss. The diagnostics add no loss terms.

### P1 · Drift from the starting checkpoint

Save a small, fixed validation batch after tokenization and packing. Each required array is int32 with shape `[batch, sequence]`. Segment ID zero denotes padding. Choose dimensions compatible with the evaluation mesh and attention kernel. Optional boolean arrays named `mask_<name>` select positions for separate reports in the same forward pass. For example, if each row has a language label, prepare the file with NumPy.

```python
import numpy as np

tokens = np.asarray(batch["inputs"], dtype=np.int32)
uk = np.broadcast_to(np.asarray(row_languages)[:, None] == "uk", tokens.shape)
en = np.broadcast_to(np.asarray(row_languages)[:, None] == "en", tokens.shape)
np.savez(
    "held_out.npz",
    inputs=tokens,
    inputs_position=np.asarray(batch["inputs_position"], dtype=np.int32),
    inputs_segmentation=np.asarray(batch["inputs_segmentation"], dtype=np.int32),
    mask_uk=uk,
    mask_en=en,
)
```

Make the NPZ accessible to every host. The first forward pass runs before the first update with dropout disabled. MaxText saves the seed expert IDs and full FP32 probabilities under `metrics_dir/moe_reference_<digest>.npz`. Keep this file with the run. A restart requires the matching cache and the same probe. The replicated reference uses about `4 × layers × batch × sequence × (experts + k)` bytes per device, including padded positions.

At each probe step, a read-only forward pass after the update compares routes at identical positions. It consumes neither training nor evaluation iterator batches. `eval/moe_top1_match_fraction` and `eval/moe_topk_overlap` measure agreement and mean set intersection divided by k. `eval/moe_js_divergence` uses full distributions in nats. `eval/moe_topk_load_l1` compares normalized assignment counts and ranges from 0 to 2. Named subsets appear under keys such as `eval/moe_topk_overlap/uk`.

### P2 · Gradients, updates and branch outputs

On sampled training steps, `learning/moe_router_grad_rms`, `learning/moe_shared_expert_grad_rms` and `learning/moe_expert_grad_rms` use accumulated gradients before clipping. `learning/moe_expert_update_ratio` divides the L2 norm of the actual routed weight change by the previous weight norm. `learning/moe_expert_combine_weight_mass` sums absolute selected weights after expert scaling, before capacity drops. `learning/moe_routed_shared_output_rms_ratio` compares branch outputs just before addition. The logger uses the suffix `_by_expert` for matrices and averages across experts for layer summaries.

### Cost and verification

Sampled steps can compile additional training programs on first use. Measure end-to-end time for the same number of useful tokens with the same checkpoint, data order, mesh and logging settings. Include probe and logging time, report compilation separately, and check peak memory. Replaying a small batch with identical RNG state helps check update parity on your hardware. Floating-point rounding can change when XLA compiles a different program.

(aot-compilation)=

## Ahead of Time compilation (AOT)

To compile your training run ahead of time, we provide a tool `train_compile.py`. This tool allows you to compile the main `train_step` in `train.py` for target hardware (e.g. a large number of v5e devices) without using the full cluster.

### TPU support

You may use only a CPU or a single VM from a different family to pre-compile for a TPU cluster. This compilation helps with two main goals:

- It will flag any out of memory (OOM) information, such as when the `per_device_batch_size` is set too high, with an identical OOM stack trace as if it was compiled on the target hardware.

- The ahead of time compilation can be saved and then loaded for fast startup and restart times on the target hardware.

The tool `train_compile.py` is tightly linked to `train.py` and uses the same configuration file `src/maxtext/configs/base.yml`. Although you don't need to run on a TPU, you do need to install `jax[tpu]` in addition to other dependencies, so we recommend following the [MaxText installation instructions](../../install_maxtext.md) to install these if you have not already done so.

#### Example AOT 1: Compile ahead of time basics

After installing the dependencies listed above, you are ready to compile ahead of time:

```sh
# Run the below on a single machine, e.g. a CPU
python3 -m maxtext.trainers.pre_train.train_compile compile_topology=v5e-256 compile_topology_num_slices=2 \
  global_parameter_scale=16 per_device_batch_size=4
```

This will compile a 16B parameter MaxText model on 2 v5e pods.

#### Example AOT 2: Save compiled function, then load and run it

Here is an example that saves then loads the compiled `train_step`, starting with the save:

**Step 1: Run AOT and save compiled function**

```sh
# Run the below on a single machine, e.g. a CPU
export LIBTPU_INIT_ARGS="--xla_enable_async_all_gather=true"
python3 -m maxtext.trainers.pre_train.train_compile compile_topology=v5e-256 \
  compile_topology_num_slices=2 \
  compiled_trainstep_file=my_compiled_train.pickle global_parameter_scale=16 \
  per_device_batch_size=4 steps=10000 learning_rate=1e-3
```

**Step 2: Run `train.py` and load the compiled function**

To load the compiled train_step, you just need to pass `compiled_trainstep_file=my_compiled_train.pickle` into `train.py`:

```sh
# Run the below on each host of the target hardware, e.g. each host on 2 slices of v5e-256
export LIBTPU_INIT_ARGS="--xla_enable_async_all_gather=true"
python3 -m maxtext.trainers.pre_train.train run_name=example_load_compile \
  compiled_trainstep_file=my_compiled_train.pickle \
  global_parameter_scale=16 per_device_batch_size=4 steps=10000 learning_rate=1e-3 \
  base_output_directory=gs://<GCS_BUCKET> dataset_path=gs://<DATASET_PATH>
```

In the save step of example 2 above we included exporting the compiler flag `LIBTPU_INIT_ARGS` and `learning_rate` because those affect the compiled object `my_compiled_train.pickle.` The sizes of the model (e.g. `global_parameter_scale`, `max_sequence_length` and `per_device_batch`) are fixed when you initially compile via `compile_train.py`, you will see a size error if you try to run the saved compiled object with different sizes than you compiled with. However a subtle note is that the **learning rate schedule** is also fixed when you run `compile_train` - which is determined by both `steps` and `learning_rate`. The optimizer parameters such as `adam_b1` are passed only as shaped objects to the compiler - thus their real values are determined when you run `train.py`, not during the compilation. If you do pass in different shapes (e.g. `per_device_batch`), you will get a clear error message reporting that the compiled signature has different expected shapes than what was input. If you attempt to run on different hardware than the compilation targets requested via `compile_topology`, you will get an error saying there is a failure to map the devices from the compiled to your real devices. Using different XLA flags or a LIBTPU than what was compiled will probably run silently with the environment you compiled in without error. However there is no guaranteed behavior in this case; you should run in the same environment you compiled in.

### GPU support

Ahead-of-time compilation is also supported for GPUs with some differences from TPUs:

1. GPU does not support compilation across hardware: A GPU host is still required to run AoT compilation, but a single GPU host can compile a program for a larger cluster of the same hardware.

2. For [A3 Cloud GPUs](https://docs.cloud.google.com/compute/docs/gpus#h100-gpus), the maximum "slice" size is a single host, and the `compile_topology_num_slices` parameter represents the number of A3 machines to precompile for.

#### Example

This example illustrates the flags to use for a multihost GPU compilation targeting a cluster of 4 A3 hosts:

**Step 1: Run AOT and save compiled function**

```sh
# Run the below on a single A3 machine
export XLA_FLAGS="--xla_gpu_enable_async_collectives=true"
python3 -m maxtext.trainers.pre_train.train_compile compile_topology=a3 \
  compile_topology_num_slices=4 \
  compiled_trainstep_file=my_compiled_train.pickle global_parameter_scale=16 \
  attention=dot_product per_device_batch_size=4 steps=10000 learning_rate=1e-3
```

**Step 2: Run `train.py` and load the compiled function**

To load the compiled `train_step`, you just need to pass `compiled_trainstep_file=my_compiled_train.pickle` into `train.py`:

```sh
# Run the below on each of the 4 target A3 hosts.
export XLA_FLAGS="--xla_gpu_enable_async_collectives=true"
python3 -m maxtext.trainers.pre_train.train run_name=example_load_compile \
  compiled_trainstep_file=my_compiled_train.pickle \
  attention=dot_product global_parameter_scale=16  per_device_batch_size=4 steps=10000 learning_rate=1e-3 \
  base_output_directory=gs://<GCS_BUCKET> dataset_path=gs://<DATASET_PATH>
```

As in the TPU case, note that the compilation environment must match the execution environment, in this case by setting the same `XLA_FLAGS`.

## Automatically upload logs to Vertex AI Tensorboard

MaxText supports automatic upload of logs collected in a directory to a Tensorboard instance in Vertex AI. Follow [](use_vertex_ai_tensorboard.md) to know more.
