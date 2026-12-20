# Gemma token embedding convention

Applies to Gemma 2, Gemma 3 and Gemma 4 (`decoder_block` `gemma2`, `gemma3`, `gemma4`, `gemma4_small`). Other models are not affected.

## The two conventions

Gemma multiplies the looked-up token embeddings by `sqrt(hidden_size)`. MaxText supports two ways to do this, selected by `scale_embedding_at_lookup`:

| | `scale_embedding_at_lookup: true` (default for Gemma 2/3/4) | `scale_embedding_at_lookup: false` (legacy) |
|---|---|---|
| Stored `token_embedder.embedding` | `W_hf` (same as Hugging Face) | `sqrt(hidden_size) * W_hf` |
| Forward pass | rows multiplied by `sqrt(hidden_size)` at lookup | no multiplication at lookup |
| Tied output head | logits not divided | logits divided by `sqrt(hidden_size)` |
| Element RMS of the stored table | ~0.01–0.04 | ~1–2 |

Both conventions give the same forward pass. They train differently: AdamW's per-element step does not depend on the parameter's magnitude, so in the legacy convention the stored table, which is `sqrt(hidden_size)` times larger, receives an update that is relatively `sqrt(hidden_size)` times smaller, ~100x smaller in practice (gradient clipping and Adam's `eps` add to the effect). With the default convention the embedding is trained as in Hugging Face.

The default (`scale_embedding_at_lookup: null` in `base.yml`) resolves to `true` for Gemma 2/3/4 and `false` for every other model. Setting `true` for a non-Gemma model is rejected.

## Checkpoints are not interchangeable

A checkpoint is written in one convention and must be loaded with the same value of `scale_embedding_at_lookup`. Every load path checks this (training restore and resume, `load_parameters_path`, `load_full_state_path`, decode, NNX model creation, and the MaxText → Hugging Face export). On a mismatch MaxText stops with an error such as:

```
Gemma embedding convention mismatch: scale_embedding_at_lookup=true, but the loaded token embedding has element RMS 1.0 (> 0.3), i.e. it was written in the legacy convention ...
```

The check measures the element RMS of the stored table. On the Hugging Face Gemma 2/3/4 checkpoints this is at most 0.037 unscaled and at least 0.96 scaled, so the thresholds (0.1 and 0.3) separate them with a wide margin. `skip_embedding_scale_check: true` turns the check off; use it only if you know the check is wrong for your checkpoint.

## What to do with a checkpoint made before the default changed

Gemma checkpoints converted or trained before `scale_embedding_at_lookup` became the Gemma default are in the legacy convention. Choose one:

1. **Keep using it as is.** Pass `scale_embedding_at_lookup=false` in every run, decode and export that uses this checkpoint or checkpoints derived from it. The embedding then keeps training ~100x more slowly than in Hugging Face.
2. **Re-convert from Hugging Face** (exact; preferred when the HF source is available): run the HF → MaxText converter with the default (`true`).
3. **Migrate it once** to the new convention:

   ```bash
   python -m maxtext.checkpoint_conversion.rescale_gemma_embedding \
       --input <old_ckpt>/<step>/items --output <new_ckpt>/<step>/items
   ```

   For a full training state that will be resumed, add `--full-state`: the Adam moments of the embedding are converted too (`mu * sqrt(d)`, `nu * d`), so the optimizer continues smoothly. Use `--dry-run` to see what would change. The output directory must not exist.

## Exporting to Hugging Face

The MaxText → Hugging Face converter uses the same flag. Export a legacy checkpoint with `scale_embedding_at_lookup=false`; export a checkpoint in the default convention with the default. A wrong value is caught by the same check.
