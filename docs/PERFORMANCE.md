# Performance notes

This branch makes QT-Net faster **without changing its results**. Every
change is a different way of computing the same quantity. Model parameters,
checkpoints, loss values and the training procedure from the paper are
unchanged, and existing checkpoints load as before.

| Stage | Original | This branch | Speed-up |
|---|---|---|---|
| Precompute complexes, `max_dim=1` | 164 ms / molecule | 1.3 ms / molecule | **~126×** |
| Precompute complexes, `max_dim=2` (default) | 526 ms / molecule | 2.0 ms / molecule | **~263×** |
| One training step, forward + backward (batch 256) | 11.6 s | 4.2 s | **2.8×** |
| Compute per training step (XLA estimate) | 357 GFLOP | 227 GFLOP | −36 % |
| Full training loop, original loop | 9.1 s / step | 6.8 s / step | 1.34× |

Measured on CPU (16 threads, JAX 0.6.2, Flax 0.10.7) with the SG-8-12
configuration (8 Bohr cutoff, 12 neighbours, 7 layers, width 32, hidden 64).
GPU results are in [GPU measurements](#gpu-measurements).

What the precompute change means in practice:

| Data set | Original | This branch |
|---|---|---|
| AIMEl, 30 812 molecules, `max_dim=2` | ~4.5 h | ~1 min |
| QM9 inference, 98 096 molecules, `max_dim=1` | ~4.5 h | ~2 min |

## 1. Precomputing cell complexes

**File:** `src/qtnet/jax_models/representations.py`

**Problem.** `row_to_complex` built every molecule with eager `jax.numpy`
operations. JAX compiles a separate XLA program for every new array shape,
and almost every molecule has its own number of atoms and edges. About 95 %
of the precompute time was spent compiling.

**Change.**
- All arrays are built with NumPy. This includes positions, species,
  adjacency index lists, edge distances, the bags-of-bonds tensors and the
  bounds checks in `Cochain.__post_init__`.
- The edge gyration tensors still use the jitted `compute_gyration_tensor`.
  The edge list is zero-padded to the next power of two (at least 64 rows)
  by `_gyration_tensor_bucketed`, so only a handful of programs are
  compiled.

**Equivalence.**
- Node and edge arrays are bit-identical to the original.
- The bags-of-bonds tensors (dimension 2) differ by at most 6e-5, because
  NumPy sums in a different order. QT-Net does not use dimension 2.

## 2. Message passing: gather after projecting

**Files:** `src/qtnet/jax_models/layer_utils.py` (`gathered_linear`,
`apply_mlp_tail`), `layers_inference.py`, `scalar_layers.py`

**Problem.** Each message MLP gets a concatenation of gathered features. In
the edge-to-edge step the input is `[e_receiver, e_sender, h_shared_atom]`.
A 256-molecule batch has about 23 000 edges but about **527 000 edge pairs**.
The first `Linear` layer was evaluated once per pair on a 96-wide input,
which was the largest single cost in the model.

**Change.** A linear layer on a concatenation is a sum of block products:

```
[a, b, c] @ W + bias  =  a @ W_a  +  b @ W_b  +  c @ W_c  +  bias
```

`gathered_linear` multiplies each per-edge or per-atom feature table by its
block of `W` once, then gathers the projected rows for every pair and sums
them. This gives the same result with far fewer operations. Nothing
96-wide is materialised per pair.

| Layer | Pairs it runs over | Change |
|---|---|---|
| `ScalarEdgeDownMessages_v2` (edge → edge) | edge pairs that share an atom | `gathered_linear` |
| `ScalarNodeUpMessages_v2` (atom → atom) | directed edges | `gathered_linear` |
| `ScalarNodeEncoder_v2` (initial atom features) | directed edges | `gathered_linear` |
| `ScalarNodeCoboundaryMessages` (edge → atom) | atom-edge incidences | `gathered_linear` |
| `ScalarEdgeEncoder_v2`, `ScalarEdgeBoundaryMessages_v2` (atom → edge) | atom-edge incidences | The MLP depends only on the sending atom, so it runs once per atom instead of twice per edge |

**Equivalence.**
- Predictions and gradients match the original to a relative difference of
  4e-7 (floating-point reassociation).
- The loss is identical to 7 digits.
- Parameter names and shapes are unchanged.

**Note.** XLA estimates that the bytes moved per step stay about the same
(89 → 90 GB). On a GPU, where these models are usually limited by memory
bandwidth, the gain from the FLOP reduction is therefore smaller than on CPU:
about 1.15–1.2× per step (see [GPU measurements](#gpu-measurements)).

## 3. Device-resident training loop (optional)

**Files:** `src/qtnet/jax_models/fast_train.py`,
`scripts/atomic/train_multitask.py --fast-loop`

`train_multitask_fast` has the same arguments, history format and checkpoint
layout as `train_utils.train_multitask`.

| Original loop | Fast loop |
|---|---|
| Copies every batch to the device in every epoch, including arrays the model never reads (≈51 % of a `max_dim=2` batch) | `prune_batches` drops the unused arrays; the batches are copied to the device once |
| Calls `float()` on five losses after every step, which waits for the device each time | Keeps the losses on the device; one host sync per epoch |
| Rotates batches with NumPy on the host | Rotates them on the device with one jitted function (same random keys and sampler) |
| `nnx.jit`: re-splits the module graph on every call | Plain `jax.jit` on the split state, with buffer donation |

**Equivalence.** With validation, checkpoints and augmentation enabled, the
loss histories of both loops agree to about 1e-7.

**Status.** The loop is **opt-in**.
- **On a GPU, use it.** It was 1.54× faster than the original loop on an
  RTX 4050 and 1.2–1.5× faster on a Tesla T4 (see
  [GPU measurements](#gpu-measurements)).
- **On CPU it makes no difference:** 6.57 s per step for both loops
  (16 threads, batch 256), with identical loss histories. An earlier
  version was ~15 % slower on CPU. The cause was buffer donation of the
  model and optimiser state, which made a single step ~20 % slower on the
  XLA CPU backend (7.2 s vs. 6.1 s). Donation is now used only on
  accelerators.

## GPU measurements

SG-8-12 configuration, JAX 0.6.2 with CUDA 12. "Original" is the
original model and loop with only the precompute change applied, so that the
data pipeline is identical.

**One training step** (forward + backward, median of 20 steps):

| GPU | Batch | Original | This branch | Speed-up |
|---|---|---|---|---|
| Tesla T4, 16 GB (Kaggle) | 256 | 335 ms | 293 ms | 1.14× |
| Tesla T4, 16 GB (Kaggle) | 128 | 134 ms | 112 ms | 1.20× |
| RTX 4050 Laptop, 6 GB | 128 | 116 ms | 99 ms | 1.17× |

**Full training loop** (steady state, per step):

| GPU | Batch | Original model, original loop | This branch, original loop | This branch, `--fast-loop` |
|---|---|---|---|---|
| Tesla T4, 16 GB | 256 | 679 ms | 638 ms | 531 ms (**1.28×** overall) |
| Tesla T4, 16 GB | 128 | 445 ms | 453 ms | 301 ms (**1.48×** overall) |
| RTX 4050 Laptop, 6 GB | 128 | **5 750 ms** | 331 ms | 215 ms |
| RTX 4050 Laptop, 6 GB | 64 | 230 ms | 220 ms | – |

- **Memory cliff on small GPUs.** At batch 128 on the 6 GB card, the
  original model was 18× slower inside the training loop than in the
  single-step benchmark. The training step was compiled only once (checked
  with `JAX_LOG_COMPILES=1`), and at batch 64 both models ran at the same
  speed. The original step therefore crosses the memory limit, most likely
  forcing XLA to recompute intermediates; this branch stays just below it.
  The margin is small, so do not read this as a general memory saving.
  Batch 256, the paper's setting, needs a 16 GB card with either version.
- **Loop overhead dominates on GPU.** On the T4 at batch 256 the model step
  takes ~290 ms, but the original loop needs ~640 ms per step. Most of the
  difference is host-side work and host-device traffic, which is what
  `--fast-loop` removes.
- On the T4 both steps agree with the original to ≤1.1e-6 relative
  (predictions and gradients), and all loss histories match to 4 digits
  or better.

**Floating-point precision on Ampere and newer GPUs.** By default XLA runs
float32 matrix products in TF32 there (about 3 decimal digits). Different
but equivalent operation orders then differ by ~5e-4 relative, which is
rounding noise, not a change in the model. With full precision
(`JAX_DEFAULT_MATMUL_PRECISION=highest`) the RTX 4050 gives a relative
difference of 7e-7 between both versions, the same as on CPU and T4. The
equivalence tests set full precision themselves.

## How to verify

```bash
# Equivalence tests: each optimised path vs. a naive reference (≈2 min on CPU)
pytest tests/test_speedups.py -q

# Speed: run on this branch and on an upstream checkout, then compare
python scripts/benchmarks/benchmark_speed.py precompute --n 512 --max-dim 2
python scripts/benchmarks/benchmark_speed.py step --save step.npz
python scripts/benchmarks/benchmark_speed.py loop --n 1024 --epochs 3
python scripts/benchmarks/benchmark_speed.py compare step_upstream.npz step.npz
```

`tests/test_speedups.py` checks:

- `gathered_linear` against concatenate-then-`Linear`.
- The bucketed gyration tensor against the direct call.
- The NumPy `row_to_complex` geometry against tensors recomputed from the
  atom positions.
- The full `SGNN_v2` forward and backward pass with `gathered_linear`
  against the naive concatenation.
- Pruned batches against full batches.
- The fast training loop against the original loop.

## Recommendations

- **Use `--max-dim 1`** when precomputing complexes for QT-Net (`SGNN_v2`).
  The model never reads the bags-of-bonds (dimension 2), and their
  edge-to-edge "up" adjacency is the largest array in a `max_dim=2` batch.

## Observations not changed here

These would change results or training dynamics, so they are left as they
are:

- **Rotation sampler.**
  - `augmentation.random_rotation_matrix`, used for the paper's models, does
    not sample rotations uniformly, although its docstring says it does. The
    docstring of `random_rotation_matrix_haar` (the corrected sampler)
    describes the bias.
  - `train_multitask_fast(rotation_sampler=...)` accepts either sampler.
- **No reshuffling.** Training batches are built once and never reshuffled
  between epochs.
- **Possible further speed-ups.**
  - Mixed precision (bf16) would roughly halve memory traffic.
  - Sorting message pairs by receiver would allow
    `segment_sum(..., indices_are_sorted=True)`.

  Both change numerics slightly.
