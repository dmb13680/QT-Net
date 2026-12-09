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
JAX has no GPU support on native Windows, so GPU timings still need to be
measured; see [Open points](#open-points).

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
bandwidth, the gain from the FLOP reduction will therefore be smaller than
on CPU.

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

**Status.** This loop targets GPUs and is **opt-in** for now.
- In one CPU measurement on 16 threads it was ~15 % slower than the
  original loop.
- In a run limited to 2 threads it was clearly faster.
- The CPU behaviour is still being investigated, and GPU numbers are
  missing.

The default stays the original loop until both are measured.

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

## Open points

- **GPU timings.** Measure the end-to-end speed-up on a GPU, especially
  `--fast-loop` against the original loop.
- **CPU behaviour of `--fast-loop`.** Explain why it depends on the thread
  count.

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
