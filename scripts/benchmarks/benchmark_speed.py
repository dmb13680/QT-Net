#!/usr/bin/env python
"""Speed benchmarks for QT-Net (SGNN_v2, SG-8-12 settings).

Measures the three stages that were optimised (see docs/PERFORMANCE.md):

  precompute  time per molecule of ``precompute_complexes``
  step        one jitted forward+backward pass on a 256-molecule batch,
              plus XLA's hardware-independent FLOP / byte estimate
  loop        steady-state time per training step of the full training loop
              (original ``train_multitask`` vs. ``train_multitask_fast``)

To compare against the original code, run the same command on a checkout of
the upstream repository (pablomcrespo/QT-Net) and on this branch.  Use
``--save`` in ``step`` mode on both checkouts and ``compare`` to check that
predictions and gradients agree.

Examples:
    python scripts/benchmarks/benchmark_speed.py precompute --n 512 --max-dim 1
    python scripts/benchmarks/benchmark_speed.py step --save step_new.npz
    python scripts/benchmarks/benchmark_speed.py loop --n 1024 --epochs 3
    python scripts/benchmarks/benchmark_speed.py compare step_old.npz step_new.npz

Timings on a shared machine are noisy: close other jobs before measuring.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir))
sys.path.insert(0, os.path.join(REPO, "src"))
DATA = os.path.join(REPO, "data_curation", "atomic", "cluster_analysis",
                    "train_and_val.pkl")

TARGETS = ['N', 'LI', 'Mu_X', 'Mu_Y', 'Mu_Z', 'Q_XY', 'Q_XZ', 'Q_YZ', 'Q_aniso', 'Q_ZZ']
ELEMENT_TO_IDX = {e: i for i, e in enumerate(['H', 'C', 'N', 'O'])}
# QT-Net = SG-8-12: 8 Bohr cutoff, 12 nearest neighbours, 7 layers.
CUTOFF, MAX_NEIGHBORS = 8.0, 12
MODEL_KWARGS = dict(num_node_scalars=32, num_edge_scalars=32, embedding_dim=32,
                    hidden_dim=64, geometric_filter_dim=32, num_layers=7)


def load_molecules(n):
    import pandas as pd
    if not os.path.exists(DATA):
        sys.exit(f"Dataset not found: {DATA}\n"
                 "Decompress the curated AIMEl data first (see README, Data "
                 "Preparation) or pass --data.")
    return pd.read_pickle(DATA).iloc[:n]


def build_batches(df, batch_size, max_dim=2):
    """Complexes + per-element normalisation + padded numpy batches."""
    from qtnet.data_utils import (apply_z_regularization, compute_molecular_stats,
                                  compute_per_atom_stats)
    from qtnet.jax_models.representations import (precompute_complexes,
                                                   prepare_padded_batches)
    complexes = precompute_complexes(df, ELEMENT_TO_IDX, cutoff=CUTOFF,
                                     max_neighbors=MAX_NEIGHBORS, max_dim=max_dim,
                                     verbose=False)
    reg = apply_z_regularization(df, compute_molecular_stats(df), compute_per_atom_stats(df))
    return lambda: prepare_padded_batches(complexes, reg, TARGETS, batch_size=batch_size,
                                          verbose=False, as_numpy=True)


# ---------------------------------------------------------------------------

def bench_precompute(args):
    from qtnet.jax_models.representations import precompute_complexes
    df = load_molecules(args.n)
    t = time.perf_counter()
    precompute_complexes(df, ELEMENT_TO_IDX, cutoff=CUTOFF, max_neighbors=MAX_NEIGHBORS,
                         max_dim=args.max_dim, verbose=False)
    dt = time.perf_counter() - t
    print(f"precompute (max_dim={args.max_dim}, {args.n} molecules): "
          f"{dt:.2f} s total, {dt / args.n * 1e3:.1f} ms/molecule")


def bench_step(args):
    import jax
    from flax import nnx
    from qtnet.jax_models.models_inference import SGNN_v2
    from qtnet.jax_models.train_utils import compute_multitask_loss

    batch = jax.device_put(build_batches(load_molecules(args.batch_size), args.batch_size)()[0])
    model = SGNN_v2(num_species=4, rngs=nnx.Rngs(42), **MODEL_KWARGS)
    graphdef, params, rest = nnx.split(model, nnx.Param, ...)

    def loss(p):
        preds = nnx.merge(graphdef, p, rest)(batch)
        total, _ = compute_multitask_loss(preds, batch.cochain_batches[0].y, preds['x_mask'])
        return total, preds

    step = jax.jit(lambda p: jax.value_and_grad(loss, has_aux=True)(p))
    compiled = step.lower(params).compile()
    cost = compiled.cost_analysis()
    cost = cost[0] if isinstance(cost, (list, tuple)) else cost
    print(f"XLA estimate per step: {cost.get('flops', 0) / 1e9:.1f} GFLOP, "
          f"{cost.get('bytes accessed', 0) / 1e9:.1f} GB accessed")

    (l, preds), grads = jax.block_until_ready(step(params))  # warm-up
    times = []
    for _ in range(args.steps):
        t = time.perf_counter()
        jax.block_until_ready(step(params))
        times.append(time.perf_counter() - t)
    print(f"forward+backward: median {np.median(times):.3f} s over {args.steps} steps "
          f"(batch {args.batch_size}), loss {float(l):.6f}")
    if args.save:
        flat = np.concatenate([np.ravel(g) for g in jax.tree_util.tree_leaves(grads)])
        np.savez(args.save, loss=float(l), grads=flat,
                 **{k: np.asarray(preds[k]) for k in ('scalars', 'vectors', 'tensors')})
        print(f"saved predictions and gradients to {args.save}")


def bench_loop(args):
    import jax
    import jax.numpy as jnp
    from flax import nnx
    from qtnet.jax_models.augmentation import augment_batches_fast
    from qtnet.jax_models.models_inference import SGNN_v2
    from qtnet.jax_models.train_utils import make_optimizer, train_multitask
    loops = {"original": train_multitask}
    try:
        from qtnet.jax_models.fast_train import train_multitask_fast
        loops["fast"] = train_multitask_fast
    except ImportError:  # upstream checkout without fast_train.py
        pass

    make_batches = build_batches(load_molecules(args.n), args.batch_size)
    weights = jnp.array([0.49, 0.58, 1.62, 1.32], dtype=jnp.float32)

    def run(train_fn, epochs):
        batches = make_batches()  # fresh copy: augmentation rotates in place
        model = SGNN_v2(num_species=4, rngs=nnx.Rngs(42), **MODEL_KWARGS)
        opt = nnx.Optimizer(model, make_optimizer(lr=3.8e-3, weight_decay=1.1e-4,
                                                  plateau_accumulation_size=len(batches)))
        t = time.perf_counter()
        hist, _ = train_fn(model=model, optimizer=opt, train_batches=batches,
                           val_batches=None, epochs=epochs, disable_saving=True,
                           verbose=False, element_weight_array=weights,
                           augment_fn=augment_batches_fast,
                           augment_key=jax.random.PRNGKey(0), rotate_every=1)
        return time.perf_counter() - t, hist, len(batches)

    # Each run builds a new model, so every jitted function is traced and
    # compiled again.  The persistent compilation cache makes that cost the
    # same in every run (a cache load instead of a fresh compile); without it,
    # compile-time noise can exceed the K epochs being measured.
    cache = os.path.join(REPO, ".jax_cache")
    jax.config.update("jax_compilation_cache_dir", cache)
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)
    jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)

    for name, fn in loops.items():
        run(fn, 1)  # warm-up: fills the compilation cache
        # Time 1 epoch and 1+K epochs; the difference is the steady-state
        # cost of K epochs.
        t1, _, nb = run(fn, 1)
        tk, hist, _ = run(fn, 1 + args.epochs)
        per_step = (tk - t1) / (args.epochs * nb)
        print(f"{name:8s} loop: {per_step * 1e3:.0f} ms/step ({nb} batches/epoch), "
              f"loss history {np.round(hist['total'], 5).tolist()}")


def compare(args):
    a, b = np.load(args.a), np.load(args.b)
    print(f"loss: {float(a['loss']):.7f} vs {float(b['loss']):.7f}")
    for k in ('scalars', 'vectors', 'tensors', 'grads'):
        diff = np.abs(a[k] - b[k]).max()
        rel = diff / (np.abs(a[k]).max() + 1e-12)
        print(f"{k:8s}: max abs diff {diff:.2e}, relative {rel:.2e}")


def main():
    global DATA
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--data", default=DATA,
                        help="AIMEl train_and_val.pkl (default: %(default)s)")
    sub = p.add_subparsers(dest="mode", required=True)
    s = sub.add_parser("precompute", parents=[common], help="time precompute_complexes")
    s.add_argument("--n", type=int, default=512, help="number of molecules")
    s.add_argument("--max-dim", type=int, default=1, choices=(1, 2))
    s = sub.add_parser("step", parents=[common], help="time one forward+backward pass")
    s.add_argument("--batch-size", type=int, default=256)
    s.add_argument("--steps", type=int, default=5)
    s.add_argument("--save", help="save predictions/gradients (.npz) for 'compare'")
    s = sub.add_parser("loop", parents=[common], help="time the training loops")
    s.add_argument("--n", type=int, default=1024, help="number of molecules")
    s.add_argument("--batch-size", type=int, default=256)
    s.add_argument("--epochs", type=int, default=3, help="timed epochs")
    s = sub.add_parser("compare", help="compare two --save outputs")
    s.add_argument("a")
    s.add_argument("b")
    args = p.parse_args()
    DATA = getattr(args, "data", DATA)
    {"precompute": bench_precompute, "step": bench_step,
     "loop": bench_loop, "compare": compare}[args.mode](args)


if __name__ == "__main__":
    main()
