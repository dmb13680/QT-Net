"""
Faster drop-in replacement for :func:`train_utils.train_multitask`.

The model, loss, optimizer, augmentation RNG stream and checkpoint layout are
identical to the original loop; only *how* the work is scheduled changes:

1. **Device-resident data.**  All padded batches are pruned to the arrays the
   model actually reads (see :func:`prune_batches`) and copied to the
   accelerator once, instead of ``device_put``-ing every batch every epoch.
2. **On-device SO(3) augmentation.**  The same rotations as
   ``augment_batches_fast`` (same key splitting, same sampler, same cumulative
   in-place semantics) are applied by one jitted function on the device, so no
   eager per-batch JAX dispatch / host round-trip is needed.
3. **No per-step host syncs.**  The original loop called ``float()`` on five
   loss values after every step, which blocks until the step has finished and
   prevents JAX from queueing the next one.  Losses are now kept on device
   and transferred once per epoch.
4. **Functional jit.**  ``nnx.jit`` re-splits/merges the module graph on every
   call (Python overhead per step).  The model+optimizer state is split once
   and a plain ``jax.jit`` step is used, with buffer donation on accelerators.

Numerically the result matches the original loop up to floating point
reassociation (rotations are applied by XLA instead of numpy); in tests the
loss histories agree to ~1e-7.

When to use it: the loop removes host<->device traffic and per-step
synchronisation, which matters on a GPU (1.2-1.5x faster per step in our
measurements).  On a CPU-only JAX install there is no transfer to save and
both loops run at the same speed.  ``scripts/atomic/train_multitask.py`` uses
this loop only with ``--fast-loop``.  See ``docs/PERFORMANCE.md``.
"""

from __future__ import annotations

import time
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import nnx

from qtnet.jax_models.augmentation import random_rotation_matrix, wigner_d_l2
from qtnet.jax_models.train_utils import (
    LOSS_KEYS,
    compute_multitask_loss,
    compute_multitask_loss_mse,
    _init_histories,
    _load_history,
    _save_history,
    _optuna_report,
    _state_to_numpy,
    get_lr_scale,
    save_checkpoint,
    save_state_checkpoint,
)


# ═══════════════════════════════════════════════════════════════════════
# Batch pruning
# ═══════════════════════════════════════════════════════════════════════

# Fields read by the scalar/equivariant v2 models (SGNN_v2, SGNN_v2_FC,
# ScalarGNN, EquivariantGNN, ...): nodes + edges only, no bags of bonds.
_NODE_EDGE_FIELDS = {
    0: ('x_mask', 'y', 'num_cells', 'up_senders', 'up_receivers',
        'up_intermediaries', 'up_mask', 'coboundary_senders',
        'coboundary_receivers', 'coboundary_mask'),
    1: ('x_mask', 'num_cells', 'boundary_senders', 'boundary_receivers',
        'boundary_mask', 'down_senders', 'down_receivers',
        'down_intermediaries', 'down_mask'),
}
_NODE_EDGE_STATIC = {0: ('Z', 'pos'), 1: ('G', 'G_norm', 'distance', 'atoms')}


def prune_batches(batches: Sequence, keep_fields=None, keep_static=None) -> List:
    """Drop arrays the model never reads (bags of bonds, edge-up pairs, ...).

    With ``max_dim=2`` (the default of ``precompute_complexes``) every batch
    also carries the dim-2 cochain and the edge "up" adjacency (all edge
    pairs inside the same bag of bonds), which is by far the largest array of
    the batch but is unused by the node/edge models.  Pruning keeps the
    pytree structure the model expects (missing fields become ``None``).
    """
    keep_fields = keep_fields or _NODE_EDGE_FIELDS
    keep_static = keep_static or _NODE_EDGE_STATIC
    out = []
    for b in batches:
        cbs = []
        for cb in b.cochain_batches:
            if cb.dim not in keep_fields:
                continue
            kept = {f: getattr(cb, f) for f in keep_fields[cb.dim]}
            static = {k: v for k, v in (cb.static or {}).items()
                      if k in keep_static.get(cb.dim, ())}
            cbs.append(type(cb)(dim=cb.dim, static=static or None, **kept))
        out.append(b.replace(cochain_batches=cbs, dimension=len(cbs) - 1))
    return out


def batch_nbytes(batch) -> int:
    return sum(np.asarray(x).nbytes for x in jax.tree_util.tree_leaves(batch))


# ═══════════════════════════════════════════════════════════════════════
# On-device augmentation (same semantics as augment_batches_fast)
# ═══════════════════════════════════════════════════════════════════════

def _rotate_arrays(pos, G, y, key, sampler):
    R = sampler(key)
    D2 = wigner_d_l2(R)
    pos = pos @ R.T
    G = G @ D2.T
    y = jnp.concatenate([y[:, :2], y[:, 2:5] @ R.T, y[:, 5:10] @ D2.T], axis=-1)
    return pos, G, y


def make_device_augment(sampler: Callable = random_rotation_matrix):
    rotate = jax.jit(lambda pos, G, y, key: _rotate_arrays(pos, G, y, key, sampler),
                     donate_argnums=(0, 1, 2))

    def augment(batches: List, key) -> List:
        keys = jax.random.split(key, len(batches))
        new = []
        for b, k in zip(batches, keys):
            n, e = b.cochain_batches[0], b.cochain_batches[1]
            pos, G, y = rotate(n.static['pos'], e.static['G'], n.y, k)
            n = n.replace(static={**n.static, 'pos': pos}, y=y)
            e = e.replace(static={**e.static, 'G': G})
            new.append(b.replace(cochain_batches=[n, e] + list(b.cochain_batches[2:])))
        return new

    return augment


# ═══════════════════════════════════════════════════════════════════════
# Functional train / val steps
# ═══════════════════════════════════════════════════════════════════════

def _loss_and_aux(model, batch, element_weight_array, loss_fn):
    preds = model(batch)
    node = batch.cochain_batches[0]
    ew = None
    if element_weight_array is not None:
        ew = element_weight_array[node.static['Z']]
    total, losses = loss_fn(preds, node.y, preds['x_mask'], element_weights=ew)
    return total, jnp.stack([losses[k] for k in LOSS_KEYS])


def make_steps(graphdef, element_weight_array, use_mse_loss, pass_loss_value):
    loss_fn = compute_multitask_loss_mse if use_mse_loss else compute_multitask_loss

    def train_step(state, batch):
        model, optimizer = nnx.merge(graphdef, state)

        def f(m):
            return _loss_and_aux(m, batch, element_weight_array, loss_fn)

        grads, losses = nnx.grad(f, has_aux=True)(model)
        if pass_loss_value:
            optimizer.update(grads, value=losses[0])
        else:
            optimizer.update(grads)
        return nnx.state((model, optimizer)), losses

    def val_step(state, batch):
        model, _ = nnx.merge(graphdef, state)
        return _loss_and_aux(model, batch, element_weight_array, loss_fn)[1]

    # Donating the state lets XLA update parameters and optimiser moments in
    # place, which saves memory and copies on accelerators.  On the CPU
    # backend it made the step ~20 % slower in our measurements (aliasing
    # constraints cost more than the copies they save), so it is skipped there.
    donate = () if jax.default_backend() == "cpu" else (0,)
    return (jax.jit(train_step, donate_argnums=donate), jax.jit(val_step))


# ═══════════════════════════════════════════════════════════════════════
# Main loop
# ═══════════════════════════════════════════════════════════════════════

def train_multitask_fast(
    model: nnx.Module,
    optimizer: nnx.Optimizer,
    train_batches: List,
    val_batches: Optional[List] = None,
    epochs: int = 100,
    save_every: int = 100,
    checkpoint_dir: Optional[str] = None,
    verbose: bool = True,
    print_every: int = 10,
    disable_saving: bool = False,
    loss_dir: Optional[str] = None,
    initial_history: Optional[Dict] = None,
    use_mse_loss: bool = False,
    trial: object = None,
    element_weight_array: Optional[jnp.ndarray] = None,
    augment_key: Optional[jnp.ndarray] = None,
    rotate_every: int = 0,
    start_epoch: int = 0,
    prune: bool = True,
    rotation_sampler: Callable = random_rotation_matrix,
    **kwargs,
) -> Tuple[Dict[str, List[float]], Optional[Dict[str, List[float]]]]:
    """Same contract as ``train_utils.train_multitask`` (augmentation is
    enabled with ``rotate_every > 0`` and ``augment_key``)."""
    has_plateau = isinstance(optimizer.tx, optax.GradientTransformationExtraArgs)

    t0 = time.perf_counter()
    if prune:
        train_batches = prune_batches(train_batches)
        val_batches = prune_batches(val_batches) if val_batches is not None else None
    train_batches = jax.device_put(train_batches)
    val_batches = jax.device_put(val_batches) if val_batches is not None else None
    if verbose:
        mb = sum(batch_nbytes(b) for b in train_batches) / 1e6
        print(f"Moved {len(train_batches)} train batches to device "
              f"({mb:.0f} MB) in {time.perf_counter() - t0:.1f}s")

    graphdef, state = nnx.split((model, optimizer))
    train_step, val_step = make_steps(graphdef, element_weight_array,
                                      use_mse_loss, has_plateau)
    augment = make_device_augment(rotation_sampler) if rotate_every > 0 else None

    if initial_history is None and start_epoch > 0:
        initial_history = _load_history(loss_dir, verbose)
    train_history, val_history, best_val_loss = _init_histories(
        initial_history, has_val=(val_batches is not None))
    best_state = None

    def sync_back():
        nnx.update((model, optimizer), state)

    if verbose:
        print(f"Training for {epochs - start_epoch} epochs "
              f"({len(train_batches)} batches/epoch)")
        print("=" * 72)

    for epoch in range(start_epoch, epochs):
        if augment is not None and epoch % rotate_every == 0:
            k, augment_key = jax.random.split(augment_key)
            train_batches = augment(train_batches, k)

        step_losses = []
        for batch in train_batches:
            state, losses = train_step(state, batch)
            step_losses.append(losses)
        tr = np.asarray(jnp.stack(step_losses)).mean(axis=0)  # one sync / epoch
        for i, k in enumerate(LOSS_KEYS):
            train_history[k].append(float(tr[i]))

        avg_val_total = None
        if val_batches is not None:
            vl = np.asarray(jnp.stack([val_step(state, b) for b in val_batches])).mean(axis=0)
            for i, k in enumerate(LOSS_KEYS):
                val_history[k].append(float(vl[i]))
            avg_val_total = val_history['total'][-1]
            if avg_val_total < best_val_loss:
                best_val_loss = avg_val_total
                sync_back()
                best_state = jax.tree_util.tree_map(lambda x: x.copy(), nnx.state(model))
            _optuna_report(trial, avg_val_total, epoch)

        need_sync = ((checkpoint_dir and not disable_saving and (epoch + 1) % save_every == 0)
                     or (verbose and ((epoch + 1) % print_every == 0 or epoch == start_epoch)))
        if need_sync:
            sync_back()
            cur_lr_scale = get_lr_scale(optimizer)

        if checkpoint_dir and not disable_saving and (epoch + 1) % save_every == 0:
            save_checkpoint(model, checkpoint_dir, filename=f"model_epoch{epoch + 1}")
            save_state_checkpoint(_state_to_numpy(nnx.state(optimizer)),
                                  checkpoint_dir, filename=f"optimizer_epoch{epoch + 1}")
            if best_state is not None:
                save_state_checkpoint(best_state, checkpoint_dir, filename="model_best_so_far")
            _save_history(train_history, val_history, best_val_loss, loss_dir, verbose,
                          lr_scale=cur_lr_scale)
            if verbose:
                print(f"  Checkpoint saved at epoch {epoch + 1}")

        if verbose and ((epoch + 1) % print_every == 0 or epoch == start_epoch):
            parts = [f"{k}={train_history[k][-1]:.4f}" for k in LOSS_KEYS]
            msg = f"Epoch {epoch + 1}/{epochs}: " + ", ".join(parts)
            if avg_val_total is not None:
                msg += f" | Val total {avg_val_total:.4f}"
            if cur_lr_scale < 1.0:
                msg += f" | LR scale {cur_lr_scale:.4f}"
            print(msg)

    sync_back()
    if not disable_saving:
        if val_history is not None and val_history['total'][-1] < best_val_loss:
            best_val_loss = val_history['total'][-1]
            best_state = jax.tree_util.tree_map(lambda x: x.copy(), nnx.state(model))
        _save_history(train_history, val_history, best_val_loss, loss_dir, verbose,
                      lr_scale=get_lr_scale(optimizer))
        if checkpoint_dir:
            save_checkpoint(model, checkpoint_dir, filename=f"model_epoch{epochs}")
            save_state_checkpoint(_state_to_numpy(nnx.state(optimizer)),
                                  checkpoint_dir, filename=f"optimizer_epoch{epochs}")
            if best_state is not None:
                save_state_checkpoint(best_state, checkpoint_dir, filename="model_best_so_far")
            if verbose:
                print("Saved final checkpoint")
    if verbose:
        print("=" * 72)
        print("Training complete")
    return train_history, val_history
