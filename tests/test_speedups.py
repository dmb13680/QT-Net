"""Equivalence tests for the performance changes (see docs/PERFORMANCE.md).

Every optimisation in this fork is meant to change *how* a result is computed,
never *what* is computed.  Each test therefore compares an optimised code path
against a straightforward reference implementation of the same quantity:

* ``gathered_linear``      vs. concatenate-then-``Linear``
* bucketed gyration tensor vs. direct ``compute_gyration_tensor``
* numpy ``row_to_complex`` vs. gyration tensors recomputed from positions
* ``SGNN_v2`` forward/backward with ``gathered_linear`` vs. with the naive
  concatenation (model-level check of all patched layers)
* ``prune_batches``        vs. the full batch
* ``train_multitask_fast`` vs. the original ``train_multitask`` loop

Run with:  ``pytest tests/test_speedups.py -q``
"""

from __future__ import annotations

import importlib.util
import os
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

# Load the shared helpers in tests/tests.py under a unique module name (the
# file is called ``tests.py``, which would clash with the ``tests`` folder).
# Importing it also puts ``src/`` on ``sys.path``.
_HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location(
    "qtnet_test_helpers", os.path.join(_HERE, "tests.py"))
helpers = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = helpers  # dataclasses need the module registered
_spec.loader.exec_module(helpers)

# The tests compare two orderings of the same float32 arithmetic.  On Ampere
# and newer NVIDIA GPUs XLA runs float32 matmuls in TF32 by default (~3 decimal
# digits), which would hide real differences behind rounding noise of ~1e-3.
# Full float32 precision makes the comparisons meaningful on every backend.
jax.config.update("jax_default_matmul_precision", "highest")

from qtnet.jax_models import layers_inference, scalar_layers  # noqa: E402
from qtnet.jax_models.augmentation import augment_batches_fast  # noqa: E402
from qtnet.jax_models.fast_train import (  # noqa: E402
    prune_batches,
    train_multitask_fast,
)
from qtnet.jax_models.layer_utils import gathered_linear  # noqa: E402
from qtnet.jax_models.models_inference import SGNN_v2  # noqa: E402
from qtnet.jax_models.representations import (  # noqa: E402
    _gyration_tensor_bucketed,
    compute_gyration_tensor,
    precompute_complexes,
    prepare_padded_batches,
)
from qtnet.jax_models.train_utils import (  # noqa: E402
    compute_multitask_loss,
    make_optimizer,
    train_multitask,
)

# QT-Net (SG-8-12) connectivity; the model itself is kept small for speed.
CUTOFF, MAX_NEIGHBORS = 8.0, 12
SMALL_MODEL = dict(num_node_scalars=16, num_edge_scalars=16, embedding_dim=16,
                   hidden_dim=24, geometric_filter_dim=16, num_layers=3,
                   cutoff=CUTOFF)
ELEMENT_TO_IDX = {el: i for i, el in enumerate(helpers.ALL_ELEMENTS)}


# ---------------------------------------------------------------------------
# Reference implementations and fixtures
# ---------------------------------------------------------------------------

def concat_then_linear(linear, parts):
    """Reference for ``gathered_linear``: gather, concatenate, then project."""
    x = jnp.concatenate(
        [f if idx is None else f[idx] for f, idx in parts], axis=-1)
    return linear(x)


def make_batches(n_molecules=24, batch_size=8, seed=0):
    """Synthetic AIMEl-schema molecules -> padded numpy batches."""
    df = helpers.make_synthetic_dataframe(n_molecules=n_molecules, seed=seed)
    complexes = precompute_complexes(
        df, ELEMENT_TO_IDX, cutoff=CUTOFF, max_neighbors=MAX_NEIGHBORS,
        max_dim=2, verbose=False)
    return prepare_padded_batches(
        complexes, df, helpers.TARGET_COLUMNS, batch_size=batch_size,
        verbose=False, as_numpy=True)


def model_loss(model, batch):
    preds = model(batch)
    total, _ = compute_multitask_loss(
        preds, batch.cochain_batches[0].y, preds['x_mask'])
    return total, preds


def loss_preds_and_grads(model, batch):
    """Total loss, predictions and flattened parameter gradients."""
    graphdef, params, rest = nnx.split(model, nnx.Param, ...)

    def f(p):
        return model_loss(nnx.merge(graphdef, p, rest), batch)

    (loss, preds), grads = jax.value_and_grad(f, has_aux=True)(params)
    flat = np.concatenate([np.ravel(g) for g in jax.tree_util.tree_leaves(grads)])
    return float(loss), preds, flat


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------

def test_gathered_linear_matches_concatenation():
    rng = np.random.default_rng(0)
    nodes = jnp.asarray(rng.normal(size=(30, 8)), jnp.float32)
    edges = jnp.asarray(rng.normal(size=(50, 6)), jnp.float32)
    per_msg = jnp.asarray(rng.normal(size=(400, 3)), jnp.float32)
    idx_r = jnp.asarray(rng.integers(0, 50, 400))
    idx_s = jnp.asarray(rng.integers(0, 50, 400))
    idx_n = jnp.asarray(rng.integers(0, 30, 400))
    linear = nnx.Linear(6 + 6 + 8 + 3, 12, rngs=nnx.Rngs(0))
    parts = [(edges, idx_r), (edges, idx_s), (nodes, idx_n), (per_msg, None)]

    np.testing.assert_allclose(gathered_linear(linear, parts),
                               concat_then_linear(linear, parts),
                               rtol=1e-5, atol=1e-5)


def test_gathered_linear_rejects_wrong_input_width():
    linear = nnx.Linear(10, 4, rngs=nnx.Rngs(0))
    with pytest.raises(AssertionError):
        gathered_linear(linear, [(jnp.ones((5, 6)), None)])


@pytest.mark.parametrize("n_edges", [1, 7, 64, 65, 300])
def test_bucketed_gyration_tensor_matches_direct_call(n_edges):
    r = np.random.default_rng(n_edges).normal(size=(n_edges, 3)).astype(np.float32)
    G, G_norm = _gyration_tensor_bucketed(r)
    G_ref, G_norm_ref = compute_gyration_tensor(jnp.asarray(r))

    assert isinstance(G, np.ndarray) and G.shape == (n_edges, 5)
    np.testing.assert_allclose(G, G_ref, rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(G_norm, G_norm_ref, rtol=1e-6, atol=1e-7)


def test_row_to_complex_builds_numpy_arrays_with_correct_geometry():
    cx, _ = helpers.make_minimal_complex(seed=3, n_atoms=10)
    helpers.assert_complex_invariants(cx)

    node, edge = cx.cochains[0], cx.cochains[1]
    for arr in (node.up_senders, edge.down_senders, edge.static['G']):
        assert isinstance(arr, np.ndarray), "precompute must not create jax arrays"

    # Gyration tensors and distances must match the edge vectors exactly.
    pos = np.asarray(node.static['pos'])
    atoms = edge.static['atoms']
    r_ij = pos[atoms[:, 1]] - pos[atoms[:, 0]]
    G_ref, G_norm_ref = compute_gyration_tensor(jnp.asarray(r_ij))
    np.testing.assert_allclose(edge.static['G'], G_ref, rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(edge.static['G_norm'], G_norm_ref, rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(edge.static['distance'],
                               np.linalg.norm(r_ij, axis=-1), rtol=1e-6)


# ---------------------------------------------------------------------------
# Model level
# ---------------------------------------------------------------------------

def test_sgnn_v2_matches_naive_concatenation(monkeypatch):
    """All layers patched with ``gathered_linear`` give the same predictions
    and gradients as the original concatenate-then-project formulation."""
    batch = jax.device_put(make_batches(n_molecules=8, batch_size=8)[0])
    model = SGNN_v2(num_species=4, rngs=nnx.Rngs(0), **SMALL_MODEL)

    loss_fast, preds_fast, grads_fast = loss_preds_and_grads(model, batch)
    monkeypatch.setattr(layers_inference, "gathered_linear", concat_then_linear)
    monkeypatch.setattr(scalar_layers, "gathered_linear", concat_then_linear)
    loss_ref, preds_ref, grads_ref = loss_preds_and_grads(model, batch)

    assert loss_fast == pytest.approx(loss_ref, rel=1e-5)
    for key in ('scalars', 'vectors', 'tensors'):
        np.testing.assert_allclose(preds_fast[key], preds_ref[key],
                                   rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(grads_fast, grads_ref, rtol=1e-3, atol=1e-5)


def test_pruned_batch_gives_identical_predictions():
    batch = make_batches(n_molecules=8, batch_size=8)[0]
    model = SGNN_v2(num_species=4, rngs=nnx.Rngs(0), **SMALL_MODEL)
    full = model(jax.device_put(batch))
    pruned = model(jax.device_put(prune_batches([batch])[0]))
    # Bit-identical on CPU. On GPU, segment_sum uses atomic adds whose order
    # is not fixed, so two identical calls can already differ by ~1e-7.
    for key in ('scalars', 'vectors', 'tensors'):
        np.testing.assert_allclose(full[key], pruned[key], rtol=1e-5, atol=1e-6)


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def _train(train_fn, epochs=3):
    # Fresh batches per run: augmentation rotates them in place.
    train = make_batches(n_molecules=24, batch_size=8, seed=1)
    val = make_batches(n_molecules=8, batch_size=8, seed=2)
    model = SGNN_v2(num_species=4, rngs=nnx.Rngs(42), **SMALL_MODEL)
    optimizer = nnx.Optimizer(model, make_optimizer(
        lr=3e-3, weight_decay=1e-4, plateau_accumulation_size=len(train)))
    history, val_history = train_fn(
        model=model, optimizer=optimizer, train_batches=train,
        val_batches=val, epochs=epochs, disable_saving=True, verbose=False,
        element_weight_array=jnp.array([0.5, 0.6, 1.6, 1.3], jnp.float32),
        augment_fn=augment_batches_fast, augment_key=jax.random.PRNGKey(7),
        rotate_every=1)
    return history, val_history


def test_fast_training_loop_matches_original_loop():
    hist_ref, val_ref = _train(train_multitask)
    hist_fast, val_fast = _train(train_multitask_fast)
    for key in hist_ref:
        np.testing.assert_allclose(hist_fast[key], hist_ref[key], rtol=1e-4,
                                   err_msg=f"train loss '{key}' differs")
        np.testing.assert_allclose(val_fast[key], val_ref[key], rtol=1e-4,
                                   err_msg=f"val loss '{key}' differs")
