# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Fitting the Jacobian lens.

The lens reads out an early-layer residual ``h_l`` by linearly transporting it
into the final-layer basis with the average input-output Jacobian, then
decoding with the model's own unembedding::

    lens_l(h) = unembed( J_l @ h )

Estimator (:func:`jacobian_for_prompt`): for each output dimension, inject a
one-hot cotangent at *every valid target position at once* and backprop. The
gradient at source position ``p`` is then ``sum_{p' >= p} dh_final[p'] / dh_l[p]``,
the sum over later target positions; we take the mean over source positions
``p``. This is the reduction used in the paper. A per-position estimator
(``dh_final[p] / dh_l[p]`` averaged over ``p``) gives a slightly different
``J_l``; both work as a lens.

Cost: one forward pass and ``ceil(d_model / dim_batch)`` backward passes per
prompt. Shard across machines by running :func:`fit` on disjoint prompt
slices and merging with :meth:`jlens.lens.JacobianLens.merge`.

Source and target positions are *separate* arguments to the core estimator
(:func:`_jacobian_from_graph`). The text path passes the same mask for both,
reproducing the paper exactly; :mod:`jlens.multimodal` passes different ones
(image positions as sources, response positions as targets). Both paths run
the identical backward loop, so a bug in the estimator cannot show up in one
and not the other.
"""

from __future__ import annotations

import logging
import math
import os
import time
from collections.abc import Callable, Sequence
from typing import Any

import torch

from .hooks import ActivationRecorder
from .lens import JacobianLens
from .protocol import LensModel

logger = logging.getLogger(__name__)

#: Positions before this index are excluded from the Jacobian average; early
#: positions act as attention sinks and have atypical residual statistics.
SKIP_FIRST_N_POSITIONS = 16

#: Default number of prompts between checkpoint writes. The checkpoint holds
#: the full running sum (``len(source_layers) * d_model**2 * 4`` bytes, e.g.
#: 2.1 GB for a 32-layer 4096-wide model), so writing every prompt is an I/O
#: bottleneck on any real fit.
CHECKPOINT_EVERY = 100


def valid_position_mask(
    seq_len: int, *, skip_first: int = SKIP_FIRST_N_POSITIONS
) -> torch.Tensor:
    """Boolean mask over sequence positions to include in the Jacobian average.

    Early positions are dominated by attention-sink behaviour and the final
    position has no next-token target, so both are excluded.

    Args:
        seq_len: Length of the tokenized prompt.
        skip_first: Number of leading positions to exclude.

    Returns:
        Boolean tensor of shape ``[seq_len]``.

    Raises:
        ValueError: If ``skip_first`` is negative or the prompt is too short to
            leave any valid positions.
    """
    if skip_first < 0:
        raise ValueError(f"skip_first must be >= 0, got {skip_first}")
    mask = torch.zeros(seq_len, dtype=torch.bool)
    mask[skip_first : seq_len - 1] = True
    if mask.sum() == 0:
        raise ValueError(
            f"prompt too short: seq_len={seq_len}, need > {skip_first + 1} tokens"
        )
    return mask


def _check_layer_indices(
    source_layers: Sequence[int] | None, target_layer: int | None, n_layers: int
) -> tuple[list[int], int]:
    """Resolve None/negative layer indices, bounds-check, enforce source < target."""
    target = n_layers - 1 if target_layer is None else target_layer
    if target < 0:
        target += n_layers
    if not 0 <= target < n_layers:
        raise ValueError(
            f"target_layer={target_layer} out of range for {n_layers} layers"
        )
    if source_layers is None:
        return list(range(target)), target
    sources = sorted({l + n_layers if l < 0 else l for l in source_layers})
    if not sources or sources[0] < 0 or sources[-1] >= n_layers:
        raise ValueError(
            f"source_layers {sorted(source_layers)} out of range for {n_layers} layers"
        )
    if sources[-1] >= target:
        raise ValueError(
            f"source_layers must all be < target_layer={target}; got max={sources[-1]}"
        )
    return sources, target


def _jacobian_from_graph(
    *,
    source_activations: Sequence[torch.Tensor],
    target_activation: torch.Tensor,
    source_layers: Sequence[int],
    source_positions: torch.Tensor | dict[int, torch.Tensor],
    target_positions: torch.Tensor,
    d_model: int,
    dim_batch: int,
) -> dict[int, torch.Tensor]:
    """Run the backward loop against an already-built graph.

    This is the estimator itself, shared by the text and multimodal fitting
    paths. The caller is responsible for the forward pass, for recording the
    activations, and for choosing the two position sets.

    Batch element ``b`` carries a one-hot cotangent at output dimension
    ``dim_start + b``, placed at every position in ``target_positions``. The
    resulting gradient is averaged over ``source_positions`` to give
    ``dim_batch`` rows of each ``J_l``.

    Args:
        source_activations: Recorded residuals at each layer in
            ``source_layers``, in the same order, each ``[dim_batch, seq_len,
            d_model]`` and still attached to the graph.
        target_activation: Recorded residual at the target layer.
        source_layers: Layer indices, parallel to ``source_activations``.
        source_positions: Int64 indices of positions to average the gradient
            over (the ``h_l`` side of ``dh_final / dh_l``). Either one tensor
            shared by every layer, or ``{layer: positions}`` to use a different
            set per layer. Per-layer sets cost nothing: the source side never
            enters the backward, which is driven entirely by the cotangent at
            the *target* positions, and only shows up afterwards in the
            per-layer average below.
        target_positions: Int64 indices of positions to place cotangents at
            (the ``h_final`` side).
        d_model: Residual-stream width.
        dim_batch: Output dimensions per backward pass; must match the batch
            size of the recorded activations.

    Returns:
        ``{layer: Tensor[d_model, d_model]}``, fp32 on CPU.
    """
    if isinstance(source_positions, dict):
        missing = sorted(set(source_layers) - set(source_positions))
        if missing:
            raise ValueError(f"source_positions has no entry for layers {missing}")
        positions_per_layer = {l: source_positions[l] for l in source_layers}
    else:
        positions_per_layer = dict.fromkeys(source_layers, source_positions)
    for layer, positions in positions_per_layer.items():
        if not len(positions):
            raise ValueError(f"source_positions is empty for layer {layer}")
    if not len(target_positions):
        raise ValueError("target_positions is empty")

    jacobians = {
        layer: torch.zeros(d_model, d_model, dtype=torch.float32)
        for layer in source_layers
    }
    n_passes = math.ceil(d_model / dim_batch)

    device = target_activation.device
    target_positions = target_positions.to(device)
    batch_indices = torch.arange(dim_batch, device=device)
    cotangent = torch.zeros_like(target_activation)

    for pass_idx, dim_start in enumerate(range(0, d_model, dim_batch)):
        n_dims_this_pass = min(dim_batch, d_model - dim_start)
        # One-hot cotangent at dim (dim_start + b) for batch element b,
        # at every target position. Yields rows dim_start..+n of J_l.
        cotangent.zero_()
        cotangent[
            batch_indices[:n_dims_this_pass, None],
            target_positions[None, :],
            dim_start + batch_indices[:n_dims_this_pass, None],
        ] = 1.0
        grads = torch.autograd.grad(
            outputs=target_activation,
            inputs=list(source_activations),
            grad_outputs=cotangent,
            retain_graph=(pass_idx < n_passes - 1),
        )
        for layer, grad in zip(source_layers, grads, strict=True):
            # grad: [dim_batch, seq_len, d_model] on whatever device this
            # layer lives on; mean over the source positions -> dim_batch rows.
            positions_on_device = positions_per_layer[layer].to(
                grad.device, non_blocking=True
            )
            rows = grad[:n_dims_this_pass, positions_on_device, :].float().mean(dim=1)
            jacobians[layer][dim_start : dim_start + n_dims_this_pass, :] = rows.cpu()
        del grads
        if pass_idx % 100 == 0 or pass_idx == n_passes - 1:
            logger.debug(
                "    pass %d/%d (dims %d-%d)",
                pass_idx + 1,
                n_passes,
                dim_start,
                dim_start + n_dims_this_pass,
            )
    return jacobians


def jacobian_for_prompt(
    model: LensModel,
    prompt: str,
    source_layers: Sequence[int],
    *,
    target_layer: int | None = None,
    dim_batch: int = 8,
    max_seq_len: int = 128,
    skip_first: int = SKIP_FIRST_N_POSITIONS,
) -> tuple[dict[int, torch.Tensor], int, int]:
    """Compute the per-layer Jacobian estimator ``J_l`` for one prompt.

    Runs one forward pass on the prompt replicated ``dim_batch`` times along
    the batch axis, retains the graph, then runs ``ceil(d_model / dim_batch)``
    backward passes against it via :func:`_jacobian_from_graph`. The same
    position mask is used for sources and targets, as in the paper.

    Args:
        model: The model to compute Jacobians for.
        prompt: Input text.
        source_layers: Layer indices ``l`` to compute ``J_l`` at.
        target_layer: Layer to take gradients with respect to. Defaults to the
            final layer; negative indices count from the end. In some cases,
            targeting the penultimate layer can give a better-conditioned
            ``J_l``.
        dim_batch: Output dimensions computed per backward pass. Higher uses
            more GPU memory (the prompt is replicated this many times); total
            backward FLOPs are unchanged.
        max_seq_len: Truncate the prompt to this many tokens.
        skip_first: Leading positions to exclude; see :func:`valid_position_mask`.

    Returns:
        ``(jacobians, seq_len, n_valid_positions)``. ``jacobians`` maps each
        source layer to a ``[d_model, d_model]`` fp32 CPU tensor.
    """
    n_layers, d_model = model.n_layers, model.d_model
    source_layers, target_layer = _check_layer_indices(
        source_layers, target_layer, n_layers
    )

    input_ids = model.encode(prompt, max_length=max_seq_len)
    seq_len = input_ids.shape[1]
    position_mask = valid_position_mask(seq_len, skip_first=skip_first)
    n_valid_positions = int(position_mask.sum())

    with (
        ActivationRecorder(
            model.layers,
            at=[*source_layers, target_layer],
            start_graph_at=min(source_layers),
        ) as recorder,
        torch.enable_grad(),
    ):
        # One forward on the prompt replicated dim_batch times. The retained
        # graph is reused for every backward pass below.
        replicated_ids = input_ids.expand(dim_batch, -1)
        model.forward(replicated_ids)
        target_activation = recorder.activations[
            target_layer
        ]  # [dim_batch, seq_len, d_model]
        source_activations = [recorder.activations[layer] for layer in source_layers]

        valid_positions = position_mask.nonzero(as_tuple=True)[0].to(
            target_activation.device
        )
        jacobians = _jacobian_from_graph(
            source_activations=source_activations,
            target_activation=target_activation,
            source_layers=source_layers,
            source_positions=valid_positions,
            target_positions=valid_positions,
            d_model=d_model,
            dim_batch=dim_batch,
        )

    return jacobians, seq_len, n_valid_positions


def _atomic_save(obj: object, path: str) -> None:
    """``torch.save`` to a temp file then ``os.replace`` so a crash never
    leaves a half-written checkpoint."""
    tmp_path = f"{path}.tmp.{os.getpid()}"
    torch.save(obj, tmp_path)
    os.replace(tmp_path, path)


def _fit_loop(
    *,
    items: Sequence[Any],
    compute: Callable[[Any], tuple[dict[int, torch.Tensor], str]],
    source_layers: Sequence[int],
    d_model: int,
    checkpoint_state: dict[str, Any],
    checkpoint_path: str | None = None,
    checkpoint_every: int | None = CHECKPOINT_EVERY,
    resume: bool = True,
    snapshot_at: Sequence[int] | None = None,
    snapshot_dir: str | None = None,
    snapshot_prefix: str = "lens",
) -> JacobianLens:
    """Accumulate per-item Jacobians into a running mean, with checkpointing.

    Shared by :func:`fit` and :func:`jlens.multimodal.fit_multimodal`; the only
    difference between them is ``compute``.

    Args:
        items: Whatever ``compute`` consumes (prompts, or multimodal examples).
        compute: ``item -> (per_item_jacobians, detail)``. ``detail`` is a
            short string appended to the per-item log line. Raising
            ``ValueError`` skips the item.
        source_layers: Layers being fitted; keys of the accumulator.
        d_model: Residual-stream width.
        checkpoint_state: Fit settings stored in the checkpoint and validated
            on resume, so a checkpoint is never silently continued with
            different settings.
        checkpoint_path: If set, write a resumable checkpoint here.
        checkpoint_every: Items between checkpoint writes. ``None`` writes only
            at the end.
        resume: If ``True`` and ``checkpoint_path`` exists, resume from it.
        snapshot_at: Item counts at which to write an intermediate lens. Since
            the estimator is a running mean, a lens at ``n`` *is* the mean of
            the first ``n`` items -- so one fit yields a whole corpus-size
            scaling curve at no extra cost. Alongside each snapshot, two
            further lenses are written from the even- and odd-indexed items
            seen so far: they are disjoint shards of ``n/2``, which give the
            sampling floor at that corpus size. Without a floor, a scaling
            curve cannot say whether it has flattened or is merely noisy.
        snapshot_dir: Directory for snapshots. Required with ``snapshot_at``.
        snapshot_prefix: Base name for snapshot files.

    Returns:
        The fitted :class:`JacobianLens`.
    """
    if snapshot_at and snapshot_dir is None:
        raise ValueError("snapshot_at requires snapshot_dir")
    snapshot_targets = sorted(set(snapshot_at or ()))

    jacobian_sum: dict[int, torch.Tensor]
    n_done: int
    next_idx: int
    if resume and checkpoint_path is not None and os.path.exists(checkpoint_path):
        state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        for key, expected in checkpoint_state.items():
            if key in state and state[key] != expected:
                raise ValueError(
                    f"checkpoint at {checkpoint_path} was fitted with {key}="
                    f"{state[key]!r}, not {expected!r}; pass resume=False to discard it"
                )
        jacobian_sum, n_done, next_idx = (
            state["jacobian_sum"],
            state["n_done"],
            state["next_idx"],
        )
        logger.info(
            "  resuming from checkpoint: %d/%d items processed", next_idx, len(items)
        )
    else:
        jacobian_sum = {
            layer: torch.zeros(d_model, d_model, dtype=torch.float32)
            for layer in source_layers
        }
        n_done = 0
        next_idx = 0

    # Parallel even/odd accumulators, allocated only when snapshots are asked
    # for so the ordinary fit path keeps its memory profile and its arithmetic
    # untouched.
    half_sums: list[dict[int, torch.Tensor]] = []
    half_counts = [0, 0]
    if snapshot_targets:
        half_sums = [
            {
                layer: torch.zeros(d_model, d_model, dtype=torch.float32)
                for layer in source_layers
            }
            for _ in range(2)
        ]

    def write_snapshot(n: int) -> None:
        assert snapshot_dir is not None
        os.makedirs(snapshot_dir, exist_ok=True)
        JacobianLens(
            jacobians={l: jacobian_sum[l] / n_done for l in source_layers},
            n_prompts=n_done,
            d_model=d_model,
        ).save(os.path.join(snapshot_dir, f"{snapshot_prefix}_n{n}.pt"))
        for half, (sums, count) in enumerate(zip(half_sums, half_counts, strict=True)):
            if count == 0:
                continue
            JacobianLens(
                jacobians={l: sums[l] / count for l in source_layers},
                n_prompts=count,
                d_model=d_model,
            ).save(
                os.path.join(
                    snapshot_dir, f"{snapshot_prefix}_n{n}_half{'AB'[half]}.pt"
                )
            )
        logger.info(
            "  snapshot at n=%d (halves %d/%d) -> %s",
            n,
            half_counts[0],
            half_counts[1],
            snapshot_dir,
        )

    def write_checkpoint() -> None:
        if checkpoint_path is not None:
            _atomic_save(
                {
                    "jacobian_sum": jacobian_sum,
                    "n_done": n_done,
                    "next_idx": next_idx,
                    **checkpoint_state,
                },
                checkpoint_path,
            )

    sqrt_d = math.sqrt(d_model)
    for item_idx, item in enumerate(items):
        if item_idx < next_idx:
            continue
        start_time = time.perf_counter()
        try:
            per_item_J, detail = compute(item)
        except ValueError as exc:
            logger.warning("  skipping item %d: %s", item_idx, exc)
            next_idx = item_idx + 1
            continue

        # Per-item diagnostics, max over source layers: the item's own
        # Jacobian norm flags heavy-tailed outliers, and the relative shift
        # in the running mean tracks convergence (falls ~1/n once settled).
        item_norm = max(per_item_J[l].norm().item() for l in source_layers) / sqrt_d
        if n_done > 0:
            mean_rel_change = max(
                (
                    (per_item_J[l] - jacobian_sum[l] / n_done).norm()
                    / ((n_done + 1) * (jacobian_sum[l] / n_done).norm())
                ).item()
                for l in source_layers
            )
        else:
            mean_rel_change = float("nan")

        for layer in source_layers:
            jacobian_sum[layer] += per_item_J[layer]
        if half_sums:
            half = n_done % 2
            for layer in source_layers:
                half_sums[half][layer] += per_item_J[layer]
            half_counts[half] += 1
        n_done += 1
        next_idx = item_idx + 1

        logger.info(
            "  item %d/%d  %s  %.0fs  max||J||/sqrt(d)=%.3f  max_d_mean=%.2e",
            item_idx + 1,
            len(items),
            detail,
            time.perf_counter() - start_time,
            item_norm,
            mean_rel_change,
        )
        if n_done in snapshot_targets:
            write_snapshot(n_done)
        if checkpoint_every is not None and next_idx % checkpoint_every == 0:
            write_checkpoint()

    write_checkpoint()
    if n_done == 0:
        raise ValueError("no items were usable to fit on")
    jacobian_mean = {layer: jacobian_sum[layer] / n_done for layer in source_layers}
    logger.info("fit: done, %d items", n_done)
    return JacobianLens(jacobians=jacobian_mean, n_prompts=n_done, d_model=d_model)


def fit(
    model: LensModel,
    prompts: Sequence[str],
    *,
    source_layers: Sequence[int] | None = None,
    target_layer: int | None = None,
    dim_batch: int = 8,
    max_seq_len: int = 128,
    skip_first: int = SKIP_FIRST_N_POSITIONS,
    checkpoint_path: str | None = None,
    checkpoint_every: int | None = CHECKPOINT_EVERY,
    resume: bool = True,
    snapshot_at: Sequence[int] | None = None,
    snapshot_dir: str | None = None,
    snapshot_prefix: str = "lens",
) -> JacobianLens:
    """Fit ``J_l`` over a list of prompts and return a :class:`JacobianLens`.

    Per-prompt Jacobians from :func:`jacobian_for_prompt` are accumulated as a
    running mean. If ``checkpoint_path`` is set, the running sum is written
    every ``checkpoint_every`` prompts (atomic) and resumed from on restart.

    Args:
        model: The model to fit on.
        prompts: Text prompts to average over. See the README for guidance on
            corpus size and distribution.
        source_layers: Layers to fit at. Defaults to every layer below
            ``target_layer``; negative indices count from the end.
        target_layer: See :func:`jacobian_for_prompt`. Defaults to the final
            layer; negative indices count from the end.
        dim_batch: See :func:`jacobian_for_prompt`.
        max_seq_len: Truncate each prompt to this many tokens.
        skip_first: See :func:`jacobian_for_prompt`.
        checkpoint_path: If set, write a resumable checkpoint here.
        checkpoint_every: Write the checkpoint every N prompts (default
            :data:`CHECKPOINT_EVERY`). ``None`` skips per-iteration writes and
            saves once at the end; the checkpoint can be large
            (``len(source_layers) * d_model**2 * 4`` bytes).
        resume: If ``True`` and ``checkpoint_path`` exists, resume from it.

    Returns:
        The fitted :class:`JacobianLens`.
    """
    n_layers, d_model = model.n_layers, model.d_model
    source_layers, target_layer = _check_layer_indices(
        source_layers, target_layer, n_layers
    )

    logger.info(
        "fit: n_layers=%d d_model=%d, fitting %d source layers "
        "(target=L%d) on %d prompts",
        n_layers,
        d_model,
        len(source_layers),
        target_layer,
        len(prompts),
    )

    def compute(prompt: str) -> tuple[dict[int, torch.Tensor], str]:
        per_prompt_J, seq_len, n_valid = jacobian_for_prompt(
            model,
            prompt,
            source_layers,
            target_layer=target_layer,
            dim_batch=dim_batch,
            max_seq_len=max_seq_len,
            skip_first=skip_first,
        )
        return per_prompt_J, f"seq_len={seq_len} n_valid={n_valid}"

    return _fit_loop(
        items=prompts,
        compute=compute,
        source_layers=source_layers,
        d_model=d_model,
        checkpoint_state={
            "source_layers": source_layers,
            "target_layer": target_layer,
            "skip_first": skip_first,
        },
        checkpoint_path=checkpoint_path,
        checkpoint_every=checkpoint_every,
        resume=resume,
        snapshot_at=snapshot_at,
        snapshot_dir=snapshot_dir,
        snapshot_prefix=snapshot_prefix,
    )
