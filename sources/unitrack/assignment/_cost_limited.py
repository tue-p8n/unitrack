"""
Cost-limited assignment that traces and exports with :func:`torch.export.export`.

A pair is *allowed* when its cost is finite and below the limit ``max_cost``.
:func:`cost_limited_matching` minimises the total cost of the matched pairs
plus ``max_cost / 2`` for every row and every column left unmatched,
the objective of solvers that pad the matrix with one dummy row per column
and one dummy column per row at cost ``max_cost / 2``.
Matching a pair instead of leaving both of its ends unmatched changes this
objective by its cost minus ``max_cost``, so only pairs below the limit are
matched, and one pair is given up for two others only when their combined
cost is below that pair's cost plus ``max_cost``.

The same optimum follows from the matrix itself: allowed pairs receive their
cost minus the limit, all other pairs zero, and the solver's pairs that are
not allowed are dropped. Without a limit (``max_cost`` infinite) the solver
returns, among all matchings of allowed pairs, one with the most pairs and,
among those, one with the lowest total cost; the limit is then replaced by a
bound beyond which one more pair always outweighs any difference in total
cost. Rows and columns without any allowed pair are removed before solving,
so they cannot change which of several pairs of equal cost is chosen.

The solve runs in double precision on the CPU with the Jonker-Volgenant
operators of ``torchmatch``, chosen by the size of the reduced matrix as
:func:`torchmatch.assignment.solve` does. Inside a traced graph the choice is
made with :func:`torch.cond`, so a graph exported once picks the same
operator as eager code for every matrix.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import torch
import torchmatch.assignment  # noqa: F401  (registers ``torch.ops.assignment``)

from ._base import Assignment

__all__ = ["CostLimited", "cost_limited_matching"]

# Matrices of at most this many cells use the scalar operator; larger square
# ones use the compact operator and the rest the dense one, as in
# :func:`torchmatch.assignment.solve`.
_SCALAR_MAX_CELLS = 64


def _sentinel_min(x: torch.Tensor, fallback: float) -> torch.Tensor:
    """Minimum of ``x``, or ``fallback`` when ``x`` is empty."""
    return torch.cat([x.flatten(), x.new_full((1,), fallback)]).amin()


def _sentinel_max(x: torch.Tensor, fallback: float) -> torch.Tensor:
    """Maximum of ``x``, or ``fallback`` when ``x`` is empty."""
    return torch.cat([x.flatten(), x.new_full((1,), fallback)]).amax()


def _branch(
    pred: torch.Tensor,
    true_fn: Callable[..., torch.Tensor],
    false_fn: Callable[..., torch.Tensor],
    operands: tuple[torch.Tensor, ...],
) -> torch.Tensor:
    """Run one of two functions: by :func:`torch.cond` when traced, directly else."""
    if torch.compiler.is_compiling() or torch.compiler.is_exporting():
        return torch.cond(pred, true_fn, false_fn, operands)
    return true_fn(*operands) if bool(pred) else false_fn(*operands)


def _solve_reduced(
    op: torch._ops.OpOverloadPacket,
    cost: torch.Tensor,
    allowed: torch.Tensor,
    max_cost: float,
) -> torch.Tensor:
    """
    Solve the allowed rows and columns of ``cost`` with ``op``.

    Returns the ``(N,)`` column matched to each row of ``cost``, ``-1`` where a
    row stays unmatched. The input and output shapes do not depend on the
    values, so this function can be a branch of :func:`torch.cond`.
    """
    rows = torch.nonzero(allowed.any(dim=1)).flatten()
    cols = torch.nonzero(allowed.any(dim=0)).flatten()
    sub_allowed = allowed.index_select(0, rows).index_select(1, cols)
    sub = cost.index_select(0, rows).index_select(1, cols)
    sub = torch.where(sub_allowed, sub, 0.0)
    k = torch.minimum(
        torch.tensor(sub.shape[0], dtype=cost.dtype),
        torch.tensor(sub.shape[1], dtype=cost.dtype),
    )
    # Shift allowed costs to [0, span]. A limit above k * span makes one more
    # pair save more than any difference in total cost between two matchings,
    # and every such limit has the same optimum; capping the limit there keeps
    # the reduced entries at the scale of the allowed costs.
    low = _sentinel_min(torch.where(sub_allowed, sub, math.inf), 0.0)
    span = _sentinel_max(torch.where(sub_allowed, sub, -math.inf), 0.0) - low
    limit = torch.minimum(max_cost - low, (k + 1) * span + 1.0)
    reduced = torch.where(sub_allowed, (sub - low) - limit, 0.0)
    # Every full rectangular matching has k pairs, so a uniform shift to
    # nonnegative entries leaves the optimum unchanged.
    reduced = reduced - _sentinel_min(reduced, 0.0)
    mapping = op(reduced)
    matched = mapping >= 0
    col = mapping.clamp(min=0)
    keep = matched & sub_allowed.gather(1, col[:, None]).squeeze(1)
    out = torch.full((cost.shape[0],), -1, dtype=torch.int64, device=cost.device)
    return out.index_put((rows,), torch.where(keep, cols[col], -1))


def cost_limited_matching(cost: torch.Tensor, max_cost: float) -> torch.Tensor:
    """
    Match the rows of ``cost`` to its columns with a cost limit.

    Parameters
    ----------
    cost : torch.Tensor
        ``(N, M)`` cost matrix. Infinite entries forbid a pair; NaN entries
        are treated as forbidden too.
    max_cost : float
        Cost limit: the cost of leaving one row and one column unmatched.
        Only pairs below it are matched. ``inf`` sets no limit.

    Returns
    -------
    torch.Tensor
        ``(N,)`` int64 tensor on the CPU with the column matched to each row,
        ``-1`` for rows left unmatched.

    Examples
    --------
    >>> cost = torch.tensor([[0.1, 0.9], [0.2, 0.3], [0.8, 0.7]])
    >>> cost_limited_matching(cost, 0.5)
    tensor([ 0,  1, -1])

    A strong pair is kept rather than traded for two weak ones:

    >>> cost_limited_matching(torch.tensor([[0.0, 0.49], [0.49, float("inf")]]), 0.5)
    tensor([ 0, -1])

    """
    if math.isnan(max_cost):
        msg = "max_cost is NaN"
        raise ValueError(msg)
    cost = cost.detach().to(device="cpu", dtype=torch.float64)
    allowed = torch.isfinite(cost) & (cost < max_cost)
    num_rows = allowed.any(dim=1).sum()
    num_cols = allowed.any(dim=0).sum()
    ops = torch.ops.assignment

    def scalar(c: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        return _solve_reduced(ops.jonker_scalar, c, a, max_cost)

    def compact(c: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        return _solve_reduced(ops.jonker_compact, c, a, max_cost)

    def dense(c: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        return _solve_reduced(ops.jonker_dense, c, a, max_cost)

    def none(c: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        del a
        return torch.full((c.shape[0],), -1, dtype=torch.int64, device=c.device)

    def large(c: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        return _branch(num_rows == num_cols, compact, dense, (c, a))

    def some(c: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        small = num_rows * num_cols <= _SCALAR_MAX_CELLS
        return _branch(small, scalar, large, (c, a))

    return _branch(num_rows > 0, some, none, (cost, allowed))


class CostLimited(Assignment):
    """
    Solver for :class:`~unitrack.assignment.Associate` with a cost limit.

    Solves with :func:`cost_limited_matching` at the limit ``threshold``:
    pairs at or above the limit are never matched, rows and columns without
    any allowed pair stay unmatched and do not affect the other matches, and
    the matches follow the cost-limited objective rather than a full
    assignment with thresholded pairs removed afterward.

    Examples
    --------
    >>> solver = CostLimited(threshold=0.5)
    >>> matches, rows, cols = solver(torch.tensor([[0.1, float("inf")], [0.9, 0.2]]))
    >>> matches
    tensor([[0, 0],
            [1, 1]])

    """

    def forward(
        self, cost_matrix: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if min(cost_matrix.shape) == 0:
            return self._no_match(cost_matrix)
        device = cost_matrix.device
        mapping = cost_limited_matching(cost_matrix, float(self.threshold))
        rows = torch.nonzero(mapping >= 0).flatten()
        cols = mapping[rows]
        col_used = torch.zeros(cost_matrix.shape[1], dtype=torch.bool)
        col_used[cols] = True
        return (
            torch.stack([rows, cols], dim=-1).to(device),
            torch.nonzero(mapping < 0).flatten().to(device),
            torch.nonzero(~col_used).flatten().to(device),
        )

    def _assign(
        self, cost_matrix: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.forward(cost_matrix)
