r"""Helpers for downstream consumers of an assignment result."""

from __future__ import annotations

from typing import TYPE_CHECKING

from torch import Tensor

if TYPE_CHECKING:
    from shape_extensions import IntVar

__all__ = ["gather_total_cost"]


def gather_total_cost[N: IntVar, M: IntVar, K: IntVar](
    cost_matrix: Tensor[[N, M]], assignment: Tensor[[K, 2]]
) -> Tensor[[]]:
    """
    Sum the cost-matrix entries selected by a row-column assignment.

    Parameters
    ----------
    cost_matrix : torch.Tensor
        ``(N, M)`` cost matrix.
    assignment : torch.Tensor
        ``(K, 2)`` long tensor of ``(row, col)`` index pairs.

    Returns
    -------
    torch.Tensor
        Scalar tensor holding the sum of ``cost_matrix[r, c]`` over the
        assigned pairs.

    """
    return cost_matrix[assignment[:, 0], assignment[:, 1]].sum()
