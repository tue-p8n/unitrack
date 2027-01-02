"""Static and runtime verification of Pyrefly shaped tensors (PyTorch and NumPy)."""

from __future__ import annotations

from typing import assert_type

import numpy as np
import torch
from unitrack.assignment import (
    cost_limited_matching,
    gather_total_cost,
    hungarian_assignment,
    sinkhorn_log_plan,
)
from unitrack.benchmarks.hota.render import TrackRemap, render_pred_panoptic
from unitrack.costs import box_iou_distance, cosine_distance
from unitrack.lifecycle import standard_transitions
from unitrack.states.kalman import (
    kalman_predict,
    kalman_update,
)
from unitrack.states.kalman.project import (
    mahalanobis_d2,
    project_to_measurement,
    solve_psd,
)


def test_assignment_shapes() -> None:
    cost = torch.zeros((4, 6), dtype=torch.float32)

    log_plan = sinkhorn_log_plan(cost, epsilon=0.1, num_iter=5)
    assert_type(log_plan, "torch.Tensor[[4, 6]]")
    assert log_plan.shape == (4, 6)

    mapping = cost_limited_matching(cost, 1.0)
    assert_type(mapping, "torch.Tensor[[4]]")
    assert mapping.shape == (4,)

    matches, ur, uc = hungarian_assignment(cost)
    assert_type(matches, "torch.Tensor[[int, 2]]")
    assert_type(ur, "torch.Tensor[[int]]")
    assert_type(uc, "torch.Tensor[[int]]")
    assert matches.ndim == 2
    assert matches.shape[1] == 2

    fixed_pairs = torch.tensor([[0, 0], [1, 1], [2, 2]], dtype=torch.long)
    total = gather_total_cost(cost, fixed_pairs)
    assert_type(total, "torch.Tensor[[]]")
    assert total.ndim == 0


def test_cost_shapes() -> None:
    boxes_a = torch.tensor([[0.0, 0.0, 10.0, 10.0], [2.0, 2.0, 8.0, 8.0]])
    boxes_b = torch.tensor(
        [[0.0, 0.0, 10.0, 10.0], [1.0, 1.0, 9.0, 9.0], [5.0, 5.0, 6.0, 6.0]]
    )
    iou_cost = box_iou_distance(boxes_a, boxes_b)
    assert_type(iou_cost, "torch.Tensor[[2, 3]]")
    assert iou_cost.shape == (2, 3)

    emb_a = torch.randn((3, 8))
    emb_b = torch.randn((5, 8))
    cos_cost = cosine_distance(emb_a, emb_b)
    assert_type(cos_cost, "torch.Tensor[[3, 5]]")
    assert cos_cost.shape == (3, 5)

    emb_a_b = torch.randn((2, 3, 8))
    emb_b_b = torch.randn((2, 5, 8))
    cos_cost_b = cosine_distance(emb_a_b, emb_b_b)
    assert_type(cos_cost_b, "torch.Tensor[[2, 3, 5]]")
    assert cos_cost_b.shape == (2, 3, 5)


def test_kalman_shapes() -> None:
    mean = torch.zeros((3, 4))
    cov = torch.eye(4).unsqueeze(0).expand(3, 4, 4).clone()
    f = torch.eye(4)
    q = torch.eye(4) * 0.01
    h = torch.eye(2, 4)
    r = torch.eye(2) * 0.1
    z = torch.zeros((3, 2))

    pred_mean, pred_cov = kalman_predict(mean, cov, f, q)
    assert_type(pred_mean, "torch.Tensor[[3, 4]]")
    assert_type(pred_cov, "torch.Tensor[[3, 4, 4]]")
    assert pred_mean.shape == (3, 4)
    assert pred_cov.shape == (3, 4, 4)

    upd_mean, upd_cov = kalman_update(pred_mean, pred_cov, z, h, r)
    assert_type(upd_mean, "torch.Tensor[[3, 4]]")
    assert_type(upd_cov, "torch.Tensor[[3, 4, 4]]")
    assert upd_mean.shape == (3, 4)
    assert upd_cov.shape == (3, 4, 4)

    proj_mean, proj_cov = project_to_measurement(upd_mean, upd_cov, 2)
    assert_type(proj_mean, "torch.Tensor[[3, 2]]")
    assert_type(proj_cov, "torch.Tensor[[3, 2, 2]]")
    assert proj_mean.shape == (3, 2)
    assert proj_cov.shape == (3, 2, 2)

    rhs = torch.ones((3, 2, 1))
    sol = solve_psd(proj_cov, rhs, label="test")
    assert_type(sol, "torch.Tensor[[3, 2, 1]]")
    assert sol.shape == (3, 2, 1)

    det_pos = torch.zeros((5, 2))
    d2 = mahalanobis_d2(upd_mean, upd_cov, det_pos, label="test")
    assert_type(d2, "torch.Tensor[[3, 5]]")
    assert d2.shape == (3, 5)


def test_lifecycle_shapes() -> None:
    status = torch.zeros((4,), dtype=torch.int8)
    hits = torch.ones((4,), dtype=torch.int32)
    tsu = torch.zeros((4,), dtype=torch.int32)
    age = torch.ones((4,), dtype=torch.int32)
    fls = torch.zeros((4,), dtype=torch.int32)
    matched = torch.tensor([True, False, True, False])
    frame_idx = torch.tensor(1, dtype=torch.int64)

    out_s, out_h, out_tsu, out_age, out_fls = standard_transitions(
        status=status,
        hits=hits,
        time_since_update=tsu,
        age=age,
        frame_last_seen=fls,
        matched=matched,
        frame_idx=frame_idx,
        min_hits=2,
        max_age=3,
    )
    assert_type(out_s, "torch.Tensor[[4]]")
    assert_type(out_h, "torch.Tensor[[4]]")
    assert_type(out_tsu, "torch.Tensor[[4]]")
    assert_type(out_age, "torch.Tensor[[4]]")
    assert_type(out_fls, "torch.Tensor[[4]]")
    assert out_s.shape == (4,)


def test_numpy_panoptic_render_shapes() -> None:
    masks = torch.zeros((2, 8, 12), dtype=torch.bool)
    masks[0, :4, :6] = True
    categories = torch.tensor([11, 12], dtype=torch.int64)
    track_ids = torch.tensor([1, 2], dtype=torch.int64)

    pan = render_pred_panoptic(
        masks=masks,
        categories=categories,
        track_ids=track_ids,
        height=8,
        width=12,
        offset=1000,
        remap=TrackRemap(offset=1000),
    )
    assert_type(pan, "np.ndarray[[8, 12], np.dtype[np.int64]]")
    assert pan.shape == (8, 12)
    assert pan.dtype == np.int64
