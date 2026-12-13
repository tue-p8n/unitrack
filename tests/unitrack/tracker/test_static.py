"""StaticTracker returns the identifiers of the equivalent Tracker pipeline."""

from __future__ import annotations

import dataclasses
import math

import pytest
import torch
import unitrack
from unitrack.assignment import Associate, CostLimited, cost_limited_matching
from unitrack.costs import BoxIoU, Cosine, box_iou_distance, cosine_distance
from unitrack.data import Detections, FrameContext, Gate, TensorSpec, Tracklets
from unitrack.gates import ClassGate
from unitrack.lifecycle import IncludeAll, StandardLifecycle
from unitrack.pipeline import Gated, Pipe, Sequential
from unitrack.states import FromDetectionField, Identity, Replace, State
from unitrack.states.kalman import KalmanBBox
from unitrack.tracker import StaticStage, StaticTracker

KERNEL, BOX, CATEGORY, KBOX = "kernel", "box", "category", "kbox"
CHANNELS = 6


@dataclasses.dataclass(frozen=True, slots=True)
class _Recent:
    max_unseen: int

    def __call__(
        self, cs: Tracklets, ds: Detections, ctx: FrameContext
    ) -> Gate.PerPair:
        last = cs.frame_last_seen.to(torch.int64)
        recent = last >= ctx.frame_idx.to(torch.int64) - self.max_unseen
        return Gate.PerPair(mask=recent[:, None].expand(-1, ds.batch_size[0]))


def _xyah_box(xyah: torch.Tensor) -> torch.Tensor:
    x, y, a, h = xyah[:, :4].float().unbind(-1)
    w = a * h
    return torch.stack([x - w / 2, y - h / 2, x + w / 2, y + h / 2], dim=-1)


def _predicted_box_distance(tracks, detections) -> torch.Tensor:
    return box_iou_distance(_xyah_box(tracks[KBOX]), detections[BOX])


@dataclasses.dataclass(frozen=True, slots=True)
class _PredictedBoxCost:
    def __call__(self, cs: Tracklets, ds: Detections, ctx: FrameContext):
        from unitrack.data import CostExpression

        del ctx
        return CostExpression.from_matrix(
            _predicted_box_distance({KBOX: cs.get(KBOX)}, {BOX: ds.get(BOX)})
        )


def _replaced(field: str, shape: tuple[int, ...], dtype: torch.dtype) -> State:
    return State(
        schema=TensorSpec(shape=shape, dtype=dtype),
        process=Identity(field),
        observation=Replace(field),
        init=FromDetectionField(field),
    )


FIELDS = {
    KERNEL: TensorSpec(shape=(CHANNELS,), dtype=torch.float32),
    BOX: TensorSpec(shape=(4,), dtype=torch.float32),
    CATEGORY: TensorSpec(shape=(), dtype=torch.int64),
}
KALMAN = KalmanBBox(field=KBOX, q=100.0, r=10.0, model="deepsort")

# (stage kinds and limits, uses the Kalman state)
SETTINGS = {
    "kernels-then-boxes": ([("kernel", 0.2), ("box", 0.5)], False),
    "kernels-then-kalman-boxes": ([("kernel", 0.2), ("kalman", 0.3)], True),
    "boxes-without-limit": ([("box", math.inf)], False),
}


def _reference(stages, max_unseen: int, kalman: bool) -> unitrack.MultiStream:
    # ``row`` records which detection each tracklet came from.
    costs = {
        "kernel": Cosine(KERNEL),
        "box": BoxIoU(BOX),
        "kalman": _PredictedBoxCost(),
    }
    children = [
        Gated(
            gate=Sequential[Gate]([ClassGate(CATEGORY), _Recent(max_unseen)]),
            then=Pipe(cost=costs[kind], assoc=Associate(CostLimited(threshold=limit))),
        )
        for kind, limit in stages
    ]
    root = children[0] if len(children) == 1 else Sequential(children)
    states = {
        name: _replaced(name, spec.shape, spec.dtype) for name, spec in FIELDS.items()
    }
    states["row"] = _replaced("row", (), torch.int64)
    if kalman:
        states |= KALMAN.state_entries(init_cov_scale=1000.0)
    tracker = unitrack.Tracker(
        root=root,
        states=states,
        lifecycle=StandardLifecycle(min_hits=1, max_age=max_unseen),
        visibility=IncludeAll(),
    )
    return unitrack.MultiStream(tracker)


def _static(stages, max_unseen: int, kalman: bool, capacity: int) -> StaticTracker:
    costs = {
        "kernel": lambda t, d: cosine_distance(t[KERNEL], d[KERNEL]),
        "box": lambda t, d: box_iou_distance(t[BOX], d[BOX]),
        "kalman": _predicted_box_distance,
    }
    return StaticTracker(
        [StaticStage(costs[kind], limit) for kind, limit in stages],
        FIELDS,
        lifecycle=StandardLifecycle(min_hits=1, max_age=max_unseen),
        class_field=CATEGORY,
        max_unseen=max_unseen,
        kalman=KALMAN if kalman else None,
        kalman_initial_covariance=1000.0,
        track_capacity=64,
        detection_capacity=capacity,
    )


def _xyah(box: torch.Tensor) -> torch.Tensor:
    w, h = box[:, 2] - box[:, 0], box[:, 3] - box[:, 1]
    return torch.stack(
        [box[:, 0] + w / 2, box[:, 1] + h / 2, w / h.clamp(min=1), h], dim=-1
    )


def _sequence(seed: int, frames: int = 30, objects: int = 8, grid: float = 0.0):
    """Moving objects that appear, vanish, and change kernels; some frames empty."""
    g = torch.Generator().manual_seed(seed)
    start = torch.rand(objects, 2, generator=g) * 200
    size = 10 + torch.rand(objects, 2, generator=g) * 30
    velocity = torch.randn(objects, 2, generator=g) * 6
    kernel = torch.randn(objects, CHANNELS, generator=g)
    category = torch.randint(0, 2, (objects,), generator=g)
    for t in range(frames):
        present = torch.rand(objects, generator=g) < 0.75
        if t % 9 == 4:
            present[:] = False
        idx = torch.nonzero(present).flatten()
        idx = idx[torch.randperm(idx.numel(), generator=g)]
        corner = start[idx] + velocity[idx] * t
        box = torch.cat([corner, corner + size[idx]], dim=-1)
        if grid:
            box = (box / grid).round() * grid
        noise = torch.randn(idx.numel(), CHANNELS, generator=g) * 0.3
        swap = torch.rand(idx.numel(), generator=g) < 0.1
        k = torch.where(swap[:, None], torch.randn_like(noise), kernel[idx] + noise)
        yield {KERNEL: k, BOX: box, CATEGORY: category[idx], KBOX: _xyah(box)}


def _pad(detections: dict[str, torch.Tensor], capacity: int) -> dict[str, torch.Tensor]:
    out = {}
    for name, value in detections.items():
        pad = value.new_zeros((capacity - value.shape[0], *value.shape[1:]))
        out[name] = torch.cat([value, pad])
    return out


def _reference_ids(stream: unitrack.MultiStream, frame: int, det) -> list[int]:
    n = det[KERNEL].shape[0]
    ds = Detections(index=torch.arange(n), batch_size=[n], **det, row=torch.arange(n))
    result = stream.step(0, ds, FrameContext.make(frame, stream_key=0))
    snap = result.snapshot
    current = snap.frame_last_seen.to(torch.int64) == frame
    ids = torch.empty(n, dtype=torch.int64)
    ids[snap.get("row")[current]] = snap.id[current]
    return ids.tolist()


def _run_both(setting: str, seed: int, grid: float = 0.0, max_unseen: int = 2):
    stages, kalman = SETTINGS[setting]
    capacity = 12
    reference = _reference(stages, max_unseen, kalman)
    static = _static(stages, max_unseen, kalman, capacity)
    state = static.initial_state()
    for frame, det in enumerate(_sequence(seed, grid=grid)):
        n = det[KERNEL].shape[0]
        if n == 0:
            continue
        expected = _reference_ids(reference, frame, det)
        state, ids = static(
            state, _pad(det, capacity), torch.tensor(n), torch.tensor(frame)
        )
        assert ids[:n].tolist() == expected, (setting, seed, frame)
        assert (ids[n:] == -1).all()
        yield state


@pytest.mark.parametrize("setting", list(SETTINGS))
@pytest.mark.parametrize("seed", range(6))
def test_static_tracker_matches_the_tracker_pipeline(setting, seed):
    for _ in _run_both(setting, seed):
        pass


@pytest.mark.parametrize("setting", list(SETTINGS))
def test_static_tracker_matches_with_ties(setting):
    # Boxes on a coarse grid give many pairs of equal cost.
    for seed in range(4):
        for _ in _run_both(setting, seed, grid=8.0, max_unseen=1):
            pass


def test_static_tracker_keeps_the_kalman_state():
    stages, _ = SETTINGS["kernels-then-kalman-boxes"]
    reference = _reference(stages, 2, kalman=True)
    static = _static(stages, 2, kalman=True, capacity=12)
    state = static.initial_state()
    for frame, det in enumerate(_sequence(3)):
        n = det[KERNEL].shape[0]
        if n == 0:
            continue
        ds = Detections(
            index=torch.arange(n), batch_size=[n], **det, row=torch.arange(n)
        )
        snap = reference.step(0, ds, FrameContext.make(frame, stream_key=0)).snapshot
        state, _ = static(state, _pad(det, 12), torch.tensor(n), torch.tensor(frame))
        count = int(state["count"])
        assert count == snap.batch_size[0]
        assert torch.equal(state["id"][:count], snap.id)
        assert torch.equal(state[KBOX][:count], snap.get(KBOX))
        assert torch.equal(state[f"{KBOX}_cov"][:count], snap.get(f"{KBOX}_cov"))


@pytest.mark.timeout(600)
def test_static_tracker_exports_and_matches_eager():
    stages, kalman = SETTINGS["kernels-then-kalman-boxes"]
    capacity = 12
    static = _static(stages, 2, kalman, capacity).eval()
    example = _pad(next(_sequence(0)), capacity)
    exported = torch.export.export(
        static, (static.initial_state(), example, torch.tensor(3), torch.tensor(0))
    ).module()
    eager_state = graph_state = static.initial_state()
    for frame, det in enumerate(_sequence(5)):
        n = det[KERNEL].shape[0]
        if n == 0:
            continue
        args = (_pad(det, capacity), torch.tensor(n), torch.tensor(frame))
        eager_state, eager_ids = static(eager_state, *args)
        graph_state, graph_ids = exported(graph_state, *args)
        assert torch.equal(eager_ids, graph_ids), frame
        for name, value in eager_state.items():
            assert torch.equal(value, graph_state[name]), (frame, name)


@pytest.mark.timeout(300)
def test_cost_limited_matching_exports():
    class Solve(torch.nn.Module):
        def forward(self, cost):
            return cost_limited_matching(cost, 0.5)

    rows = torch.export.Dim("rows", min=2, max=64)
    cols = torch.export.Dim("cols", min=2, max=64)
    exported = torch.export.export(
        Solve(), (torch.rand(5, 7),), dynamic_shapes=({0: rows, 1: cols},)
    ).module()
    g = torch.Generator().manual_seed(0)
    solver = CostLimited(threshold=0.5)
    for _ in range(200):
        n, m = torch.randint(2, 20, (2,), generator=g).tolist()
        cost = (torch.randint(0, 10, (n, m), generator=g) / 10.0).float()
        cost[torch.rand(n, m, generator=g) < 0.4] = math.inf
        mapping = exported(cost)
        assert torch.equal(mapping, cost_limited_matching(cost, 0.5))
        pairs = [[i, j] for i, j in enumerate(mapping.tolist()) if j >= 0]
        assert pairs == solver(cost)[0].tolist()
    assert (exported(torch.full((3, 4), math.inf)) == -1).all()


def test_static_tracker_rejects_overflow():
    static = _static([("box", 0.5)], 1, False, 12)
    static.track_capacity = 4
    det = _pad(
        {
            KERNEL: torch.randn(6, CHANNELS),
            BOX: torch.arange(24.0).reshape(6, 4) * 50,
            CATEGORY: torch.zeros(6, dtype=torch.int64),
        },
        12,
    )
    with pytest.raises(RuntimeError, match="track_capacity"):
        static(static.initial_state(), det, torch.tensor(6), torch.tensor(0))
