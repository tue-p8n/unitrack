"""
Tracker step over fixed-capacity tensors, exportable with :func:`torch.export.export`.

:class:`StaticTracker` advances the tracklets of one stream by one frame,
as :class:`~unitrack.tracker.Tracker` does for a cascade of
:class:`~unitrack.assignment.Associate` stages with per-pair gates,
hard-replaced detection fields, an optional
:class:`~unitrack.states.KalmanBBox` state, and a
:class:`~unitrack.lifecycle.StandardLifecycle`.
The tracklets live in tensors of a fixed number of slots,
and the detections of a frame are padded to a fixed number of rows,
so every input and output keeps its shape from frame to frame
and the step traces into a single graph without graph breaks.
The step is a pure function of the state it receives;
the caller keeps the state between frames.

The live tracklets occupy the first ``state["count"]`` slots,
in the order :class:`~unitrack.tracker.Tracker` keeps them:
surviving tracklets in their previous order,
followed by the tracklets spawned this frame in detection order.
Costs, gates, and the solver see the same pairs in the same order,
so both trackers return the same identifiers.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING

import torch

from unitrack.assignment import cost_limited_matching
from unitrack.data import TensorSpec
from unitrack.lifecycle import StandardLifecycle, TrackletStatus, standard_transitions
from unitrack.states.kalman import KalmanBBox, kalman_predict, kalman_update
from unitrack.states.kalman.bbox import _model_f, _model_h

if TYPE_CHECKING:
    from shape_extensions import IntTuple, IntVar

__all__ = ["StaticStage", "StaticTracker"]

TensorMap = Mapping[str, torch.Tensor]
CostFunction = Callable[[TensorMap, TensorMap], torch.Tensor]

# Columns that every tracklet carries, with the dtypes of
# :class:`~unitrack.data.Tracklets`.
_COLUMNS: dict[str, torch.dtype] = {
    "id": torch.int64,
    "status": torch.int8,
    "hits": torch.int32,
    "time_since_update": torch.int32,
    "age": torch.int32,
    "frame_started": torch.int32,
    "frame_last_seen": torch.int32,
}


@dataclasses.dataclass(frozen=True, slots=True)
class StaticStage:
    """
    One association stage of a :class:`StaticTracker`.

    Parameters
    ----------
    cost : callable
        Maps the tracklet fields ``(T, ...)`` and the detection fields
        ``(D, ...)`` to a ``(T, D)`` cost matrix. Rows of empty slots and
        padded detections are masked afterward and may hold any value.
    max_cost : float, optional
        Cost limit of :func:`~unitrack.assignment.cost_limited_matching`;
        pairs at or above it are never matched. Default ``inf``.

    """

    cost: CostFunction
    max_cost: float = math.inf


def _checked_solve[Bs: IntTuple, D: IntVar, K: IntVar](
    a: torch.Tensor[[*Bs, D, D]], b: torch.Tensor[[*Bs, D, K]]
) -> torch.Tensor[[*Bs, D, K]]:
    out = torch.linalg.solve(a, b)
    torch.ops.aten._assert_async.msg(
        torch.isfinite(out).all(),
        "KalmanUpdate: covariance solve produced non-finite values",
    )
    return out


def _rows(mask: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    """Broadcast a ``(N,)`` mask over the trailing dimensions of ``like``."""
    return mask.reshape(mask.shape + (1,) * (like.dim() - 1))


class StaticTracker(torch.nn.Module):
    """
    Fixed-capacity tracker step for one stream.

    Parameters
    ----------
    stages : sequence of StaticStage
        Association stages, applied in order to the tracklets and detections
        left unmatched by the earlier stages.
    fields : mapping of str to TensorSpec
        Detection fields that tracklets copy from their spawning and matched
        detections (:class:`~unitrack.states.Replace`).
    lifecycle : StandardLifecycle
        Status transitions and removal of tracklets.
    class_field : str, optional
        Field whose values must be equal for a pair to be matched
        (:class:`~unitrack.gates.ClassGate`).
    max_unseen : int, optional
        A pair is matched only if its tracklet was last matched at most this
        many frames before the current frame.
    kalman : KalmanBBox, optional
        Box Kalman state, with its mean in ``kalman.field`` and its covariance
        in ``kalman.cov_field``. Costs read the predicted mean.
    kalman_measurement : str, optional
        Detection field with the ``[x, y, a, h]`` measurement; defaults to
        ``kalman.field``.
    kalman_initial_covariance : float, optional
        Scale of the identity covariance of new tracklets.
    delta : float, optional
        Time step between frames of the Kalman process. Default ``1``.
    track_capacity : int, optional
        Number of tracklet slots.
    detection_capacity : int, optional
        Number of detection rows per frame.

    Notes
    -----
    Call :meth:`forward` only on frames with at least one detection:
    :class:`~unitrack.tracker.Tracker` callers that skip empty frames
    leave the state unchanged on them, and the frame index still advances.

    """

    _f: torch.Tensor
    _q: torch.Tensor
    _h: torch.Tensor
    _r: torch.Tensor

    def __init__(  # noqa: PLR0913
        self,
        stages: Sequence[StaticStage],
        fields: Mapping[str, TensorSpec],
        *,
        lifecycle: StandardLifecycle,
        class_field: str | None = None,
        max_unseen: int | None = None,
        kalman: KalmanBBox | None = None,
        kalman_measurement: str | None = None,
        kalman_initial_covariance: float = 1.0,
        delta: float = 1.0,
        track_capacity: int = 1024,
        detection_capacity: int = 128,
    ) -> None:
        super().__init__()
        shadowed = (set(_COLUMNS) | {"count", "next_id"}) & set(fields)
        if shadowed:
            msg = f"StaticTracker.fields shadow tracklet columns: {sorted(shadowed)}"
            raise ValueError(msg)
        if class_field is not None and class_field not in fields:
            msg = f"class_field {class_field!r} must be one of the fields"
            raise ValueError(msg)
        if track_capacity < 1 or detection_capacity < 1:
            msg = "track_capacity and detection_capacity must be positive"
            raise ValueError(msg)
        self.stages = tuple(stages)
        self.fields = dict(fields)
        self.lifecycle = lifecycle
        self.class_field = class_field
        self.max_unseen = max_unseen
        self.kalman = kalman
        self.track_capacity = track_capacity
        self.detection_capacity = detection_capacity
        self.kalman_initial_covariance = float(kalman_initial_covariance)
        if kalman is not None:
            self.kalman_measurement = kalman_measurement or kalman.field
            d = kalman.state_dim
            # The time step in single precision, as frame contexts store it.
            dt = torch.tensor(delta, dtype=torch.float32)
            f = _model_f(kalman.model, float(dt))
            q = torch.eye(d) * kalman.q * dt
            self.register_buffer("_f", f, persistent=False)
            self.register_buffer("_q", q, persistent=False)
            self.register_buffer("_h", _model_h(kalman.model), persistent=False)
            self.register_buffer("_r", torch.eye(4) * kalman.r, persistent=False)

    def initial_state(
        self, device: torch.types.Device = None
    ) -> dict[str, torch.Tensor]:
        """
        Return the state of a stream without tracklets.

        Parameters
        ----------
        device : torch.device, optional
            Device of the state tensors.

        Returns
        -------
        dict of str to torch.Tensor
            ``count`` (live tracklets) and ``next_id`` (first free
            identifier, ``1``) as int64 scalars, then one ``(T, ...)`` tensor
            per tracklet column, field, and Kalman entry.

        """
        t = self.track_capacity
        state: dict[str, torch.Tensor] = {
            "count": torch.zeros((), dtype=torch.int64, device=device),
            "next_id": torch.ones((), dtype=torch.int64, device=device),
        }
        for name, dtype in _COLUMNS.items():
            state[name] = torch.zeros(t, dtype=dtype, device=device)
        for name, spec in self.fields.items():
            state[name] = spec.empty(slots=t, device=device)
        if self.kalman is not None:
            d = self.kalman.state_dim
            state[self.kalman.field] = torch.zeros(t, d, device=device)
            state[self.kalman.cov_field] = (
                torch.eye(d, device=device).expand(t, d, d).contiguous()
            )
        return state

    def forward(
        self,
        state: dict[str, torch.Tensor],
        detections: dict[str, torch.Tensor],
        num_detections: torch.Tensor,
        frame: torch.Tensor,
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        """
        Advance the tracklets by one frame.

        Parameters
        ----------
        state : dict of str to torch.Tensor
            State after the previous frame, or :meth:`initial_state`.
        detections : dict of str to torch.Tensor
            ``(D, ...)`` detection fields, with valid rows first.
        num_detections : torch.Tensor
            int64 scalar: number of valid detection rows, at least one.
        frame : torch.Tensor
            int64 scalar: index of this frame.

        Returns
        -------
        state : dict of str to torch.Tensor
            State after this frame.
        track_ids : torch.Tensor
            ``(D,)`` int64 identifier of the tracklet of each detection,
            ``-1`` for padded rows.

        """
        t, d = self.track_capacity, self.detection_capacity
        device = state["count"].device
        slots = torch.arange(t, device=device)
        live = slots < state["count"]
        valid = torch.arange(d, device=device) < num_detections
        frame = frame.to(torch.int64)

        tracks = self._predict(state, live)
        match, spawn = self._associate(
            state, tracks, detections, live=live, valid=valid, frame=frame
        )
        matched = match >= 0
        updated = self._observe(tracks, detections, match)
        new_ids = state["next_id"] + torch.cumsum(spawn.to(torch.int64), 0) - 1
        merged = self._merge(
            state, updated, detections, spawn=spawn, new_ids=new_ids, frame=frame
        )

        # Lifecycle.
        status, hits, tsu, age, last_seen = standard_transitions(
            status=merged["status"],
            hits=merged["hits"],
            time_since_update=merged["time_since_update"],
            age=merged["age"],
            frame_last_seen=merged["frame_last_seen"],
            matched=torch.cat([matched, torch.zeros_like(spawn)]),
            frame_idx=frame,
            min_hits=self.lifecycle.min_hits,
            max_age=self.lifecycle.max_age,
            grace_period=self.lifecycle.grace_period,
            allow_reid=self.lifecycle.allow_reid,
        )
        merged |= {
            "status": status,
            "hits": hits,
            "time_since_update": tsu,
            "age": age,
            "frame_last_seen": last_seen,
        }
        keep = torch.cat([live, spawn]) & (status != int(TrackletStatus.Removed))
        count = keep.sum()
        torch.ops.aten._assert_async.msg(
            count <= t, "StaticTracker: more live tracklets than track_capacity"
        )

        # Compact the kept tracklets into the first slots, in order.
        order = torch.argsort((~keep).to(torch.int32), stable=True)[:t]
        occupied = slots < count
        empty = self.initial_state(device)
        out = {"count": count, "next_id": state["next_id"] + spawn.sum()}
        for name, value in merged.items():
            value = value.index_select(0, order)
            out[name] = torch.where(_rows(occupied, value), value, empty[name])

        # Identifier of each detection.
        target = torch.where(matched, match, d)
        track_ids = torch.full((d + 1,), -1, dtype=torch.int64, device=device)
        track_ids = track_ids.index_put((target,), state["id"])[:d]
        track_ids = torch.where(spawn, new_ids, track_ids)
        return out, track_ids

    def _predict(
        self, state: dict[str, torch.Tensor], live: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        """Return the tracklet fields after the Kalman predict step."""
        tracks = {name: state[name] for name in self.fields}
        if self.kalman is not None:
            mean_field, cov_field = self.kalman.field, self.kalman.cov_field
            mean, cov = kalman_predict(
                state[mean_field], state[cov_field], self._f, self._q
            )
            tracks[mean_field] = torch.where(_rows(live, mean), mean, state[mean_field])
            tracks[cov_field] = torch.where(_rows(live, cov), cov, state[cov_field])
        return tracks

    def _associate(  # noqa: PLR0913
        self,
        state: dict[str, torch.Tensor],
        tracks: dict[str, torch.Tensor],
        detections: dict[str, torch.Tensor],
        *,
        live: torch.Tensor,
        valid: torch.Tensor,
        frame: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Match detections to slots; return the matches and the unmatched rows."""
        rows = torch.arange(valid.shape[0], device=valid.device)
        gate = live[:, None] & valid[None, :]
        if self.class_field is not None:
            gate = gate & (
                tracks[self.class_field][:, None]
                == detections[self.class_field][None, :]
            )
        if self.max_unseen is not None:
            last = state["frame_last_seen"].to(torch.int64)
            gate = gate & (last >= frame - self.max_unseen)[:, None]
        match = torch.full_like(live, -1, dtype=torch.int64)
        free_tracks, free_detections = live, valid
        for stage in self.stages:
            allowed = gate & free_tracks[:, None] & free_detections[None, :]
            cost = torch.where(allowed, stage.cost(tracks, detections), math.inf)
            found = cost_limited_matching(cost, stage.max_cost).to(live.device)
            hit = found >= 0
            match = torch.where(hit, found, match)
            free_tracks = free_tracks & ~hit
            taken = (hit[:, None] & (found[:, None] == rows[None, :])).any(dim=0)
            free_detections = free_detections & ~taken
        return match, free_detections

    def _observe(
        self,
        tracks: dict[str, torch.Tensor],
        detections: dict[str, torch.Tensor],
        match: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Return the tracklet fields after the updates from their detections."""
        matched = match >= 0
        source = match.clamp(min=0)
        updated = {}
        for name in self.fields:
            value = detections[name].index_select(0, source)
            updated[name] = torch.where(_rows(matched, value), value, tracks[name])
        if self.kalman is not None:
            mean_field, cov_field = self.kalman.field, self.kalman.cov_field
            mean, cov = tracks[mean_field], tracks[cov_field]
            z = detections[self.kalman_measurement].index_select(0, source)
            new_mean, new_cov = kalman_update(
                mean, cov, z, self._h, self._r, solve=_checked_solve
            )
            updated[mean_field] = torch.where(_rows(matched, mean), new_mean, mean)
            updated[cov_field] = torch.where(_rows(matched, cov), new_cov, cov)
        return updated

    def _merge(  # noqa: PLR0913
        self,
        state: dict[str, torch.Tensor],
        updated: dict[str, torch.Tensor],
        detections: dict[str, torch.Tensor],
        *,
        spawn: torch.Tensor,
        new_ids: torch.Tensor,
        frame: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Return the slots followed by a new tracklet for every detection row."""
        d = spawn.shape[0]
        device = spawn.device

        def new(value: float, dtype: torch.dtype) -> torch.Tensor:
            return torch.full((d,), value, dtype=dtype, device=device)

        frames = frame.to(torch.int32).expand(d)
        appended = {
            "id": torch.where(spawn, new_ids, 0),
            "status": new(int(TrackletStatus.Tentative), torch.int8),
            "hits": new(1, torch.int32),
            "time_since_update": new(0, torch.int32),
            "age": new(0, torch.int32),
            "frame_started": frames,
            "frame_last_seen": frames,
        }
        merged = {name: torch.cat([state[name], appended[name]]) for name in _COLUMNS}
        for name in self.fields:
            merged[name] = torch.cat([updated[name], detections[name]])
        if self.kalman is not None:
            measurement = detections[self.kalman_measurement]
            dim = self.kalman.state_dim
            pad = measurement.new_zeros(d, dim - measurement.shape[-1])
            init_mean = torch.cat([measurement, pad], dim=-1)
            init_cov = torch.eye(dim, device=device) * self.kalman_initial_covariance
            mean_field, cov_field = self.kalman.field, self.kalman.cov_field
            merged[mean_field] = torch.cat([updated[mean_field], init_mean])
            merged[cov_field] = torch.cat(
                [updated[cov_field], init_cov.expand(d, dim, dim)]
            )
        return merged
