"""GPU e-means implemented with PyTorch/CuBLAS.

This is the GPU companion to the Rust CPU implementation. Training state,
EMA updates, revival and closing remain in the same numerical representation
as the reference whenever possible. Only the nearest-centroid search uses
BF16 by default, matching the CUDA default in the FAIR implementation.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import torch


ALPHA_MIN_FACTOR = 0.1
CHECK_UNUSED_EVERY = 5
INIT_USAGE = 2.0**-16
REMOVAL_THRESHOLD = 0.3
SPLIT_GAIN = 2.0 / math.pi


def _round_power_of_two(value: float) -> int:
    if value <= 1:
        return 1
    low = 2 ** int(math.floor(math.log2(value)))
    high = 2 * low
    return low if value / low < high / value else high


def _epoch_rows(n: int, nepochs: float) -> list[int]:
    whole = math.floor(nepochs)
    remainder = round((nepochs - whole) * n)
    if whole == 0:
        return [remainder]
    return [n] * (whole - 1) + ([remainder] if remainder else []) + [n]


def _epoch_seed(seed: int, epoch: int) -> int:
    value = (seed * 1_000_003 + epoch) % 2**32
    if value == seed % 2**32:
        value = (value + 0x9E3779B9) % 2**32
    return value


def _scheduled_alpha(alpha0: float, step: int, total_steps: int) -> float:
    fraction = min(step, total_steps) / max(1, total_steps)
    cosine = 0.5 * (1.0 + math.cos(math.pi * fraction))
    return alpha0 * (ALPHA_MIN_FACTOR + (1.0 - ALPHA_MIN_FACTOR) * cosine)


def _normalize_rows_(x: torch.Tensor) -> torch.Tensor:
    maximum = x.abs().amax(dim=1, keepdim=True)
    x.div_(maximum.clamp_min(torch.finfo(x.dtype).tiny))
    norm = torch.linalg.vector_norm(x, dim=1, keepdim=True)
    x.div_(norm.clamp_min(torch.finfo(x.dtype).tiny))
    return x


@dataclass
class GPUResult:
    centroids: torch.Tensor
    labels: torch.Tensor
    objective_history: list[float]
    iteration_stats: list[dict]
    recipe: dict
    n_splits: int
    elapsed: float


class GPUEMeans:
    """Euclidean or spherical e-means on one CUDA device."""

    def __init__(
        self,
        d: int,
        k: int,
        *,
        nepochs: float = 5,
        batch_law: str = "auto",
        batch_size: int | None = None,
        alpha0: float | None = None,
        seed: int = 1234,
        spherical: bool = False,
        revival: str = "auto",
        closing_handover: bool = True,
        capture_assignments: bool = True,
        max_points_per_centroid: int | None = None,
        dtype: str = "auto",
        assignment_chunk_size: int | None = None,
        centroid_chunk_size: int = 4096,
        device: str | int | torch.device | None = None,
    ):
        if d <= 0 or k <= 0:
            raise ValueError("d and k must be positive")
        if nepochs <= 0:
            raise ValueError("nepochs must be positive")
        if revival not in ("auto", "off") and not revival.startswith("mass:"):
            raise ValueError("revival must be auto, off, or mass:<fraction>")
        self.d, self.k = int(d), int(k)
        self.nepochs = float(nepochs)
        self.batch_law = batch_law
        self.batch_size = batch_size
        self.alpha0 = alpha0
        self.seed = int(seed)
        self.spherical = bool(spherical)
        self.revival = revival
        self.closing_handover = bool(closing_handover)
        self.capture_assignments = bool(capture_assignments)
        self.max_points_per_centroid = max_points_per_centroid
        self.dtype_name = dtype
        self.assignment_chunk_size = assignment_chunk_size
        self.centroid_chunk_size = centroid_chunk_size
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.centroids: torch.Tensor | None = None
        self.recipe: dict | None = None
        if self.assignment_chunk_size is None:
            width = max(self.d, min(self.k, self.centroid_chunk_size))
            self.assignment_chunk_size = min(2**20, max(8192, 2**26 // width))

    def _resolve_recipe(self, n: int) -> dict:
        law = self.batch_law
        if law == "auto":
            law = "quality" if self.d <= 16 else "throughput"
        if law not in ("quality", "throughput"):
            raise ValueError("batch_law must be auto, quality or throughput")
        if self.batch_size is None:
            coefficient = 0.00439175 if law == "quality" else 0.035134
            raw = (
                coefficient
                * self.k**0.134749
                * n**0.876473
                * self.nepochs**0.813344
            )
            batch = _round_power_of_two(raw)
            if law == "throughput":
                batch = min(batch, _round_power_of_two(n / 2))
            else:
                batch = min(batch, n // 2)
            batch = max(1, min(batch, n))
        else:
            batch = max(1, min(int(self.batch_size), n))
        alpha0 = self.alpha0
        if alpha0 is None:
            alpha0 = 0.8244 * (
                self.k**-0.4617
                * batch**0.9003
                * n**-0.4498
                * self.nepochs**-0.1057
            )
            alpha0 = min(max(alpha0, 1e-4), 1.0)
        epochs = _epoch_rows(n, self.nepochs)
        epoch_steps = [(rows + batch - 1) // batch for rows in epochs]
        if self.revival == "off":
            resolved_revival, threshold = "disabled", None
        elif self.revival == "auto":
            if self.k <= 1 or self.d <= 2:
                resolved_revival, threshold = "disabled", None
            else:
                resolved_revival, threshold = "cost", None
        else:
            threshold = float(self.revival.split(":", 1)[1])
            resolved_revival = "disabled" if threshold <= 0 else "mass"
        return {
            "batch_law": law,
            "batch_size": batch,
            "alpha0": float(alpha0),
            "epoch_rows": epochs,
            "epoch_steps": epoch_steps,
            "steps_per_pass": (n + batch - 1) // batch,
            "total_steps": sum(epoch_steps),
            "revival": resolved_revival,
            "unused_threshold": threshold,
            "d": self.d,
            "k": self.k,
            "n": n,
            "nepochs": self.nepochs,
            "seed": self.seed,
            "spherical": self.spherical,
        }

    def _compute_dtype(self, rows: torch.Tensor) -> torch.dtype:
        if self.dtype_name == "fp32":
            return torch.float32
        if self.dtype_name == "bf16":
            return torch.bfloat16
        if self.dtype_name != "auto":
            raise ValueError("dtype must be auto, bf16 or fp32")
        if self.device.type != "cuda" or self.d <= 2:
            return torch.float32
        return torch.bfloat16

    def _assign(
        self,
        rows: torch.Tensor,
        centroids: torch.Tensor,
        *,
        axes: torch.Tensor | None,
        compute_dtype: torch.dtype,
        need_second: bool,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None,
    ]:
        n = len(rows)
        labels = torch.empty(n, dtype=torch.int64, device=self.device)
        best = torch.empty(n, dtype=torch.float32, device=self.device)
        second = torch.empty(n, dtype=torch.float32, device=self.device)
        projection = (
            torch.empty(n, dtype=torch.float32, device=self.device)
            if axes is not None
            else None
        )
        rows_search = (
            rows.float() if compute_dtype == torch.float32 else rows.to(compute_dtype)
        )
        for begin in range(0, n, self.assignment_chunk_size):
            end = min(begin + self.assignment_chunk_size, n)
            query = rows_search[begin:end]
            query_norm = (
                torch.zeros(end - begin, dtype=torch.float32, device=self.device)
                if self.spherical
                else rows[begin:end].float().square().sum(dim=1)
            )
            sentinel = float("inf" if not self.spherical else "-inf")
            best_value = torch.full(
                (end - begin,),
                sentinel,
                dtype=torch.float32,
                device=self.device,
            )
            second_value = best_value.clone()
            if not self.spherical:
                second_value.fill_(float("inf"))
            best_label = torch.full(
                (end - begin,),
                -1,
                dtype=torch.int64,
                device=self.device,
            )
            second_label = best_label.clone()
            for cbegin in range(0, self.k, self.centroid_chunk_size):
                cend = min(cbegin + self.centroid_chunk_size, self.k)
                block = centroids[cbegin:cend]
                block_search = (
                    block.float()
                    if compute_dtype == torch.float32
                    else block.to(compute_dtype)
                )
                scores = query @ block_search.t()
                if not self.spherical:
                    block_norm = block.float().square().sum(dim=1)
                    scores = (
                        query_norm[:, None]
                        + block_norm[None, :]
                        - 2.0 * scores.float()
                    )
                if not need_second:
                    value, local = (
                        scores.min(dim=1)
                        if not self.spherical
                        else scores.max(dim=1)
                    )
                    local = local + cbegin
                    if cbegin == 0:
                        best_value, best_label = value, local
                    else:
                        better = (
                            value < best_value
                            if not self.spherical
                            else value > best_value
                        )
                        best_value = torch.where(better, value, best_value)
                        best_label = torch.where(better, local, best_label)
                    continue
                if cend - cbegin == 1:
                    values = torch.cat((scores, scores), dim=1)
                    local = torch.zeros(
                        (end - begin, 2),
                        dtype=torch.int64,
                        device=self.device,
                    )
                else:
                    if self.spherical:
                        first, first_local = scores.max(dim=1)
                        scores.scatter_(1, first_local[:, None], float("-inf"))
                        second_block, second_local = scores.max(dim=1)
                    else:
                        first, first_local = scores.min(dim=1)
                        scores.scatter_(1, first_local[:, None], float("inf"))
                        second_block, second_local = scores.min(dim=1)
                    values = torch.stack((first, second_block), dim=1)
                    local = torch.stack((first_local, second_local), dim=1)
                local = local + cbegin
                if cbegin == 0 and cend == self.k:
                    best_value = values[:, 0]
                    second_value = values[:, 1]
                    best_label = local[:, 0]
                    second_label = local[:, 1]
                    continue
                candidates = torch.cat(
                    (best_value[:, None], second_value[:, None], values), dim=1
                )
                candidate_labels = torch.cat(
                    (best_label[:, None], second_label[:, None], local), dim=1
                )
                if self.spherical:
                    merged_best, position_best = candidates.max(dim=1)
                    candidates.scatter_(1, position_best[:, None], float("-inf"))
                    merged_second, position_second = candidates.max(dim=1)
                else:
                    merged_best, position_best = candidates.min(dim=1)
                    candidates.scatter_(1, position_best[:, None], float("inf"))
                    merged_second, position_second = candidates.min(dim=1)
                merged = torch.stack((merged_best, merged_second), dim=1)
                positions = torch.stack((position_best, position_second), dim=1)
                best_value, second_value = merged[:, 0], merged[:, 1]
                best_label = candidate_labels.gather(1, positions[:, 0:1]).squeeze(1)
                second_label = candidate_labels.gather(1, positions[:, 1:2]).squeeze(1)
            if not need_second:
                second_value = best_value
                second_label = best_label
            labels[begin:end] = best_label
            best[begin:end] = best_value
            second[begin:end] = second_value
            if projection is not None and axes is not None:
                chunk_rows = rows[begin:end].float()
                y = chunk_rows - centroids[best_label]
                projection[begin:end] = (y * axes[best_label]).sum(dim=1)
        return labels, second_label, best, second, projection

    def _apply_pairs(
        self,
        pairs: list[tuple[int, int]],
        *,
        closing: bool,
        handover: bool,
        done: int,
        state: dict,
    ) -> None:
        cost_without_handover = (
            closing and self.recipe["revival"] == "cost" and not handover
        )
        if not pairs:
            return
        source = torch.tensor(
            [source for source, _ in pairs], dtype=torch.int64, device=self.device
        )
        target = torch.tensor(
            [target for _, target in pairs], dtype=torch.int64, device=self.device
        )
        centers = self._centroids[source].double()
        if self._removal is not None:
            norm = torch.linalg.vector_norm(
                self._removal[source, :-1].double(), dim=1
            )
            mass = self._usage[source].double()
            valid = (norm > 0) & (mass > 0) & torch.isfinite(norm) & torch.isfinite(mass)
            spread = torch.sqrt(
                2.0
                * torch.where(valid, norm / mass.masked_fill(~valid, 1.0), 0.0)
                / math.pi
            )
            offset = spread[:, None] * self._axes[source].double()
        else:
            offset = torch.zeros_like(centers)
        donor = (centers - offset).float()
        child = (centers + offset).float()
        collapsed = (donor == child).all(dim=1)
        neighbor = torch.nextafter(
            child[:, 0],
            torch.full_like(child[:, 0], float("inf")),
        )
        fallback = torch.nextafter(
            child[:, 0],
            torch.full_like(child[:, 0], float("-inf")),
        )
        neighbor = torch.where(torch.isfinite(neighbor), neighbor, fallback)
        child[:, 0] = torch.where(collapsed, neighbor, child[:, 0])
        half = self._usage[source] / 2
        self._usage[source] = half
        self._usage[target] = half
        self._centroids[source] = donor
        self._centroids[target] = child
        if self._removal is not None:
            split_stats = self._removal[source] / 2
            self._removal[source] = split_stats
            self._removal[target] = split_stats
            self._axes[target] = self._axes[source]
        if cost_without_handover:
            self._pass_sums[source] = 0
            self._pass_sums[target] = 0
            self._pass_counts[source] = 0
            self._pass_counts[target] = 0
        if handover:
            state["moved_at"][target] = done
            state["events"].extend(
                (int(t), int(s), done) for s, t in zip(source.tolist(), target.tolist())
            )
        self._n_splits_tensor.add_(len(pairs))

    def _revive(self, *, closing: bool, handover: bool, done: int, state: dict) -> None:
        if self.recipe["revival"] == "disabled":
            return
        if self.recipe["revival"] == "mass":
            coefficient = self.recipe["unused_threshold"]
            threshold = self._usage.sum() * coefficient / self.k
            unused = self._usage < threshold
            donors_mask = (~unused) & (self._usage > 0)
            count = min(int(unused.sum()), int(donors_mask.sum()))
            if count == 0:
                return
            uniform = torch.rand(
                self.k,
                device=self.device,
                generator=self._split_rng,
            ).clamp_min(torch.finfo(self._usage.dtype).tiny)
            keys = torch.full_like(self._usage, -torch.inf)
            keys[donors_mask] = (
                self._usage[donors_mask].log()
                - (-uniform[donors_mask].log()).log()
            )
            source = torch.topk(keys, count).indices
            target = unused.nonzero().flatten()[:count]
            pairs = list(zip(source.tolist(), target.tolist()))
        else:
            axis_norm = torch.linalg.vector_norm(
                self._removal[:, :-1].double(), dim=1
            ).float()
            packed = torch.stack(
                (self._removal[:, -1], axis_norm, self._usage), dim=1
            ).cpu().tolist()
            removal = [row[0] for row in packed]
            axis_values = [row[1] for row in packed]
            usage = [row[2] for row in packed]
            ordered = sorted(removal)
            median = (
                (ordered[(self.k - 1) // 2] + ordered[self.k // 2]) / 2
                if self.k > 1
                else ordered[0]
            )
            victims = [
                i
                for i in sorted(range(self.k), key=lambda i: (removal[i], i))
                if removal[i] <= 0 or removal[i] < REMOVAL_THRESHOLD * median
            ]
            if not victims:
                return
            victim_set = set(victims)
            donors = [
                i
                for i in sorted(
                    range(self.k), key=lambda i: (-axis_values[i], i)
                )
                if usage[i] > 0 and i not in victim_set
            ]
            pairs = []
            for donor, victim in zip(donors, victims):
                if removal[victim] <= 0 or (
                    SPLIT_GAIN * axis_values[donor] > removal[victim]
                ):
                    pairs.append((donor, victim))
                else:
                    break
        self._apply_pairs(
            pairs,
            closing=closing,
            handover=handover,
            done=done,
            state=state,
        )

    def _update(
        self,
        labels: torch.Tensor,
        best: torch.Tensor,
        second: torch.Tensor,
        projection: torch.Tensor | None,
        rows: torch.Tensor,
        *,
        closing: bool,
        step: int,
        alpha_override: torch.Tensor | None = None,
    ) -> None:
        alpha = (
            alpha_override
            if alpha_override is not None
            else _scheduled_alpha(
                self.recipe["alpha0"], step, self.recipe["total_steps"]
            )
        )
        decay = 1.0 - alpha
        values = rows.float()
        sums = torch.zeros_like(self._centroids)
        sums.index_add_(0, labels, values)
        counts = torch.zeros(self.k, dtype=torch.float32, device=self.device)
        counts.scatter_add_(
            0,
            labels,
            torch.ones(len(labels), dtype=torch.float32, device=self.device),
        )
        if closing:
            self._pass_sums.index_add_(0, labels, values)
            self._pass_counts.index_add_(
                0,
                labels,
                torch.ones_like(labels, dtype=self._pass_counts.dtype),
            )

        self._objective += (
            (2.0 - 2.0 * best.double()).sum()
            if self.spherical
            else best.double().sum()
        )
        if self._removal is not None:
            y = values - self._centroids[labels]
            if projection is not None:
                p = projection
            else:
                p = (y * self._axes[labels]).sum(dim=1)
            self._removal.mul_(decay)
            batch_removal = torch.zeros_like(self._removal)
            batch_removal[:, :-1].index_add_(0, labels, p[:, None] * y)
            if self.recipe["revival"] == "cost":
                margin = (second - best).nan_to_num(0, 0)
                batch_removal[:, -1].index_add_(0, labels, margin)
            self._removal.add_(alpha * batch_removal)
            axis = self._removal[:, :-1].double()
            norm = torch.linalg.vector_norm(axis, dim=1, keepdim=True)
            projected = (
                axis / norm.clamp_min(torch.finfo(torch.float64).tiny)
            ).float()
            self._axes.copy_(
                torch.where(norm > 0, projected, self._axes)
            )

        self._usage.mul_(decay)
        touched = counts > 0
        mass = self._usage + alpha * counts
        mean = sums / counts.clamp_min(1)[:, None]
        weight = alpha * counts / mass.clamp_min(torch.finfo(self._usage.dtype).tiny)
        position = self._centroids + weight[:, None] * (mean - self._centroids)
        position = torch.where(
            (weight == 1)[:, None], mean, position
        )
        self._centroids.copy_(torch.where(touched[:, None], position, self._centroids))
        self._usage.copy_(torch.where(touched, mass, self._usage))

    def _handover_finish(
        self,
        order: torch.Tensor,
        labels: torch.Tensor,
        second_labels: torch.Tensor,
        state: dict,
    ) -> tuple[int, int]:
        moved_at = state["moved_at"]
        rows = len(order)
        rank_of = torch.empty(self._n, dtype=torch.int64, device=self.device)
        rank_of[order] = torch.arange(rows, device=self.device)
        ranks = rank_of[order]
        stale = ranks < moved_at[labels[order]]
        second = second_labels[order]
        handed = stale & (second >= 0) & (moved_at[second.clamp_min(0)] <= ranks)
        search = stale & ~handed
        labels[order[handed]] = second[handed]
        search_rows = order[search]
        if len(search_rows):
            assignment, _, _, _, _ = self._assign(
                self._x[search_rows],
                self._readout,
                axes=None,
                compute_dtype=self._compute_dtype_value,
                need_second=False,
            )
            labels[search_rows] = assignment

        stale_rows = order[stale]
        previous_birth: dict[int, int] = {}
        for source, child, born in sorted(state["events"], key=lambda event: (event[1], event[2])):
            lower = previous_birth.get(source, -1)
            candidates = order[
                (~stale)
                & (labels[order] == source)
                & (ranks >= lower)
                & (ranks < born)
            ]
            previous_birth[source] = born
            if len(candidates) == 0:
                continue
            own = self._centroids[source].double()
            twin = self._centroids[child].double()
            values = self._x[candidates].double()
            own_distance = (values - own).square().sum(dim=1)
            child_distance = (values - twin).square().sum(dim=1)
            changed = (child_distance < own_distance) | (
                (child_distance == own_distance) & (child < source)
            )
            labels[candidates[changed]] = child

        rebuild = torch.zeros(self.k, dtype=torch.bool, device=self.device)
        for source, child, _ in state["events"]:
            rebuild[source] = True
            rebuild[child] = True
        rebuild[labels[stale_rows]] = True
        self._pass_sums[rebuild] = 0
        self._pass_counts[rebuild] = 0
        selected = order[rebuild[labels[order]]]
        self._pass_sums.index_add_(0, labels[selected], self._x[selected].float())
        self._pass_counts.index_add_(
            0,
            labels[selected],
            torch.ones(len(selected), dtype=torch.float64, device=self.device),
        )
        return int(handed.sum()), int(search.sum())

    def _graph_step(
        self,
        index: torch.Tensor,
        alpha: torch.Tensor,
        *,
        closing: bool,
        step: int,
    ) -> None:
        """Fixed-shape step body used both eagerly and by CUDA Graph capture."""
        rows = self._x[index]
        self._readout = (
            _normalize_rows_(self._centroids.clone())
            if self.spherical
            else self._centroids
        )
        assignment, second_assignment, best, second, projection = self._assign(
            rows,
            self._readout,
            axes=self._axes if self._removal is not None else None,
            compute_dtype=self._compute_dtype_value,
            need_second=self.recipe["revival"] == "cost",
        )
        if closing and self._labels is not None:
            self._labels[index] = assignment
            if self._second_labels is not None:
                self._second_labels[index] = second_assignment
        self._update(
            assignment,
            best,
            second,
            projection,
            rows,
            closing=closing,
            step=step,
            alpha_override=alpha,
        )

    def train(
        self,
        x: torch.Tensor | str,
        init_centroids: torch.Tensor | None = None,
    ) -> GPUResult:
        start = time.perf_counter()
        if isinstance(x, str):
            x = torch.from_numpy(__import__("numpy").load(x))
        if not isinstance(x, torch.Tensor) or x.ndim != 2 or x.shape[1] != self.d:
            raise ValueError("x must be a two-dimensional tensor with dimension d")
        if self.max_points_per_centroid is not None:
            limit = self.max_points_per_centroid * self.k
            if len(x) > limit:
                sample_device = x.device
                keep = torch.randperm(
                    len(x),
                    device=sample_device,
                    generator=torch.Generator(device=sample_device).manual_seed(self.seed),
                )[:limit]
                keep, _ = torch.sort(keep)
                sampled = x[keep].to(self.device)
                result = self.train(sampled, init_centroids)
                if len(result.labels):
                    labels = torch.full(
                        (len(x),), -1, dtype=torch.int64, device=self.device
                    )
                    labels[keep.to(self.device)] = result.labels
                    result.labels = labels
                return result
        x = x.to(self.device, non_blocking=False)
        if not torch.isfinite(x).all():
            raise ValueError("x must contain only finite values")
        n = len(x)
        if n < self.k:
            raise ValueError("k exceeds the number of rows")
        self._n = n
        self.recipe = self._resolve_recipe(n)
        self._compute_dtype_value = self._compute_dtype(x)
        if init_centroids is None:
            generator = torch.Generator(device=self.device).manual_seed(self.seed)
            init = x[torch.randperm(n, device=self.device, generator=generator)[: self.k]]
        else:
            init = init_centroids.to(self.device, dtype=torch.float32)
            if init.shape != (self.k, self.d):
                raise ValueError("initial centroids must have shape (k, d)")
        self._centroids = init.float().clone()
        if self.spherical:
            _normalize_rows_(self._centroids)
        self._usage = torch.full(
            (self.k,), INIT_USAGE, dtype=torch.float32, device=self.device
        )
        axis_gen = torch.Generator(device=self.device).manual_seed(self.seed)
        self._axes = torch.randn(
            (self.k, self.d), dtype=torch.float32, device=self.device, generator=axis_gen
        )
        self._axes /= torch.linalg.vector_norm(
            self._axes, dim=1, keepdim=True
        ).clamp_min(torch.finfo(torch.float32).tiny)
        self._removal = (
            torch.zeros(
                (self.k, self.d + 1), dtype=torch.float32, device=self.device
            )
            if self.recipe["revival"] != "disabled"
            else None
        )
        self._x = x
        self._readout = self._centroids
        self._split_rng = torch.Generator(device=self.device).manual_seed(self.seed)
        labels = (
            torch.full((n,), -1, dtype=torch.int64, device=self.device)
            if self.capture_assignments
            else None
        )
        handover = (
            self.capture_assignments
            and self.closing_handover
            and self.recipe["revival"] == "cost"
        )
        second_labels = (
            torch.full((n,), -1, dtype=torch.int64, device=self.device)
            if handover
            else None
        )
        state = {"moved_at": torch.full((self.k,), -1, device=self.device), "events": []}
        self._labels = labels
        self._second_labels = second_labels
        objective_history: list[float] = []
        iteration_stats: list[dict] = []
        self.n_splits = 0
        self._n_splits_tensor = torch.zeros(
            (), dtype=torch.int64, device=self.device
        )
        self._objective = torch.zeros((), dtype=torch.float64, device=self.device)
        graph_steps: dict[bool, tuple[torch.Tensor, torch.Tensor, torch.cuda.CUDAGraph]] = {}
        step = 0
        for epoch, rows_this_epoch in enumerate(self.recipe["epoch_rows"]):
            closing = epoch + 1 == len(self.recipe["epoch_rows"])
            self._pass_sums = (
                torch.zeros_like(self._centroids) if closing else None
            )
            self._pass_counts = torch.zeros(
                self.k, dtype=torch.float64, device=self.device
            )
            self._objective.zero_()
            if closing and handover:
                state["moved_at"].fill_(-1)
                state["events"].clear()
                second_labels.fill_(-1)
            generator = torch.Generator(device=self.device).manual_seed(
                _epoch_seed(self.seed, epoch)
            )
            order = torch.randperm(n, device=self.device, generator=generator)
            splits_before = int(self._n_splits_tensor)
            done = 0
            for begin in range(0, rows_this_epoch, self.recipe["batch_size"]):
                end = min(begin + self.recipe["batch_size"], rows_this_epoch)
                index = order[begin:end]
                if closing and handover:
                    done += len(index)
                alpha_value = _scheduled_alpha(
                    self.recipe["alpha0"], step, self.recipe["total_steps"]
                )
                captured = graph_steps.get(closing)
                if captured is not None and len(index) == len(captured[0]):
                    graph_index, graph_alpha, graph = captured
                    graph_index.copy_(index)
                    graph_alpha.fill_(alpha_value)
                    graph.replay()
                elif (
                    self.device.type == "cuda"
                    and not self.spherical
                    and step >= 3
                    and len(index) == self.recipe["batch_size"]
                    and closing not in graph_steps
                ):
                    graph_index = torch.empty_like(index)
                    graph_index.copy_(index)
                    graph_alpha = torch.tensor(
                        alpha_value, dtype=torch.float32, device=self.device
                    )
                    torch.cuda.synchronize(self.device)
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        self._graph_step(
                            graph_index,
                            graph_alpha,
                            closing=closing,
                            step=step,
                        )
                    graph_steps[closing] = (graph_index, graph_alpha, graph)
                    graph.replay()
                else:
                    eager_alpha = torch.tensor(
                        alpha_value, dtype=torch.float32, device=self.device
                    )
                    self._graph_step(
                        index,
                        eager_alpha,
                        closing=closing,
                        step=step,
                    )
                if (step + 1) % CHECK_UNUSED_EVERY == 0:
                    self._revive(
                        closing=closing,
                        handover=closing and handover,
                        done=done,
                        state=state,
                    )
                step += 1
            count_square = float(self._pass_counts.double().square().sum())
            objective = float(self._objective)
            self.n_splits = int(self._n_splits_tensor)
            objective_history.append(objective)
            iteration_stats.append(
                {
                    "objective": objective,
                    "imbalance_factor": self.k
                    * count_square
                    / (rows_this_epoch * rows_this_epoch),
                    "splits": self.n_splits - splits_before,
                }
            )

        handover_second = handover_search = 0
        if second_labels is not None and bool((state["moved_at"] >= 0).any()):
            missing_labels = int((labels[order[:rows_this_epoch]] < 0).sum())
            if missing_labels:
                raise RuntimeError(
                    f"closing pass retained {missing_labels} unassigned rows"
                )
            handover_second, handover_search = self._handover_finish(
                order[:rows_this_epoch], labels, second_labels, state
            )
        result = self._centroids.clone()
        nonempty = self._pass_counts > 0
        raw_mean = self._pass_sums / self._pass_counts.clamp_min(1)[:, None]
        result[nonempty] = raw_mean[nonempty].float()
        if self.spherical:
            _normalize_rows_(result)
        self.centroids = result
        torch.cuda.synchronize(self.device) if self.device.type == "cuda" else None
        elapsed = time.perf_counter() - start
        self.recipe["handover_second"] = handover_second
        self.recipe["handover_searched"] = handover_search
        return GPUResult(
            centroids=result,
            labels=labels if labels is not None else torch.empty(0, device=self.device),
            objective_history=objective_history,
            iteration_stats=iteration_stats,
            recipe=dict(self.recipe),
            n_splits=self.n_splits,
            elapsed=elapsed,
        )

    def assign(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.centroids is None:
            raise RuntimeError("call train before assign")
        x = x.to(self.device)
        compute_dtype = self._compute_dtype(x)
        labels, _, best, _, _ = self._assign(
            x,
            self.centroids,
            axes=None,
            compute_dtype=compute_dtype,
            need_second=False,
        )
        return best, labels
