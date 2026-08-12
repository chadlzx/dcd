"""Runtime primitives for Wave-1 contrastive-family decoding.

This module intentionally contains small, composable building blocks that can
be used by the retained DCD, SCD-OPT, CoS, and pure-CD paths without tying the
scheduler to each implementation detail.
"""

from __future__ import annotations

from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import torch

from sglang.srt.speculative.sampling_utils import top_k_top_p_normalize_probs


class ContrastiveMethod(str, Enum):
    PURE_CD = "pure_cd"
    DCD = "dcd"
    LINEAR_DCD = "linear_dcd"
    LOOKAHEAD_DCD = "lookahead_dcd"

    @classmethod
    def from_string(cls, value: Optional[str]) -> Optional["ContrastiveMethod"]:
        if value is None:
            return None
        normalized = value.strip().lower().replace("-", "_")
        aliases = {
            "pure_contrastive": cls.PURE_CD,
            "pure_cd": cls.PURE_CD,
            "vanilla_cd": cls.PURE_CD,
            "cd": cls.PURE_CD,
            "contrastive": cls.DCD,
            "dcd": cls.DCD,
            "scd": cls.LINEAR_DCD,
            "scd_opt": cls.LINEAR_DCD,
            "scd_optimal": cls.LINEAR_DCD,
            "linear": cls.LINEAR_DCD,
            "linear_dcd": cls.LINEAR_DCD,
            "cos": cls.LOOKAHEAD_DCD,
            "lookahead": cls.LOOKAHEAD_DCD,
            "lookahead_dcd": cls.LOOKAHEAD_DCD,
        }
        if normalized not in aliases:
            raise ValueError(
                f"Unsupported contrastive method: {value!r}. "
                "Expected one of cd, dcd, scd, cos."
            )
        return aliases[normalized]


@dataclass(frozen=True)
class ContrastiveMethodConfig:
    method: Optional[ContrastiveMethod]
    algorithm: Optional[str]
    amateur_model_path: Optional[str]
    draft_model_path: Optional[str]
    alpha: float
    temperature: float
    plausibility_threshold: float
    mode: str
    enable_lazy_bonus_forward: bool
    enable_speculative_lookahead: bool
    explicit_method: bool = False

    @classmethod
    def from_server_args(cls, server_args: Any) -> "ContrastiveMethodConfig":
        explicit_method = getattr(server_args, "contrastive_method", None)
        method = ContrastiveMethod.from_string(explicit_method)
        algorithm = getattr(server_args, "speculative_algorithm", None)
        normalized_algorithm = algorithm.upper() if isinstance(algorithm, str) else None

        if method is None:
            if normalized_algorithm == "PURE_CONTRASTIVE":
                method = ContrastiveMethod.PURE_CD
            elif normalized_algorithm == "CONTRASTIVE":
                method = ContrastiveMethod.DCD
            elif normalized_algorithm == "SCD":
                method = (
                    ContrastiveMethod.LOOKAHEAD_DCD
                    if getattr(server_args, "scd_enable_speculative_lookahead", False)
                    else ContrastiveMethod.LINEAR_DCD
                )

        amateur_model_path = getattr(
            server_args,
            "contrastive_amateur_model_path",
            None,
        ) or getattr(server_args, "contrastive_small_model_path", None)

        return cls(
            method=method,
            algorithm=normalized_algorithm,
            amateur_model_path=amateur_model_path,
            draft_model_path=getattr(server_args, "speculative_draft_model_path", None),
            alpha=getattr(server_args, "contrastive_alpha", 1.0),
            temperature=getattr(server_args, "contrastive_temperature", 1.0),
            plausibility_threshold=getattr(
                server_args, "contrastive_plausibility_threshold", 0.1
            ),
            mode=getattr(server_args, "contrastive_mode", "contrastive"),
            enable_lazy_bonus_forward=getattr(
                server_args, "scd_enable_lazy_bonus_forward", False
            ),
            enable_speculative_lookahead=getattr(
                server_args, "scd_enable_speculative_lookahead", False
            ),
            explicit_method=explicit_method is not None,
        )

    @property
    def is_contrastive_family(self) -> bool:
        return self.method is not None

    @property
    def uses_eagle_draft(self) -> bool:
        return self.method == ContrastiveMethod.DCD

    @property
    def uses_linear_speculation(self) -> bool:
        return self.method in (
            ContrastiveMethod.LINEAR_DCD,
            ContrastiveMethod.LOOKAHEAD_DCD,
        )

    @property
    def small_model_path(self) -> Optional[str]:
        """Compatibility alias for pre-refactor callers."""
        return self.amateur_model_path

    def apply_explicit_method_to(self, server_args: Any) -> None:
        """Normalize legacy algorithm flags when --contrastive-method is used."""

        if not self.explicit_method or self.method is None:
            return

        if self.method == ContrastiveMethod.PURE_CD:
            server_args.speculative_algorithm = "PURE_CONTRASTIVE"
        elif self.method == ContrastiveMethod.DCD:
            server_args.speculative_algorithm = "CONTRASTIVE"
        elif self.method == ContrastiveMethod.LINEAR_DCD:
            server_args.speculative_algorithm = "SCD"
            server_args.scd_enable_lazy_bonus_forward = True
            server_args.scd_enable_speculative_lookahead = False
        elif self.method == ContrastiveMethod.LOOKAHEAD_DCD:
            server_args.speculative_algorithm = "SCD"
            server_args.scd_enable_lazy_bonus_forward = True
            server_args.scd_enable_speculative_lookahead = True

        if self.amateur_model_path is not None:
            server_args.contrastive_amateur_model_path = self.amateur_model_path
            server_args.contrastive_small_model_path = self.amateur_model_path

    def validate_server_args(self, server_args: Any) -> None:
        if self.method is None:
            return

        if not self.amateur_model_path:
            raise ValueError(
                f"contrastive_amateur_model_path must be specified for {self.method.value}"
            )

        if self.method == ContrastiveMethod.DCD and not self.draft_model_path:
            raise ValueError("speculative_draft_model_path must be specified for dcd")

        if self.uses_linear_speculation:
            if not getattr(server_args, "scd_enable_lazy_bonus_forward", False):
                raise ValueError(
                    f"{self.method.value} requires scd_enable_lazy_bonus_forward=True"
                )
            if getattr(server_args, "page_size", 1) != 1:
                raise ValueError(
                    f"{self.method.value} currently supports only page_size=1"
                )
            if (
                getattr(server_args, "enable_dp_attention", False)
                or getattr(server_args, "dp_size", 1) > 1
            ):
                raise ValueError(
                    f"{self.method.value} does not currently support DP attention or dp_size > 1"
                )

        if self.method == ContrastiveMethod.LOOKAHEAD_DCD:
            max_running = getattr(server_args, "max_running_requests", None)
            if max_running is not None and max_running != 1:
                raise ValueError(
                    "lookahead_dcd currently supports only max_running_requests=1"
                )


class ContrastiveStrategy:
    method: Optional[ContrastiveMethod] = None

    def __init__(self, config: ContrastiveMethodConfig):
        self.config = config

    @property
    def is_pure_cd(self) -> bool:
        return self.method == ContrastiveMethod.PURE_CD

    @property
    def is_dcd(self) -> bool:
        return self.method == ContrastiveMethod.DCD

    @property
    def is_scd_opt(self) -> bool:
        return self.is_linear_dcd

    @property
    def is_cos(self) -> bool:
        return self.is_lookahead_dcd

    @property
    def is_linear_dcd(self) -> bool:
        return self.method == ContrastiveMethod.LINEAR_DCD

    @property
    def is_lookahead_dcd(self) -> bool:
        return self.method == ContrastiveMethod.LOOKAHEAD_DCD

    def worker_import_path(self) -> Optional[str]:
        if self.method == ContrastiveMethod.DCD:
            return "sglang.srt.speculative.dcd_worker.DCDWorker"
        if self.method == ContrastiveMethod.LINEAR_DCD:
            return "sglang.srt.speculative.linear_dcd_worker.LinearDCDWorker"
        if self.method == ContrastiveMethod.LOOKAHEAD_DCD:
            return "sglang.srt.speculative.lookahead_dcd_worker.LookaheadDCDWorker"
        return None


class PureCDStrategy(ContrastiveStrategy):
    method = ContrastiveMethod.PURE_CD


class DCDStrategy(ContrastiveStrategy):
    method = ContrastiveMethod.DCD


class LinearDCDStrategy(ContrastiveStrategy):
    method = ContrastiveMethod.LINEAR_DCD


class LookaheadDCDStrategy(ContrastiveStrategy):
    method = ContrastiveMethod.LOOKAHEAD_DCD


class NoContrastiveStrategy(ContrastiveStrategy):
    method = None


_STRATEGY_BY_METHOD = {
    ContrastiveMethod.PURE_CD: PureCDStrategy,
    ContrastiveMethod.DCD: DCDStrategy,
    ContrastiveMethod.LINEAR_DCD: LinearDCDStrategy,
    ContrastiveMethod.LOOKAHEAD_DCD: LookaheadDCDStrategy,
}


def build_contrastive_strategy(
    config: ContrastiveMethodConfig,
) -> ContrastiveStrategy:
    strategy_cls = _STRATEGY_BY_METHOD.get(config.method, NoContrastiveStrategy)
    return strategy_cls(config)


class ModelRole(str, Enum):
    TARGET = "target"
    AMATEUR = "amateur"
    EAGLE_DRAFT = "eagle_draft"


class SpeculativeTimingStats:
    """Shared timing and acceptance counters for retained speculative workers."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.total_draft_time_ms = 0.0
        self.draft_forward_count = 0
        self.total_verify_time_ms = 0.0
        self.verify_forward_count = 0
        self.total_draft_extend_time_ms = 0.0
        self.draft_extend_count = 0
        self.total_accepted_tokens = 0
        self.total_draft_tokens = 0
        self.total_alignment_lhs = 0.0
        self.total_alignment_rhs = 0.0
        self.alignment_count = 0
        self.total_alignment_weight = 0.0
        self.total_alignment_lhs_by_depth = {}
        self.total_alignment_rhs_by_depth = {}
        self.alignment_count_by_depth = {}
        self.total_alignment_weight_by_depth = {}

    def add_draft_time(self, time_ms: float):
        self.total_draft_time_ms += time_ms
        self.draft_forward_count += 1

    def add_verify_time(self, time_ms: float):
        self.total_verify_time_ms += time_ms
        self.verify_forward_count += 1

    def add_draft_extend_time(self, time_ms: float):
        self.total_draft_extend_time_ms += time_ms
        self.draft_extend_count += 1

    def add_acceptance_stats(self, accepted: int, drafted: int):
        self.total_accepted_tokens += accepted
        self.total_draft_tokens += drafted

    def add_alignment_stats(self, lhs: float, rhs: float, weight: float = 1.0):
        self.total_alignment_lhs += lhs * weight
        self.total_alignment_rhs += rhs * weight
        self.total_alignment_weight += weight
        self.alignment_count += 1

    def add_alignment_stats_by_depth(
        self, depth: int, lhs: float, rhs: float, weight: float = 1.0
    ):
        if depth not in self.total_alignment_lhs_by_depth:
            self.total_alignment_lhs_by_depth[depth] = 0.0
            self.total_alignment_rhs_by_depth[depth] = 0.0
            self.alignment_count_by_depth[depth] = 0
            self.total_alignment_weight_by_depth[depth] = 0.0
        self.total_alignment_lhs_by_depth[depth] += lhs * weight
        self.total_alignment_rhs_by_depth[depth] += rhs * weight
        self.total_alignment_weight_by_depth[depth] += weight
        self.alignment_count_by_depth[depth] += 1

    @property
    def avg_draft_time_ms(self) -> float:
        return (
            0.0
            if self.draft_forward_count == 0
            else self.total_draft_time_ms / self.draft_forward_count
        )

    @property
    def avg_verify_time_ms(self) -> float:
        return (
            0.0
            if self.verify_forward_count == 0
            else self.total_verify_time_ms / self.verify_forward_count
        )

    @property
    def avg_draft_extend_time_ms(self) -> float:
        return (
            0.0
            if self.draft_extend_count == 0
            else self.total_draft_extend_time_ms / self.draft_extend_count
        )

    @property
    def acceptance_rate(self) -> float:
        return (
            0.0
            if self.total_draft_tokens == 0
            else self.total_accepted_tokens / self.total_draft_tokens
        )

    def get_alignment_by_depth_dict(self) -> dict:
        ret = {}
        for depth in sorted(self.alignment_count_by_depth.keys()):
            count = self.alignment_count_by_depth[depth]
            total_weight = self.total_alignment_weight_by_depth.get(depth, 0.0)
            if count <= 0 or total_weight <= 0:
                continue
            avg_lhs = self.total_alignment_lhs_by_depth[depth] / total_weight
            avg_rhs = self.total_alignment_rhs_by_depth[depth] / total_weight
            ret[f"depth_{depth}"] = {
                "avg_alignment_lhs": round(avg_lhs, 4),
                "avg_alignment_rhs": round(avg_rhs, 4),
                "alignment_diff": round(avg_lhs - avg_rhs, 4),
                "count": count,
                "weight": round(total_weight, 4),
            }
        return ret

    def get_stats_dict(self) -> dict:
        stats = {
            "avg_draft_time_ms": round(self.avg_draft_time_ms, 3),
            "avg_verify_time_ms": round(self.avg_verify_time_ms, 3),
            "avg_draft_extend_time_ms": round(self.avg_draft_extend_time_ms, 3),
            "total_draft_time_ms": round(self.total_draft_time_ms, 3),
            "total_verify_time_ms": round(self.total_verify_time_ms, 3),
            "draft_forward_count": self.draft_forward_count,
            "verify_count": self.verify_forward_count,
            "verify_forward_count": self.verify_forward_count,
            "draft_extend_count": self.draft_extend_count,
            "total_accepted_tokens": self.total_accepted_tokens,
            "total_draft_tokens": self.total_draft_tokens,
            "acceptance_rate": round(self.acceptance_rate, 4),
            "avg_alignment_lhs": 0.0,
            "avg_alignment_rhs": 0.0,
            "alignment_diff": 0.0,
            "alignment_count": self.alignment_count,
            "alignment_weight": round(self.total_alignment_weight, 4),
            "alignment_by_depth": {},
        }
        if self.total_alignment_weight > 0:
            avg_lhs = self.total_alignment_lhs / self.total_alignment_weight
            avg_rhs = self.total_alignment_rhs / self.total_alignment_weight
            stats.update(
                {
                    "avg_alignment_lhs": round(avg_lhs, 4),
                    "avg_alignment_rhs": round(avg_rhs, 4),
                    "alignment_diff": round(avg_lhs - avg_rhs, 4),
                    "alignment_count": self.alignment_count,
                    "alignment_weight": round(self.total_alignment_weight, 4),
                    "alignment_by_depth": self.get_alignment_by_depth_dict(),
                }
            )
        return stats

    def log_stats(self, logger: Any, prefix: str = ""):
        stats = self.get_stats_dict()
        logger.info(
            "%sSpecTiming: draft_avg=%.2fms, verify_avg=%.2fms, "
            "draft_extend_avg=%.2fms, accept_rate=%.2f%%, "
            "draft_count=%s, verify_count=%s",
            prefix,
            stats["avg_draft_time_ms"],
            stats["avg_verify_time_ms"],
            stats["avg_draft_extend_time_ms"],
            stats["acceptance_rate"] * 100,
            stats["draft_forward_count"],
            stats["verify_forward_count"],
        )


@dataclass
class ModelHandle:
    role: ModelRole
    worker: Any
    runner: Any = None
    model_config: Any = None
    req_to_token_pool: Any = None
    token_to_kv_pool_allocator: Any = None
    tree_cache: Any = None

    @classmethod
    def from_worker(
        cls,
        role: ModelRole,
        worker: Any,
        *,
        tree_cache: Any = None,
        req_to_token_pool: Any = None,
        token_to_kv_pool_allocator: Any = None,
    ) -> "ModelHandle":
        runner = getattr(worker, "model_runner", None)
        return cls(
            role=role,
            worker=worker,
            runner=runner,
            model_config=getattr(worker, "model_config", None)
            or getattr(runner, "model_config", None),
            req_to_token_pool=req_to_token_pool
            or getattr(runner, "req_to_token_pool", None),
            token_to_kv_pool_allocator=token_to_kv_pool_allocator
            or getattr(runner, "token_to_kv_pool_allocator", None),
            tree_cache=tree_cache or getattr(runner, "tree_cache", None),
        )

    def forward_generation(self, model_worker_batch: Any, *, skip_sample: bool = False):
        return self.worker.forward_batch_generation(
            model_worker_batch, skip_sample=skip_sample
        )


@dataclass
class BatchRoleState:
    """Persistent scheduler-side state for one model role in a shared batch."""

    role: ModelRole
    req_to_token_pool: Any = None
    token_to_kv_pool_allocator: Any = None
    tree_cache: Any = None
    req_pool_indices: Optional[torch.Tensor] = None
    out_cache_loc: Optional[torch.Tensor] = None
    output_ids: Optional[torch.Tensor] = None
    seq_lens_sum: Optional[int] = None
    spec_info: Any = None
    draft_out_cache_loc: Optional[torch.Tensor] = None

    def active_overrides(self, **overrides: Any) -> Dict[str, Any]:
        values = {
            "req_to_token_pool": self.req_to_token_pool,
            "token_to_kv_pool_allocator": self.token_to_kv_pool_allocator,
            "tree_cache": self.tree_cache,
            "req_pool_indices": self.req_pool_indices,
            "out_cache_loc": self.out_cache_loc,
            "seq_lens_sum": self.seq_lens_sum,
            "spec_info": self.spec_info,
        }
        active = {key: value for key, value in values.items() if value is not None}
        active.update(overrides)
        return active

    def capture_from_batch(
        self,
        batch: Any,
        *,
        out_cache_loc: Any = None,
        seq_lens_sum: Optional[int] = None,
        spec_info: Any = None,
        capture_spec_info: bool = False,
    ) -> None:
        self.out_cache_loc = (
            out_cache_loc
            if out_cache_loc is not None
            else getattr(batch, "out_cache_loc", None)
        )

        if seq_lens_sum is None:
            seq_lens_sum = getattr(batch, "seq_lens_sum", None)
        if seq_lens_sum is not None:
            self.seq_lens_sum = int(seq_lens_sum)

        if capture_spec_info:
            self.spec_info = (
                spec_info
                if spec_info is not None
                else getattr(batch, "spec_info", None)
            )

    def filter_batch(
        self,
        keep_indices_device: torch.Tensor,
        *,
        seq_lens_sum: Optional[int] = None,
    ) -> None:
        self.out_cache_loc = None
        if self.output_ids is not None:
            self.output_ids = self.output_ids[keep_indices_device]
        if self.req_pool_indices is not None:
            self.req_pool_indices = self.req_pool_indices[keep_indices_device]
        if self.spec_info is not None and hasattr(self.spec_info, "filter_batch"):
            try:
                self.spec_info.filter_batch(
                    keep_indices_device, has_been_filtered=False
                )
            except TypeError:
                self.spec_info.filter_batch(keep_indices_device)
        self.seq_lens_sum = seq_lens_sum

    def clear_batch(self) -> None:
        self.out_cache_loc = None
        self.output_ids = None
        self.seq_lens_sum = 0
        self.req_pool_indices = None
        self.spec_info = None
        self.draft_out_cache_loc = None

    def merge_batch(self, other: "BatchRoleState") -> None:
        self.out_cache_loc = None
        if self.output_ids is not None and other.output_ids is not None:
            self.output_ids = torch.cat([self.output_ids, other.output_ids])
        elif other.output_ids is not None:
            self.output_ids = other.output_ids

        if self.seq_lens_sum is None:
            self.seq_lens_sum = other.seq_lens_sum
        elif other.seq_lens_sum is not None:
            self.seq_lens_sum += other.seq_lens_sum

        if self.req_pool_indices is not None and other.req_pool_indices is not None:
            self.req_pool_indices = torch.cat(
                [self.req_pool_indices, other.req_pool_indices]
            )
        elif other.req_pool_indices is not None:
            self.req_pool_indices = other.req_pool_indices

        if (
            self.spec_info is not None
            and other.spec_info is not None
            and hasattr(self.spec_info, "merge_batch")
        ):
            self.spec_info.merge_batch(other.spec_info)
        elif self.spec_info is None:
            self.spec_info = other.spec_info


@dataclass
class ForwardPlan:
    input_ids: torch.Tensor
    req_to_token_pool: Any
    token_to_kv_pool_allocator: Any
    out_cache_loc: Optional[torch.Tensor] = None
    tree_cache: Any = None
    req_pool_indices: Optional[torch.Tensor] = None
    seq_lens: Optional[torch.Tensor] = None
    seq_lens_sum: Optional[int] = None
    prefix_lens: Optional[Sequence[int]] = None
    extend_lens: Optional[Sequence[int]] = None
    extend_num_tokens: Optional[int] = None
    forward_mode: Any = None
    spec_info: Any = None
    return_hidden_states: Optional[bool] = None
    return_all_logits: bool = False

    def overrides(self) -> Dict[str, Any]:
        values = {
            "input_ids": self.input_ids,
            "req_to_token_pool": self.req_to_token_pool,
            "token_to_kv_pool_allocator": self.token_to_kv_pool_allocator,
            "out_cache_loc": self.out_cache_loc,
            "tree_cache": self.tree_cache,
            "req_pool_indices": self.req_pool_indices,
            "seq_lens": self.seq_lens,
            "seq_lens_sum": self.seq_lens_sum,
            "prefix_lens": self.prefix_lens,
            "extend_lens": self.extend_lens,
            "extend_num_tokens": self.extend_num_tokens,
            "forward_mode": self.forward_mode,
            "spec_info": self.spec_info,
            "return_hidden_states": self.return_hidden_states,
        }
        return {key: value for key, value in values.items() if value is not None}


_MISSING = object()


class BatchStateGuard(AbstractContextManager):
    """Temporarily override ScheduleBatch fields and restore them exactly."""

    def __init__(self, batch: Any, **overrides: Any):
        self.batch = batch
        self.overrides = overrides
        self._originals: Dict[str, Any] = {}

    def __enter__(self):
        for name, value in self.overrides.items():
            self._originals[name] = getattr(self.batch, name, _MISSING)
            setattr(self.batch, name, value)
        return self.batch

    def __exit__(self, exc_type, exc_value, traceback):
        for name, value in reversed(list(self._originals.items())):
            if value is _MISSING:
                delattr(self.batch, name)
            else:
                setattr(self.batch, name, value)
        return False

    @classmethod
    def from_plan(cls, batch: Any, plan: ForwardPlan) -> "BatchStateGuard":
        return cls(batch, **plan.overrides())


class RoleBatchStateGuard(AbstractContextManager):
    """Activate one role's batch state and optionally persist active results."""

    def __init__(
        self,
        batch: Any,
        role_state: BatchRoleState,
        *,
        capture: bool = False,
        capture_spec_info: bool = False,
        capture_seq_lens_sum: Optional[int] = None,
        **overrides: Any,
    ):
        self.batch = batch
        self.role_state = role_state
        self.capture = capture
        self.capture_spec_info = capture_spec_info
        self.capture_seq_lens_sum = capture_seq_lens_sum
        self.overrides = overrides
        self._guard: Optional[BatchStateGuard] = None

    def __enter__(self):
        self._guard = BatchStateGuard(
            self.batch, **self.role_state.active_overrides(**self.overrides)
        )
        return self._guard.__enter__()

    def __exit__(self, exc_type, exc_value, traceback):
        if exc_type is None and self.capture:
            self.role_state.capture_from_batch(
                self.batch,
                seq_lens_sum=self.capture_seq_lens_sum,
                capture_spec_info=self.capture_spec_info,
            )
        assert self._guard is not None
        return self._guard.__exit__(exc_type, exc_value, traceback)


def sync_amateur_batch_state(
    batch: Any,
    *,
    req_to_token_pool: Any,
    token_to_kv_pool_allocator: Any,
    out_cache_loc: Any = None,
    seq_lens_sum: Optional[int] = None,
    activate_seq_lens_sum: bool = False,
) -> None:
    """Persist the active amateur forward state back onto a ContrastiveBatch.

    The active batch fields are temporarily swapped by BatchStateGuard before an
    amateur-model forward. This helper captures the resulting cache locations
    and pool handles in one place instead of open-coding small_* assignments in
    every worker path. When a caller already has the sequence-length sum, pass it
    directly to avoid a GPU sync from torch.sum(...).item().
    """

    if hasattr(batch, "role_state"):
        role_state = batch.role_state(ModelRole.AMATEUR)
        role_state.req_to_token_pool = req_to_token_pool
        role_state.token_to_kv_pool_allocator = token_to_kv_pool_allocator
        role_state.capture_from_batch(
            batch,
            out_cache_loc=out_cache_loc,
            seq_lens_sum=seq_lens_sum,
        )
    else:
        batch.small_out_cache_loc = (
            out_cache_loc
            if out_cache_loc is not None
            else getattr(batch, "out_cache_loc", None)
        )
        batch.small_token_to_kv_pool_allocator = token_to_kv_pool_allocator
        batch.small_req_to_token_pool = req_to_token_pool

    if seq_lens_sum is not None:
        batch.small_seq_lens_sum = int(seq_lens_sum)
        if activate_seq_lens_sum:
            batch.seq_lens_sum = int(seq_lens_sum)


@dataclass
class ModelRoleRequestState:
    req_pool_idx: Optional[int] = None
    seq_len: int = 0
    prefix_indices: Any = None
    last_node: Any = None
    allocated_slots: List[Any] = field(default_factory=list)
    accepted_length: int = 0
    prefetched_draft_token: Optional[torch.Tensor] = None
    prefetched_draft_logits: Optional[torch.Tensor] = None
    has_prefetched: bool = False


@dataclass
class MultiModelRequestState:
    rid: str
    roles: Dict[ModelRole, ModelRoleRequestState] = field(default_factory=dict)

    def for_role(self, role: ModelRole) -> ModelRoleRequestState:
        if role not in self.roles:
            self.roles[role] = ModelRoleRequestState()
        return self.roles[role]


class ContrastiveScorer:
    def __init__(
        self,
        *,
        preserve_legacy_small_only: bool = True,
        small_only_alpha_threshold: float = -5.0,
        enable_plausibility_mask: bool = False,
    ):
        self.preserve_legacy_small_only = preserve_legacy_small_only
        self.small_only_alpha_threshold = small_only_alpha_threshold
        self.enable_plausibility_mask = enable_plausibility_mask

    def compute(
        self,
        large_logits: torch.Tensor,
        small_logits: torch.Tensor,
        *,
        alpha: float = 1.0,
        temperature: float = 1.0,
        plausibility_threshold: float = 0.1,
        mode: str = "contrastive",
    ) -> torch.Tensor:
        if self.preserve_legacy_small_only and alpha <= self.small_only_alpha_threshold:
            return small_logits

        large_logits, small_logits = self._align_vocab_sizes(large_logits, small_logits)

        if mode == "probability":
            large_probs = torch.softmax(large_logits, dim=-1)
            small_probs = torch.softmax(small_logits, dim=-1)
            weighted_probs = alpha * large_probs + (1 - alpha) * small_probs
            contrastive_logits = torch.log(weighted_probs + 1e-10)
        else:
            large_log_probs = torch.log_softmax(large_logits, dim=-1)
            small_log_probs = torch.log_softmax(small_logits, dim=-1)
            contrastive_logits = (1 + alpha) * large_log_probs - alpha * small_log_probs

        if temperature and temperature > 0:
            # Preserve existing behavior when temperature == 1.0.
            contrastive_logits = contrastive_logits / temperature

        if self.enable_plausibility_mask and plausibility_threshold > 0:
            large_probs = torch.softmax(large_logits, dim=-1)
            threshold = (
                plausibility_threshold * large_probs.max(dim=-1, keepdim=True).values
            )
            mask = large_probs >= threshold
            contrastive_logits = torch.where(
                mask,
                contrastive_logits,
                torch.full_like(contrastive_logits, -1e10),
            )

        return contrastive_logits

    @staticmethod
    def _align_vocab_sizes(
        large_logits: torch.Tensor, small_logits: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        size = min(large_logits.shape[-1], small_logits.shape[-1])
        return large_logits[..., :size], small_logits[..., :size]


class SpeculativeSampler:
    @staticmethod
    def _expand_parameter(
        value: Any,
        logits: torch.Tensor,
        *,
        dtype: torch.dtype,
        name: str,
    ) -> torch.Tensor:
        """Broadcast a scalar or one value per request over logit positions."""
        leading_shape = logits.shape[:-1]
        value_tensor = torch.as_tensor(
            value, device=logits.device, dtype=dtype
        ).reshape(-1)
        num_rows = 1
        for dim in leading_shape:
            num_rows *= dim

        if value_tensor.numel() == 1:
            return value_tensor.expand(num_rows)
        if value_tensor.numel() == num_rows:
            return value_tensor
        if leading_shape and value_tensor.numel() == leading_shape[0]:
            repeats = num_rows // leading_shape[0]
            return value_tensor.repeat_interleave(repeats)
        raise ValueError(
            f"{name} has {value_tensor.numel()} values for logits shape "
            f"{tuple(logits.shape)}"
        )

    @staticmethod
    def is_all_greedy(temperature: Any, top_k: Any) -> bool:
        temperature_tensor = torch.as_tensor(temperature)
        top_k_tensor = torch.as_tensor(top_k)
        temperature_tensor, top_k_tensor = torch.broadcast_tensors(
            temperature_tensor, top_k_tensor
        )
        return bool(torch.all((temperature_tensor < 1e-6) | (top_k_tensor == 1)))

    @staticmethod
    def select_parameters(indices: torch.Tensor, *values: Any) -> Tuple[Any, ...]:
        """Select request-level sampling parameters for a batch subset."""
        selected = []
        for value in values:
            value_tensor = torch.as_tensor(value, device=indices.device).reshape(-1)
            selected.append(
                value_tensor if value_tensor.numel() == 1 else value_tensor[indices]
            )
        return tuple(selected)

    @staticmethod
    def sample_from_logits(
        logits: torch.Tensor,
        *,
        temperature: float = 1.0,
        top_k: int = -1,
        top_p: float = 1.0,
    ) -> torch.Tensor:
        reshape_back = logits.dim() == 3
        if reshape_back:
            bs, k, vocab_size = logits.shape
        else:
            bs, k = logits.shape[0], 1

        probs = SpeculativeSampler._filtered_probs(
            logits,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
        ).reshape(-1, logits.shape[-1])
        sampled = torch.multinomial(probs, num_samples=1).squeeze(-1)

        if reshape_back:
            sampled = sampled.reshape(bs, k)
        return sampled

    @staticmethod
    def verify_greedy(
        draft_tokens: torch.Tensor,
        target_logits: torch.Tensor,
        *,
        bs: int,
        k: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        sampled_tokens = torch.argmax(target_logits, dim=-1)
        draft_generated = draft_tokens[:, 1 : k + 1].long()
        matches = sampled_tokens[:, :k] == draft_generated

        accept_length = torch.zeros(bs, dtype=torch.int32, device=draft_tokens.device)
        verified_id = torch.zeros(bs, dtype=torch.int32, device=draft_tokens.device)
        needs_bonus = torch.zeros(bs, dtype=torch.bool, device=draft_tokens.device)

        for i in range(bs):
            mismatch_positions = torch.where(~matches[i])[0]
            if len(mismatch_positions) > 0:
                first_mismatch = mismatch_positions[0].item()
                accept_length[i] = first_mismatch
                verified_id[i] = sampled_tokens[i, first_mismatch]
            else:
                accept_length[i] = k
                needs_bonus[i] = True
        return accept_length, verified_id, needs_bonus

    @staticmethod
    def verify_probabilistic(
        draft_tokens: torch.Tensor,
        target_logits: torch.Tensor,
        draft_logits: torch.Tensor,
        *,
        bs: int,
        k: int,
        temperature: float,
        top_k: int,
        top_p: float,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        target_probs = SpeculativeSampler._filtered_probs(
            target_logits, temperature=temperature, top_k=top_k, top_p=top_p
        )
        draft_probs = SpeculativeSampler._filtered_probs(
            draft_logits, temperature=temperature, top_k=top_k, top_p=top_p
        )
        draft_generated = draft_tokens[:, 1 : k + 1].long()

        accept_length = torch.zeros(bs, dtype=torch.int32, device=draft_tokens.device)
        verified_id = torch.zeros(bs, dtype=torch.int32, device=draft_tokens.device)
        needs_bonus = torch.zeros(bs, dtype=torch.bool, device=draft_tokens.device)

        for i in range(bs):
            accepted = 0
            final_token = None
            for step in range(k):
                draft_token = draft_generated[i, step]
                p_x = target_probs[i, step, draft_token]
                q_x = draft_probs[i, step, draft_token]
                accept_prob = torch.clamp(p_x / (q_x + 1e-10), max=1.0)
                if torch.rand(1, device=draft_tokens.device) < accept_prob:
                    accepted = step + 1
                    continue

                correction = SpeculativeSampler._correction_probs(
                    target_probs[i, step], draft_probs[i, step]
                )
                final_token = torch.multinomial(correction, num_samples=1).squeeze()
                break

            if final_token is None:
                accept_length[i] = k
                needs_bonus[i] = True
            else:
                accept_length[i] = accepted
                verified_id[i] = final_token

        return accept_length, verified_id, needs_bonus

    @staticmethod
    def verify_token_probabilistic(
        proposal_tokens: torch.Tensor,
        target_logits: torch.Tensor,
        draft_logits: torch.Tensor,
        *,
        temperature: float,
        top_k: int,
        top_p: float,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Verify one proposal token per request with exact p/q correction."""
        target_probs = SpeculativeSampler._filtered_probs(
            target_logits, temperature=temperature, top_k=top_k, top_p=top_p
        )
        draft_probs = SpeculativeSampler._filtered_probs(
            draft_logits, temperature=temperature, top_k=top_k, top_p=top_p
        )
        token_index = proposal_tokens.long().unsqueeze(-1)
        p_x = target_probs.gather(-1, token_index).squeeze(-1)
        q_x = draft_probs.gather(-1, token_index).squeeze(-1)
        accept_prob = torch.where(
            q_x > 0,
            torch.clamp(p_x / q_x, max=1.0),
            torch.ones_like(p_x),
        )
        accepted = torch.rand_like(accept_prob) < accept_prob
        correction = SpeculativeSampler._correction_probs(target_probs, draft_probs)
        corrected_tokens = torch.multinomial(correction, num_samples=1).squeeze(-1)
        output_tokens = torch.where(accepted, proposal_tokens.long(), corrected_tokens)
        return output_tokens, accepted

    @staticmethod
    def _correction_probs(
        target_probs: torch.Tensor, draft_probs: torch.Tensor
    ) -> torch.Tensor:
        """Return normalized ``(p - q)+``, with a stable target fallback."""
        correction = torch.clamp(target_probs - draft_probs, min=0.0)
        correction_sum = correction.sum(dim=-1, keepdim=True)
        normalized = correction / correction_sum.clamp_min(1e-10)
        return torch.where(correction_sum > 1e-10, normalized, target_probs)

    @staticmethod
    def _filtered_probs(
        logits: torch.Tensor,
        *,
        temperature: float,
        top_k: int,
        top_p: float,
    ) -> torch.Tensor:
        vocab_size = logits.shape[-1]
        flat_logits = logits.reshape(-1, vocab_size)
        temperatures = SpeculativeSampler._expand_parameter(
            temperature, logits, dtype=logits.dtype, name="temperature"
        )
        top_ks = SpeculativeSampler._expand_parameter(
            top_k, logits, dtype=torch.long, name="top_k"
        )
        top_ps = SpeculativeSampler._expand_parameter(
            top_p, logits, dtype=logits.dtype, name="top_p"
        )

        greedy = (temperatures < 1e-6) | (top_ks == 1)
        safe_temperatures = torch.where(
            greedy, torch.ones_like(temperatures), temperatures
        )
        scaled = flat_logits / safe_temperatures.unsqueeze(-1)

        effective_top_ks = torch.where(
            top_ks <= 0,
            torch.full_like(top_ks, vocab_size),
            torch.clamp(top_ks, max=vocab_size),
        )
        probs = torch.softmax(scaled, dim=-1)
        filtered_probs = top_k_top_p_normalize_probs(probs, effective_top_ks, top_ps)

        greedy_probs = torch.zeros_like(filtered_probs)
        greedy_probs.scatter_(
            dim=-1,
            index=torch.argmax(flat_logits, dim=-1, keepdim=True),
            value=1.0,
        )
        filtered_probs = torch.where(greedy.unsqueeze(-1), greedy_probs, filtered_probs)
        return filtered_probs.reshape_as(logits)
