import logging
import time
from typing import Optional, Tuple

import torch

from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.tp_worker import TpModelWorker
from sglang.srt.model_executor.forward_batch_info import ForwardBatch, ForwardMode
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative.contrastive_batch import ContrastiveBatch
from sglang.srt.speculative.contrastive_core import ContrastiveCore
from sglang.srt.speculative.contrastive_utils import compute_contrastive_distribution
from sglang.srt.speculative.ngram_utils import NgramVerifyInput
from sglang.srt.speculative.ngram_worker import NGRAMWorker
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.srt.utils import get_bool_env_var

logger = logging.getLogger(__name__)

ENABLE_SPEC_TIMING = get_bool_env_var("SGLANG_ENABLE_SPEC_TIMING")


class NgramDCDWorker(NGRAMWorker):
    """NGRAM proposer with contrastive target verification."""

    def __init__(
        self,
        server_args: ServerArgs,
        gpu_id: int,
        tp_rank: int,
        dp_rank: Optional[int],
        moe_ep_rank: int,
        nccl_port: int,
        target_worker: TpModelWorker,
    ):
        super().__init__(
            server_args=server_args,
            gpu_id=gpu_id,
            tp_rank=tp_rank,
            dp_rank=dp_rank,
            moe_ep_rank=moe_ep_rank,
            nccl_port=nccl_port,
            target_worker=target_worker,
        )

        self.contrastive_alpha = server_args.contrastive_alpha
        self.contrastive_temperature = getattr(
            server_args, "contrastive_temperature", 1.0
        )
        self.contrastive_plausibility_threshold = getattr(
            server_args, "contrastive_plausibility_threshold", 0.1
        )
        self.contrastive_mode = server_args.contrastive_mode
        self.token_to_kv_pool_allocator = (
            self.target_worker.model_runner.token_to_kv_pool_allocator
        )

        target_tree_cache = getattr(self.target_worker.model_runner, "tree_cache", None)
        tp_cpu_group = getattr(self.target_worker.model_runner, "tp_cpu_group", None)
        tp_group = getattr(self.target_worker.model_runner, "tp_group", None)
        sliding_window_size = getattr(
            self.target_worker.model_config, "sliding_window", None
        )

        self.contrastive_core = ContrastiveCore(
            server_args=server_args,
            gpu_id=gpu_id,
            tp_rank=tp_rank,
            dp_rank=dp_rank,
            moe_ep_rank=moe_ep_rank,
            nccl_port=nccl_port,
            device=self.device,
            page_size=self.page_size,
            target_tree_cache=target_tree_cache,
            tp_cpu_group=tp_cpu_group,
            tp_size=server_args.tp_size,
            tp_group=tp_group,
            sliding_window_size=sliding_window_size,
        )

        self.small_worker = self.contrastive_core.small_worker
        self.small_model_runner = self.contrastive_core.small_model_runner
        self.small_model_config = self.contrastive_core.small_model_config
        self.small_req_to_token_pool = self.contrastive_core.small_req_to_token_pool
        self.small_token_to_kv_pool_allocator = (
            self.contrastive_core.small_token_to_kv_pool_allocator
        )
        self.small_tree_cache = self.contrastive_core.small_tree_cache
        self.small_max_total_tokens = self.contrastive_core.small_max_total_tokens
        self.enable_spec_timing = ENABLE_SPEC_TIMING

    def _record_req_phase_time(
        self,
        batch: ScheduleBatch,
        elapsed_ms: float,
        total_attr: str,
        history_attr: str,
    ):
        bs = batch.batch_size()
        per_req_time = elapsed_ms / bs if bs > 0 else 0.0
        for req in batch.reqs:
            if hasattr(req, total_attr):
                setattr(req, total_attr, getattr(req, total_attr) + per_req_time)
            if hasattr(req, history_attr):
                getattr(req, history_attr).append(per_req_time)

    def clear_cache_pool(self):
        super().clear_cache_pool()
        self.small_req_to_token_pool.clear()
        self.small_token_to_kv_pool_allocator.clear()
        if self.small_tree_cache is not None:
            self.small_tree_cache.reset()

    def _prepare_for_speculative_decoding(self, batch: ScheduleBatch):
        super()._prepare_for_speculative_decoding(batch)
        if batch.forward_mode.is_target_verify():
            batch.spec_algorithm = SpeculativeAlgorithm.NGRAM_DCD

    def _build_contrastive_logits_output(
        self,
        target_logits_output: LogitsProcessorOutput,
        small_logits: torch.Tensor,
    ) -> LogitsProcessorOutput:
        contrastive_logits = compute_contrastive_distribution(
            large_logits=target_logits_output.next_token_logits,
            small_logits=small_logits,
            alpha=self.contrastive_alpha,
            temperature=self.contrastive_temperature,
            plausibility_threshold=self.contrastive_plausibility_threshold,
            mode=self.contrastive_mode,
        )
        return LogitsProcessorOutput(
            next_token_logits=contrastive_logits,
            hidden_states=target_logits_output.hidden_states,
            next_token_logprobs=target_logits_output.next_token_logprobs,
            input_token_logprobs=target_logits_output.input_token_logprobs,
            input_top_logprobs_val=target_logits_output.input_top_logprobs_val,
            input_top_logprobs_idx=target_logits_output.input_top_logprobs_idx,
        )

    def _sample_from_contrastive_logits(
        self,
        model_worker_batch,
        logits_output: LogitsProcessorOutput,
    ) -> torch.Tensor:
        forward_batch = ForwardBatch.init_new(model_worker_batch, self.model_runner)
        return self.model_runner.sample(logits_output, forward_batch)

    def _forward_contrastive_extend(
        self,
        batch: ContrastiveBatch,
    ) -> Tuple[LogitsProcessorOutput, torch.Tensor, int, int, bool]:
        original_input_ids = batch.input_ids.clone()
        model_worker_batch = batch.get_model_worker_batch()

        if self.enable_spec_timing:
            torch.cuda.synchronize()
            target_forward_start = time.perf_counter()

        target_logits_output, _, can_run_cuda_graph = (
            self.target_worker.forward_batch_generation(
                model_worker_batch,
                skip_sample=True,
            )
        )

        if self.enable_spec_timing:
            torch.cuda.synchronize()
            target_forward_time_ms = (time.perf_counter() - target_forward_start) * 1000
            self._record_req_phase_time(
                batch,
                target_forward_time_ms,
                "spec_verify_time_ms",
                "verify_forward_times_ms",
            )

        changed_input_ids = batch.input_ids.clone()

        batch.input_ids = original_input_ids

        if self.enable_spec_timing:
            torch.cuda.synchronize()
            small_forward_start = time.perf_counter()

        small_logits_output, _ = self.contrastive_core.forward_extend(batch)

        if self.enable_spec_timing:
            torch.cuda.synchronize()
            small_forward_time_ms = (time.perf_counter() - small_forward_start) * 1000
            self._record_req_phase_time(
                batch,
                small_forward_time_ms,
                "spec_small_time_ms",
                "small_forward_times_ms",
            )

        batch.input_ids = changed_input_ids

        contrastive_logits_output = self._build_contrastive_logits_output(
            target_logits_output,
            small_logits_output.next_token_logits,
        )
        next_token_ids = self._sample_from_contrastive_logits(
            model_worker_batch, contrastive_logits_output
        )
        return (
            contrastive_logits_output,
            next_token_ids,
            model_worker_batch.bid,
            0,
            can_run_cuda_graph,
        )

    def _forward_ngram_contrastive_verify(
        self,
        batch: ContrastiveBatch,
        model_worker_batch,
        target_logits_output: LogitsProcessorOutput,
    ) -> Tuple[LogitsProcessorOutput, torch.Tensor, int]:
        verify_input: NgramVerifyInput = model_worker_batch.spec_info

        if self.enable_spec_timing:
            torch.cuda.synchronize()
            small_verify_start = time.perf_counter()

        small_logits = self.contrastive_core.forward_verify_ngram(batch, verify_input)

        if self.enable_spec_timing:
            torch.cuda.synchronize()
            small_verify_time_ms = (time.perf_counter() - small_verify_start) * 1000
            self._record_req_phase_time(
                batch,
                small_verify_time_ms,
                "spec_small_time_ms",
                "small_forward_times_ms",
            )

        contrastive_logits_output = self._build_contrastive_logits_output(
            target_logits_output,
            small_logits,
        )
        logits_output, next_token_ids, num_accepted_tokens = verify_input.verify(
            batch,
            contrastive_logits_output,
            self.page_size,
            small_token_to_kv_pool_allocator=self.small_token_to_kv_pool_allocator,
            small_req_to_token_pool=self.small_req_to_token_pool,
            small_req_pool_indices=getattr(batch, "small_req_pool_indices", None),
            small_out_cache_loc=getattr(batch, "small_out_cache_loc", None),
        )
        self._update_ngram_cache(batch)
        batch.forward_mode = ForwardMode.DECODE
        return logits_output, next_token_ids, num_accepted_tokens

    def forward_batch_speculative_generation(
        self,
        batch: ContrastiveBatch,
    ) -> Tuple[LogitsProcessorOutput, torch.Tensor, int, int, bool]:
        self._prepare_for_speculative_decoding(batch)
        model_worker_batch = batch.get_model_worker_batch()
        bid = model_worker_batch.bid

        if model_worker_batch.forward_mode.is_target_verify():

            if self.enable_spec_timing:
                torch.cuda.synchronize()
                target_verify_start = time.perf_counter()

            target_logits_output, _, can_run_cuda_graph = (
                self.target_worker.forward_batch_generation(
                    model_worker_batch, skip_sample=True
                )
            )

            if self.enable_spec_timing:
                torch.cuda.synchronize()
                target_verify_time_ms = (time.perf_counter() - target_verify_start) * 1000
                self._record_req_phase_time(
                    batch,
                    target_verify_time_ms,
                    "spec_verify_time_ms",
                    "verify_forward_times_ms",
                )

            logits_output, next_token_ids, num_accepted_tokens = (
                self._forward_ngram_contrastive_verify(
                    batch,
                    model_worker_batch,
                    target_logits_output,
                )
            )
            return (
                logits_output,
                next_token_ids,
                bid,
                num_accepted_tokens,
                can_run_cuda_graph,
            )

        return self._forward_contrastive_extend(batch)