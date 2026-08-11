"""
PureCDWorker - Pure Contrastive Decoding Worker

This worker implements pure contrastive decoding (without EAGLE speculation).
It reuses ContrastiveCore for small model management and contrastive distribution computation.

Key Features:
- Inherits from TpModelWorker (target model)
- Uses ContrastiveCore to manage small model
- Supports both extend (prefill) and decode (generation) phases
- Computes contrastive logits: logits = (1+α)*logits_large - α*logits_small

Architecture:
    PureCDWorker
        ├─> TpModelWorker (target/large model) [inherited]
        └─> ContrastiveCore (small model + contrastive logic)

Usage:
    worker = PureCDWorker(server_args, gpu_id, tp_rank, ...)
    logits_output, next_token_ids = worker.forward_batch_generation(batch)
"""

import logging
import time
from typing import Optional, Tuple, List

import torch

from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.managers.schedule_batch import ModelWorkerBatch, ScheduleBatch
from sglang.srt.managers.tp_worker import TpModelWorker
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.mem_cache.allocator import BaseTokenToKVPoolAllocator
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative.contrastive_core import ContrastiveCore
from sglang.srt.speculative.contrastive_runtime import SpeculativeTimingStats
from sglang.srt.speculative.contrastive_utils import (
    compute_contrastive_distribution,
)
from sglang.srt.utils import get_bool_env_var

logger = logging.getLogger(__name__)

ENABLE_SPEC_TIMING = get_bool_env_var("SGLANG_ENABLE_SPEC_TIMING")


class PureCDWorker(TpModelWorker):
    """
    Pure contrastive decoding worker.
    
    Extends TpModelWorker to add contrastive decoding capability using a small model.
    The worker maintains two models:
    1. Target (large) model - inherited from TpModelWorker
    2. Small (amateur) model - managed by ContrastiveCore
    
    During generation, both models produce logits, which are combined using
    contrastive decoding formula to amplify the target model's advantage.
    
    Attributes:
        contrastive_core: ContrastiveCore instance managing small model
        contrastive_alpha: Alpha coefficient for contrastive decoding
        contrastive_temperature: Temperature for contrastive softmax
        debug_mode: Enable debug logging
    """
    
    def __init__(
        self,
        server_args: ServerArgs,
        gpu_id: int,
        tp_rank: int,
        moe_ep_rank: int,
        pp_rank: int,
        dp_rank: Optional[int],
        nccl_port: int,
        is_draft_worker: bool = False,
        req_to_token_pool: Optional[ReqToTokenPool] = None,
        token_to_kv_pool_allocator: Optional[BaseTokenToKVPoolAllocator] = None,
    ):
        """
        Initialize PureCDWorker.
        
        Args:
            server_args: Server configuration containing:
                - contrastive_small_model_path: Path to small model
                - contrastive_alpha: Alpha coefficient for CD formula
                - contrastive_temperature: Temperature for softmax
                - enable_contrastive_debug: Enable debug logging
            gpu_id: GPU device ID
            tp_rank: Tensor parallel rank
            moe_ep_rank: MoE expert parallel rank
            pp_rank: Pipeline parallel rank
            dp_rank: Data parallel rank
            nccl_port: NCCL communication port
            is_draft_worker: Whether this is a draft worker (not used in pure CD)
            req_to_token_pool: Request-to-token pool (optional)
            token_to_kv_pool_allocator: KV pool allocator (optional)
        """
        # Initialize target (large) model via TpModelWorker
        logger.info("Initializing PureCDWorker target model")
        super().__init__(
            server_args=server_args,
            gpu_id=gpu_id,
            tp_rank=tp_rank,
            moe_ep_rank=moe_ep_rank,
            pp_rank=pp_rank,
            dp_rank=dp_rank,
            nccl_port=nccl_port,
            is_draft_worker=is_draft_worker,
            req_to_token_pool=req_to_token_pool,
            token_to_kv_pool_allocator=token_to_kv_pool_allocator,
        )
        self.server_args = server_args
        # Initialize ContrastiveCore (small model + logic)
        logger.info("Initializing PureCDWorker amateur model")
        self.contrastive_core = ContrastiveCore(
            server_args=server_args,
            gpu_id=gpu_id,
            tp_rank=tp_rank,
            dp_rank=dp_rank,
            moe_ep_rank=moe_ep_rank,
            nccl_port=nccl_port,
            device=self.device,
            page_size=self.model_runner.page_size,
        )
        
        # Store contrastive decoding parameters
        self.contrastive_alpha = server_args.contrastive_alpha
        self.contrastive_mode = server_args.contrastive_mode
        self.contrastive_temperature = getattr(
            server_args, 'contrastive_temperature', 1.0
        )
        self.debug_mode = getattr(server_args, 'enable_contrastive_debug', False)
        
        # Initialize timing statistics
        self.timing_stats = SpeculativeTimingStats()
        self.enable_spec_timing = ENABLE_SPEC_TIMING
        self._timing_log_interval = 100  # Log every N forward calls
        self._last_timing_log_count = 0
        
        logger.info(
            "PureCDWorker ready: target_model=%s, amateur_model=%s, "
            "mode=%s, alpha=%s, temperature=%s",
            self.model_config.model_path,
            self.contrastive_core.small_model_config.model_path,
            self.contrastive_mode,
            self.contrastive_alpha,
            self.contrastive_temperature,
        )
    
    def forward_batch_contrastive(
        self, batch: ScheduleBatch
    ) -> Tuple[LogitsProcessorOutput, torch.Tensor, int, bool]:
        """
        Forward pass with contrastive decoding (使用完整的ScheduleBatch).
        
        Process flow:
        1. Determine forward mode (extend or decode)
        2. Execute forward passes through both models:
           - Extend phase: Process prefill for both models
           - Decode phase: Generate next token with both models
        3. Compute contrastive logits: (1+α)*logits_large - α*logits_small
        4. Return contrastive logits for sampling
        
        Args:
            batch: Complete ScheduleBatch (or ContrastiveBatch) with all context
            
        Returns:
            Tuple of (logits_output, next_token_ids, bid, can_run_cuda_graph)
            - logits_output: Contrastive logits for sampling
            - next_token_ids: Sampled next tokens
            - bid: Batch ID (generated from get_model_worker_batch)
            - can_run_cuda_graph: Whether CUDA graph can be used
        """
        forward_mode = batch.forward_mode
        
        
        # Generate bid by calling get_model_worker_batch (needed for scheduler)
        # We call this early to generate the bid, even though we pass the full batch
        model_worker_batch = batch.get_model_worker_batch()
        bid = model_worker_batch.bid
        
        # Branch based on forward mode
        if forward_mode.is_extend():
            logits_output, next_token_ids, can_run_cuda_graph = self._forward_extend_with_batch(batch)
        elif forward_mode.is_decode():
            logits_output, next_token_ids, can_run_cuda_graph = self._forward_decode_with_batch(batch)
        else:
            raise ValueError(f"Unsupported forward mode: {forward_mode}")
        
        # Periodic logging of timing statistics
        if self.enable_spec_timing:
            if self.timing_stats.verify_forward_count - self._last_timing_log_count >= self._timing_log_interval:
                self.timing_stats.log_stats(logger, "[PureCD] ")
                self._last_timing_log_count = self.timing_stats.verify_forward_count
        
        return logits_output, next_token_ids, bid, can_run_cuda_graph
    
    def forward_batch_generation(
        self, model_worker_batch: ModelWorkerBatch
    ) -> Tuple[LogitsProcessorOutput, torch.Tensor, bool]:
        """
        兼容接口：从ModelWorkerBatch调用（但PURE_CONTRASTIVE应该使用forward_batch_contrastive）.
        
        注意：这个方法保留是为了兼容性，但由于ModelWorkerBatch缺少batch引用，
        无法用于contrastive decoding。Scheduler应该调用forward_batch_contrastive()。
        """
        raise NotImplementedError(
            "PureCDWorker requires full batch context. "
            "Scheduler should call forward_batch_contrastive() instead of forward_batch_generation()."
        )
    
    def _forward_extend_with_batch(
        self, batch: ScheduleBatch
    ) -> Tuple[LogitsProcessorOutput, torch.Tensor, bool]:
        """
        Forward pass during extend (prefill) phase.
        
        Process:
        1. Forward through target model (via super().forward_batch_generation)
        2. Forward through small model (via contrastive_core.forward_extend)
        3. Compute contrastive logits
        4. Sample next tokens using contrastive logits
        
        Args:
            batch: ScheduleBatch for extend phase
            
        Returns:
            Tuple of (contrastive_logits_output, next_token_ids, can_run_cuda_graph)
        """
        
        # Step 1: Target model forward
        # Save original input_ids so we can restore them for the small model
        original_input_ids = batch.input_ids.clone()
        
        # 检查batch的关键属性
        
        model_worker_batch = batch.get_model_worker_batch()
        
        try:
            target_logits_output, target_next_token_ids, can_run_cuda_graph = super().forward_batch_generation(
                model_worker_batch,
                skip_sample=True,
            )

        except Exception as e:
            import traceback
            traceback.print_exc()
            raise
        # If target forward modified batch.input_ids, keep changed copy and restore original
        changed_input_ids = batch.input_ids.clone()
        

        # Step 2: Small model forward
        # Restore original inputs for small model extend to ensure consistent inputs
        batch.input_ids = original_input_ids
        
        # Increment verification count for each request in extend phase as well
        if self.enable_spec_timing:
            for req in batch.reqs:
                req.spec_verify_ct += 1

        
        # 检查小模型输入前的batch状态
        
        try:
            small_logits_output, small_next_token_ids = self.contrastive_core.forward_extend(
                batch
            )

        except Exception as e:
            import traceback
            traceback.print_exc()
            raise
        
        
        # Restore changed input_ids produced by target forward for later stages
        batch.input_ids = changed_input_ids
        
        # Step 3: Compute contrastive logits
        
        # 检查两个模型预测的top-5 tokens是否一致
        
        contrastive_logits = compute_contrastive_distribution(
            large_logits=target_logits_output.next_token_logits,
            small_logits=small_logits_output.next_token_logits,
            alpha=self.contrastive_alpha,
            temperature=self.contrastive_temperature,
            plausibility_threshold=self.contrastive_core.contrastive_plausibility_threshold,
            mode=self.contrastive_mode,
        )
        
        #     # Compute probs from logits

        
        # Note: compute_contrastive_distribution already returns logits, not probabilities!
        
        # Create new LogitsProcessorOutput with contrastive logits
        # Note: We reuse the target model's logprobs/top_logprobs since they're metadata
        contrastive_logits_output = LogitsProcessorOutput(
            next_token_logits=contrastive_logits,
            hidden_states=target_logits_output.hidden_states,
            next_token_logprobs=target_logits_output.next_token_logprobs,
            input_token_logprobs=target_logits_output.input_token_logprobs,
            input_top_logprobs_val=target_logits_output.input_top_logprobs_val,
            input_top_logprobs_idx=target_logits_output.input_top_logprobs_idx,
        )
        
        # Step 4: Sample from contrastive logits
        # CRITICAL: We must sample from contrastive logits, not target logits!
        
        forward_batch = ForwardBatch.init_new(model_worker_batch, self.model_runner)
        contrastive_next_token_ids = self.model_runner.sample(
            contrastive_logits_output, forward_batch
        )
        
        
        return contrastive_logits_output, contrastive_next_token_ids, can_run_cuda_graph

    
    def _forward_decode_with_batch(
        self, batch: ScheduleBatch
    ) -> Tuple[LogitsProcessorOutput, torch.Tensor, bool]:
        """
        Forward pass during decode (generation) phase.
        
        Process:
        1. Prepare small model batch state (allocate cache via prepare_small_model_decode)
        2. Forward through target model (via super().forward_batch_generation)
        3. Forward through small model (via contrastive_core.forward_decode_pure)
        4. Compute contrastive logits
        5. Return contrastive logits (sampling happens in scheduler)
        
        Args:
            batch: ScheduleBatch for decode phase
            
        Returns:
            Tuple of (contrastive_logits_output, next_token_ids, can_run_cuda_graph)
        """
        # Only log every 50 decode steps to avoid log spam
        
        
        # Step 1: Target model forward
        # Save original input_ids so we can restore them for the small model
        original_input_ids = batch.input_ids.clone()
        
        
        model_worker_batch = batch.get_model_worker_batch()
        
        # Time target model forward
        if self.enable_spec_timing:
            torch.cuda.synchronize()
            forward_start = time.perf_counter()

        target_logits_output, target_next_token_ids, can_run_cuda_graph = super().forward_batch_generation(
            model_worker_batch,
            skip_sample=True,
        )

        if self.enable_spec_timing:
            torch.cuda.synchronize()
            forward_time_ms = (time.perf_counter() - forward_start) * 1000
            self.timing_stats.add_verify_time(forward_time_ms)
            
            # Record for each request in the batch
            bs = batch.batch_size()
            per_req_time = forward_time_ms / bs if bs > 0 else 0
            for req in batch.reqs:
                if hasattr(req, 'spec_verify_time_ms'):
                    req.spec_verify_time_ms += per_req_time
                if hasattr(req, 'verify_forward_times_ms'):
                    req.verify_forward_times_ms.append(per_req_time)

        # Keep changed input_ids to restore after small model forward
        changed_input_ids = batch.input_ids.clone()
        

        # Step 2: Small model forward (using simplified forward_decode_pure)
        # Restore original inputs for small model decode to ensure consistent inputs
        batch.input_ids = original_input_ids
        
        # Time small model forward
        if self.enable_spec_timing:
            torch.cuda.synchronize()
            forward_start = time.perf_counter()

        small_logits_output, small_next_token_ids = self.contrastive_core.forward_decode_pure(
            batch=batch,
        )

        if self.enable_spec_timing:
            torch.cuda.synchronize()
            forward_time_ms = (time.perf_counter() - forward_start) * 1000
            self.timing_stats.add_draft_time(forward_time_ms)
            
            # Record for each request in the batch
            bs = batch.batch_size()
            per_req_time = forward_time_ms / bs if bs > 0 else 0
            for req in batch.reqs:
                # Increment verification count for each decode step
                req.spec_verify_ct += 1
                
                if hasattr(req, 'spec_draft_time_ms'):
                    req.spec_draft_time_ms += per_req_time
                if hasattr(req, 'draft_forward_times_ms'):
                    req.draft_forward_times_ms.append(per_req_time)

        # Restore changed input_ids produced by target forward
        batch.input_ids = changed_input_ids
        
        
        # Step 3: Compute contrastive logits
            
        


        contrastive_logits = compute_contrastive_distribution(
            large_logits=target_logits_output.next_token_logits,
            small_logits=small_logits_output.next_token_logits,
            alpha=self.contrastive_alpha,
            temperature=self.contrastive_temperature,
            plausibility_threshold=self.contrastive_core.contrastive_plausibility_threshold,
            mode=self.contrastive_mode,
        )

        
        # # Print input sequence for debugging
        
        #     # Compute probs from logits


        
        # Note: compute_contrastive_distribution already returns logits, not probabilities!
        
        # Create new LogitsProcessorOutput with contrastive logits
        # Note: We reuse the target model's logprobs/top_logprobs since they're metadata

        contrastive_logits_output = LogitsProcessorOutput(
            next_token_logits=contrastive_logits,
            hidden_states=target_logits_output.hidden_states,
            next_token_logprobs=target_logits_output.next_token_logprobs,
            input_token_logprobs=target_logits_output.input_token_logprobs,
            input_top_logprobs_val=target_logits_output.input_top_logprobs_val,
            input_top_logprobs_idx=target_logits_output.input_top_logprobs_idx,
        )
        
        # Step 4: Sample from contrastive logits
        # CRITICAL: We must sample from contrastive logits, not target logits!
        
        forward_batch = ForwardBatch.init_new(model_worker_batch, self.model_runner)
        contrastive_next_token_ids = self.model_runner.sample(
            contrastive_logits_output, forward_batch
        )
        
        
        return contrastive_logits_output, contrastive_next_token_ids, can_run_cuda_graph
