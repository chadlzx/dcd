"""
Contrastive Decoding Worker

This module implements contrastive decoding by maintaining three models:
1. Target Model (Large): Main generation model, managed by target_worker
2. Draft Model (EAGLE): Speculation model, managed by EAGLEWorker base class
3. Small Model (Amateur): Contrastive model, independently managed by this worker

The worker computes contrastive distribution: P_contrast = P_large - α * P_small
during the verify phase, while reusing EAGLE's draft phase for speculation.

Architecture:
    TpModelWorker
        └─> EAGLEWorker (manages target + draft)
                └─> DCDWorker (additionally manages small) ⭐

Key Design:
- EAGLEWorker handles target and draft models normally (speculation)
- DCDWorker independently loads and manages small model
- Reuse EAGLE's extend and draft phases
- Only modify verify phase to use contrastive distribution
"""

import logging
import os
import time
from typing import Optional, Tuple, List, Union

import torch

from sglang.srt.configs.model_config import ModelConfig
from sglang.srt.utils import get_bool_env_var

# 默认启用推测解码计时统计，可通过 SGLANG_DISABLE_SPEC_TIMING=1 禁用
ENABLE_SPEC_TIMING = get_bool_env_var("SGLANG_ENABLE_SPEC_TIMING")


from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.managers.schedule_batch import (
    ScheduleBatch,
    ModelWorkerBatch,
    Req,
    get_last_loc,
    global_server_args_dict,
)
from sglang.srt.managers.tp_worker import TpModelWorker
from sglang.srt.model_executor.forward_batch_info import (
    ForwardBatch,
    ForwardMode,
    CaptureHiddenMode,
)
from sglang.srt.model_executor.model_runner import ModelRunner
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative.eagle_utils import (
    EagleDraftInput,
    EagleVerifyInput,
    EagleVerifyOutput,
    assign_req_to_token_pool,
)
from sglang.srt.speculative.eagle_worker import EAGLEWorker
from sglang.srt.speculative.contrastive_core import ContrastiveCore
from sglang.srt.speculative.contrastive_runtime import SpeculativeTimingStats
from sglang.srt.speculative.contrastive_utils import compute_contrastive_distribution
from sglang.srt.utils import get_available_gpu_memory, next_power_of_2
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool, MHATokenToKVPool
from sglang.srt.mem_cache.allocator import TokenToKVPoolAllocator, BaseTokenToKVPoolAllocator
from sglang.srt.mem_cache.base_prefix_cache import BasePrefixCache
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.srt.speculative.contrastive_batch import ContrastiveBatch

logger = logging.getLogger(__name__)

class DCDWorker(EAGLEWorker):
    """
    Contrastive Decoding Worker
    
    Manages three models for contrastive decoding:
    - Target (large model): Inherited from EAGLEWorker via target_worker
    - Draft (EAGLE model): Inherited from EAGLEWorker via draft_model_runner
    - Small (amateur model): Independently managed by this worker
    
    The worker performs:
    1. Extend phase: Target forward + draft captures hidden states (reuse EAGLE)
    2. Draft phase: Draft model speculates N tokens (reuse EAGLE)
    3. Verify phase: Compute P_contrast = P_large - α * P_small (modified)
    """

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
        """
        Initialize contrastive decoding worker.
        
        This worker combines EAGLE's speculation capability with contrastive decoding:
        - EAGLE handles draft token generation
        - ContrastiveCore handles small model and contrastive distribution
        
        Args:
            server_args: Server configuration with contrastive parameters
            gpu_id: GPU device ID
            tp_rank: Tensor parallel rank
            dp_rank: Data parallel rank
            moe_ep_rank: MoE expert parallel rank
            nccl_port: NCCL communication port
            target_worker: Target (large) model worker
        """
        logger.info("=" * 80)
        logger.info("Initializing DCDWorker for Contrastive Decoding")
        logger.info("=" * 80)
        
        # Step 1: Save contrastive decoding parameters
        self.contrastive_alpha = server_args.contrastive_alpha
        self.contrastive_temperature = getattr(server_args, 'contrastive_temperature', 1.0)
        self.contrastive_plausibility_threshold = getattr(
            server_args, 'contrastive_plausibility_threshold', 0.1
        )
        self.contrastive_mode = server_args.contrastive_mode

        self._is_dcd_worker = True
        
        # Step 2: Initialize EAGLE worker (loads target + draft models)
        logger.info("\nInitializing EAGLEWorker (target + draft models)...")
        super().__init__(
            server_args=server_args,
            gpu_id=gpu_id,
            tp_rank=tp_rank,
            dp_rank=dp_rank,
            moe_ep_rank=moe_ep_rank,
            nccl_port=nccl_port,
            target_worker=target_worker,
        )
        logger.info("✓ EAGLEWorker initialized successfully")
        
        # Step 2: Initialize ContrastiveCore (loads small model)
        # ContrastiveCore manages all small model logic independently
        logger.info("\nInitializing ContrastiveCore (small model)...")
        
        # Get target model's tree_cache from scheduler (if available)
        target_tree_cache = getattr(self.target_worker.model_runner, 'tree_cache', None)
        tp_cpu_group = getattr(self.target_worker.model_runner, 'tp_cpu_group', None)
        tp_group = getattr(self.target_worker.model_runner, 'tp_group', None)
        sliding_window_size = getattr(
            self.target_worker.model_config, 'sliding_window', None
        )
        
        if target_tree_cache is None:
            logger.warning(
                "Target model has no tree_cache, small model will be created without prefix cache"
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
        logger.info("✓ ContrastiveCore initialized successfully")
        
        # Expose small model components for batch management
        self.small_worker = self.contrastive_core.small_worker
        self.small_model_runner = self.contrastive_core.small_model_runner
        self.small_model_config = self.contrastive_core.small_model_config
        self.small_req_to_token_pool = self.contrastive_core.small_req_to_token_pool
        self.small_token_to_kv_pool = self.contrastive_core.small_token_to_kv_pool
        self.small_token_to_kv_pool_allocator = self.contrastive_core.small_token_to_kv_pool_allocator
        self.small_max_total_tokens = self.contrastive_core.small_max_total_tokens
        self.small_cache_size_gb = self.contrastive_core.small_cache_size_gb
        self.small_tree_cache = self.contrastive_core.small_tree_cache

        # Final summary
        logger.info("\n" + "=" * 80)
        logger.info("DCDWorker Initialization Complete!")
        logger.info("=" * 80)

        
        small_info = self.contrastive_core.get_small_model_info()
        logger.info(
            f"Three models loaded:\n"
            f"  1. Target (Large): {self.target_worker.model_config.model_path}\n"
            f"  2. Draft (EAGLE):  {self.draft_model_runner.model_config.model_path}\n"
            f"  3. Small (Amateur): {small_info['model_path']}\n"
            f"  Mode:         {self.contrastive_mode}"
            f"\n"
            f"Memory allocation:\n"
            f"  - Target KV cache: {self.target_worker.model_runner.max_total_num_tokens} tokens\n"
            f"  - Small KV cache:  {small_info['max_tokens']} tokens ({small_info['cache_size_gb']:.2f} GB)\n"
            f"  - Draft uses target's cache (temporary allocation)\n"
            f"\n"
            f"Contrastive decoding ready!"
        )
        logger.info("=" * 80)
        
        # Initialize timing statistics for speculative decoding
        # Note: We override parent class timing stats initialization
        self.timing_stats = SpeculativeTimingStats()
        self.enable_spec_timing = ENABLE_SPEC_TIMING
        self._timing_log_interval = 100  # Log every N verify calls
        self._last_timing_log_count = 0

    def forward_small_extend(self, batch: ContrastiveBatch):
        """
        使用ContrastiveCore进行小模型extend阶段推理。
        """
        
        logits_output, next_token_ids = self.contrastive_core.forward_extend(batch)
        return logits_output, next_token_ids, None, None

    def _forward_small_model(self, batch: ContrastiveBatch, spec_info: EagleVerifyInput) -> torch.Tensor:
        """
        使用ContrastiveCore进行小模型verify阶段推理。
        """
        return self.contrastive_core.forward_verify(batch, spec_info)
        

    def verify_contrastive(
        self,
        batch: ContrastiveBatch,
        spec_info: EagleVerifyInput,
    ) -> Tuple[LogitsProcessorOutput, EagleVerifyOutput, object, bool]:
        """
        Verify draft tokens using contrastive distribution.
        
        This is the core difference from EAGLE's verify method.
        Instead of using only target model's distribution, we compute:
            P_contrast = P_large - α * P_small
        
        Process:
        1. Prepare verify batch (reuse EAGLE's prepare_for_verify)
        2. Forward through target (large) model → large_logits
        3. Prepare small model's batch state (allocate cache, etc.)
        4. Forward through small model → small_logits
        5. Compute contrastive distribution
        6. Verify tokens using contrastive logits (reuse spec_info.verify)
        
        Args:
            batch: ContrastiveBatch with both target and small model state
            spec_info: Verify information from draft phase (EagleVerifyInput)
            
        Returns:
            Tuple of (logits_output, verify_output, model_worker_batch, can_run_cuda_graph)
        """
        
        # Step 1: Prepare verify batch (reuse EAGLE logic)
        spec_info.prepare_for_verify(batch, self.page_size)
        batch.return_hidden_states = False
        batch.forward_mode = (
            ForwardMode.TARGET_VERIFY
            if not batch.forward_mode.is_idle()
            else ForwardMode.IDLE
        )
        batch.spec_info = spec_info

        # Step 2: Forward through target (large) model
        model_worker_batch = batch.get_model_worker_batch(
            seq_lens_cpu_cache=spec_info.seq_lens_cpu
        )
        
        assert batch.has_grammar == False, "Grammar not supported in contrastive decoding"
        assert model_worker_batch.capture_hidden_mode == spec_info.capture_hidden_mode
        
        # Time target model forward in verify phase
        if self.enable_spec_timing:
            torch.cuda.synchronize()
            target_verify_start = time.perf_counter()
        
        large_logits_output, _, can_run_cuda_graph = (
            self.target_worker.forward_batch_generation(
                model_worker_batch, skip_sample=True
            )
        )
        
        if self.enable_spec_timing:
            torch.cuda.synchronize()
            target_verify_time_ms = (time.perf_counter() - target_verify_start) * 1000
            # Record per-request target verify forward time
            bs = len(batch.reqs)
            per_req_time = target_verify_time_ms / bs
            for req in batch.reqs:
                req.verify_forward_times_ms.append(per_req_time)
                req.spec_verify_time_ms += per_req_time

        large_logits = large_logits_output.next_token_logits  # [verify_batch_size, vocab_size]
        
        # Time small model forward in verify phase
        if self.enable_spec_timing:
            torch.cuda.synchronize()
            small_verify_start = time.perf_counter()
        
        small_logits = self._forward_small_model(batch, spec_info)  # [verify_batch_size, vocab_size]
        
        if self.enable_spec_timing:
            torch.cuda.synchronize()
            small_verify_time_ms = (time.perf_counter() - small_verify_start) * 1000
            # Record per-request small verify forward time
            per_req_time = small_verify_time_ms / bs
            for req in batch.reqs:
                req.small_forward_times_ms.append(per_req_time)
                req.spec_small_time_ms += per_req_time

        contrastive_logits = compute_contrastive_distribution(
            large_logits=large_logits,
            small_logits=small_logits,
            alpha=self.contrastive_alpha,
            temperature=self.contrastive_temperature,
            plausibility_threshold=self.contrastive_plausibility_threshold,
            mode=self.contrastive_mode
        )
        
        contrastive_logits_output = LogitsProcessorOutput(
            next_token_logits=contrastive_logits,
            hidden_states=large_logits_output.hidden_states,  # Use target's hidden states for EAGLE
        )
        
        self._detect_nan_if_needed(contrastive_logits_output)
        spec_info.hidden_states = contrastive_logits_output.hidden_states
                
        # Verify tokens using contrastive distribution
        # Pass small_token_to_kv_pool_allocator to enable small model KV cache management
        
        verify_output: EagleVerifyOutput = spec_info.verify(
            batch,
            contrastive_logits_output,
            self.token_to_kv_pool_allocator,
            self.page_size,
            None,  # vocab_mask for grammar (not used for now)
            self.small_token_to_kv_pool_allocator,  # Enable small model KV cache management
        )

        # Post process based on verified outputs (same as EAGLE)
        contrastive_logits_output.next_token_logits = contrastive_logits_output.next_token_logits[
            verify_output.accepted_indices
        ]
        contrastive_logits_output.hidden_states = contrastive_logits_output.hidden_states[
            verify_output.accepted_indices
        ]
        
        assert self.target_worker.model_runner.is_hybrid_gdn == False, "Hybrid GDN not supported in contrastive decoding"
        assert batch.return_logprob == False, "Logprob not supported in contrastive decoding"
        
        # Update batch.spec_info for next draft phase
        # This is CRITICAL: draft() expects spec_info to be EagleDraftInput with verified_id
        batch.forward_mode = (
            ForwardMode.DECODE if not batch.forward_mode.is_idle() else ForwardMode.IDLE
        )
        batch.spec_info = verify_output.draft_input
                
        return contrastive_logits_output, verify_output, model_worker_batch, can_run_cuda_graph
    
    def forward_target_extend(
        self, batch: ScheduleBatch
    ) -> Tuple[LogitsProcessorOutput, ModelWorkerBatch, int, Optional[torch.Tensor]]:
        """Run the target extend.

        Args:
            batch: The batch to run. States could be modified.

        Returns:
            logits_output: The output of logits. It will contain the full hidden states.
            model_worker_batch: The target batch used to construct sampling metadata.
            bid: The model batch ID. Used for overlap schedule.
        """
        # Forward with the target model and get hidden states.
        # We need the full hidden states to prefill the KV cache of the draft model.
        model_worker_batch = batch.get_model_worker_batch()
        model_worker_batch.capture_hidden_mode = CaptureHiddenMode.FULL
        # model_worker_batch.return_logprob = True
        # model_worker_batch.top_logprobs_nums = [0,1,2,3,4]
        # Keep raw target logits.  The regular sampler mutates logits in-place for
        # non-greedy requests; DCD must combine the unmodified target and amateur
        # logits before applying the request sampling policy.
        logits_output, _, _ = self.target_worker.forward_batch_generation(
            model_worker_batch,
            skip_sample=True,
        )
        return (
            logits_output,
            model_worker_batch,
            model_worker_batch.bid,
            model_worker_batch.seq_lens_cpu,
        )
    def forward_batch_speculative_generation(
        self, batch: ContrastiveBatch
    ) -> Tuple[LogitsProcessorOutput, torch.Tensor, int, int, bool]:
        """
        Main entry point for contrastive decoding.
        
        Workflow:
        1. Extend phase: Target forward + draft captures hidden states (reuse EAGLE)
        2. Draft phase: Draft model speculates N tokens (reuse EAGLE)
        3. Verify phase: Compute contrastive distribution and verify (modified) ⭐
        
        The only difference from EAGLE is in the verify phase where we use
        contrastive distribution instead of target distribution.
        
        Args:
            batch: ContrastiveBatch to process (contains both target and small model state)
            
        Returns:
            Tuple of (logits_output, verified_tokens, batch_id, accept_length, can_run_cuda_graph)
        """
        
        if batch.forward_mode.is_extend() or batch.is_extend_in_batch:
            
            if self.enable_spec_timing:
                stats = self.timing_stats.get_stats_dict()
            
            # Extend phase: Completely reuse EAGLE
            # Target model generates first token + captures hidden states for draft
            original_input_ids = batch.input_ids.clone()
            
            logits_output, model_worker_batch, bid, seq_lens_cpu = (
                self.forward_target_extend(batch)
            )
            
            changed_input_ids = batch.input_ids.clone()
            
            # Small model extends in parallel to maintain state consistency ⭐
            # This ensures small model's KV cache stays synchronized with target model
            batch.input_ids = original_input_ids  # Restore input_ids for small model
            
            small_logits_output, next_small_token_ids, _ ,_ = self.forward_small_extend(batch)

            batch.input_ids = changed_input_ids  # Restore changed input_ids after small model extend

            


            # 我们这里手动从两个logits output中采样
            next_token_logits = logits_output.next_token_logits  # [batch_size, vocab_size]
            small_next_token_logits = small_logits_output.next_token_logits  # [batch_size, vocab_size]

            # 从对比分布中采样下一个token
            contrastive_logits = compute_contrastive_distribution(
                large_logits=next_token_logits,
                small_logits=small_next_token_logits,
                alpha=self.contrastive_alpha,
                temperature=self.contrastive_temperature,
                plausibility_threshold=self.contrastive_plausibility_threshold,
                mode=self.contrastive_mode,
            )

            # Apply the same request-level sampler used by the target worker.  This
            # preserves temperature/top-k/top-p/min-p and deterministic-sampling
            # behavior instead of forcing the first DCD token to be greedy.
            contrastive_logits_output = LogitsProcessorOutput(
                next_token_logits=contrastive_logits,
                hidden_states=logits_output.hidden_states,
            )
            forward_batch = ForwardBatch.init_new(
                model_worker_batch, self.target_worker.model_runner
            )
            contrastive_token_ids = self.target_worker.model_runner.sample(
                contrastive_logits_output, forward_batch
            )


            # Draft model captures hidden states for future speculation using the
            # token sampled from the final contrastive distribution.
            with self.draft_tp_context(self.draft_model_runner.tp_group):
                self.forward_draft_extend(
                    batch, logits_output.hidden_states, contrastive_token_ids, seq_lens_cpu
                )
            
            return contrastive_logits_output, contrastive_token_ids, bid, 0, False
        else:
            
            # Draft phase: Reuse EAGLE's draft (detailed timing inside draft_forward)
            # Draft model speculates N future tokens based on captured hidden states
            with self.draft_tp_context(self.draft_model_runner.tp_group):
                spec_info = self.draft(batch)
            
            
            # Verify phase: Use contrastive verification (detailed timing inside verify_contrastive)
            # Compute P_contrast = P_large - α * P_small and verify tokens
            logits_output, verify_output, model_worker_batch, can_run_cuda_graph = (
                self.verify_contrastive(batch, spec_info)
            )
            
            
            # Post-processing with timing: Reuse EAGLE logic
            # If tokens were accepted, prepare for next draft
            if self.enable_spec_timing:
                torch.cuda.synchronize()
                draft_extend_start = time.perf_counter()
            
            with self.draft_tp_context(self.draft_model_runner.tp_group):
                if (
                    self.server_args.enable_dp_attention
                    or batch.spec_info.verified_id.shape[0] > 0
                ):
                    self.forward_draft_extend_after_decode(batch)
            
            if self.enable_spec_timing:
                torch.cuda.synchronize()
                draft_extend_time_ms = (time.perf_counter() - draft_extend_start) * 1000
                bs = len(batch.reqs)
                per_req_time = draft_extend_time_ms / bs
                for req in batch.reqs:
                    req.draft_forward_times_ms.append(per_req_time)
                    req.spec_draft_time_ms += per_req_time
            
            
            return (
                logits_output,
                verify_output.verified_id,
                model_worker_batch.bid,
                sum(verify_output.accept_length_per_req_cpu),
                can_run_cuda_graph,
            )
