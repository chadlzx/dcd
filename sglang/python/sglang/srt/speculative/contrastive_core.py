"""
Contrastive Decoding Core Module

This module encapsulates the core logic of contrastive decoding, providing:
1. Amateur model initialization and management
2. Amateur model KV cache management (allocation, updates, releases)
3. Amateur model forward pass (extend and verify phases)
4. Contrastive distribution computation

Design Goals:
- **Independent**: No dependency on EAGLE or any specific Worker framework
- **Reusable**: Can be used by DCDWorker, PureCDWorker, etc.
- **Testable**: Core logic can be unit tested independently
- **Safe**: Proper cache management with allocation/deallocation pairing

Architecture:
    ContrastiveCore
        ├─> Amateur Model Management (TpModelWorker)
        ├─> Cache Management (ReqToTokenPool, TokenToKVPool)
        ├─> Forward Pass (extend, verify)
        └─> Contrastive Distribution Computation
"""

import logging
import copy
from typing import Optional, Tuple, List

import torch

from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.managers.schedule_batch import (
    ScheduleBatch,
    get_last_loc,
)
from sglang.srt.model_executor.forward_batch_info import (
    ForwardMode,
    CaptureHiddenMode,
)

from sglang.srt.managers.tp_worker import TpModelWorker
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative.eagle_utils import (
    assign_req_to_token_pool,
    EagleVerifyInput,
)
from sglang.srt.speculative.contrastive_runtime import (
    BatchRoleState,
    ModelRole,
    RoleBatchStateGuard,
)
from sglang.srt.speculative.contrastive_utils import compute_contrastive_distribution
from sglang.srt.utils import get_available_gpu_memory

logger = logging.getLogger(__name__)


class ContrastiveCore:
    """
    Core implementation of contrastive decoding logic.
    
    This class manages the small (amateur) model and provides methods for:
    - Small model initialization with independent KV cache
    - Cache allocation and management for small model
    - Forward passes through small model (extend and verify phases)
    - Contrastive distribution computation
    
    The core is independent of any specific Worker framework and can be
    integrated into different architectures (EAGLE-based, pure CD, etc.).
    
    Attributes:
        device: GPU device
        gpu_id: GPU device ID
        page_size: Page size for KV cache allocation
        contrastive_alpha: Alpha coefficient for contrastive distribution
        contrastive_temperature: Temperature for softmax
        contrastive_plausibility_threshold: Threshold for plausibility masking
        
        small_worker: TpModelWorker for small model
        small_model_runner: ModelRunner for small model
        small_model_config: Configuration of small model
        small_req_to_token_pool: Request-to-token mapping pool for small model
        small_token_to_kv_pool: Token-to-KV cache pool for small model
        small_token_to_kv_pool_allocator: KV cache allocator for small model
        small_max_total_tokens: Maximum total tokens in small model's KV cache
        small_cache_size_gb: Total size of small model's KV cache in GB
    """
    
    def __init__(
        self,
        server_args: ServerArgs,
        gpu_id: int,
        tp_rank: int,
        dp_rank: Optional[int],
        moe_ep_rank: int,
        nccl_port: int,
        device: torch.device,
        page_size: int,
        target_tree_cache=None,  # Target model's prefix cache
        tp_cpu_group=None,  # Tensor parallel CPU group
        tp_size: int = 1,
        tp_group=None,  # Tensor parallel group
        sliding_window_size: Optional[int] = None,  # Sliding window size
    ):
        """
        Initialize ContrastiveCore with amateur model and its resources.
        
        Args:
            server_args: Server configuration containing:
                - contrastive_amateur_model_path: Path to amateur model
                - contrastive_alpha: Alpha coefficient
                - contrastive_temperature: Temperature for softmax
                - contrastive_plausibility_threshold: Plausibility threshold
            gpu_id: GPU device ID
            tp_rank: Tensor parallel rank
            dp_rank: Data parallel rank
            moe_ep_rank: MoE expert parallel rank
            nccl_port: NCCL communication port
            device: GPU device
            page_size: Page size for KV cache allocation
            target_tree_cache: Target model's prefix cache (for type matching)
            tp_cpu_group: Tensor parallel CPU group
            tp_size: Tensor parallel world size
            tp_group: Tensor parallel group
            sliding_window_size: Sliding window size for attention
        """
        # Save configuration
        self.device = device
        self.gpu_id = gpu_id
        self.page_size = page_size
        self.tp_size = tp_size
        self.tp_rank = tp_rank
        
        # Contrastive decoding parameters
        self.contrastive_alpha = server_args.contrastive_alpha
        self.contrastive_temperature = getattr(server_args, 'contrastive_temperature', 1.0)
        self.contrastive_plausibility_threshold = getattr(
            server_args, 'contrastive_plausibility_threshold', 0.1
        )
        self.contrastive_mode = getattr(server_args, "contrastive_mode", "contrastive")
        self.target_tree_cache = target_tree_cache
        
        logger.info(
            "Initializing ContrastiveCore: alpha=%s, temperature=%s, "
            "plausibility_threshold=%s, mode=%s",
            self.contrastive_alpha,
            self.contrastive_temperature,
            self.contrastive_plausibility_threshold,
            self.contrastive_mode,
        )
        
        # Initialize small model
        self._init_small_model(
            server_args, gpu_id, tp_rank, dp_rank, moe_ep_rank, nccl_port,
            target_tree_cache, tp_cpu_group, tp_group, sliding_window_size
        )
        
        # Add cache monitoring counters
        self.total_requests_processed = 0
        self.total_extend_calls = 0
        self.total_decode_calls = 0
        self.cache_allocation_warnings = 0
        
        logger.info(
            "ContrastiveCore ready: amateur_model=%s, layers=%s, "
            "context_len=%s, kv_cache_tokens=%s, kv_cache_size_gb=%.2f",
            self.small_model_config.model_path,
            self.small_model_config.num_hidden_layers,
            self.small_model_config.context_len,
            self.small_max_total_tokens,
            self.small_cache_size_gb,
        )
        self.last_small_verify_output: Optional[LogitsProcessorOutput] = None
        self.last_small_verify_spec_info: Optional[EagleVerifyInput] = None
        self.last_small_verify_model_worker_batch = None

    def _amateur_role_state(self, batch: ScheduleBatch) -> BatchRoleState:
        if hasattr(batch, "role_state"):
            role_state = batch.role_state(ModelRole.AMATEUR)
        else:
            role_state = BatchRoleState(
                role=ModelRole.AMATEUR,
                req_pool_indices=getattr(batch, "small_req_pool_indices", None),
                out_cache_loc=getattr(batch, "small_out_cache_loc", None),
                seq_lens_sum=getattr(batch, "small_seq_lens_sum", None),
            )
        role_state.req_to_token_pool = self.small_req_to_token_pool
        role_state.token_to_kv_pool_allocator = self.small_token_to_kv_pool_allocator
        role_state.tree_cache = self.small_tree_cache
        return role_state

    def _init_small_model(
        self,
        server_args: ServerArgs,
        gpu_id: int,
        tp_rank: int,
        dp_rank: Optional[int],
        moe_ep_rank: int,
        nccl_port: int,
        target_tree_cache=None,
        tp_cpu_group=None,
        tp_group=None,
        sliding_window_size: Optional[int] = None,
    ):
        """
        Initialize amateur model using TpModelWorker.
        
        Creates a complete TpModelWorker for the small model with:
        1. Model configuration (ModelConfig)
        2. Independent KV cache pools (ReqToTokenPool, TokenToKVPool)
        3. Model runner (ModelRunner)
        4. Tokenizer/Processor (if needed)
        5. Prefix cache matching target model's type
        
        The small model is completely independent with its own KV cache.
        
        Args:
            server_args: Server configuration
            gpu_id: GPU device ID
            tp_rank: Tensor parallel rank
            dp_rank: Data parallel rank
            moe_ep_rank: MoE expert parallel rank
            nccl_port: NCCL communication port
            target_tree_cache: Target model's prefix cache (for type matching)
            tp_cpu_group: Tensor parallel CPU group
            tp_group: Tensor parallel group
            sliding_window_size: Sliding window size for attention
        """
        # Create modified server_args for small model
        small_server_args = copy.copy(server_args)
        amateur_model_path = (
            getattr(server_args, "contrastive_amateur_model_path", None)
            or server_args.contrastive_small_model_path
        )
        logger.info("Loading amateur model from %s", amateur_model_path)
        
        # Override model path to small model.
        # Keep small worker as a normal worker to match scheduler's initialization
        # order (target worker first, then speculative worker) and avoid relying on
        # EAGLE draft-worker-specific assumptions in ContrastiveCore.
        small_server_args.model_path = amateur_model_path
        small_server_args.revision = getattr(
            server_args, 'contrastive_small_model_revision', None
        )
        
        # Calculate memory fraction for small model
        # Use available memory after target+draft models loaded
        available_mem_gb = get_available_gpu_memory(self.device, gpu_id)
        total_mem = torch.cuda.get_device_properties(self.device).total_memory / (1024**3)
        
        # Use 85% of available memory, but clamp to reasonable range
        small_mem_fraction = (available_mem_gb * 0.85) / total_mem
        small_mem_fraction = 0.8
        small_server_args.mem_fraction_static = small_mem_fraction
        
        logger.info(
            "Amateur model memory allocation: total_gpu=%.2f GB, "
            "available=%.2f GB, mem_fraction=%.2f%%",
            total_mem,
            available_mem_gb,
            small_mem_fraction * 100,
        )
        
        # Create TpModelWorker for small model
        self.small_worker = TpModelWorker(
            server_args=small_server_args,
            gpu_id=gpu_id,
            tp_rank=tp_rank,
            moe_ep_rank=moe_ep_rank,
            pp_rank=0,  # Small model doesn't use pipeline parallelism
            dp_rank=dp_rank,
            nccl_port=nccl_port,
            is_draft_worker=False,
        )
        
        # Extract references to small model components
        self.small_model_runner = self.small_worker.model_runner
        self.small_model_config = self.small_worker.model_config
        self.small_req_to_token_pool = self.small_worker.model_runner.req_to_token_pool
        self.small_token_to_kv_pool = self.small_worker.model_runner.token_to_kv_pool
        self.small_token_to_kv_pool_allocator = self.small_worker.model_runner.token_to_kv_pool_allocator
        self.small_max_total_tokens = self.small_worker.max_total_num_tokens
        
        # Calculate cache size for logging
        k_size, v_size = self.small_token_to_kv_pool.get_kv_size_bytes()
        self.small_cache_size_gb = (k_size + v_size) / (1024**3)
        
        # Create prefix cache for small model matching target model's type
        from sglang.srt.speculative.contrastive_utils import create_small_tree_cache
        
        # Check if small model uses hybrid (sliding window attention)
        small_is_hybrid = hasattr(self.small_worker, 'is_hybrid') and self.small_worker.is_hybrid
        
        # Check if target model uses hierarchical cache
        enable_hierarchical_cache = server_args.enable_hierarchical_cache
        
        # Small model doesn't need KV cache events
        enable_kv_cache_events = False
        
        # For DP attention, use attention-specific CPU group, otherwise use regular TP CPU group
        attn_tp_cpu_group = None  # Not available in this context, will use tp_cpu_group
        
        self.small_tree_cache = create_small_tree_cache(
            server_args=server_args,
            small_req_to_token_pool=self.small_req_to_token_pool,
            small_token_to_kv_pool_allocator=self.small_token_to_kv_pool_allocator,
            page_size=self.page_size,
            is_hybrid=small_is_hybrid,
            enable_hierarchical_cache=enable_hierarchical_cache,
            enable_kv_cache_events=enable_kv_cache_events,
            attn_tp_cpu_group=attn_tp_cpu_group,
            tp_cpu_group=tp_cpu_group,
            model_config=self.small_model_config,
            tp_size=self.tp_size,
            tp_rank=self.tp_rank,
            tp_group=tp_group,
            sliding_window_size=sliding_window_size,
        )
        logger.info(
            "Amateur model initialized: model=%s, layers=%s, kv_heads=%s, "
            "head_dim=%s, context_len=%s, kv_cache_tokens=%s, "
            "kv_cache_size_gb=%.2f, prefix_cache=%s",
            self.small_model_config.model_path,
            self.small_model_config.num_hidden_layers,
            self.small_model_config.get_num_kv_heads(server_args.tp_size),
            self.small_model_config.head_dim,
            self.small_model_config.context_len,
            self.small_max_total_tokens,
            self.small_cache_size_gb,
            type(self.small_tree_cache).__name__,
        )

    def forward_extend(
        self,
        batch,
    ) -> Tuple[LogitsProcessorOutput, torch.Tensor]:
        """
        Forward pass through small model during extend phase.
        
        During extend, the small model processes the same input as the target model
        to maintain state consistency. This ensures correct contrastive distribution
        computation in the verify phase.
        
        Strategy:
        1. Reconstruct input_ids for small model (based on small model's prefix length)
        2. Temporarily replace batch's memory pools with small model's
        3. Create ModelWorkerBatch using batch.get_model_worker_batch()
        4. Forward through small model
        5. Restore original batch state
        
        Args:
            batch: ScheduleBatch (can be ContrastiveBatch or base ScheduleBatch)
                Must have small_out_cache_loc already allocated
            original_out_cache_loc: Original out_cache_loc to restore after forward
            
        Returns:
            Tuple of (logits_output, next_token_ids)
        """
        self.total_extend_calls += 1
        self.total_requests_processed += 1
        
                
        # Reconstruct small model's input_ids (remove small model's prefix)
        small_input_ids = []
        small_prefix_lens = []
        small_extend_lens = []
        
        for req in batch.reqs:
            small_prefix_len = len(req.small_prefix_indices) if hasattr(req, 'small_prefix_indices') else 0
            small_extend_len = len(req.fill_ids) - small_prefix_len
            
            # Extract tokens after small model's prefix
            small_input_ids.extend(req.fill_ids[small_prefix_len:])
            small_prefix_lens.append(small_prefix_len)
            small_extend_lens.append(small_extend_len)
        
        # Replace batch tensors with small model's version
        small_input_ids_tensor = torch.tensor(small_input_ids, dtype=torch.int64).to(
            batch.device, non_blocking=True
        )
        small_extend_num_tokens = sum(small_extend_lens)

        role_state = self._amateur_role_state(batch)
        with RoleBatchStateGuard(
            batch,
            role_state,
            capture=True,
            input_ids=small_input_ids_tensor,
            prefix_lens=small_prefix_lens,
            extend_lens=small_extend_lens,
            extend_num_tokens=small_extend_num_tokens,
        ):
            model_worker_batch = batch.get_model_worker_batch()
            model_worker_batch.capture_hidden_mode = CaptureHiddenMode.FULL

            # The amateur logits are combined with the target logits below.  Sampling
            # here would mutate them in-place into probabilities for non-greedy
            # requests, so always keep the raw logits.
            logits_output, next_token_ids, _ = self.small_worker.forward_batch_generation(
                model_worker_batch,
                skip_sample=True,
            )
        
        return logits_output, next_token_ids
    
    def forward_verify(
        self,
        batch: ScheduleBatch,
        spec_info: EagleVerifyInput,
    ) -> torch.Tensor:
        """
        Forward pass through small model during verify phase.
        
        Processes draft tokens through small model to get small_logits for
        contrastive distribution computation.
        
        Strategy:
        1. Allocate KV cache for small model (num_verify_tokens)
        2. Update small model's req_to_token_pool with cache locations
        3. Temporarily replace batch's memory pools with small model's
        4. Forward through small model
        5. Restore original batch state
        
        Args:
            batch: ScheduleBatch (can be ContrastiveBatch or base ScheduleBatch)
            spec_info: Verify information from draft phase
            num_verify_tokens: Number of tokens to verify
            
        Returns:
            small_logits: Logits from small model, shape [num_verify_tokens, vocab_size]
        """
        original_forward_mode = batch.forward_mode

        small_spec_info = EagleVerifyInput(
            draft_token=spec_info.draft_token,
            custom_mask=spec_info.custom_mask,
            positions=spec_info.positions,
            retrive_index=spec_info.retrive_index,
            retrive_next_token=spec_info.retrive_next_token,
            retrive_next_sibling=spec_info.retrive_next_sibling,
            retrive_cum_len=spec_info.retrive_cum_len,
            spec_steps=spec_info.spec_steps,
            topk=spec_info.topk,
            draft_token_num=spec_info.draft_token_num,
            capture_hidden_mode=spec_info.capture_hidden_mode,
            seq_lens_sum=spec_info.seq_lens_sum,
            seq_lens_cpu=spec_info.seq_lens_cpu,
            grammar=spec_info.grammar,
            draft_full_probs=spec_info.draft_full_probs,
            root_full_probs=spec_info.root_full_probs,
            draft_selected_pos_list=spec_info.draft_selected_pos_list,
            hot_token_id=spec_info.hot_token_id,
        )

        role_state = self._amateur_role_state(batch)
        with RoleBatchStateGuard(
            batch,
            role_state,
            capture=True,
            capture_spec_info=True,
            input_ids=batch.input_ids,
            out_cache_loc=batch.out_cache_loc,
            seq_lens_sum=batch.seq_lens_sum,
            req_pool_indices=batch.small_req_pool_indices,
            forward_mode=batch.forward_mode,
            return_hidden_states=batch.return_hidden_states,
            spec_info=batch.spec_info,
        ):
            small_spec_info.prepare_for_verify(batch, self.page_size)
            batch.seq_lens_sum = small_spec_info.seq_lens_sum
            role_state.seq_lens_sum = small_spec_info.seq_lens_sum
            batch.forward_mode = (
                ForwardMode.TARGET_VERIFY
                if not original_forward_mode.is_idle()
                else ForwardMode.IDLE
            )
            batch.return_hidden_states = False
            batch.spec_info = small_spec_info

            model_worker_batch = batch.get_model_worker_batch(
                seq_lens_cpu_cache=small_spec_info.seq_lens_cpu
            )
            self.last_small_verify_model_worker_batch = model_worker_batch
            logits_output, _, _ = self.small_worker.forward_batch_generation(
                model_worker_batch, skip_sample=True
            )
            self.last_small_verify_output = logits_output
            self.last_small_verify_spec_info = small_spec_info
            return logits_output.next_token_logits

    def forward_verify_ngram(
        self,
        batch: ScheduleBatch,
        spec_info,
    ) -> torch.Tensor:
        """Run amateur-model verify for NGRAM-style speculative inputs."""
        original_forward_mode = batch.forward_mode

        small_spec_info = spec_info.__class__(
            spec_info.draft_token,
            spec_info.custom_mask,
            spec_info.positions,
            spec_info.retrive_index,
            spec_info.retrive_next_token,
            spec_info.retrive_next_sibling,
            spec_info.draft_token_num,
        )

        role_state = self._amateur_role_state(batch)
        with RoleBatchStateGuard(
            batch,
            role_state,
            capture=True,
            capture_spec_info=True,
            input_ids=batch.input_ids,
            out_cache_loc=batch.out_cache_loc,
            seq_lens_sum=batch.seq_lens_sum,
            req_pool_indices=batch.small_req_pool_indices,
            forward_mode=batch.forward_mode,
            return_hidden_states=batch.return_hidden_states,
            spec_info=batch.spec_info,
        ):
            small_spec_info.prepare_for_verify(batch, self.page_size)
            batch.seq_lens_sum = torch.sum(batch.seq_lens).item()
            role_state.seq_lens_sum = batch.seq_lens_sum
            batch.forward_mode = (
                ForwardMode.TARGET_VERIFY
                if not original_forward_mode.is_idle()
                else ForwardMode.IDLE
            )
            batch.return_hidden_states = False
            batch.spec_info = small_spec_info

            model_worker_batch = batch.get_model_worker_batch()
            logits_output, _, _ = self.small_worker.forward_batch_generation(
                model_worker_batch, skip_sample=True
            )
            self.last_small_verify_output = logits_output
            self.last_small_verify_spec_info = small_spec_info
            self.last_small_verify_model_worker_batch = model_worker_batch
            return logits_output.next_token_logits
    
    def compute_contrastive_logits(
        self,
        large_logits: torch.Tensor,
        small_logits: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute contrastive distribution: P_contrast = P_large - α * P_small
        
        Args:
            large_logits: Logits from large model, shape [batch_size, vocab_size]
            small_logits: Logits from small model, shape [batch_size, vocab_size]
            
        Returns:
            contrastive_logits: Contrastive logits, shape [batch_size, vocab_size]
        """
        return compute_contrastive_distribution(
            large_logits=large_logits,
            small_logits=small_logits,
            alpha=self.contrastive_alpha,
            temperature=self.contrastive_temperature,
            plausibility_threshold=self.contrastive_plausibility_threshold,
            mode=self.contrastive_mode,
        )
    
    def forward_decode_pure(
        self,
        batch,
    ) -> Tuple[LogitsProcessorOutput, torch.Tensor]:
        """
        Forward pass through small model during pure contrastive decode phase.
        
        This is a simplified version of forward_verify designed specifically for
        PureCDWorker (without EAGLE speculation).
        
        Process:
        1. Temporarily replace batch's memory pools with small model's
        2. Create ModelWorkerBatch using batch.get_model_worker_batch()
        3. Forward through small model
        4. Restore original batch state
        
        Args:
            batch: ContrastiveBatch with small_out_cache_loc already allocated
            
        Returns:
            Tuple of (logits_output, next_token_ids)
        """
        self.total_decode_calls += 1
        self.total_requests_processed += 1
        
        
        role_state = self._amateur_role_state(batch)
        with RoleBatchStateGuard(
            batch,
            role_state,
        ):
            model_worker_batch = batch.get_model_worker_batch()

            logits_output, next_token_ids, _ = self.small_worker.forward_batch_generation(
                model_worker_batch, skip_sample=True
            )


        return logits_output, next_token_ids
    
    def get_small_model_info(self) -> dict:
        """
        Get information about the small model.
        
        Returns:
            dict: Information about small model including:
                - model_path: Path to small model
                - num_layers: Number of layers
                - context_len: Maximum context length
                - cache_size_gb: KV cache size in GB
                - max_tokens: Maximum tokens in KV cache
        """
        return {
            'model_path': self.small_model_config.model_path,
            'num_layers': self.small_model_config.num_hidden_layers,
            'context_len': self.small_model_config.context_len,
            'cache_size_gb': self.small_cache_size_gb,
            'max_tokens': self.small_max_total_tokens,
        }
