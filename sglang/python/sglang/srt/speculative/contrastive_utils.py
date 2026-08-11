"""
Contrastive Decoding Utilities

This module provides utilities for contrastive decoding, which combines
distributions from a large model and a small model to improve generation quality.
"""

import logging
import os
from typing import Optional, Any

import torch
import torch.nn.functional as F

from sglang.srt.mem_cache.base_prefix_cache import BasePrefixCache
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.srt.mem_cache.allocator import BaseTokenToKVPoolAllocator
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative.contrastive_batch import ContrastiveBatch
from sglang.srt.speculative.contrastive_runtime import ContrastiveScorer

logger = logging.getLogger(__name__)


def align_logits_to_global_vocab(
    logits: torch.Tensor,
    hot_token_id: Optional[torch.Tensor],
    global_vocab_size: Optional[int] = None,
    side_name: str = "logits",
) -> torch.Tensor:
    if hot_token_id is None:
        return logits

    if hot_token_id.dim() != 1:
        raise ValueError(
            f"{side_name}_hot_token_id must be a 1D tensor, got shape={tuple(hot_token_id.shape)}"
        )
    if logits.shape[-1] != hot_token_id.numel():
        raise ValueError(
            f"{side_name} logits last dim ({logits.shape[-1]}) does not match "
            f"{side_name}_hot_token_id size ({hot_token_id.numel()})"
        )

    if global_vocab_size is None:
        resolved_vocab_size = int(hot_token_id.max().item()) + 1
    else:
        resolved_vocab_size = int(global_vocab_size)

    if int(hot_token_id.max().item()) >= resolved_vocab_size:
        raise ValueError(
            f"{side_name}_hot_token_id max={int(hot_token_id.max().item())} exceeds "
            f"global_vocab_size={resolved_vocab_size}"
        )

    if torch.unique(hot_token_id).numel() != hot_token_id.numel():
        logger.warning(
            "%s_hot_token_id contains duplicated global token ids; this may cause index overwrite.",
            side_name,
        )

    expanded = torch.full(
        (logits.shape[0], resolved_vocab_size),
        float("-inf"),
        dtype=logits.dtype,
        device=logits.device,
    )
    expanded.index_copy_(1, hot_token_id.to(logits.device, dtype=torch.long), logits)
    return expanded


def compute_contrastive_distribution(
    large_logits: torch.Tensor,
    small_logits: torch.Tensor,
    alpha: float = 1.0,
    temperature: float = 1.0,
    plausibility_threshold: float = 0.1,
    mode: str = "contrastive",
) -> torch.Tensor:
    """
    Compute contrastive distribution: logits_contrast = logits_large - α * logits_small
    
    Args:
        large_logits: Logits from large model [batch_size, vocab_size_large]
        small_logits: Logits from small model [batch_size, vocab_size_small]
        alpha: Contrastive coefficient (default 1.0)
        temperature: Temperature for softmax (default 1.0)
        plausibility_threshold: Minimum probability threshold (default 0.1)
        mode: Operation mode, 'contrastive' (default) or 'probability'
    
    Returns:
        contrastive_logits: Logits after contrastive decoding [batch_size, vocab_size_large]
    """
    return ContrastiveScorer(
        preserve_legacy_small_only=True,
        enable_plausibility_mask=False,
    ).compute(
        large_logits=large_logits,
        small_logits=small_logits,
        alpha=alpha,
        temperature=temperature,
        plausibility_threshold=plausibility_threshold,
        mode=mode,
    )


def create_small_tree_cache(
    server_args: ServerArgs,
    small_req_to_token_pool: ReqToTokenPool,
    small_token_to_kv_pool_allocator: BaseTokenToKVPoolAllocator,
    page_size: int,
    is_hybrid: bool = False,
    enable_hierarchical_cache: bool = False,
    enable_kv_cache_events: bool = False,
    attn_tp_cpu_group: Optional[Any] = None,
    tp_cpu_group: Optional[Any] = None,
    model_config: Optional[Any] = None,
    tp_size: int = 1,
    tp_rank: int = 0,
    tp_group: Optional[Any] = None,
    sliding_window_size: Optional[int] = None,
) -> BasePrefixCache:
    """
    Create prefix cache for small model that matches the target model's cache type.
    
    This function follows the same logic as scheduler.init_memory_pool_and_cache() to ensure
    the small model's cache type matches the target model's cache type. It handles all cache 
    types supported by SGLang in the correct order:
    1. ChunkCache/SWAChunkCache: For chunked prefill without radix
    2. RadixCacheCpp: C++ optimized radix cache
    3. HiRadixCache: Hierarchical cache with storage backend
    4. SWARadixCache: For sliding window attention
    5. LMCRadixCache: LMCache integration
    6. RadixCache: Default radix tree-based prefix sharing
    
    Args:
        server_args: Server configuration containing cache settings
        small_req_to_token_pool: Request-to-token mapping pool for small model
        small_token_to_kv_pool_allocator: KV cache memory allocator for small model
        page_size: Size of memory pages for cache allocation
        is_hybrid: Whether using hybrid memory pool (sliding window attention)
        enable_hierarchical_cache: Whether to enable hierarchical cache
        enable_kv_cache_events: Whether to enable KV cache events
        attn_tp_cpu_group: Attention tensor parallel CPU group for DP attention
        tp_cpu_group: Tensor parallel CPU group for communication
        model_config: Model configuration object
        tp_size: Tensor parallel world size
        tp_rank: Tensor parallel rank
        tp_group: Tensor parallel group
        sliding_window_size: Size of sliding window for attention (if applicable)
    
    Returns:
        BasePrefixCache: A prefix cache instance matching the target model's type
    
    Example:
        >>> small_tree_cache = create_small_tree_cache(
        ...     server_args=server_args,
        ...     small_req_to_token_pool=self.small_req_to_token_pool,
        ...     small_token_to_kv_pool_allocator=self.small_token_to_kv_pool_allocator,
        ...     page_size=page_size,
        ...     is_hybrid=self.is_hybrid,
        ...     enable_hierarchical_cache=self.enable_hierarchical_cache,
        ...     enable_kv_cache_events=False,
        ...     attn_tp_cpu_group=self.attn_tp_cpu_group,
        ...     tp_cpu_group=self.tp_cpu_group,
        ...     model_config=self.small_model_config,
        ...     tp_size=self.tp_size,
        ...     tp_rank=self.tp_rank,
        ...     tp_group=self.tp_group,
        ...     sliding_window_size=sliding_window_size,
        ... )
    """
    import os
    
    logger.info("Creating small model prefix cache following scheduler logic...")
    
    # Follow scheduler's logic exactly (from scheduler.py:init_memory_pool_and_cache)
    
    # Case 1: ChunkCache (for chunked prefill without radix)
    if (
        server_args.chunked_prefill_size is not None
        and server_args.disable_radix_cache
    ):
        if is_hybrid:
            from sglang.srt.mem_cache.chunk_cache import SWAChunkCache
            logger.info("Creating SWAChunkCache for small model")
            return SWAChunkCache(
                req_to_token_pool=small_req_to_token_pool,
                token_to_kv_pool_allocator=small_token_to_kv_pool_allocator,
                page_size=page_size,
            )
        else:
            from sglang.srt.mem_cache.chunk_cache import ChunkCache
            logger.info("Creating ChunkCache for small model")
            return ChunkCache(
                req_to_token_pool=small_req_to_token_pool,
                token_to_kv_pool_allocator=small_token_to_kv_pool_allocator,
                page_size=page_size,
            )
    
    # Case 2: RadixCacheCpp (C++ optimized implementation)
    if os.environ.get("SGLANG_EXPERIMENTAL_CPP_RADIX_TREE") == "1":
        from sglang.srt.mem_cache.radix_cache_cpp import RadixCacheCpp
        logger.info("Creating RadixCacheCpp for small model")
        return RadixCacheCpp(
            disable=False,
            use_hicache=enable_hierarchical_cache,
            req_to_token_pool=small_req_to_token_pool,
            token_to_kv_pool=small_token_to_kv_pool_allocator,
            tp_cache_group=tp_cpu_group,
            page_size=page_size,
            hicache_ratio=server_args.hicache_ratio,
            hicache_size=server_args.hicache_size,
            hicache_write_policy=server_args.hicache_write_policy,
            enable_kv_cache_events=enable_kv_cache_events,
        )
    
    # Case 3: HiRadixCache (hierarchical cache)
    # Note: For small model, we simplify and use RadixCache instead to avoid complexity
    if enable_hierarchical_cache:
        from sglang.srt.mem_cache.radix_cache import RadixCache
        logger.warning(
            "HiRadixCache detected for target model, using simplified RadixCache for small model. "
            "Small model will not use hierarchical storage backend."
        )
        return RadixCache(
            req_to_token_pool=small_req_to_token_pool,
            token_to_kv_pool_allocator=small_token_to_kv_pool_allocator,
            page_size=page_size,
            disable=server_args.disable_radix_cache,
            enable_kv_cache_events=enable_kv_cache_events,
            eviction_policy=server_args.radix_eviction_policy,
        )
    
    # Case 4: SWARadixCache (sliding window attention)
    if is_hybrid:
        from sglang.srt.mem_cache.radix_cache import SWARadixCache
        assert (
            server_args.disaggregation_mode == "null"
        ), "Hybrid mode does not support disaggregation yet"
        logger.info("Creating SWARadixCache for small model")
        return SWARadixCache(
            req_to_token_pool=small_req_to_token_pool,
            token_to_kv_pool_allocator=small_token_to_kv_pool_allocator,
            sliding_window_size=sliding_window_size,
            page_size=page_size,
            disable=server_args.disable_radix_cache,
        )
    
    # Case 5: LMCRadixCache (LMCache integration)
    # Note: For small model, we simplify and use RadixCache instead
    if server_args.enable_lmcache:
        from sglang.srt.mem_cache.radix_cache import RadixCache
        logger.warning(
            "LMCRadixCache detected for target model, using simplified RadixCache for small model. "
            "Small model will not use LMCache backend."
        )
        return RadixCache(
            req_to_token_pool=small_req_to_token_pool,
            token_to_kv_pool_allocator=small_token_to_kv_pool_allocator,
            page_size=page_size,
            disable=server_args.disable_radix_cache,
            enable_kv_cache_events=enable_kv_cache_events,
            eviction_policy=server_args.radix_eviction_policy,
        )
    
    # Case 6: RadixCache (default)
    from sglang.srt.mem_cache.radix_cache import RadixCache
    logger.info("Creating RadixCache for small model")
    return RadixCache(
        req_to_token_pool=small_req_to_token_pool,
        token_to_kv_pool_allocator=small_token_to_kv_pool_allocator,
        page_size=page_size,
        disable=server_args.disable_radix_cache,
        enable_kv_cache_events=enable_kv_cache_events,
        eviction_policy=server_args.radix_eviction_policy,
    )
