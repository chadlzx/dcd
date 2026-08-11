

import logging
from typing import Dict, Optional, Tuple, List, Union

import torch

from sglang.srt.configs.model_config import ModelConfig
from sglang.srt.managers.schedule_batch import (
    ScheduleBatch,
    ModelWorkerBatch,
    Req,
    get_last_loc,
    global_server_args_dict,
)
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool, MHATokenToKVPool
from sglang.srt.mem_cache.allocator import TokenToKVPoolAllocator, BaseTokenToKVPoolAllocator
from sglang.srt.mem_cache.base_prefix_cache import BasePrefixCache
from sglang.srt.speculative.contrastive_runtime import BatchRoleState, ModelRole
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.srt.mem_cache.chunk_cache import ChunkCache, SWAChunkCache
from itertools import chain

logger = logging.getLogger(__name__)





class ContrastiveBatch(ScheduleBatch):
    """
    Extended ScheduleBatch for contrastive decoding.
    
    In addition to managing the target model's batch state (inherited from ScheduleBatch),
    this class also maintains batch state for the small (amateur) model used in contrastive decoding.
    
    Key additions:
    - Small model's memory pools (req_to_token_pool, token_to_kv_pool_allocator)
    - Small model's batch tensors (out_cache_loc, seq_lens_sum, etc.)
    - Contrastive decoding parameters (alpha, round count)
    - Methods to allocate and manage small model's memory
    """

    role_states: Dict[ModelRole, BatchRoleState] = None
    auxiliary_role: ModelRole = ModelRole.AMATEUR
    
    # Contrastive decoding parameters
    contrastive_round: int = 1  # Number of forward rounds for small model
    contrastive_alpha: float = 0.1  # Alpha coefficient for contrastive distribution

    def role_state(self, role: ModelRole) -> BatchRoleState:
        if self.role_states is None:
            self.role_states = {}
        if role not in self.role_states:
            self.role_states[role] = BatchRoleState(role=role)
        return self.role_states[role]

    def register_role_state(self, role_state: BatchRoleState) -> None:
        if self.role_states is None:
            self.role_states = {}
        self.role_states[role_state.role] = role_state

    def iter_role_states(self):
        if self.role_states is None:
            return ()
        return tuple(self.role_states.values())

    @property
    def small_state(self) -> BatchRoleState:
        return self.role_state(self.auxiliary_role)

    @property
    def amateur_state(self) -> BatchRoleState:
        return self.role_state(ModelRole.AMATEUR)

    @property
    def small_req_to_token_pool(self):
        return self.small_state.req_to_token_pool

    @small_req_to_token_pool.setter
    def small_req_to_token_pool(self, value):
        self.small_state.req_to_token_pool = value

    @property
    def small_token_to_kv_pool_allocator(self):
        return self.small_state.token_to_kv_pool_allocator

    @small_token_to_kv_pool_allocator.setter
    def small_token_to_kv_pool_allocator(self, value):
        self.small_state.token_to_kv_pool_allocator = value

    @property
    def small_tree_cache(self):
        return self.small_state.tree_cache

    @small_tree_cache.setter
    def small_tree_cache(self, value):
        self.small_state.tree_cache = value

    @property
    def small_out_cache_loc(self):
        return self.small_state.out_cache_loc

    @small_out_cache_loc.setter
    def small_out_cache_loc(self, value):
        self.small_state.out_cache_loc = value

    @property
    def small_output_ids(self):
        return self.small_state.output_ids

    @small_output_ids.setter
    def small_output_ids(self, value):
        self.small_state.output_ids = value

    @property
    def small_seq_lens_sum(self):
        return self.small_state.seq_lens_sum

    @small_seq_lens_sum.setter
    def small_seq_lens_sum(self, value):
        self.small_state.seq_lens_sum = value

    @property
    def small_req_pool_indices(self):
        return self.small_state.req_pool_indices

    @small_req_pool_indices.setter
    def small_req_pool_indices(self, value):
        self.small_state.req_pool_indices = value

    @property
    def small_spec_info(self):
        return self.small_state.spec_info

    @small_spec_info.setter
    def small_spec_info(self, value):
        self.small_state.spec_info = value

    @property
    def small_draft_out_cache_loc(self):
        return self.small_state.draft_out_cache_loc

    @small_draft_out_cache_loc.setter
    def small_draft_out_cache_loc(self, value):
        self.small_state.draft_out_cache_loc = value
    
    @classmethod
    def init_new(
        cls,
        reqs: List[Req],
        req_to_token_pool: ReqToTokenPool,
        token_to_kv_pool_allocator: BaseTokenToKVPoolAllocator,
        tree_cache: BasePrefixCache,
        model_config: ModelConfig,
        enable_overlap: bool,
        spec_algorithm: SpeculativeAlgorithm,
        chunked_req: Optional[Req] = None,
        # Contrastive-specific parameters
        small_req_to_token_pool: Optional[ReqToTokenPool] = None,
        small_token_to_kv_pool_allocator: Optional[BaseTokenToKVPoolAllocator] = None,
        small_tree_cache: Optional[BasePrefixCache] = None,
        auxiliary_role: ModelRole = ModelRole.AMATEUR,
        contrastive_round: int = 1,
        contrastive_alpha: float = 0.1,
    ):
        """
        Initialize a new ContrastiveBatch.
        
        Args:
            reqs: List of requests
            req_to_token_pool: Target model's request-to-token pool
            token_to_kv_pool_allocator: Target model's KV cache allocator
            tree_cache: Prefix cache for target model
            model_config: Model configuration
            enable_overlap: Enable computation overlap
            spec_algorithm: Speculative algorithm type
            chunked_req: Optional chunked request
            small_req_to_token_pool: Small model's request-to-token pool
            small_token_to_kv_pool_allocator: Small model's KV cache allocator
            small_tree_cache: Prefix cache for small model
            contrastive_round: Number of forward rounds for small model
            contrastive_alpha: Alpha coefficient for contrastive distribution
        """
        # First, call parent's init_new to initialize target model's batch state
        batch = super().init_new(
            reqs=reqs,
            req_to_token_pool=req_to_token_pool,
            token_to_kv_pool_allocator=token_to_kv_pool_allocator,
            tree_cache=tree_cache,
            model_config=model_config,
            enable_overlap=enable_overlap,
            spec_algorithm=spec_algorithm,
            chunked_req=chunked_req,
        )

        batch.role_states = {}
        batch.auxiliary_role = auxiliary_role
        batch.register_role_state(
            BatchRoleState(
                role=auxiliary_role,
                req_to_token_pool=small_req_to_token_pool,
                token_to_kv_pool_allocator=small_token_to_kv_pool_allocator,
                tree_cache=small_tree_cache,
            )
        )
        
        # Then, add contrastive-specific fields
        batch.small_req_pool_indices = None
        batch.small_draft_out_cache_loc = None
        batch.small_spec_info = None
        batch.contrastive_round = contrastive_round
        batch.contrastive_alpha = contrastive_alpha
                
        return batch
    
    def alloc_role_req_slots(
        self,
        role: ModelRole,
        num_reqs: int,
        reqs: Optional[List[Req]] = None,
    ):
        """        
        allocate req slots for small model's req_to_token_pool.
        
        Args:
            num_reqs: Number of request slots to allocate
            reqs: Optional list of requests (for HybridReqToTokenPool)
            
        Returns:
            req_pool_indices: Allocated request pool indices (shared by both models)
        """
        
        from sglang.srt.mem_cache.memory_pool import HybridReqToTokenPool

        role_state = self.role_state(role)
        req_to_token_pool = role_state.req_to_token_pool
        if req_to_token_pool is None:
            raise RuntimeError(f"{role.value} req_to_token_pool is not initialized")
        
        if isinstance(req_to_token_pool, HybridReqToTokenPool):
            role_indices = req_to_token_pool.alloc(num_reqs, reqs)
        else:
            role_indices = req_to_token_pool.alloc(num_reqs)
        
        if role_indices is None:
            raise RuntimeError(
                f"{role.value} req_to_token_pool failed to allocate {num_reqs} slots. "
                f"Available: {req_to_token_pool.available_size()}"
            )

        role_state.req_pool_indices = torch.tensor(
            role_indices, dtype=torch.int64, device=self.device
        )
        return role_indices

    def alloc_small_req_slots(self, num_reqs: int, reqs: Optional[List[Req]] = None):
        return self.alloc_role_req_slots(self.auxiliary_role, num_reqs, reqs)

    def _evict_role_tree_cache_if_needed(
        self, role_state: BatchRoleState, num_tokens: int
    ):
        tree_cache = role_state.tree_cache
        token_to_kv_pool_allocator = role_state.token_to_kv_pool_allocator
        if isinstance(tree_cache, (SWAChunkCache, ChunkCache)):
            return

        if self.is_hybrid:
            full_available_size = token_to_kv_pool_allocator.full_available_size()
            swa_available_size = token_to_kv_pool_allocator.swa_available_size()

            if full_available_size < num_tokens or swa_available_size < num_tokens:
                if tree_cache is not None:
                    full_num_tokens = max(0, num_tokens - full_available_size)
                    swa_num_tokens = max(0, num_tokens - swa_available_size)
                    tree_cache.evict(full_num_tokens, swa_num_tokens)
        else:
            if token_to_kv_pool_allocator.available_size() < num_tokens:
                if tree_cache is not None:
                    tree_cache.evict(num_tokens)

    def alloc_role_token_slots(self, role: ModelRole, num_tokens: int) -> torch.Tensor:
        role_state = self.role_state(role)
        if role_state.token_to_kv_pool_allocator is None:
            raise RuntimeError(f"{role.value} token_to_kv_pool_allocator is not initialized")
        self._evict_role_tree_cache_if_needed(role_state, num_tokens)
        out_cache_loc = role_state.token_to_kv_pool_allocator.alloc(num_tokens)
        if out_cache_loc is None:
            available_size = role_state.token_to_kv_pool_allocator.available_size()
            evictable_size = (
                role_state.tree_cache.evictable_size()
                if role_state.tree_cache is not None
                else 0
            )
            raise RuntimeError(
                f"No enough space for {role.value} token request. "
                f"{num_tokens=}, {available_size=}, {evictable_size=}"
            )
        role_state.out_cache_loc = out_cache_loc
        return out_cache_loc
    
    def alloc_small_token_slots(self, num_tokens: int) -> torch.Tensor:
        """
        Allocate token slots for the small model.
        
        Args:
            num_tokens: Number of tokens to allocate
            
        Returns:
            out_cache_loc: Allocated cache locations
            
        Raises:
            RuntimeError: If allocation fails (OOM)
        """
        return self.alloc_role_token_slots(self.auxiliary_role, num_tokens)

    def alloc_role_paged_token_slots_decode(
        self,
        role: ModelRole,
        seq_lens: torch.Tensor,
        last_loc: torch.Tensor,
    ) -> torch.Tensor:
        role_state = self.role_state(role)
        token_to_kv_pool_allocator = role_state.token_to_kv_pool_allocator
        num_tokens = len(seq_lens) * token_to_kv_pool_allocator.page_size
        self._evict_role_tree_cache_if_needed(role_state, num_tokens)

        out_cache_loc = token_to_kv_pool_allocator.alloc_decode(seq_lens, last_loc)

        if out_cache_loc is None:
            available = token_to_kv_pool_allocator.available_size()
            total = token_to_kv_pool_allocator.total_size
            raise RuntimeError(
                f"{role.value} decode out of memory. "
                f"Tried to allocate slots for {len(seq_lens)} sequences. "
                f"Available: {available}/{total} tokens"
            )

        role_state.out_cache_loc = out_cache_loc
        return out_cache_loc
    
    def alloc_small_paged_token_slots_decode(
        self,
        seq_lens: torch.Tensor,
        last_loc: torch.Tensor,
    ) -> torch.Tensor:
        """
        Allocate paged token slots for small model during decode phase.
        
        Args:
            seq_lens: Sequence lengths for each request
            last_loc: Last cache locations for each request
            
        Returns:
            out_cache_loc: Allocated cache locations
            
        Raises:
            RuntimeError: If allocation fails (OOM)
        """
        return self.alloc_role_paged_token_slots_decode(
            self.auxiliary_role, seq_lens, last_loc
        )

    def _evict_small_tree_cache_if_needed(self, num_tokens: int):
        self._evict_role_tree_cache_if_needed(self.small_state, num_tokens)

    def alloc_role_paged_token_slots_extend(
        self,
        role: ModelRole,
        prefix_lens: torch.Tensor,
        seq_lens: torch.Tensor,
        last_loc: torch.Tensor,
        extend_num_tokens: int,
    ) -> torch.Tensor:
        """
        Allocate paged token slots for small model during extend phase.
        
        Args:
            prefix_lens: Prefix lengths for each request
            seq_lens: Target sequence lengths for each request
            last_loc: Last cache locations for each request
            extend_num_tokens: Total number of tokens to extend
            
        Returns:
            out_cache_loc: Allocated cache locations
            
        Raises:
            RuntimeError: If allocation fails (OOM)
        """
        role_state = self.role_state(role)
        token_to_kv_pool_allocator = role_state.token_to_kv_pool_allocator
        num_tokens = (
            extend_num_tokens
            + len(seq_lens) * token_to_kv_pool_allocator.page_size
        )
        self._evict_role_tree_cache_if_needed(role_state, num_tokens)

        out_cache_loc = token_to_kv_pool_allocator.alloc_extend(
            prefix_lens, seq_lens, last_loc, extend_num_tokens
        )
        
        if out_cache_loc is None:
            available = token_to_kv_pool_allocator.available_size()
            total = token_to_kv_pool_allocator.total_size
            raise RuntimeError(
                f"{role.value} extend out of memory. "
                f"Tried to allocate {extend_num_tokens} tokens. "
                f"Available: {available}/{total} tokens"
            )

        role_state.out_cache_loc = out_cache_loc
        return out_cache_loc

    def alloc_small_paged_token_slots_extend(
        self,
        prefix_lens: torch.Tensor,
        seq_lens: torch.Tensor,
        last_loc: torch.Tensor,
        extend_num_tokens: int,
    ) -> torch.Tensor:
        return self.alloc_role_paged_token_slots_extend(
            self.auxiliary_role,
            prefix_lens,
            seq_lens,
            last_loc,
            extend_num_tokens,
        )
    
    def prepare_for_extend(self):
        """
        Override ScheduleBatch.prepare_for_extend to also allocate cache for small model.
        
        This method:
        1. Calls parent's prepare_for_extend() to allocate cache for target model
        2. Writes cached tokens for small model (FIX for cache loss issue)
        3. Allocates cache for small model using the same logic
        4. Writes allocated cache locations to small model's token pool
        """
        # Step 1: Call parent to prepare target model's batch
        super().prepare_for_extend()
        self.alloc_role_req_slots(self.auxiliary_role, len(self.reqs), self.reqs)
        if not torch.equal(self.small_req_pool_indices, self.req_pool_indices):
            role_req_pool_indices = self.small_req_pool_indices
            self.small_req_to_token_pool.free(
                role_req_pool_indices.detach().cpu().tolist()
            )
            self.small_req_pool_indices = None
            raise RuntimeError(
                f"{self.auxiliary_role.value} req_pool_indices diverged from target "
                f"req_pool_indices: role={role_req_pool_indices}, "
                f"target={self.req_pool_indices}. The current compatibility path "
                "requires shared request-pool indices."
            )
        
        bs = len(self.reqs)
        for i in range(bs):
            req = self.reqs[i]
            small_pre_len = len(req.small_prefix_indices) if hasattr(req, 'small_prefix_indices') else 0
            
            if small_pre_len > 0:
                # Write cached tokens' cache locations from req.small_prefix_indices
                self.small_req_to_token_pool.write(
                    (self.small_req_pool_indices[i], slice(0, small_pre_len)),
                    req.small_prefix_indices  # Small model's cached tokens
                )
        
        # Step 2: Calculate small model's own prefix and extend lengths
        small_prefix_lens = [
            len(req.small_prefix_indices) if hasattr(req, 'small_prefix_indices') else 0
            for req in self.reqs
        ]
        small_seq_lens = [len(req.fill_ids) for req in self.reqs]
        small_extend_lens = [
            seq_len - prefix_len
            for seq_len, prefix_len in zip(small_seq_lens, small_prefix_lens)
        ]
        small_prefix_lens_tensor = torch.tensor(
            small_prefix_lens, dtype=torch.int64, device=self.device
        )
        
        # Calculate small model's extend lengths (may differ from target model)
        # We can also get the extend lens from req.small_extend_input_len
        small_extend_lens_tensor = torch.tensor(
            small_extend_lens, dtype=torch.int64, device=self.device
        )
        small_extend_num_tokens = sum(small_extend_lens)
        
        # Step 3: Allocate cache for small model (using small model's own extend length)
        if self.small_token_to_kv_pool_allocator.page_size == 1:
            # Non-paged allocation
            # self.small_out_cache_loc = self.small_token_to_kv_pool_allocator.alloc(
                # small_extend_num_tokens
            # )
            self.small_out_cache_loc = self.alloc_small_token_slots(small_extend_num_tokens)
        else:
            # Paged allocation
            last_loc = get_last_loc(
                self.small_req_to_token_pool.req_to_token,
                self.small_req_pool_indices,
                small_prefix_lens_tensor,
            )
            self.small_out_cache_loc = self.alloc_small_paged_token_slots_extend(
                small_prefix_lens_tensor, self.seq_lens, last_loc, small_extend_num_tokens
            )
                    
        # Step 4: Write allocated cache locations to small model's token pool
        # This mirrors what ScheduleBatch.prepare_for_extend() does for the target model
        # CRITICAL: Use small model's own prefix lengths, not target model's
        from sglang.srt.utils import support_triton
        bs = len(self.reqs)
        
        if support_triton(global_server_args_dict.get("attention_backend")):
            from sglang.srt.managers.schedule_batch import write_req_to_token_pool_triton
            write_req_to_token_pool_triton[(bs,)](
                self.small_req_to_token_pool.req_to_token,
                self.small_req_pool_indices,
                small_prefix_lens_tensor,
                self.seq_lens,
                small_extend_lens_tensor,
                self.small_out_cache_loc,
                self.small_req_to_token_pool.req_to_token.shape[1],
            )
        else:
            # Fallback: write cache locations one by one
            pt = 0
            for i in range(bs):
                small_prefix_len = small_prefix_lens[i]
                small_extend_len = small_extend_lens_tensor[i].item()
                self.small_req_to_token_pool.write(
                    (self.small_req_pool_indices[i].item(), slice(small_prefix_len, self.seq_lens[i].item())),
                    self.small_out_cache_loc[pt : pt + small_extend_len],
                )
                pt += small_extend_len
        
        # Update small model's sequence length sum
        self.small_seq_lens_sum = self.seq_lens_sum
        
    def prepare_for_decode(self):
        """
        Override ScheduleBatch.prepare_for_decode to also prepare small model's decode state.
        
        This method:
        1. Calls parent's prepare_for_decode() to prepare target model
        2. Allocates cache for small model's next decode step
        3. Writes allocated cache locations to small model's token pool
        """
        # Step 1: Call parent to prepare target model's decode batch
        super().prepare_for_decode()
        
        # Step 2: For speculative decoding algorithms, skip small model preparation
        # (handled elsewhere in the pipeline)
        if (
            self.spec_algorithm.is_eagle()
            or self.spec_algorithm.is_standalone()
            or self.spec_algorithm.is_ngram()
            or self.spec_algorithm.is_ngram_dcd()
        ):
            return
        
        # Step 3: Allocate cache for small model's decode
        bs = len(self.reqs)
        
        # 🔍 CRITICAL CHECK: Verify req_pool_indices consistency in decode phase
        if self.small_req_pool_indices is not None:
            if not torch.equal(self.small_req_pool_indices, self.req_pool_indices):
                print(f"❌ [DECODE PHASE] req_pool_indices mismatch detected!")
                print(f"   Target indices: {self.req_pool_indices.tolist()}")
                print(f"   Small indices:  {self.small_req_pool_indices.tolist()}")
                print(f"   This will cause KV cache lookup failures in decode phase!")
        
        # CRITICAL: Small model must write to the SAME position as target model.
        # In parent's prepare_for_decode(), seq_lens is incremented AFTER saving locs.
        # Since we call super().prepare_for_decode() first, seq_lens is already incremented.
        # Therefore, we must subtract 1 to get the correct write position.
        if self.model_config.is_encoder_decoder:
            # For encoder-decoder, the position includes encoder_lens + old seq_lens
            locs = self.encoder_lens + (self.seq_lens - 1)
        else:
            # For decoder-only, use old seq_lens (current value - 1)
            locs = self.seq_lens - 1
        
        # Allocate new cache locations for small model
        if self.small_token_to_kv_pool_allocator.page_size == 1:
            # Non-paged allocation
            self.small_out_cache_loc = self.alloc_small_token_slots(bs)
        else:
            # Paged allocation
            last_loc = self.small_req_to_token_pool.req_to_token[
                self.small_req_pool_indices, self.seq_lens - 2
            ]
            self.small_out_cache_loc = self.alloc_small_paged_token_slots_decode(
                self.seq_lens, last_loc
            )
        
        # Step 4: Write to small model's token pool
        self.small_req_to_token_pool.write(
            (self.small_req_pool_indices, locs), self.small_out_cache_loc.to(torch.int32)
        )
        
        # Update small model's sequence length sum
        self.small_seq_lens_sum = self.seq_lens_sum
            
    def filter_batch(
        self,
        chunked_req_to_exclude: Optional[Union[Req, List[Req]]] = None,
        keep_indices: Optional[List[int]] = None,
    ):
        """
        Override ScheduleBatch.filter_batch to also filter small model's state.
        
        This method:
        1. 🔧 FIX: Release small model resources for requests being removed
        2. Calls parent's filter_batch() to filter target model's state
        3. Filters small model's tensors using the same keep_indices
        """
        # Step 0: Determine which requests will be kept and which will be removed
        original_reqs = self.reqs.copy()  # Save original reqs list
        if keep_indices is None:
            if isinstance(chunked_req_to_exclude, Req):
                chunked_req_to_exclude = [chunked_req_to_exclude]
            elif chunked_req_to_exclude is None:
                chunked_req_to_exclude = []
            keep_indices = [
                i
                for i in range(len(original_reqs))
                if not original_reqs[i].finished()
                and original_reqs[i] not in chunked_req_to_exclude
            ]

        keep_index_set = set(keep_indices)
        removed_indices = [
            i for i in range(len(original_reqs)) if i not in keep_index_set
        ]
        self._release_finished_role_resources(original_reqs, removed_indices)

        super().filter_batch(chunked_req_to_exclude, keep_indices)

        # Step 2: If batch is empty, clear small model's state
        if len(self.reqs) == 0:
            for role_state in self.iter_role_states():
                role_state.clear_batch()
            return
        
        # Step 3: If no filtering happened, return early
        if len(keep_indices) == len(original_reqs):
            return
        
        keep_indices_device = torch.tensor(keep_indices, dtype=torch.int64).to(
            self.device, non_blocking=True
        )
        
        for role_state in self.iter_role_states():
            role_state.filter_batch(
                keep_indices_device,
                seq_lens_sum=self.seq_lens_sum,
            )
    
    def merge_batch(self, other: "ContrastiveBatch"):
        """
        Override ScheduleBatch.merge_batch to also merge small model's state.
        
        This method:
        1. Calls parent's merge_batch() to merge target model's state
        2. Merges small model's tensors from other batch
        
        Args:
            other: Another ContrastiveBatch to merge with this batch
        """
        # Step 1: Call parent to merge target model's batch
        super().merge_batch(other)
        
        if self.role_states is None:
            self.role_states = {}
        other_role_states = getattr(other, "role_states", None) or {}
        for role, other_state in other_role_states.items():
            if role in self.role_states:
                self.role_states[role].merge_batch(other_state)
            else:
                copied_state = BatchRoleState(
                    role=role,
                    req_to_token_pool=other_state.req_to_token_pool,
                    token_to_kv_pool_allocator=other_state.token_to_kv_pool_allocator,
                    tree_cache=other_state.tree_cache,
                    req_pool_indices=other_state.req_pool_indices,
                    output_ids=other_state.output_ids,
                    seq_lens_sum=other_state.seq_lens_sum,
                    spec_info=other_state.spec_info,
                    draft_out_cache_loc=other_state.draft_out_cache_loc,
                )
                copied_state.out_cache_loc = None
                self.register_role_state(copied_state)
        
        logger.debug(
            f"[ContrastiveBatch.merge_batch] Merged small model state: "
            f"new batch size={len(self.reqs)}, small_seq_lens_sum={self.small_seq_lens_sum}"
        )
    
    def release_req(self, idx: int, remaing_req_count: int, server_args):
        """
        Override ScheduleBatch.release_req to also release small model's resources.
        
        This method:
        1. Calls parent's release_req() to release target model's resources
        2. Releases small model's KV cache and req slot
        
        Args:
            idx: Index of the request to release
            remaing_req_count: Number of remaining requests after release
            server_args: Server configuration
        """
        req = self.reqs[idx]
        req_pool_idx = req.req_pool_idx
        seq_lens_cpu = self.seq_lens.cpu().numpy()
        role_release_info = []
        for role_state in self.iter_role_states():
            if (
                role_state.req_to_token_pool is None
                or role_state.token_to_kv_pool_allocator is None
                or role_state.req_to_token_pool is self.req_to_token_pool
            ):
                continue
            role_req_pool_idx = req_pool_idx
            if role_state.req_pool_indices is not None:
                role_req_pool_idx = role_state.req_pool_indices[idx].item()
            role_release_info.append((role_state, role_req_pool_idx))
        
        # Step 1: Release target model's resources (via parent method)
        super().release_req(idx, remaing_req_count, server_args)
        
        for role_state, role_req_pool_idx in role_release_info:
            self._release_role_resources(
                role_state,
                req,
                role_req_pool_idx,
                int(seq_lens_cpu[idx]),
                server_args,
            )
        
        logger.debug(
            f"[ContrastiveBatch.release_req] Released role resources for req_idx={idx}, "
            f"req_pool_idx={req_pool_idx}"
        )

    def _release_finished_role_resources(
        self,
        original_reqs: List[Req],
        removed_indices: List[int],
    ) -> None:
        if not removed_indices or self.seq_lens is None:
            return

        seq_lens_cpu = self.seq_lens.detach().cpu().tolist()
        for idx in removed_indices:
            req = original_reqs[idx]
            if not req.finished():
                continue

            for role_state in self.iter_role_states():
                if (
                    role_state.req_to_token_pool is None
                    or role_state.token_to_kv_pool_allocator is None
                    or role_state.req_to_token_pool is self.req_to_token_pool
                    or role_state.req_pool_indices is None
                    or idx >= len(role_state.req_pool_indices)
                ):
                    continue

                self._release_role_resources(
                    role_state,
                    req,
                    int(role_state.req_pool_indices[idx].item()),
                    int(seq_lens_cpu[idx]),
                    server_args=None,
                )

    def _release_role_resources(
        self,
        role_state: BatchRoleState,
        req: Req,
        req_pool_idx: int,
        seq_len: int,
        server_args,
    ) -> None:
        if isinstance(role_state.tree_cache, ChunkCache):
            token_indices = role_state.req_to_token_pool.req_to_token[
                req_pool_idx, :seq_len
            ]
        else:
            page_size = getattr(server_args, "page_size", None)
            if page_size is None:
                page_size = getattr(role_state.token_to_kv_pool_allocator, "page_size", 1)
            prefix_len = (
                len(req.small_prefix_indices)
                if hasattr(req, "small_prefix_indices")
                else 0
            )
            last_uncached_pos = (prefix_len // page_size) * page_size
            token_indices = role_state.req_to_token_pool.req_to_token[
                req_pool_idx, last_uncached_pos:seq_len
            ]

        role_state.token_to_kv_pool_allocator.free(token_indices)
        role_state.req_to_token_pool.free(req_pool_idx)
