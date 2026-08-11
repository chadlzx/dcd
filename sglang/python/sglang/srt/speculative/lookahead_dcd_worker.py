"""
Speculative Contrastive Decoding (SCD) Worker

本模块实现了一个基于推测解码 (Speculative Decoding) 和对比解码 (Contrastive Decoding) 的推理加速方案。

核心思想:
- Draft 阶段: 使用轻量级的 Amateur (小) 模型快速生成候选 token (线性生成)
- Verify 阶段: 使用 Expert (大) 模型通过对比解码验证并修正这些候选 token
- 通过并行验证和高接受率实现显著的推理加速

与 EAGLE 的主要区别:
1. **线性推测**: 生成连续的 token，而非树状结构
2. **标准 LLM 作为 Draft 模型**: 不需要特殊训练的 EAGLE 模型
3. **独立的 KV Cache 池**: Draft 和 Target 模型使用各自的内存管理
4. **简化的数据结构**: 针对线性推测场景优化

架构设计:
    LookaheadDCDWorker
        ├─> Target Model (Expert, 由 target_worker 提供)
        ├─> Draft Model (Amateur, 由 ContrastiveCore 管理)
        │   └─> 独立的 KV Cache 内存池
        └─> 对比解码验证逻辑

====================
版本切换机制:
====================

本模块支持两种工作模式，通过 `scd_enable_lazy_bonus_forward` 参数控制:

1. **原版模式** (enable_lazy_bonus_forward=False):
   - Token 流转: Extend → Draft([verified_id, gen_0, ..., gen_{K-1}]) → Verify → 接受/拒绝 → 下一轮 Draft
   - Draft 阶段 forward K+1 次，预先生成可能的 bonus token
   - 所有 K 个 logits 都计算对比分布

2. **优化模式** (enable_lazy_bonus_forward=True, 默认):
   - Token 流转: Extend → Draft([verified_id, gen_0, ..., gen_{K-2}]) → Verify → 接受/拒绝 → 下一轮 Draft
   - Draft 阶段只 forward K 次 (而不是 K+1 次)
   - 在 Verify 阶段先验证前 K-1 个 token
   - 只有当所有 K-1 个 token 都被接受时，才额外进行一次 Draft forward 获取 bonus 位置的 logits
   - Bonus token 使用完整的对比分布采样，保持分布一致性
   - 平均情况下可以节省大量 Draft forward (因为大多数序列不会全部接受)

使用方式:
    在 server_args 中设置 `scd_enable_lazy_bonus_forward=True/False` 来切换模式
"""

import logging
import os
import time
from dataclasses import dataclass
from typing import Optional, Tuple, List

import torch

from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.utils import get_bool_env_var

# 默认启用推测解码计时统计，可通过 SGLANG_DISABLE_SPEC_TIMING=1 禁用
ENABLE_SPEC_TIMING = get_bool_env_var("SGLANG_ENABLE_SPEC_TIMING")

from sglang.srt.managers.schedule_batch import ScheduleBatch, get_last_loc
from sglang.srt.managers.tp_worker import TpModelWorker
from sglang.srt.model_executor.forward_batch_info import ForwardMode, CaptureHiddenMode
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative.contrastive_core import ContrastiveCore
from sglang.srt.speculative.contrastive_runtime import (
    BatchRoleState,
    ModelRole,
    RoleBatchStateGuard,
    SpeculativeTimingStats,
    SpeculativeSampler,
)
from sglang.srt.speculative.contrastive_utils import compute_contrastive_distribution
from sglang.srt.speculative.eagle_utils import assign_req_to_token_pool
from sglang.srt.utils import next_power_of_2

logger = logging.getLogger(__name__)


def sample_from_logits(
    logits: torch.Tensor,
    temperature: float = 1.0,
    top_k: int = -1,
    top_p: float = 1.0,
) -> torch.Tensor:
    """
    从 logits 中采样 token。
    
    支持以下采样策略:
    - temperature=0 或 top_k=1: 贪婪采样 (argmax)
    - temperature>0: 温度采样 (softmax + multinomial)
    - 可选 top_k 和 top_p 过滤
    
    Args:
        logits: 模型输出的 logits [B, V] 或 [B, K, V]
        temperature: 温度参数 (0 表示贪婪采样)
        top_k: top-k 过滤 (-1 表示不过滤)
        top_p: top-p (nucleus) 过滤 (1.0 表示不过滤)
    
    Returns:
        采样的 token IDs [B] 或 [B, K]
    """
    return SpeculativeSampler.sample_from_logits(
        logits,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
    )


# ============================================================================
# Data Structures for Linear Speculation
# ============================================================================

@dataclass
class LinearDraftInput:
    """
    Draft 阶段的输入数据结构。
    
    用途: 承载从上一轮 Verify (或 Extend) 阶段传递到本轮 Draft 阶段的信息。
    
    Attributes:
        verified_id: 上一步验证通过的 token ID [B]
                    - 来源: Extend 阶段的对比采样结果，或上一轮 Verify 的输出
                    - 作用: 作为本轮 Draft 生成的起始 token
        verified_logits: 上一步验证通过的 token 对应的 logits [B, V]
                        - 用于避免在 Verify 阶段重新计算对比分布
                        - 可选字段，主要用于性能优化
        prefetched_draft_token: 提前生成的 draft token [B]
                               - 来源: 上一轮 lazy bonus forward 时，从 t_sample 位置生成的 draft token
                               - 如果 t_sample 被接受，这个 token 可以作为下一轮 draft 的第一个生成 token
                               - 可选字段，用于 speculative lookahead 优化
        prefetched_draft_logits: 提前生成的 draft logits [B, V]
                                - 来源: 上一轮 lazy bonus forward 时，预测 t_sample 后一个 token 的 logits
                                - 如果 t_sample 被接受，这个 logits 可以直接用于下一轮的验证
                                - 可选字段，用于 speculative lookahead 优化
        has_prefetched: 标记是否有可用的 prefetched 状态 [B] (bool tensor)
                       - True: 可以跳过第一次 draft forward
                       - False: 需要正常执行所有 draft forward
    """
    verified_id: torch.Tensor
    verified_logits: Optional[torch.Tensor] = None
    prefetched_draft_token: Optional[torch.Tensor] = None
    prefetched_draft_logits: Optional[torch.Tensor] = None
    has_prefetched: Optional[torch.Tensor] = None
    
    @classmethod
    def create_idle_input(cls, device: torch.device):
        """为 Idle (空闲) batch 创建空输入。"""
        return cls(
            verified_id=torch.empty((0,), dtype=torch.int32, device=device),
            prefetched_draft_token=None,
            prefetched_draft_logits=None,
            has_prefetched=None,
        )
    
    def filter_batch(self, new_indices: torch.Tensor, has_been_filtered: bool = True):
        """
        过滤 Batch，只保留未完成的请求。
        
        该方法由 ScheduleBatch.filter_batch() 调用，用于移除已完成的请求。
        当所有请求都完成时，verified_id 将为空，表示不应继续进行 Draft 生成。
        
        Args:
            new_indices: 保留的请求索引 [K]
            has_been_filtered: 如果为 True，则直接截断；如果为 False，则使用索引选择
        """
        if has_been_filtered:
            # 已经在其他地方过滤过了，只需截断以匹配新长度
            if len(new_indices) != len(self.verified_id):
                logger.warning(
                    f"[SCD] filter_batch: length mismatch - "
                    f"new_indices={len(new_indices)}, verified_id={len(self.verified_id)}"
                )
            self.verified_id = self.verified_id[: len(new_indices)]
            if self.verified_logits is not None:
                self.verified_logits = self.verified_logits[: len(new_indices)]
            # 过滤 prefetched 字段
            if self.prefetched_draft_token is not None:
                self.prefetched_draft_token = self.prefetched_draft_token[: len(new_indices)]
            if self.prefetched_draft_logits is not None:
                self.prefetched_draft_logits = self.prefetched_draft_logits[: len(new_indices)]
            if self.has_prefetched is not None:
                self.has_prefetched = self.has_prefetched[: len(new_indices)]
        else:
            # 使用索引进行选择
            self.verified_id = self.verified_id[new_indices]
            if self.verified_logits is not None:
                self.verified_logits = self.verified_logits[new_indices]
            # 过滤 prefetched 字段
            if self.prefetched_draft_token is not None:
                self.prefetched_draft_token = self.prefetched_draft_token[new_indices]
            if self.prefetched_draft_logits is not None:
                self.prefetched_draft_logits = self.prefetched_draft_logits[new_indices]
            if self.has_prefetched is not None:
                self.has_prefetched = self.has_prefetched[new_indices]


@dataclass
class LinearDraftInfo:
    """
    Draft 阶段的输出数据结构。
    
    用途: 承载 Draft 阶段生成的候选 tokens 及相关信息，传递给 Verify 阶段。
    
    Attributes (优化后):
        draft_tokens: Draft 生成的 token 序列 [B, K]
                     - 结构: [verified_id, gen_0, gen_1, ..., gen_{K-2}]
                     - verified_id: 起始 token (来自上一轮)
                     - gen_0 到 gen_{K-2}: 本轮 Draft 生成的 K-1 个新 token
                     - 注意: 优化后不再生成额外的 bonus token 候选
        draft_logits: Draft 模型输出的 logits [B, K-1, V]
                     - 对应 K-1 个生成步骤的 logits
                     - 用于在 Verify 阶段计算对比分布
        seq_lens_before_draft: Draft 开始前的序列长度 [B]
                              - 用于计算 KV Cache 位置和序列更新
        num_steps: 实际执行的 Draft 步数 (K)
                  - K = draft_tokens 的长度 = verified_id + (K-1) 个生成的 token
                  - 可能因上下文长度限制而小于 speculative_num_steps
    """
    draft_tokens: torch.Tensor
    draft_logits: torch.Tensor
    seq_lens_before_draft: torch.Tensor
    num_steps: int


@dataclass
class LinearVerifyOutput:
    """
    Verify 阶段的输出数据结构。
    
    用途: 承载验证结果，包括接受的 token 数量、最终 token ID 和相关元数据。
    
    Attributes:
        verified_id: 每个序列最终确定的 token ID [B]
                    - 来源: 对比采样的结果 (可能是 Draft token 或修正后的 token)
                    - 作用: 作为本轮输出的 token，并成为下一轮 Draft 的起始输入
        accept_length: 每个序列接受的 Draft token 数量 [B]
                      - 取值范围: 0 到 K-2 (优化后)
                      - 用于更新序列长度和清理 KV Cache
        accept_length_cpu: accept_length 的 CPU 版本
                          - 便于在 Python 层面处理请求更新
        logits_output: 验证通过的 token 对应的 logits
                      - 用于后续的采样和日志记录
        next_draft_input: 下一轮 Draft 的输入数据
                         - 包含 verified_id 和 verified_logits
    """
    verified_id: torch.Tensor
    accept_length: torch.Tensor
    accept_length_cpu: List[int]
    logits_output: LogitsProcessorOutput
    next_draft_input: LinearDraftInput


# ============================================================================
# LookaheadDCDWorker Implementation
# ============================================================================

class LookaheadDCDWorker:
    """
    Speculative Contrastive Decoding (SCD) Worker - 推测对比解码工作者。
    
    功能概述:
        实现了一种结合推测解码和对比解码的高效推理方案，通过 Amateur (小) 模型
        快速生成候选 token，再用 Expert (大) 模型进行验证和修正。
    
    工作流程:
        1. **Draft 阶段**: Amateur 模型自回归生成 K 个候选 token
           - 输入: 上一轮的 verified_id
           - 输出: [verified_id, gen_0, ..., gen_{K-1}] 及其 logits
        
        2. **Verify 阶段**: Expert 模型并行验证所有候选 token
           - 输入: Draft 的前 K 个 token
           - 使用对比解码 (Expert - Amateur) 计算修正分布
           - 通过推测采样决定接受/拒绝每个 token
        
        3. **Update 阶段**: 更新序列状态和 KV Cache
           - 清理被拒绝 token 的 Cache
           - 为下一轮 Draft 准备输入
    
    设计特点:
        - 不继承 TpModelWorker (因为不直接管理 Target 模型)
        - 独立的内存池管理 (Draft 和 Target 模型各自的 KV Cache)
        - 简化的数据结构 (针对线性推测优化)
        - 支持动态 Draft 步数调整 (避免超出上下文长度)
    
    性能优化:
        - 并行验证: Target 模型一次性处理 K 个 token
        - Cache 复用: 接受的 token 复用 Draft 阶段的 KV Cache
        - Logits 缓存: 避免重复计算对比分布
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
        初始化 SCD Worker。
        
        初始化流程:
            1. 保存基础配置 (设备、并行参数等)
            2. 提取推测解码参数 (步数、对比解码参数)
            3. 通过 ContrastiveCore 初始化 Amateur 模型及其内存池
            4. 获取 Target 模型的内存池引用
            5. 建立必要的接口映射
        
        Args:
            server_args: 服务器配置参数 (包含模型路径、推测参数等)
            gpu_id: GPU 设备 ID
            tp_rank: 张量并行 (Tensor Parallel) Rank
            dp_rank: 数据并行 (Data Parallel) Rank (可选)
            moe_ep_rank: MoE 专家并行 Rank
            nccl_port: NCCL 通信端口
            target_worker: Target (Expert) 模型的工作者实例
        
        关键配置:
            - speculative_num_draft_tokens: 每次 Draft 生成的 token 数 (K)
            - contrastive_alpha: 对比解码的权重参数 (通常为负数，如 -5.0)
            - contrastive_temperature: 对比解码的温度参数 (默认 1.0)
        """
        logger.info("Initializing LookaheadDCDWorker (Speculative Contrastive Decoding)")
        
        # 保存配置
        self.server_args = server_args
        self.gpu_id = gpu_id
        self.tp_rank = tp_rank
        self.dp_rank = dp_rank
        self.moe_ep_rank = moe_ep_rank
        self.device = server_args.device
        self.target_worker = target_worker
        self.page_size = server_args.page_size
        
        # 推测解码参数
        self.speculative_num_steps = server_args.speculative_num_steps  # K: 每次推测的步数
        self.speculative_num_draft_tokens = server_args.speculative_num_draft_tokens
        
        # 对比解码参数
        self.contrastive_alpha = server_args.contrastive_alpha
        self.contrastive_temperature = getattr(
            server_args, 'contrastive_temperature', 1.0
        )
        self.contrastive_plausibility_threshold = getattr(
            server_args, 'contrastive_plausibility_threshold', 0.1
        )
        
        # 延迟 Bonus Forward 优化开关
        # 当 enable_lazy_bonus_forward=True 时，使用新版优化逻辑：
        #   - Draft 阶段只 forward K 次（而不是 K+1 次）
        #   - 只有当所有 K-1 个 token 都被接受时，才额外进行一次 Draft forward 获取 bonus 位置的 logits
        # 当 enable_lazy_bonus_forward=False 时，使用原版逻辑：
        #   - Draft 阶段 forward K+1 次，预先生成 bonus token
        self.enable_lazy_bonus_forward = getattr(
            server_args, 'scd_enable_lazy_bonus_forward', True
        )
        
        # Speculative Lookahead 优化开关
        # 当 enable_speculative_lookahead=True 时：
        #   - 在 Target forward 后，从最后一个 logits 采样 t_sample
        #   - 在 lazy bonus forward 时，让 draft model 多验证 t_sample 这个 token
        #   - 如果 t_sample 被接受，draft model 的 KV cache 已包含 t_sample，下一轮可以跳过第一次 forward
        #   - 如果 t_sample 被拒绝，正常从对比分布采样 bonus token
        # 注意：此优化仅在 enable_lazy_bonus_forward=True 时生效
        self.enable_speculative_lookahead = getattr(
            server_args, 'scd_enable_speculative_lookahead', True
        )
        
        logger.info(f"Speculation parameters: steps={self.speculative_num_steps}, draft_tokens={self.speculative_num_draft_tokens}")
        logger.info(f"Contrastive parameters: alpha={self.contrastive_alpha}, temp={self.contrastive_temperature}, threshold={self.contrastive_plausibility_threshold}")
        logger.info(f"Lazy Bonus Forward optimization: {'ENABLED' if self.enable_lazy_bonus_forward else 'DISABLED'}")
        logger.info(f"Speculative Lookahead optimization: {'ENABLED' if self.enable_speculative_lookahead and self.enable_lazy_bonus_forward else 'DISABLED'}")
        
        # 初始化 ContrastiveCore 来管理 Amateur (Draft) 模型
        # ContrastiveCore 负责加载小模型，并管理其独立的 KV Cache 池
        logger.info("Initializing ContrastiveCore for amateur model...")
        self.contrastive_core = ContrastiveCore(
            server_args=server_args,
            gpu_id=gpu_id,
            tp_rank=tp_rank,
            dp_rank=dp_rank,
            moe_ep_rank=moe_ep_rank,
            nccl_port=nccl_port,
            device=self.device,
            page_size=self.page_size,
            target_tree_cache=getattr(
                target_worker.model_runner, "tree_cache", None
            ) if hasattr(target_worker, "model_runner") else None,
            tp_size=server_args.tp_size,
            tp_group=getattr(target_worker, "tp_group", None),
            tp_cpu_group=getattr(target_worker, "tp_cpu_group", None),
        )
        self.target_tree_cache = self.contrastive_core.target_tree_cache
        
        # 暴露 Draft 模型的接口
        self.draft_model_runner = self.contrastive_core.small_model_runner
        self.draft_req_to_token_pool = self.contrastive_core.small_req_to_token_pool
        self.draft_tree_cache = self.contrastive_core.small_tree_cache
        self.draft_token_to_kv_pool_allocator = (
            self.contrastive_core.small_token_to_kv_pool_allocator
        )
        
        # 获取 Target 模型的内存池 (用于在 Verify 阶段切换)
        self.target_req_to_token_pool, self.target_token_to_kv_pool_allocator = (
            target_worker.get_memory_pool()
        )
        
        # 获取 Target 模型的配置 (用于获取 vocab_size 等)
        if hasattr(target_worker, 'model_runner'):
            self.target_model_config = target_worker.model_runner.model_config
        elif hasattr(target_worker, 'model_config'):
            self.target_model_config = target_worker.model_config
        else:
            logger.warning("[SCD] WARNING: Could not find target model config!")
            self.target_model_config = None
        
        # 获取 Pipeline Parallel 组信息
        self.pp_group = getattr(target_worker, 'pp_group', None)
        
        # 检查是否为 Overlap 调度模式 (目前 SCD 对此模式支持有限)
        self.is_overlap_mode = target_worker.__class__.__name__ == 'TpModelWorkerClient'
        if self.is_overlap_mode:
            logger.warning("WARNING: Overlap scheduling mode detected! SCD may have limitations.")
        
        # Initialize timing statistics for speculative decoding
        self.timing_stats = SpeculativeTimingStats()
        self.enable_spec_timing = ENABLE_SPEC_TIMING
        self._timing_log_interval = 100  # Log every N verify calls
        self._last_timing_log_count = 0
        
        logger.info("LookaheadDCDWorker initialization complete!")

    def _draft_role_state(self, batch: ScheduleBatch) -> BatchRoleState:
        if hasattr(batch, "role_state"):
            role_state = batch.role_state(ModelRole.EAGLE_DRAFT)
        else:
            role_state = BatchRoleState(role=ModelRole.EAGLE_DRAFT)

        role_state.req_to_token_pool = self.draft_req_to_token_pool
        role_state.token_to_kv_pool_allocator = self.draft_token_to_kv_pool_allocator
        role_state.tree_cache = self.draft_tree_cache
        if role_state.req_pool_indices is None:
            role_state.req_pool_indices = getattr(batch, "small_req_pool_indices", None)
        if role_state.out_cache_loc is None:
            role_state.out_cache_loc = getattr(batch, "small_out_cache_loc", None)
        return role_state
    
    def _get_sampling_params(self, batch: ScheduleBatch) -> Tuple[float, int, float]:
        """
        从 batch 中获取采样参数。
        
        对于 SCD，我们使用批次中第一个请求的采样参数。
        在实际应用中，批次内的请求可能有不同的采样参数，
        但为了简化，我们暂时只使用第一个请求的参数。
        
        TODO: 支持批次内不同请求的不同采样参数
        
        Args:
            batch: 当前批次
        
        Returns:
            Tuple[float, int, float]: (temperature, top_k, top_p)
        """
        if batch.reqs and hasattr(batch.reqs[0], 'sampling_params'):
            sp = batch.reqs[0].sampling_params
            temperature = getattr(sp, 'temperature', 0.0)
            top_k = getattr(sp, 'top_k', -1)
            top_p = getattr(sp, 'top_p', 1.0)
            return temperature, top_k, top_p
        
        # 默认参数 (贪婪采样)
        return 0.0, -1, 1.0
    
    # ========================================================================
    # Main Entry Point
    # ========================================================================
    
    def forward_batch_speculative_generation(
        self, batch: ScheduleBatch
    ) -> Tuple[LogitsProcessorOutput, torch.Tensor, int, int, bool]:
        """
        推测生成的主入口点。
        
        根据 batch 的状态 (Extend/Decode) 路由到相应的处理函数。
        
        Returns:
            Tuple[LogitsProcessorOutput, torch.Tensor, int, int, bool]:
                - logits_output: Logits 处理器输出
                - next_token_ids: 生成的 token ID
                - bid: Batch ID
                - num_accepted: 本轮接受的推测 token 数量
                - can_run_cuda_graph: 是否可以使用 CUDA Graph (当前不支持)
        """
        # Handle extend (prefill) phase
        if batch.forward_mode.is_extend() or batch.is_extend_in_batch:
            return self.forward_extend(batch)
        
        # Handle decode (generation) phase with speculation
        else:
            return self.forward_decode(batch)
    
    # ========================================================================
    # Extend Phase (Prefill)
    # ========================================================================
    
    def forward_extend(
        self, batch: ScheduleBatch
    ) -> Tuple[LogitsProcessorOutput, torch.Tensor, int, int, bool]:
        """
        处理 Extend (Prefill) 阶段。
        
        在这个阶段，我们需要:
            1. 通过 Target 模型处理输入序列 (Prefill)
            2. 通过 Draft 模型同步处理相同的输入 (建立 KV Cache)
            3. 计算对比分布并采样得到第一个输出 token
            4. 将该 token 作为下一轮 Draft 的起始输入
        
        关键点:
            - Target 和 Draft 模型使用相同的 input_ids
            - 两个模型各自建立独立的 KV Cache
            - 输出 token 通过对比采样获得 (不是简单的 Greedy)
            - 为 Overlap 模式提供特殊处理
        
        Returns:
            与 forward_batch_speculative_generation 相同的返回格式
        """
        # Save original input_ids for draft model
        original_input_ids = batch.input_ids.clone()
        
        # 1. Forward through target model
        
        # Check if batch is idle
        if batch.forward_mode.is_idle():
            # Return empty results for idle batch
            vocab_size = (
                self.target_model_config.vocab_size 
                if self.target_model_config 
                else self.draft_model_runner.model_config.vocab_size
            )
            empty_logits = LogitsProcessorOutput(
                next_token_logits=torch.empty((0, vocab_size), 
                                             device=self.device, dtype=torch.float32),
                hidden_states=None,
            )
            empty_tokens = torch.empty((0,), device=self.device, dtype=torch.int64)
            return empty_logits, empty_tokens, 0, 0, False
        
        batch.return_hidden_states = False
        model_worker_batch = batch.get_model_worker_batch()
        model_worker_batch.capture_hidden_mode = CaptureHiddenMode.FULL
        

        try:
            # 关键修复: 传递 skip_sample=True，防止 Target Worker 内部的 Sampler 将 Logits 转换为 Probabilities。
            # SCD 需要原始 Logits 来进行对比解码计算。
            result = self.target_worker.forward_batch_generation(
                model_worker_batch, skip_sample=True
            )
            
            if result is None:
                raise RuntimeError("Target worker forward_batch_generation returned None")
            
            # Safely unpack
            if len(result) >= 3:
                target_logits_output = result[0]
                target_next_token_ids = result[1]
                can_run_cuda_graph = result[2]
            else:
                raise RuntimeError(f"Expected 3-tuple, got {len(result)}-tuple")
            
            # Check if we're in pipeline parallelism and not the last rank
            if self.pp_group and not self.pp_group.is_last_rank:
                return target_logits_output, target_next_token_ids, model_worker_batch.bid, 0, False
            
            # Check if logits_output is None (happens in overlap scheduling mode)
            if target_logits_output is None:
                # Overlap mode: target worker returns None for logits
                # We need to get the REAL last token from request history
                bs = batch.batch_size()
                verified_tokens = torch.empty((bs,), dtype=torch.long, device=self.device)
                
                for i, req in enumerate(batch.reqs):
                    if len(req.fill_ids) > 0:
                        verified_tokens[i] = req.fill_ids[-1]
                    else:
                        raise RuntimeError(f"Request {i} has no fill_ids in overlap mode")
                
                batch.spec_info = LinearDraftInput(verified_id=verified_tokens)
                
                empty_logits = LogitsProcessorOutput(
                    next_token_logits=None,
                    hidden_states=None,
                )
                return empty_logits, target_next_token_ids, model_worker_batch.bid, 0, False
            
            target_logits = target_logits_output.next_token_logits

        except Exception as e:
            raise
            
        bid = model_worker_batch.bid
        
        # 2. Forward through draft model with same inputs
        batch.input_ids = original_input_ids
        draft_logits = self._forward_draft_extend(batch)
        
        # 3. Compute contrastive distribution
        contrastive_logits = compute_contrastive_distribution(
            large_logits=target_logits,
            small_logits=draft_logits,
            alpha=self.contrastive_alpha,
            plausibility_threshold=self.contrastive_plausibility_threshold,
        )
        
        # 4. Sample from contrastive distribution
        # 获取采样参数 (支持 temperature, top_k, top_p)
        temperature, top_k, top_p = self._get_sampling_params(batch)
        contrastive_token_ids = sample_from_logits(
            contrastive_logits,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
        )
        
        # 5. Prepare spec_info for next decode step
        # Store verified_id - draft will include this as first token
        # Store verified_logits - to avoid re-computing it in verify phase
        batch.spec_info = LinearDraftInput(
            verified_id=contrastive_token_ids,
            verified_logits=contrastive_logits
        )
        
        
        # Update logits output to use contrastive logits
        target_logits_output.next_token_logits = contrastive_logits
        
        return target_logits_output, contrastive_token_ids, bid, 0, False
    
    def _forward_draft_extend(
        self, batch: ScheduleBatch
    ) -> torch.Tensor:
        """
        Forward through draft model during extend phase.
        
        This syncs the draft model's KV cache with the input sequence.
        Strategy (following contrastive_core.forward_extend):
        1. Use batch.small_out_cache_loc (already allocated by ContrastiveBatch.prepare_for_extend)
        2. Temporarily replace batch's memory pools with small model's
        3. Forward through small model using small_worker
        4. Restore original batch state
        """
        small_input_ids = []
        small_prefix_lens = []
        small_extend_lens = []

        for req in batch.reqs:
            small_prefix_len = len(req.small_prefix_indices) if hasattr(req, 'small_prefix_indices') else 0
            small_extend_len = len(req.fill_ids) - small_prefix_len

            small_input_ids.extend(req.fill_ids[small_prefix_len:])
            small_prefix_lens.append(small_prefix_len)
            small_extend_lens.append(small_extend_len)

        small_input_ids_tensor = torch.tensor(small_input_ids, dtype=torch.int64).to(
            batch.device, non_blocking=True
        )

        draft_state = self._draft_role_state(batch)
        with RoleBatchStateGuard(
            batch,
            draft_state,
            capture=True,
            input_ids=small_input_ids_tensor,
            prefix_lens=small_prefix_lens,
            extend_lens=small_extend_lens,
            extend_num_tokens=sum(small_extend_lens),
            seq_lens=batch.seq_lens,
            spec_info=None,
        ):
            model_worker_batch = batch.get_model_worker_batch()
            model_worker_batch.capture_hidden_mode = CaptureHiddenMode.FULL
            
            
            # Forward through small worker (just like contrastive_core does)
            
            # Time this specific forward pass
            bs = batch.batch_size()
            
            logits_output, _, _ = self.contrastive_core.small_worker.forward_batch_generation(
                model_worker_batch,
                skip_sample=True,
            )
            
            # Record per-request draft forward time
                
            #     # Record for each request in the batch
            
            if logits_output is None:
                raise RuntimeError("Draft logits output is None")
            
            return logits_output.next_token_logits

    # ========================================================================
    # Decode Phase (Generation with Speculation)
    # ========================================================================
    
    def forward_decode(
        self, batch: ScheduleBatch
    ) -> Tuple[LogitsProcessorOutput, torch.Tensor, int, int, bool]:
        """
        处理 Decode (生成) 阶段，实现完整的推测解码逻辑。
        
        三阶段流程:
            1. **Draft**: 使用 Amateur 模型生成 K 个候选 token
            2. **Verify**: 使用 Expert 模型验证并修正候选 token
            3. **Update**: 更新状态、清理 Cache、准备下一轮输入
        
        优化机制:
            - 并行验证: 一次性验证所有 K 个候选 token
            - 早停机制: 遇到不匹配立即停止接受后续 token
            - Cache 复用: 接受的 token 复用 Draft 阶段的 KV Cache
            - 智能清理: 只清理被拒绝 token 的 Cache
        
        Returns:
            与 forward_batch_speculative_generation 相同的返回格式
        """
        # 1. Draft Phase (草稿阶段)
        # 使用 Amateur 模型快速生成 K 个候选 token。
        # 时间统计在 draft() 函数内部完成（每次forward单独计时）
        draft_info = self.draft(batch)
        
        # Check if all requests finished (draft returns empty)
        if draft_info.num_steps == 0:
            # Return empty results
            vocab_size = (
                self.target_model_config.vocab_size 
                if self.target_model_config 
                else self.draft_model_runner.model_config.vocab_size
            )
            empty_logits = LogitsProcessorOutput(
                next_token_logits=torch.empty((0, vocab_size), 
                                             device=self.device, dtype=torch.float32),
                hidden_states=None,
            )
            empty_tokens = torch.empty((0,), device=self.device, dtype=torch.int64)
            return empty_logits, empty_tokens, 0, 0, False
        
        # 2. Verify Phase (验证阶段)
        # 使用 Target 模型验证 Draft 阶段生成的 token。
        # 时间统计在 verify() 函数内部完成（每次forward单独计时）
        verify_output, bid = self.verify(batch, draft_info)
        
        # Record acceptance stats and periodic logging
        if self.enable_spec_timing:
            num_accepted_for_stats = sum(verify_output.accept_length_cpu)
            num_drafted = draft_info.num_steps * len(batch.reqs)
            self.timing_stats.add_acceptance_stats(num_accepted_for_stats, num_drafted)
            
            # Periodic logging
            if self.timing_stats.verify_forward_count - self._last_timing_log_count >= self._timing_log_interval:
                self.timing_stats.log_stats(logger, "[LookaheadDCD] ")
                self._last_timing_log_count = self.timing_stats.verify_forward_count
        
        # 3. 过滤已完成的请求 (Filter Finished Requests)
        # 类似于 EAGLE，我们需要在 Scheduler 过滤之前更新 spec_info。
        # 如果请求已完成，我们需要将其从 spec_info 中移除。
        has_finished = False
        unfinished_req_index = []
        for i, req in enumerate(batch.reqs):
            if req.finished():
                has_finished = True
            else:
                unfinished_req_index.append(i)
        
        if has_finished:
            unfinished_index_device = torch.tensor(
                unfinished_req_index,
                dtype=torch.int64,
                device=verify_output.next_draft_input.verified_id.device,
            )
            verify_output.next_draft_input.filter_batch(
                unfinished_index_device, has_been_filtered=False
            )
        
        # 4. 更新 Batch 的 spec_info
        # 为下一次迭代的 Draft 阶段做准备。
        batch.spec_info = verify_output.next_draft_input
        
        num_accepted = sum(verify_output.accept_length_cpu)
        
        # Return
        return (
            verify_output.logits_output,
            verify_output.verified_id,
            bid,  # bid from model_worker_batch
            num_accepted,
            False,  # can_run_cuda_graph - not supported yet
        )
    
    # ========================================================================
    # Draft Phase
    # ========================================================================
    
    def draft(self, batch: ScheduleBatch) -> LinearDraftInfo:
        """
        Draft Phase (草稿阶段): 使用 Amateur 模型自回归生成候选 token 序列。
        
        生成流程 (优化后):
            输入: verified_id (来自上一轮 Verify 或 Extend)
            循环 K 次 (而不是 K+1 次):
                1. 为当前 token 分配 KV Cache slot
                2. 更新 req_to_token 映射
                3. Draft 模型前向传播
                4. 采样得到下一个 token
                5. 保存 token 和 logits
            输出: [verified_id, gen_0, ..., gen_{K-2}] (K 个 tokens) + K-1 个 logits
        
        优化说明:
            - 之前: Draft forward K+1 次，最后一次用于可能的 bonus token
            - 优化后: Draft 只 forward K 次，bonus token 直接从 Target logits 采样
            - 节省一次 Draft model forward，不影响接受率
        
        关键实现:
            - 使用 Draft 模型的独立内存池
            - 临时修改 batch 状态 (seq_lens, input_ids 等)
            - 在 finally 块中恢复原始状态
            - 支持动态调整步数 (避免超出 context_length)
        
        内存管理:
            - 切换到 draft_req_to_token_pool 和 draft_token_to_kv_pool_allocator
            - 清除 spec_info (避免 FlashInfer backend 的类型检查失败)
            - 完成后恢复 Target 模型的内存池引用
        
        Returns:
            LinearDraftInfo: 包含生成的 token 序列、logits 和元数据
        """
        if batch.forward_mode.is_idle():
            # Return empty draft for idle batch
            return LinearDraftInfo(
                draft_tokens=torch.empty((0, 0), dtype=torch.int64, device=self.device),
                draft_logits=torch.empty((0, 0, 0), dtype=torch.float32, device=self.device),
                seq_lens_before_draft=torch.empty((0,), dtype=torch.int32, device=self.device),
                num_steps=0,
            )
        
        # Check if all requests are finished (no unfinished requests to draft for)
        if not hasattr(batch, 'spec_info') or batch.spec_info is None:
            raise RuntimeError("batch.spec_info is None in draft phase")
        
        if batch.spec_info.verified_id.numel() == 0:
            # All requests finished, return empty draft
            return LinearDraftInfo(
                draft_tokens=torch.empty((0, 0), dtype=torch.int64, device=self.device),
                draft_logits=torch.empty((0, 0, 0), dtype=torch.float32, device=self.device),
                seq_lens_before_draft=torch.empty((0,), dtype=torch.int32, device=self.device),
                num_steps=0,
            )
        
        # 检查上下文长度限制
        # 如果生成的 token 会导致超过 context length，则减少 draft steps。
        bs = batch.batch_size()
        
        # 假设 batch_size = 1，简化逻辑
        assert bs == 1, f"Expected batch_size=1, got {bs}"
        
        max_seq_len = batch.seq_lens.max().item()
        context_length = self.target_model_config.context_len if self.target_model_config else 2048
        max_seq_len_after_draft = max_seq_len + self.speculative_num_steps + 1
        
        if max_seq_len_after_draft > context_length:
            # Some sequences would exceed context length, reduce draft steps
            remaining_tokens = context_length - max_seq_len
            if remaining_tokens <= 1:
                actual_draft_steps = 1
            else:
                actual_draft_steps = remaining_tokens
        else:
            # 根据优化开关决定 draft 步数
            if self.enable_lazy_bonus_forward:
                # 🔧 优化模式: Draft 阶段只需要 forward K 次而不是 K+1 次
                # 原因: 第 K+1 次生成的 token 只有在所有前 K 个都被接受时才可能被使用 (作为 bonus)
                # 但 bonus token 可以直接从 Target 模型在 verify 阶段输出的第 K 个 logits 采样
                # 这样可以节省一次 Draft model forward
                actual_draft_steps = self.speculative_num_steps
            else:
                # 原版模式: Draft 阶段 forward K+1 次，预先生成 bonus token
                actual_draft_steps = self.speculative_num_steps + 1
        
        # 获取起始 token (上一轮验证通过的 token)
        # 🔧 FIX: verified_id 将作为 draft 的第一个 token
        first_token = batch.spec_info.verified_id  # [B]
        bs = batch.batch_size()
        
        # Validate token IDs (should not be -1 or other invalid values)
        if torch.any(first_token < 0):
            raise RuntimeError(f"Invalid token IDs in draft: {first_token.tolist()}")
        
        # 保存 Draft 前的序列长度（不包含first_token，因为它已经在target model的cache中了）
        seq_lens_before_draft = batch.seq_lens.clone()
        
        # ========== Speculative Lookahead 优化 ==========
        # 检查是否有可复用的 prefetched 状态
        # 如果有，可以跳过第一次 draft forward
        use_prefetched = (
            self.enable_speculative_lookahead and
            self.enable_lazy_bonus_forward and
            batch.spec_info.has_prefetched is not None and
            batch.spec_info.prefetched_draft_token is not None and
            batch.spec_info.prefetched_draft_logits is not None and
            torch.all(batch.spec_info.has_prefetched)  # 所有序列都有 prefetched 状态
        )
        
        if use_prefetched:
            # 使用 prefetched 状态
            # 
            # 上一轮的情况:
            #   - t_sample 被接受，成为 bonus token
            #   - _forward_draft_for_bonus_with_lookahead 执行了两次 forward:
            #     1. 第一次: 输入 gen_{K-1}，KV cache += 1，输出 bonus_logits
            #     2. 第二次: 输入 t_sample，KV cache += 1，输出 lookahead_logits
            #   - prefetched_draft_token 是从 lookahead_logits 采样的
            #   - prefetched_draft_logits = lookahead_logits
            #
            # 这一轮:
            #   - verified_id = t_sample（因为 bonus token == t_sample）
            #   - first_token = verified_id = t_sample
            #   - Draft model 的 KV cache 已经包含了 t_sample
            #   - 我们可以直接使用 prefetched_draft_token 和 prefetched_draft_logits
            #   - 相当于跳过了第一次 draft forward！
            #
            # 但是需要注意：
            #   - 上一轮 lookahead forward 后，draft model 的 seq_lens 是 old_seq_lens_before_draft + K + 2
            #   - 这一轮的 seq_lens_before_draft 是基于 target model 的 seq_lens
            #   - target model 接受了 K 个 draft tokens + 1 个 bonus token = K + 1 个 tokens
            #   - 所以这一轮的 seq_lens_before_draft = old_seq_lens_before_draft + K + 1
            #   - draft model 需要从 seq_lens_before_draft + 1 的位置继续（因为 t_sample 已经在 cache 中）
            #
            start_step = 1  # 跳过第一次 forward
            draft_tokens_list = [first_token, batch.spec_info.prefetched_draft_token]
            draft_logits_list = [batch.spec_info.prefetched_draft_logits]
            input_ids = batch.spec_info.prefetched_draft_token
            
            # 上一轮 lookahead forward 为 t_sample 分配了 KV cache slot
            # 上一轮结束时：
            #   - Draft KV cache 有 old_target_seq_lens + K + 2 个 tokens (包含 gen_{K-1} 和 t_sample)
            #   - Target 接受 K 个 draft + 1 个 bonus = K + 1 个 tokens
            #   - 这一轮 seq_lens_before_draft = old_target_seq_lens + K + 1
            # 
            # 这一轮 step=1 时:
            #   - current_seq_lens = seq_lens_before_draft + step + offset
            #   - 需要 current_seq_lens = old_target_seq_lens + K + 1 + 1 = old + K + 2
            #                           = draft KV cache 当前长度
            #   - seq_lens_before_draft + 1 + offset = old + K + 1 + 1 + offset = old + K + 2 + offset
            #   - 所以 offset = 0
            draft_seq_lens_offset = 0  # 由于 step 从 1 开始，offset 已经被隐式包含了
        else:
            start_step = 0
            draft_tokens_list = [first_token]
            draft_logits_list = []
            input_ids = first_token
            draft_seq_lens_offset = 0
        

        guard_overrides = dict(
            req_to_token_pool=self.draft_req_to_token_pool,
            token_to_kv_pool_allocator=self.draft_token_to_kv_pool_allocator,
            input_ids=batch.input_ids.clone(),
            seq_lens=batch.seq_lens.clone(),
            seq_lens_sum=batch.seq_lens_sum,
            out_cache_loc=batch.out_cache_loc,
            extend_num_tokens=batch.extend_num_tokens,
            spec_info=None,
        )
        if hasattr(batch, 'orig_seq_lens'):
            guard_overrides['orig_seq_lens'] = (
                batch.orig_seq_lens.clone()
                if batch.orig_seq_lens is not None
                else None
            )

        draft_state = self._draft_role_state(batch)
        seq_lens_sum_before_draft = int(batch.seq_lens_sum)
        with RoleBatchStateGuard(batch, draft_state, capture=True, **guard_overrides):
            
            # 🔧 FIX: 循环生成 tokens
            # 如果有 prefetched 状态，从 step=1 开始（跳过第一次 forward）
            # Step 0: forward first_token 获取logits（为了contrastive decoding）+ 生成token_1
            # Step 1-K-1: 生成剩余的 tokens
            for step in range(start_step, actual_draft_steps):
                # 计算当前 step 对应的 draft model seq_lens
                # 如果有 prefetched 状态，draft model 的 KV cache 比 target 多 1
                current_seq_lens = seq_lens_before_draft + step + draft_seq_lens_offset
                
                # 为当前 token 分配 Cache Slot
                if self.page_size == 1:
                    out_cache_loc = batch.alloc_role_token_slots(
                        ModelRole.EAGLE_DRAFT, bs
                    )
                else:
                    last_loc = get_last_loc(
                        self.draft_req_to_token_pool.req_to_token,
                        batch.req_pool_indices,
                        current_seq_lens,
                    )
                    out_cache_loc = batch.alloc_role_paged_token_slots_decode(
                        ModelRole.EAGLE_DRAFT,
                        current_seq_lens + 1,  # seq_lens (after adding current token)
                        last_loc,
                    )
                
                # 更新 req_to_token 映射
                assign_req_to_token_pool[(bs,)](
                    batch.req_pool_indices,
                    self.draft_req_to_token_pool.req_to_token,
                    current_seq_lens,
                    current_seq_lens + 1,
                    out_cache_loc,
                    self.draft_req_to_token_pool.req_to_token.shape[1],
                    next_power_of_2(bs),
                )
                
                # 设置当前步的 input_ids 和 seq_lens
                batch.input_ids = input_ids
                batch.out_cache_loc = out_cache_loc
                # 🔧 FIX: seq_lens 应该是当前序列的总长度 (包含当前 token)
                batch.seq_lens = current_seq_lens + 1
                batch.seq_lens_sum = seq_lens_sum_before_draft + bs * (step + 1)
                # 🔧 FIX: 在 Decode 阶段，extend_num_tokens 应该是当前 batch 的 token 数
                batch.extend_num_tokens = bs
                
                
                if hasattr(batch, 'orig_seq_lens') and batch.orig_seq_lens is not None:
                    batch.orig_seq_lens = (current_seq_lens + 1).clone()  # Keep in sync
                
                # Draft 模型前向传播
                model_worker_batch = batch.get_model_worker_batch()
                model_worker_batch.capture_hidden_mode = CaptureHiddenMode.NULL
                
                from sglang.srt.model_executor.forward_batch_info import ForwardBatch
                forward_batch = ForwardBatch.init_new(model_worker_batch, self.draft_model_runner)
                
                
                
                # Time this specific forward pass
                if self.enable_spec_timing:
                    torch.cuda.synchronize()
                    forward_start = time.perf_counter()
                
                logits_output, _ = self.draft_model_runner.forward(forward_batch)
                
                # Record per-request draft forward time
                if self.enable_spec_timing:
                    torch.cuda.synchronize()
                    forward_time_ms = (time.perf_counter() - forward_start) * 1000
                    self.timing_stats.add_draft_time(forward_time_ms)
                    
                    # Record for each request in the batch
                    per_req_time = forward_time_ms / bs
                    for req in batch.reqs:
                        req.spec_draft_time_ms += per_req_time
                        req.draft_forward_times_ms.append(per_req_time)
                
                # 采样 (支持温度采样)
                # 注意：Draft 阶段的采样参数与用户请求的采样参数一致
                temperature, top_k, top_p = self._get_sampling_params(batch)
                next_token = sample_from_logits(
                    logits_output.next_token_logits,
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                )
                
                # 保存结果
                draft_tokens_list.append(next_token)
                draft_logits_list.append(logits_output.next_token_logits)
                
                # 更新 input_ids 为当前生成的 token，用于下一步
                input_ids = next_token
            
            # 堆叠结果
            # 🔧 FIX: draft_tokens 包含 K+1 个 tokens: [first_token, generated_tokens]
            draft_tokens = torch.stack(draft_tokens_list, dim=1)  # [B, K+1]
            draft_logits = torch.stack(draft_logits_list, dim=1)  # [B, K, V]
            
            
            # num_steps 仍然是 K（生成的新token数），但draft_tokens包含K+1个
            return LinearDraftInfo(
                draft_tokens=draft_tokens,
                draft_logits=draft_logits,
                seq_lens_before_draft=seq_lens_before_draft,
                num_steps=actual_draft_steps,
            )
    
    # ========================================================================
    # Verify Phase
    # ========================================================================
    
    def verify(
        self, batch: ScheduleBatch, draft_info: LinearDraftInfo
    ) -> Tuple[LinearVerifyOutput, int]:
        """
        Verify Phase (验证阶段): 使用对比解码并行验证所有候选 token。
        
        验证流程:
            1. **准备输入**:
               - 提取 Draft 的前 K 个 token: [verified_id, gen_0, ..., gen_{K-2}]
               - 为这 K 个 token 在 Target 模型中分配 KV Cache
            
            2. **Target 模型前向传播**:
               - 使用 EXTEND 模式并行处理 K 个 token
               - 获得 K 个输出 logits
            
            3. **计算对比分布**:
               - 结合 Target 和 Draft 的 logits
               - 应用对比解码公式: CD(x) = Expert(x) - alpha * Amateur(x)
            
            4. **推测采样**:
               - 从对比分布中采样 K 个 token
               - 与 Draft 的候选 token 逐一比较
               - 找到第一个不匹配位置或全部匹配
            
            5. **状态更新**:
               - 更新请求的 output_ids
               - 更新序列长度 (seq_lens)
               - 清理被拒绝 token 的 KV Cache
            
            6. **准备输出**:
               - 提取 verified token 的 logits
               - 创建下一轮 Draft 的输入
        
        Token 对应关系 (优化后 - Draft 只 forward K 次):
            - Draft tokens: [verified_id, gen_0, gen_1, ..., gen_{K-2}]  (K 个)
            - Draft logits: [logits_0, logits_1, ..., logits_{K-2}]      (K-1 个)
            - Target input:  [verified_id, gen_0, ..., gen_{K-2}]        (K 个，与 Draft tokens 相同)
            - Target output: K 个 logits
            - 验证 tokens:   [gen_0, ..., gen_{K-2}]                     (K-1 个)
            - Bonus token:   从 Target 第 K 个 logit 采样 (如果前 K-1 个全部匹配)
            
        优化说明:
            - Draft 阶段不再额外 forward 一次来生成可能的 bonus token
            - Bonus token 直接从 Target 模型在 verify 阶段输出的第 K 个 logits 采样
            - 这样节省了一次 Draft model forward，同时不影响接受率
        
        KV Cache 策略:
            - Target 模型为验证的 K 个 token 分配 Cache
            - 接受的 token: Cache 保留
            - 拒绝的 token: Cache 立即释放
            - 通过 out_cache_loc 精确控制 Cache 分配
        
        Returns:
            Tuple[LinearVerifyOutput, int]:
                - verify_output: 验证结果 (包含 verified_id, accept_length 等)
                - bid: Batch ID
        """
        bs = batch.batch_size()
        K = draft_info.num_steps
        
        # 假设 batch_size = 1，简化逻辑
        assert bs == 1, f"Expected batch_size=1, got {bs}"
        
        # 保存原始 Batch 状态 - 我们将在最后恢复内存池
        # 注意：seq_lens 将在验证后永久更新 (加上接受的 token 数量)
        batch.req_to_token_pool = self.target_req_to_token_pool
        batch.token_to_kv_pool_allocator = self.target_token_to_kv_pool_allocator
        
        # 1. 准备验证用的 Batch (Prepare Batch for Verification)
        # 
        # Draft 阶段的输出:
        #   - 优化模式: actual_draft_steps = K，循环 K 次，生成 K 个新 tokens
        #     - draft_tokens = [first_token, gen_0, ..., gen_{K-1}] = K+1 个
        #     - draft_logits = [logit_0, ..., logit_{K-1}] = K 个 (对应 gen_0 到 gen_{K-1} 的生成)
        #   - 原版模式: actual_draft_steps = K+1，循环 K+1 次，生成 K+1 个新 tokens (含 bonus)
        #     - draft_tokens = [first_token, gen_0, ..., gen_K] = K+2 个
        #     - draft_logits = [logit_0, ..., logit_K] = K+1 个
        #
        # Target 验证阶段:
        #   - 需要输入 draft_tokens 并输出对应的 logits
        #   - 优化模式: 输入 K+1 个 tokens，输出 K+1 个 logits (前 K 个验证，最后 1 个用于 bonus 采样)
        #   - 原版模式: 输入 K+1 个 tokens (去掉最后一个 bonus token)，输出 K+1 个 logits
        #
        if self.enable_lazy_bonus_forward:
            # 优化模式: draft_tokens = [first_token, gen_0, ..., gen_{K-1}]，共 K+1 个
            # 全部输入 Target 进行验证，输出 K+1 个 logits:
            #   - 前 K 个 logits 用于验证 gen_0 到 gen_{K-1}
            #   - 第 K+1 个 logits 用于 bonus token 采样 (如果所有 K 个都接受)
            tokens_to_verify = draft_info.draft_tokens  # [B, K+1]
            K_verify = K + 1  # Target 输入 K+1 个 tokens
        else:
            # 原版模式: draft_tokens = [first_token, gen_0, ..., gen_{K-1}]，共 K+1 个
            # 其中 K = speculative_num_steps + 1 (在 draft 阶段已经 +1)
            # 取前 K 个 tokens 进行验证 (与原版 scd_worker.py 一致)
            tokens_to_verify = draft_info.draft_tokens[:, :K]  # [B, K]
            K_verify = K  # Target 输入 K 个 tokens，输出 K 个 logits
        
        batch.input_ids = tokens_to_verify.reshape(-1)  # [B*K_verify]
        
        # 获取前缀长度 (Draft 之前的长度)
        prefix_lens = draft_info.seq_lens_before_draft
        # 为所有 K_verify 个 token 在 Target 模型的内存池中分配 Cache
        # 注意：verified_id (draft_tokens[0]) 虽然是上一轮的输出，但尚未在 Target 模型中作为 INPUT 处理过，
        # 因此它还没有 KV Cache。我们需要为它分配 Slot。
        num_verify_tokens = bs * K_verify
        if self.page_size == 1:
            batch.out_cache_loc = batch.alloc_token_slots(num_verify_tokens)
        else:
            # Paged attention
            raise NotImplementedError(
                "Paged attention in SCD verify not implemented yet"
            )
            end_lens = prefix_lens + K_verify
            last_loc = get_last_loc(
                self.target_req_to_token_pool.req_to_token,
                batch.req_pool_indices,
                prefix_lens,
            )
            batch.out_cache_loc = batch.alloc_paged_token_slots_extend(
                prefix_lens,
                end_lens,
                last_loc,
                num_verify_tokens,
            )
        
        # 更新 Target 模型的 req_to_token 映射
        end_lens = prefix_lens + K_verify
        assign_req_to_token_pool[(bs,)](
            batch.req_pool_indices,
            self.target_req_to_token_pool.req_to_token,
            prefix_lens,
            end_lens,
            batch.out_cache_loc,
            self.target_req_to_token_pool.req_to_token.shape[1],
            next_power_of_2(bs),
        )
        
        # 2. Target 模型前向传播 (Target Model Forward)
        # 🔧 FIX: 使用普通的 EXTEND 模式而不是 TARGET_VERIFY
        # TARGET_VERIFY 是专门为 EAGLE 树状推测设计的，需要特定的 spec_info 类型
        # 对于线性 SCD，使用标准的 EXTEND 模式即可实现并行验证
        batch.forward_mode = ForwardMode.EXTEND
        batch.return_hidden_states = False
        
        # 🔧 FIX: 移除 return_logprob=True，改用 return_all_logits
        # 我们通过设置 forward_batch.return_all_logits = True 来强制返回所有 logits
        # batch.return_logprob = True
        
        # 设置 extend 相关字段
        # Attention backend 需要这些信息来正确计算位置编码和 Mask
        batch.extend_lens = [K_verify] * bs
        prefix_lens_cpu = prefix_lens.cpu().tolist()
        batch.prefix_lens = prefix_lens_cpu
        batch.extend_num_tokens = num_verify_tokens
        batch.seq_lens = prefix_lens + K_verify
        original_seq_lens = prefix_lens + 1
        batch.seq_lens_sum = int(batch.seq_lens_sum) + bs * K_verify

        model_worker_batch = batch.get_model_worker_batch()
        
        # 直接使用 model_runner.forward() 避免 wrapper 逻辑干扰
        from sglang.srt.model_executor.forward_batch_info import ForwardBatch
        
        if hasattr(self.target_worker, 'model_runner'):
            forward_batch = ForwardBatch.init_new(model_worker_batch, self.target_worker.model_runner)
            
            # 🔧 FIX: 强制 LogitsProcessor 返回所有 logits
            # 我们在 LogitsProcessor 中添加了对 return_all_logits 的支持
            forward_batch.return_all_logits = True
            
            
            # Time this specific forward pass
            if self.enable_spec_timing:
                torch.cuda.synchronize()
                forward_start = time.perf_counter()
            
            target_logits_output, _ = self.target_worker.model_runner.forward(forward_batch)
            
            # Record per-request verify forward time
            if self.enable_spec_timing:
                torch.cuda.synchronize()
                forward_time_ms = (time.perf_counter() - forward_start) * 1000
                self.timing_stats.add_verify_time(forward_time_ms)
                
                # Record for each request in the batch
                per_req_time = forward_time_ms / bs
                for req in batch.reqs:
                    req.spec_verify_time_ms += per_req_time
                    req.verify_forward_times_ms.append(per_req_time)

        else:
            raise RuntimeError("Cannot access target model_runner")
        
        # In overlap mode, target_logits_output might be None
        if target_logits_output is None:
            raise RuntimeError("Cannot perform verification without target logits")
        
        target_logits = target_logits_output.next_token_logits  # [B*K, V]
        
        # 根据优化开关选择不同的验证逻辑
        if self.enable_lazy_bonus_forward:
            # ========== 新版优化模式 (Lazy Bonus Forward) ==========
            # 维度说明:
            #   - K = num_steps = Draft forward 次数 (例如 5)
            #   - K_verify = K + 1 = Target 输入 tokens 数 (例如 6)
            #   - draft_tokens: [B, K+1] = [first_token, gen_0, ..., gen_{K-1}]
            #   - draft_logits: [B, K, V] = 预测 gen_0 到 gen_{K-1} 的 logits
            #   - target_logits: [B * K_verify, V] = [B * (K+1), V]
            #
            # 验证逻辑:
            #   - 用 target 的前 K 个 logits 验证 draft 的 K 个生成 tokens (gen_0 到 gen_{K-1})
            #   - 如果全部接受，用 target 的第 K+1 个 logits 采样 bonus token
            #
            # 3. 获取 Draft Logits (Get Draft Logits)
            draft_logits_flat = draft_info.draft_logits.reshape(-1, draft_info.draft_logits.size(-1))  # [B*K, V]
            
            # 分离 Target logits: 验证部分和 bonus 部分
            target_logits_reshaped = target_logits.reshape(bs, K_verify, -1)  # [B, K+1, V]
            target_verify_logits = target_logits_reshaped[:, :K, :].reshape(-1, target_logits_reshaped.size(-1))  # [B*K, V]
            target_bonus_logits = target_logits_reshaped[:, K, :]  # [B, V] - 第 K+1 个位置
            
            # 4. 计算对比分布 (Compute Contrastive Distribution)
            # 对 K 个验证位置计算对比分布
            contrastive_verify_logits = compute_contrastive_distribution(
                large_logits=target_verify_logits,  # [B*K, V]
                small_logits=draft_logits_flat,  # [B*K, V]
                alpha=self.contrastive_alpha,
                plausibility_threshold=self.contrastive_plausibility_threshold,
            )
            
            # 5. 推测采样 (Speculative Sampling)
            # 🔧 优化: 使用延迟 Bonus Forward 策略
            # 验证 K 个 tokens，找出需要 bonus 的序列
            
            # 获取采样参数
            temperature, top_k, top_p = self._get_sampling_params(batch)
            
            # 使用延迟 Bonus Forward 的采样函数
            # 注意: Draft 模型在 draft 阶段已经 forward 了 K 次
            # Draft 的 KV Cache 长度是 seq_lens_before_draft + K (= prefix_lens + K)
            draft_seq_lens_after_draft = prefix_lens + K  # Draft 模型的当前序列长度
            draft_seq_lens_after_draft_cpu = [
                int(seq_len) + K for seq_len in prefix_lens_cpu
            ]
            
            (accept_length, verified_id, 
             prefetched_draft_token, prefetched_draft_logits, has_prefetched,
             bonus_slots_per_seq) = self._speculative_sample_with_lazy_bonus(
                batch=batch,
                draft_tokens=draft_info.draft_tokens,  # [B, K+1]: [first_token, gen_0, ..., gen_{K-1}]
                contrastive_verify_logits=contrastive_verify_logits,  # [B*K, V]
                target_bonus_logits=target_bonus_logits,  # [B, V]
                draft_logits=draft_info.draft_logits,  # [B, K, V]
                draft_seq_lens=draft_seq_lens_after_draft,  # Draft 模型的序列长度 (用于 bonus forward)
                draft_seq_lens_cpu=draft_seq_lens_after_draft_cpu,
                bs=bs,
                K=K,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
            )
            
            # 用于后续输出 logits 的重组
            contrastive_verify_reshaped = contrastive_verify_logits.reshape(bs, K, -1)
            contrastive_logits = torch.cat([
                contrastive_verify_reshaped,
                target_bonus_logits.unsqueeze(1)  # [B, 1, V]
            ], dim=1).reshape(-1, contrastive_verify_reshaped.size(-1))  # [B*(K+1), V]
        else:
            # ========== 原版模式 (Non-optimized) ==========
            # 初始化 prefetched 状态为 None
            prefetched_draft_token = None
            prefetched_draft_logits = None
            has_prefetched = None
            bonus_slots_per_seq = None
            
            # 维度说明 (与 scd_worker.py 一致):
            #   - K = num_steps = Draft forward 次数 (例如 6，因为原版是 speculative_num_steps + 1)
            #   - K_verify = K = Target 输入 tokens 数 (例如 6)
            #   - draft_tokens: [B, K+1] = [first_token, gen_0, ..., gen_{K-1}]
            #   - draft_logits: [B, K, V] = 预测 gen_0 到 gen_{K-1} 的 logits
            #   - target_logits: [B * K, V]
            #   - 我们取 draft_tokens[:, :K] 进行 Target 验证
            #
            # 3. 获取 Draft Logits (Get Draft Logits)
            # draft_logits 有 K 个，target_logits 有 K 个，一一对应
            draft_logits = draft_info.draft_logits.reshape(-1, draft_info.draft_logits.size(-1))  # [B*K, V]
            
            # 4. 计算对比分布 (Compute Contrastive Distribution)
            # Target 和 Draft 都有 K 个 logits，一一对应计算 contrastive distribution
            contrastive_logits = compute_contrastive_distribution(
                large_logits=target_logits,  # [B*K, V]
                small_logits=draft_logits,  # [B*K, V]
                alpha=self.contrastive_alpha,
                plausibility_threshold=self.contrastive_plausibility_threshold,
            )
            
            # 5. 推测采样 (Speculative Sampling)
            # 决定接受多少个 token，以及修正后的 token 是什么
            
            # 获取采样参数
            temperature, top_k, top_p = self._get_sampling_params(batch)
            
            # 传入完整的 draft_tokens [B, K+1] 和 contrastive_logits [B*K, V]
            # contrastive_logits 的前 K-1 个用于验证，最后 1 个是 bonus token
            # 同时传入 draft_logits 用于计算 draft 概率 (标准推测采样需要)
            accept_length, verified_id = self._speculative_sample_linear(
                draft_tokens=draft_info.draft_tokens,  # [B, K+1]: [first_token, gen_0, ..., gen_{K-1}]
                contrastive_logits=contrastive_logits,  # [B*K, V]: 前 K-1 个验证 + 1 个 bonus
                draft_logits=draft_info.draft_logits,  # [B, K, V]: Draft 模型的原始 logits
                bs=bs,
                K=K,  # 传入 K (draft 步数)
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
            )
        
        
        
        accept_length_cpu = accept_length.tolist()
        
        # 6. 更新请求状态 (Update Requests)
        draft_tokens_cpu = draft_info.draft_tokens.cpu()
        verified_id_cpu = verified_id.cpu()
        
        for i, req in enumerate(batch.reqs):
            k = accept_length_cpu[i]
            
            # 递增 spec_verify_ct (每次 verify 阶段调用一次)
            req.spec_verify_ct += 1
            
            # Collect all new tokens to be added
            new_tokens = []
            # 添加接受的 Draft token
            # 🔧 FIX: draft_tokens 包含 [verified_id, gen_0, ...].
            # verified_id 已经在 output_ids 中了，所以从 index 1 开始添加。
            if k > 0:
                new_tokens.extend(draft_tokens_cpu[i, 1 : k+1].tolist())
            # 添加验证后的 token (Bonus token 或修正后的 token)
            new_tokens.append(verified_id_cpu[i].item())
            
            
            # Add tokens one by one and check for finish conditions
            added_count = 0
            for token in new_tokens:
                req.output_ids.append(token)
                req.check_finished()
                added_count += 1
                if req.finished():
                    break
            
            # Update accept_length if we stopped early
            if added_count < len(new_tokens):
                new_accept_len = added_count - 1
                accept_length_cpu[i] = new_accept_len
                accept_length[i] = new_accept_len
            
            
        # 7. 更新 batch.seq_lens
        # 增加长度 = 接受的长度 + 1 (verified token)
        # IMPORTANT: 确保 dtype 一致，避免溢出
        increment = (accept_length + 1).to(batch.seq_lens.dtype)
        batch.seq_lens = original_seq_lens + increment - 1 # -1 是因为我们需要抵消下一次draft时优先+1
        
        if hasattr(batch, 'orig_seq_lens') and batch.orig_seq_lens is not None:
            increment_int32 = (accept_length + 1).to(batch.orig_seq_lens.dtype)
            batch.orig_seq_lens = batch.orig_seq_lens + increment_int32
        
        # 8. 更新 input_ids 为 verified_id，用于下一步
        batch.input_ids = verified_id
        
        # 9. 更新 forward mode 为 DECODE
        batch.forward_mode = ForwardMode.DECODE

        # 10. KV Cache 清理 (KV Cache Cleanup)
        # 释放被拒绝的 token 占用的 Cache Slot
        if self.page_size == 1:
            out_cache_loc_view = batch.out_cache_loc.view(bs, K_verify)
            slots_to_free = []
            for i in range(bs):
                keep_len = accept_length_cpu[i] + 1
                if keep_len < K_verify:
                    slots_to_free.append(out_cache_loc_view[i, keep_len:])
            
            if slots_to_free:
                to_free = torch.cat(slots_to_free)
                self.target_token_to_kv_pool_allocator.free(to_free)
            
            # 更新 batch.out_cache_loc 只保留接受的 token
            kept_slots = []
            for i in range(bs):
                keep_len = accept_length_cpu[i] + 1
                kept_slots.append(out_cache_loc_view[i, :keep_len])
            batch.out_cache_loc = torch.cat(kept_slots)
            ########################################################################
            # 🔧 FIX: Cleanup small model cache
            # 释放 Draft 模型中被拒绝的 token 占用的 Cache Slot
            slots_to_free_small = []
            draft_steps = draft_info.num_steps
            
            draft_state = self._draft_role_state(batch)
            small_req_to_token_pool = draft_state.req_to_token_pool
            small_token_allocator = draft_state.token_to_kv_pool_allocator
            
            small_avail_before = self.draft_token_to_kv_pool_allocator.available_size()
            
            for i in range(bs):
                k = accept_length_cpu[i]
                # Drafted tokens range: [original_seq_lens-1, original_seq_lens-1 + draft_steps)
                # We keep: [original_seq_lens-1, original_seq_lens-1 + k] (inclusive)
                # We free: [original_seq_lens + k, original_seq_lens + draft_steps - 1)
                #
                # 🔧 FIX: 当 bonus forward 已执行时, draft 模型额外分配了 slot:
                #   - 非 lookahead: 1 个额外 slot (位置 sbd+K)
                #   - lookahead: 2 个额外 slot (位置 sbd+K 和 sbd+K+1)
                # 如果请求提前结束导致 accept_length < K, 这些 bonus slot 也需要释放.
                extra_bonus_slots = 0
                if (self.enable_lazy_bonus_forward
                    and bonus_slots_per_seq is not None):
                    extra_bonus_slots = bonus_slots_per_seq[i].item()
                
                actual_draft_end = draft_steps + extra_bonus_slots
                
                # � FIX: 当所有 K 个 draft tokens 都被接受、lookahead 模式分配了 2 个
                # 额外 slot、且 t_sample 被接受 (has_prefetched=True) 时，lookahead slot
                # 会被下一轮 draft 作为 prefetched step 0 复用，因此不应被释放。
                # 只减少 actual_draft_end 排除 lookahead slot。
                # 当 t_sample 未被接受 (has_prefetched=False) 时，下一轮 draft 会从
                # step 0 重新开始，覆盖 lookahead slot 的位置，所以需要先释放它。
                #
                # 🔧 FIX: 但如果请求已经结束 (finished=True)，则不会有下一轮 draft，
                # lookahead slot 不会被复用，必须在此处释放，否则会导致 small KV cache 泄漏。
                if (k == draft_steps
                    and extra_bonus_slots == 2
                    and has_prefetched is not None
                    and has_prefetched[i].item()
                    and not batch.reqs[i].finished()):
                    actual_draft_end -= 1  # 排除 lookahead slot
                
                
                if k < actual_draft_end:
                    start_idx = original_seq_lens[i].item() + k
                    end_idx = original_seq_lens[i].item() + actual_draft_end - 1
                    
                    if start_idx < end_idx:
                        req_pool_idx = batch.req_pool_indices[i]
                        slots = small_req_to_token_pool.req_to_token[req_pool_idx, start_idx:end_idx]
                        slots_to_free_small.append(slots)
            
            if slots_to_free_small:
                to_free_small = torch.cat(slots_to_free_small)
                small_token_allocator.free(to_free_small)
            
            small_avail_after = self.draft_token_to_kv_pool_allocator.available_size()
            #########################################################################
        
        # TODO: Handle paged attention cleanup (目前 Paged Attention 的清理逻辑尚未完全实现)
        
        # 11. 准备输出 (Prepare Output)
        # 选择 verified token 对应的 logits
        # 注意: contrastive_logits 已经在上面的条件分支中设置好了
        verified_indices = self._get_verified_indices(accept_length, bs, K_verify)
        verified_logits = contrastive_logits[verified_indices]
        
        logits_output = LogitsProcessorOutput(
            next_token_logits=verified_logits,
            hidden_states=target_logits_output.hidden_states[verified_indices] if target_logits_output.hidden_states is not None else None,
        )
        
        # 12. 创建下一次 Draft 的输入
        # 🔧 FIX: 传递 verified_logits 和 prefetched 状态
        next_draft_input = LinearDraftInput(
            verified_id=verified_id,
            verified_logits=verified_logits,
            prefetched_draft_token=prefetched_draft_token,
            prefetched_draft_logits=prefetched_draft_logits,
            has_prefetched=has_prefetched,
        )
        
        
        verify_output = LinearVerifyOutput(
            verified_id=verified_id,
            accept_length=accept_length,
            accept_length_cpu=accept_length_cpu,
            logits_output=logits_output,
            next_draft_input=next_draft_input,
        )
                
        return verify_output, model_worker_batch.bid
    
    def _speculative_sample_with_lazy_bonus(
        self,
        batch: ScheduleBatch,
        draft_tokens: torch.Tensor,
        contrastive_verify_logits: torch.Tensor,
        target_bonus_logits: torch.Tensor,
        draft_logits: torch.Tensor,
        draft_seq_lens: torch.Tensor,
        draft_seq_lens_cpu: List[int],
        bs: int,
        K: int,
        temperature: float = 1.0,
        top_k: int = -1,
        top_p: float = 1.0,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor], torch.Tensor]:
        """
        带延迟 Bonus Forward 的推测采样。
        
        核心优化思想:
            - 先验证 K 个 token
            - 只有当所有 K 个 token 都被接受时，才额外进行 Draft forward 获取 bonus logits
            - 使用对比分布采样 bonus token，保持分布一致性
        
        Speculative Lookahead 优化:
            - 在 Target forward 后，从 bonus 位置的 logits 采样 t_sample
            - 在 lazy bonus forward 时，让 draft model 额外处理 t_sample
            - 如果 t_sample 被接受（即 bonus token == t_sample），则保存 prefetched 状态
            - 下一轮 draft 可以跳过第一次 forward
        
        参数:
            batch: 当前批次 (用于在需要时进行 Draft forward)
            draft_tokens: Draft 生成的 token 序列 [B, K+1]
            contrastive_verify_logits: K 个验证位置的对比 logits [B*K, V]
            target_bonus_logits: Target 模型在 bonus 位置的 logits [B, V]
            draft_logits: Draft 模型的原始 logits [B, K, V]
            draft_seq_lens: Draft 模型当前的序列长度 [B] (draft 阶段结束后的长度)
            bs: Batch size (假设为 1)
            K: 验证的 token 数量
            temperature: 采样温度
            top_k: top-k 过滤参数
            top_p: top-p 过滤参数
        
        Returns:
            Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor], torch.Tensor]:
                - accept_length: 每个序列接受的 token 数量 [B]
                - verified_id: 每个序列最终确定的 token ID [B]
                - prefetched_draft_token: 提前生成的 draft token [B] (如果 t_sample 被接受)
                - prefetched_draft_logits: 提前生成的 draft logits [B, V] (如果 t_sample 被接受)
                - has_prefetched: 是否有 prefetched 状态 [B] (bool tensor)
                - bonus_slots_per_seq: 每个序列 bonus forward 分配的额外 slot 数 [B] (int tensor, 0/1/2)
        """
        
        # Reshape verify logits to [B, K, V]
        # contrastive_verify_logits 对应 K 个验证位置 (gen_0 到 gen_{K-1})
        contrastive_verify_reshaped = contrastive_verify_logits.reshape(bs, K, -1)
        
        # 第一步：先验证 K 个 token
        # 使用贪婪或概率采样验证
        if temperature < 1e-6 or top_k == 1:
            # 贪婪模式
            preliminary_accept, preliminary_verified, needs_bonus = self._verify_tokens_greedy(
                draft_tokens, contrastive_verify_reshaped, bs, K
            )
        else:
            # 概率模式
            preliminary_accept, preliminary_verified, needs_bonus = self._verify_tokens_probabilistic(
                draft_tokens, contrastive_verify_reshaped, draft_logits, bs, K, temperature, top_k, top_p
            )
        
        
        # 第二步：对于需要 bonus 的序列，进行额外的 Draft forward
        accept_length = preliminary_accept.clone()
        verified_id = preliminary_verified.clone()
        
        # 初始化 prefetched 状态
        prefetched_draft_token = None
        prefetched_draft_logits = None
        has_prefetched = None
        
        # 找出需要 bonus 的序列索引
        bonus_indices = torch.where(needs_bonus)[0]
        
        if len(bonus_indices) > 0:
            bonus_indices_cpu = bonus_indices.detach().cpu().tolist()
            bonus_draft_seq_lens_cpu = [
                draft_seq_lens_cpu[i] for i in bonus_indices_cpu
            ]
            bonus_draft_seq_lens_sum = sum(bonus_draft_seq_lens_cpu)
            
            # 获取这些序列最后一个 draft token (gen_{K-1})
            # 这将作为 Draft 模型的输入来获取 bonus 位置的 logits
            last_draft_tokens = draft_tokens[bonus_indices, -1]  # [num_bonus]
            
            # Draft 模型在 draft 阶段结束后的序列长度是 draft_seq_lens
            # bonus forward 需要在这个位置继续
            bonus_draft_seq_lens = draft_seq_lens[bonus_indices]  # [num_bonus]
            
            # ========== Speculative Lookahead 优化 ==========
            if self.enable_speculative_lookahead:
                # 从 target_bonus_logits 采样 t_sample
                # 这是 target model 对 bonus 位置的预测
                t_sample = sample_from_logits(
                    target_bonus_logits[bonus_indices],
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                )  # [num_bonus]
                
                
                # 进行额外的 Draft forward，处理 [gen_{K-1}, t_sample]
                # 这会返回两个位置的 logits:
                #   - 第一个: 预测 bonus 位置的 logits (用于对比分布采样)
                #   - 第二个: 预测 t_sample 之后的 logits (用于 prefetch)
                draft_bonus_logits, draft_lookahead_logits = self._forward_draft_for_bonus_with_lookahead(
                    batch=batch,
                    input_tokens=last_draft_tokens,
                    t_sample=t_sample,
                    seq_lens=bonus_draft_seq_lens,
                    seq_lens_cpu=bonus_draft_seq_lens_cpu,
                    seq_lens_sum=bonus_draft_seq_lens_sum,
                    bonus_indices=bonus_indices,
                )  # [num_bonus, V], [num_bonus, V]
                
                # 计算 bonus 位置的对比分布
                contrastive_bonus_logits = compute_contrastive_distribution(
                    large_logits=target_bonus_logits[bonus_indices],  # [num_bonus, V]
                    small_logits=draft_bonus_logits,  # [num_bonus, V]
                    alpha=self.contrastive_alpha,
                    plausibility_threshold=self.contrastive_plausibility_threshold,
                )  # [num_bonus, V]
                
                # ========== 使用标准推测解码验证 t_sample ==========
                # 
                # 标准推测采样流程:
                #   - t_sample 是从 target_bonus_logits 采样出来的
                #   - 我们用 contrastive_bonus_logits (对比分布) 来验证它
                #   - p(t_sample) = contrastive 分布对 t_sample 的概率
                #   - q(t_sample) = target_bonus_logits 对 t_sample 的概率 (采样出 t_sample 的分布)
                #   - 接受概率 = min(1, p/q)
                #   - 如果接受，bonus token = t_sample
                #   - 如果拒绝，从修正分布 norm(max(0, p - q)) 采样
                #
                bonus_tokens, t_sample_accepted = self._verify_t_sample_speculative(
                    t_sample=t_sample,
                    target_logits=contrastive_bonus_logits,  # p: 验证用的分布 (对比分布)
                    draft_logits=target_bonus_logits[bonus_indices],  # q: 采样出 t_sample 的分布 (target logits)
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                )  # [num_bonus], [num_bonus]
                
                
                # 更新需要 bonus 的序列的 verified_id
                verified_id[bonus_indices] = bonus_tokens.to(verified_id.dtype)
                
                # 初始化全局 prefetched 状态
                prefetched_draft_token = torch.zeros(bs, dtype=torch.long, device=draft_tokens.device)
                prefetched_draft_logits = torch.zeros(bs, draft_lookahead_logits.size(-1), 
                                                       dtype=draft_lookahead_logits.dtype, 
                                                       device=draft_tokens.device)
                has_prefetched = torch.zeros(bs, dtype=torch.bool, device=draft_tokens.device)
                
                # 对于 t_sample 被接受的序列，采样 prefetched draft token
                accepted_mask = t_sample_accepted  # [num_bonus]
                if torch.any(accepted_mask):
                    accepted_indices_in_bonus = torch.where(accepted_mask)[0]
                    accepted_global_indices = bonus_indices[accepted_indices_in_bonus]
                    
                    # 从 lookahead logits 采样 prefetched draft token
                    prefetched_tokens = sample_from_logits(
                        draft_lookahead_logits[accepted_indices_in_bonus],
                        temperature=temperature,
                        top_k=top_k,
                        top_p=top_p,
                    )  # [num_accepted]
                    
                    # 更新 prefetched 状态
                    prefetched_draft_token[accepted_global_indices] = prefetched_tokens
                    prefetched_draft_logits[accepted_global_indices] = draft_lookahead_logits[accepted_indices_in_bonus]
                    has_prefetched[accepted_global_indices] = True
                    
            else:
                # 原始逻辑：只进行一次 Draft forward
                draft_bonus_logits = self._forward_draft_for_bonus(
                    batch=batch,
                    input_tokens=last_draft_tokens,
                    seq_lens=bonus_draft_seq_lens,
                    seq_lens_sum=bonus_draft_seq_lens_sum,
                    bonus_indices=bonus_indices,
                )  # [num_bonus, V]
                
                # 计算 bonus 位置的对比分布
                contrastive_bonus_logits = compute_contrastive_distribution(
                    large_logits=target_bonus_logits[bonus_indices],  # [num_bonus, V]
                    small_logits=draft_bonus_logits,  # [num_bonus, V]
                    alpha=self.contrastive_alpha,
                    plausibility_threshold=self.contrastive_plausibility_threshold,
                )  # [num_bonus, V]
                
                # 从对比分布中采样 bonus token
                bonus_tokens = sample_from_logits(
                    contrastive_bonus_logits,
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                )  # [num_bonus]
                
                # 更新需要 bonus 的序列的 verified_id
                verified_id[bonus_indices] = bonus_tokens.to(verified_id.dtype)
        
        
        # � FIX: 跟踪每个序列 bonus forward 分配的额外 slot 数
        # 用于后续 KV cache 清理，确保 bonus slot 不会泄漏
        bonus_slots_per_seq = torch.zeros(bs, dtype=torch.int32, device=self.device)
        if len(bonus_indices) > 0:
            if self.enable_speculative_lookahead:
                # lookahead 模式: 分配了 2 个 slot (gen_{K-1} 和 t_sample)
                bonus_slots_per_seq[bonus_indices] = 2
            else:
                # 非 lookahead 模式: 分配了 1 个 slot (gen_{K-1})
                bonus_slots_per_seq[bonus_indices] = 1
        
        return accept_length, verified_id, prefetched_draft_token, prefetched_draft_logits, has_prefetched, bonus_slots_per_seq
    
    def _verify_tokens_greedy(
        self,
        draft_tokens: torch.Tensor,
        contrastive_verify_logits: torch.Tensor,
        bs: int,
        K: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        贪婪模式验证 token。
        
        Args:
            draft_tokens: [B, K+1] = [first_token, gen_0, ..., gen_{K-1}]
            contrastive_verify_logits: [B, K, V] = 对应 gen_0 到 gen_{K-1} 的验证 logits
            bs: batch size
            K: 验证的 token 数量 (gen_0 到 gen_{K-1})
        
        Returns:
            Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                - accept_length: 接受的 token 数量 [B]
                - verified_id: 验证后的 token ID [B] (对于需要 bonus 的序列，此处为占位符)
                - needs_bonus: 是否需要 bonus [B] (bool tensor)
        """
        # Sample from contrastive distribution (greedy)
        sampled_tokens = torch.argmax(contrastive_verify_logits, dim=-1)  # [B, K]
        
        # draft 生成的 tokens (不包括 first_token)
        draft_generated = draft_tokens[:, 1:]  # [B, K]
        
        # 比较
        matches = (sampled_tokens == draft_generated)  # [B, K]
        
        accept_length = torch.zeros(bs, dtype=torch.int32, device=draft_tokens.device)
        verified_id = torch.zeros(bs, dtype=torch.int32, device=draft_tokens.device)
        needs_bonus = torch.zeros(bs, dtype=torch.bool, device=draft_tokens.device)
        
        for i in range(bs):
            match_positions = torch.where(~matches[i])[0]
            
            if len(match_positions) > 0:
                # 有不匹配的 token
                first_mismatch = match_positions[0].item()
                accept_length[i] = first_mismatch
                verified_id[i] = sampled_tokens[i, first_mismatch]
                needs_bonus[i] = False
            else:
                # 所有 K 个 token 都匹配，需要 bonus
                accept_length[i] = K
                needs_bonus[i] = True
                # verified_id 将在 bonus 处理中设置
        
        return accept_length, verified_id, needs_bonus
    
    def _verify_tokens_probabilistic(
        self,
        draft_tokens: torch.Tensor,
        contrastive_verify_logits: torch.Tensor,
        draft_logits: torch.Tensor,
        bs: int,
        K: int,
        temperature: float,
        top_k: int,
        top_p: float,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        概率模式验证 token。
        
        Args:
            draft_tokens: [B, K+1] = [first_token, gen_0, ..., gen_{K-1}]
            contrastive_verify_logits: [B, K, V] = 对应 gen_0 到 gen_{K-1} 的验证 logits
            draft_logits: [B, K, V] = Draft 模型的 logits
            bs: batch size
            K: 验证的 token 数量
        
        Returns:
            Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                - accept_length: 接受的 token 数量 [B]
                - verified_id: 验证后的 token ID [B]
                - needs_bonus: 是否需要 bonus [B] (bool tensor)
        """
        # 计算 Target 概率分布 (从 contrastive logits)
        target_scaled = contrastive_verify_logits / temperature
        
        if top_k > 0 and top_k < target_scaled.shape[-1]:
            top_k_values, _ = torch.topk(target_scaled, top_k, dim=-1)
            min_top_k = top_k_values[:, :, -1].unsqueeze(-1)
            target_scaled = torch.where(
                target_scaled < min_top_k,
                torch.full_like(target_scaled, float('-inf')),
                target_scaled
            )
        target_probs = torch.softmax(target_scaled, dim=-1)  # [B, K, V]
        
        # 计算 Draft 概率分布
        draft_scaled = draft_logits / temperature
        
        if top_k > 0 and top_k < draft_scaled.shape[-1]:
            top_k_values, _ = torch.topk(draft_scaled, top_k, dim=-1)
            min_top_k = top_k_values[:, :, -1].unsqueeze(-1)
            draft_scaled = torch.where(
                draft_scaled < min_top_k,
                torch.full_like(draft_scaled, float('-inf')),
                draft_scaled
            )
        draft_probs = torch.softmax(draft_scaled, dim=-1)  # [B, K, V]
        
        # draft 生成的 tokens (不包括 first_token)
        draft_generated = draft_tokens[:, 1:].long()  # [B, K]
        
        accept_length = torch.zeros(bs, dtype=torch.int32, device=draft_tokens.device)
        verified_id = torch.zeros(bs, dtype=torch.int32, device=draft_tokens.device)
        needs_bonus = torch.zeros(bs, dtype=torch.bool, device=draft_tokens.device)
        
        for i in range(bs):
            accepted = 0
            final_token = None
            
            for k in range(K):
                draft_token = draft_generated[i, k]
                
                p_x = target_probs[i, k, draft_token]
                q_x = draft_probs[i, k, draft_token]
                
                accept_prob = torch.clamp(p_x / (q_x + 1e-10), max=1.0)
                r = torch.rand(1, device=draft_tokens.device)
                
                if r < accept_prob:
                    accepted = k + 1
                else:
                    # 拒绝，从修正分布采样
                    p_dist = target_probs[i, k]
                    q_dist = draft_probs[i, k]
                    
                    correction = torch.clamp(p_dist - q_dist, min=0.0)
                    correction_sum = correction.sum()
                    
                    if correction_sum > 1e-10:
                        correction_probs = correction / correction_sum
                        new_token = torch.multinomial(correction_probs, num_samples=1)
                    else:
                        new_token = torch.multinomial(p_dist, num_samples=1)
                    
                    final_token = new_token.squeeze()
                    break
            
            if final_token is not None:
                accept_length[i] = accepted
                verified_id[i] = final_token
                needs_bonus[i] = False
            else:
                # 所有 K 个 token 都接受，需要 bonus
                accept_length[i] = K
                needs_bonus[i] = True
        
        return accept_length, verified_id, needs_bonus
    
    def _verify_t_sample_speculative(
        self,
        t_sample: torch.Tensor,
        target_logits: torch.Tensor,
        draft_logits: torch.Tensor,
        temperature: float = 1.0,
        top_k: int = -1,
        top_p: float = 1.0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        使用标准推测解码验证 t_sample。
        
        标准推测采样流程:
            - t_sample 是从 draft_logits (采样分布 q) 中采样出来的
            - 我们用 target_logits (验证分布 p) 来验证它
            - p(t_sample) = target_logits 对 t_sample 的概率
            - q(t_sample) = draft_logits 对 t_sample 的概率 (采样出 t_sample 的分布)
            - 接受概率 = min(1, p/q)
            - 如果接受，返回 t_sample
            - 如果拒绝，从修正分布 norm(max(0, p - q)) 采样
        
        在 Speculative Lookahead 场景中:
            - t_sample 是从 target_bonus_logits 采样出来的
            - target_logits = contrastive_bonus_logits (对比分布，作为 p)
            - draft_logits = target_bonus_logits (采样出 t_sample 的分布，作为 q)
        
        Args:
            t_sample: 从 draft_logits 采样的 token [num_bonus]
            target_logits: 验证分布 p 的 logits [num_bonus, V]
            draft_logits: 采样分布 q 的 logits [num_bonus, V]
            temperature: 采样温度
            top_k: top-k 过滤参数
            top_p: top-p 过滤参数
        
        Returns:
            Tuple[torch.Tensor, torch.Tensor]:
                - bonus_tokens: 最终的 bonus token [num_bonus]
                - t_sample_accepted: t_sample 是否被接受 [num_bonus] (bool tensor)
        """
        num_bonus = t_sample.shape[0]
        device = t_sample.device
        
        # 贪婪模式: 直接检查 t_sample 是否等于 argmax
        if temperature < 1e-6 or top_k == 1:
            # 贪婪模式下，只检查 t_sample 是否是 target 分布的 argmax
            argmax_tokens = torch.argmax(target_logits, dim=-1)  # [num_bonus]
            t_sample_accepted = (t_sample == argmax_tokens)
            bonus_tokens = argmax_tokens  # 贪婪采样总是返回 argmax
            return bonus_tokens, t_sample_accepted
        
        # 概率模式: 使用标准推测采样
        # 1. 计算 target 概率分布 (验证分布 p)
        target_scaled = target_logits / temperature
        if top_k > 0 and top_k < target_scaled.shape[-1]:
            top_k_values, _ = torch.topk(target_scaled, top_k, dim=-1)
            min_top_k = top_k_values[:, -1].unsqueeze(-1)
            target_scaled = torch.where(
                target_scaled < min_top_k,
                torch.full_like(target_scaled, float('-inf')),
                target_scaled
            )
        target_probs = torch.softmax(target_scaled, dim=-1)  # [num_bonus, V]
        
        # 2. 计算 draft 概率分布 (采样分布 q)
        draft_scaled = draft_logits / temperature
        if top_k > 0 and top_k < draft_scaled.shape[-1]:
            top_k_values, _ = torch.topk(draft_scaled, top_k, dim=-1)
            min_top_k = top_k_values[:, -1].unsqueeze(-1)
            draft_scaled = torch.where(
                draft_scaled < min_top_k,
                torch.full_like(draft_scaled, float('-inf')),
                draft_scaled
            )
        draft_probs = torch.softmax(draft_scaled, dim=-1)  # [num_bonus, V]
        
        # 3. 逐个序列验证 t_sample
        bonus_tokens = torch.zeros(num_bonus, dtype=torch.long, device=device)
        t_sample_accepted = torch.zeros(num_bonus, dtype=torch.bool, device=device)
        
        for i in range(num_bonus):
            token = t_sample[i]
            
            # 获取 p(token) 和 q(token)
            p_token = target_probs[i, token]
            q_token = draft_probs[i, token]
            
            # 计算接受概率: min(1, p/q)
            accept_prob = torch.clamp(p_token / (q_token + 1e-10), max=1.0)
            
            # 采样决定
            r = torch.rand(1, device=device)
            
            if r < accept_prob:
                # 接受 t_sample
                bonus_tokens[i] = token
                t_sample_accepted[i] = True
            else:
                # 拒绝，从修正分布采样: norm(max(0, p - q))
                p_dist = target_probs[i]
                q_dist = draft_probs[i]
                
                correction = torch.clamp(p_dist - q_dist, min=0.0)
                correction_sum = correction.sum()
                
                if correction_sum > 1e-10:
                    correction_probs = correction / correction_sum
                    new_token = torch.multinomial(correction_probs, num_samples=1)
                else:
                    # fallback: 直接从 target 分布采样
                    new_token = torch.multinomial(p_dist, num_samples=1)
                
                bonus_tokens[i] = new_token.squeeze()
                t_sample_accepted[i] = False
        
        return bonus_tokens, t_sample_accepted
    
    def _forward_draft_for_bonus(
        self,
        batch: ScheduleBatch,
        input_tokens: torch.Tensor,
        seq_lens: torch.Tensor,
        seq_lens_sum: int,
        bonus_indices: torch.Tensor,
    ) -> torch.Tensor:
        """
        为需要 bonus 的序列执行 Draft model forward。
        
        这是延迟 Bonus Forward 优化的核心：只有在真正需要时才执行这次 forward。
        
        注意: 假设 batch_size = 1
        
        Args:
            batch: 当前批次
            input_tokens: 输入 token [num_bonus] (实际上 num_bonus = 1)
            seq_lens: Draft 模型当前的序列长度 [num_bonus]
            bonus_indices: 需要 bonus 的序列在原 batch 中的索引 [num_bonus]
        
        Returns:
            bonus_logits: Draft 模型在 bonus 位置的 logits [num_bonus, V]
        """
        num_bonus = len(bonus_indices)
        
        # 由于假设 batch_size = 1，num_bonus 也应该是 1
        assert num_bonus == 1, f"Expected num_bonus=1, got {num_bonus}"
        
        # 为 bonus token 分配 Cache Slot (在 Draft 模型的内存池中)
        if self.page_size == 1:
            out_cache_loc = batch.alloc_role_token_slots(
                ModelRole.EAGLE_DRAFT, num_bonus
            )
        else:
            # Paged attention - 暂不支持
            raise NotImplementedError("Paged attention for bonus forward not implemented")
        
        
        # 更新 req_to_token 映射 (Draft 模型的)
        bonus_req_pool_indices = batch.req_pool_indices[bonus_indices]
        assign_req_to_token_pool[(num_bonus,)](
            bonus_req_pool_indices,
            self.draft_req_to_token_pool.req_to_token,
            seq_lens,
            seq_lens + 1,
            out_cache_loc,
            self.draft_req_to_token_pool.req_to_token.shape[1],
            next_power_of_2(num_bonus),
        )
        
        bonus_seq_lens = seq_lens + 1
        draft_state = self._draft_role_state(batch)
        with RoleBatchStateGuard(
            batch,
            draft_state,
            capture=True,
            input_ids=input_tokens,
            seq_lens=bonus_seq_lens,
            seq_lens_sum=seq_lens_sum + num_bonus,
            out_cache_loc=out_cache_loc,
            extend_num_tokens=num_bonus,
            spec_info=None,
            forward_mode=ForwardMode.DECODE,
        ):
            # 创建 model_worker_batch
            model_worker_batch = batch.get_model_worker_batch()
            model_worker_batch.capture_hidden_mode = CaptureHiddenMode.NULL
            
            from sglang.srt.model_executor.forward_batch_info import ForwardBatch
            forward_batch = ForwardBatch.init_new(model_worker_batch, self.draft_model_runner)
            
            
            # Time this specific forward pass
            if self.enable_spec_timing:
                torch.cuda.synchronize()
                forward_start = time.perf_counter()
            
            logits_output, _ = self.draft_model_runner.forward(forward_batch)
            
            # Record per-request draft forward time
            if self.enable_spec_timing:
                torch.cuda.synchronize()
                forward_time_ms = (time.perf_counter() - forward_start) * 1000
                self.timing_stats.add_draft_time(forward_time_ms)
                
                # Record for each request in the batch (bonus tokens)
                bs = len(bonus_indices)
                if bs > 0:
                    per_req_time = forward_time_ms / bs
                    for idx in bonus_indices:
                        req = batch.reqs[idx]
                        req.spec_draft_time_ms += per_req_time
                        req.draft_forward_times_ms.append(per_req_time)
            
            return logits_output.next_token_logits  # [num_bonus, V]

    def _forward_draft_for_bonus_with_lookahead(
        self,
        batch: ScheduleBatch,
        input_tokens: torch.Tensor,
        t_sample: torch.Tensor,
        seq_lens: torch.Tensor,
        seq_lens_cpu: List[int],
        seq_lens_sum: int,
        bonus_indices: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        为需要 bonus 的序列执行 Draft model forward，同时处理 t_sample (Speculative Lookahead)。
        
        这个函数使用 EXTEND 模式一次性处理两个 token: [gen_{K-1}, t_sample]
        输出两个位置的 logits:
          - bonus_logits: 预测 t_sample 的 logits (用于对比分布采样)
          - lookahead_logits: 预测 t_sample 之后下一个 token 的 logits (用于 prefetch)
        
        注意: 假设 batch_size = 1
        
        Args:
            batch: 当前批次
            input_tokens: 最后一个 draft token (gen_{K-1}) [1]
            t_sample: 从 target_bonus_logits 采样的 token [1]
            seq_lens: Draft 模型当前的序列长度 [1]
            bonus_indices: 需要 bonus 的序列在原 batch 中的索引 [1]
        
        Returns:
            Tuple[torch.Tensor, torch.Tensor]:
                - bonus_logits: Draft 模型在 bonus 位置的 logits [1, V]
                - lookahead_logits: Draft 模型在 t_sample 之后位置的 logits [1, V]
        """
        num_bonus = len(bonus_indices)
        
        # 假设 batch_size = 1
        assert num_bonus == 1, f"Expected num_bonus=1, got {num_bonus}"
        bs = 1  # 简化后续代码
        
        # ========== 一次性 Forward 两个 token: [gen_{K-1}, t_sample] ==========
        # 使用 EXTEND 模式一次处理两个 token
        num_tokens = 2  # gen_{K-1} 和 t_sample

        # 为两个 token 分配 Cache Slot
        if self.page_size == 1:
            out_cache_loc = batch.alloc_role_token_slots(
                ModelRole.EAGLE_DRAFT, num_tokens
            )
        else:
            raise NotImplementedError("Paged attention for bonus forward not implemented")


        # 更新 req_to_token 映射
        bonus_req_pool_indices = batch.req_pool_indices[bonus_indices]
        assign_req_to_token_pool[(bs,)](
            bonus_req_pool_indices,
            self.draft_req_to_token_pool.req_to_token,
            seq_lens,
            seq_lens + num_tokens,
            out_cache_loc,
            self.draft_req_to_token_pool.req_to_token.shape[1],
            next_power_of_2(bs),
        )

        combined_input = torch.cat([input_tokens, t_sample], dim=0)  # [2]
        combined_seq_lens = seq_lens + num_tokens

        draft_state = self._draft_role_state(batch)
        with RoleBatchStateGuard(
            batch,
            draft_state,
            capture=True,
            input_ids=combined_input,
            seq_lens=combined_seq_lens,
            seq_lens_sum=seq_lens_sum + num_tokens,
            out_cache_loc=out_cache_loc,
            extend_num_tokens=num_tokens,
            spec_info=None,
            forward_mode=ForwardMode.EXTEND,
            extend_lens=[num_tokens],
            prefix_lens=seq_lens_cpu,
        ):
            # 创建 model_worker_batch
            model_worker_batch = batch.get_model_worker_batch()
            model_worker_batch.capture_hidden_mode = CaptureHiddenMode.NULL
            
            from sglang.srt.model_executor.forward_batch_info import ForwardBatch
            forward_batch = ForwardBatch.init_new(model_worker_batch, self.draft_model_runner)
            
            # 强制返回所有 logits
            forward_batch.return_all_logits = True
            
            
            # Time this specific forward pass
            if self.enable_spec_timing:
                torch.cuda.synchronize()
                forward_start = time.perf_counter()
            
            logits_output, _ = self.draft_model_runner.forward(forward_batch)
            
            # Record per-request draft forward time
            if self.enable_spec_timing:
                torch.cuda.synchronize()
                forward_time_ms = (time.perf_counter() - forward_start) * 1000
                self.timing_stats.add_draft_time(forward_time_ms)
                
                # Record for the single request
                if self.enable_spec_timing:
                    req = batch.reqs[0]
                    req.spec_draft_time_ms += forward_time_ms
                    req.draft_forward_times_ms.append(forward_time_ms)
            
            # logits_output.next_token_logits 应该是 [2, V]
            # 第一个是 bonus 位置的 logits (预测 t_sample 之后的 token)
            # 第二个是 lookahead 位置的 logits (预测 t_sample 之后的下一个 token)
            all_logits = logits_output.next_token_logits  # [2, V]
            
            bonus_logits = all_logits[0:1, :]  # [1, V]
            lookahead_logits = all_logits[1:2, :]  # [1, V]
            
            return bonus_logits, lookahead_logits

    def _speculative_sample_linear(
        self,
        draft_tokens: torch.Tensor,
        contrastive_logits: torch.Tensor,
        draft_logits: torch.Tensor,
        bs: int,
        K: int,
        temperature: float = 1.0,
        top_k: int = -1,
        top_p: float = 1.0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        执行线性推测采样 - SCD 的核心验证逻辑 (仅用于原版模式)。
        
        采样模式:
            1. 贪婪模式 (temperature=0 或 top_k=1): 直接比较 argmax 结果
            2. 概率模式 (temperature>0): 使用标准推测采样拒绝算法
        
        推测采样算法 (temperature > 0):
            对于每个 draft token x_d:
            1. 计算 target 概率 p(x_d) 和 draft 概率 q(x_d)
            2. 生成均匀随机数 r ~ U(0, 1)
            3. 如果 r < min(1, p(x_d)/q(x_d))，接受该 token
            4. 否则，从修正分布 max(0, p - q) / sum(max(0, p - q)) 中采样
        
        原版模式 (enable_lazy_bonus_forward=False):
            - K = K_verify = num_steps + 1
            - draft_tokens: [B, K] = [first_token, gen_0, ..., gen_{K-2}]
            - contrastive_logits: [B*K, V]，前 K-1 个用于验证，最后 1 个用于 bonus
            - draft_logits: [B, K, V]
            - 验证 K-1 个 tokens
        
        Returns:
            Tuple[torch.Tensor, torch.Tensor]:
                - accept_length: 每个序列接受的 token 数量 [B]，取值范围 [0, K-1]
                - verified_id: 每个序列最终确定的 token ID [B]
        """
        
        # Reshape logits to [B, K, V]
        contrastive_logits = contrastive_logits.reshape(bs, K, -1)
        
        # 贪婪模式: 直接比较 argmax 结果
        if temperature < 1e-6 or top_k == 1:
            return self._speculative_sample_greedy(draft_tokens, contrastive_logits, bs, K)
        
        # 概率模式: 使用推测采样拒绝算法
        return self._speculative_sample_probabilistic(
            draft_tokens, contrastive_logits, draft_logits, bs, K, temperature, top_k, top_p
        )
    
    def _speculative_sample_greedy(
        self,
        draft_tokens: torch.Tensor,
        contrastive_logits: torch.Tensor,
        bs: int,
        K: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        贪婪模式的推测采样 - 直接比较 argmax 结果。
        
        原版模式 (enable_lazy_bonus_forward=False):
            - draft_tokens: [B, K] = [first_token, gen_0, ..., gen_{K-2}]
            - contrastive_logits: [B, K, V]，前 K-1 个用于验证，最后 1 个用于 bonus
            - 需要验证的 tokens: [gen_0, ..., gen_{K-2}] (K-1 个)
            - accept_length 范围: [0, K-1]
        """
        # Sample from contrastive distribution (greedy)
        sampled_tokens = torch.argmax(contrastive_logits, dim=-1)  # [B, K]
        
        # 提取验证部分和 bonus 部分
        sampled_verify = sampled_tokens[:, :K-1]  # [B, K-1] 用于验证
        sampled_bonus = sampled_tokens[:, K-1]    # [B] bonus token
        
        # draft 生成的 tokens（不包括第一个 verified_id）
        draft_generated = draft_tokens[:, 1:]  # [B, ?]: 长度取决于模式
        # 取前 K-1 个用于验证（这在两种模式下都是正确的）
        draft_to_verify = draft_generated[:, :K-1]  # [B, K-1]
        
        # 比较
        matches = (sampled_verify == draft_to_verify)  # [B, K-1]
        
        # Find first mismatch position for each sequence
        accept_length = torch.zeros(bs, dtype=torch.int32, device=draft_tokens.device)
        verified_id = torch.zeros(bs, dtype=torch.int32, device=draft_tokens.device)
        
        for i in range(bs):
            match_positions = torch.where(~matches[i])[0]
            
            if len(match_positions) > 0:
                # 有不匹配的 token
                first_mismatch = match_positions[0].item()
                accept_length[i] = first_mismatch
                verified_id[i] = sampled_verify[i, first_mismatch]
            else:
                # 所有 K-1 个 token 都匹配，使用 bonus token
                accept_length[i] = K - 1
                verified_id[i] = sampled_bonus[i]
        
        return accept_length, verified_id
    
    def _speculative_sample_probabilistic(
        self,
        draft_tokens: torch.Tensor,
        contrastive_logits: torch.Tensor,
        draft_logits: torch.Tensor,
        bs: int,
        K: int,
        temperature: float,
        top_k: int,
        top_p: float,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        概率模式的推测采样 - 使用标准推测采样拒绝算法。
        
        标准推测采样算法 (Speculative Sampling):
            对于每个位置 k (从 0 到 K-2):
            1. 获取 draft token x_d = draft_tokens[k+1]
            2. 计算 target 概率 p(x_d) 和 draft 概率 q(x_d)
            3. 计算接受概率 accept_prob = min(1, p(x_d) / q(x_d))
            4. 生成均匀随机数 r ~ U(0, 1)
            5. 如果 r < accept_prob，接受该 token，继续下一个位置
            6. 否则，从修正分布 (p - q)_+ / sum((p - q)_+) 中采样新 token
        
        该方法同时支持两种模式:
        
        1. 优化模式 (enable_lazy_bonus_forward=True):
            - draft_tokens: [B, K] = [verified_id, gen_0, ..., gen_{K-2}]
            - draft_logits: [B, K-1, V]，只有验证部分
            
        2. 原版模式 (enable_lazy_bonus_forward=False):
            - draft_tokens: [B, K+1] = [verified_id, gen_0, ..., gen_{K-1}]
            - draft_logits: [B, K, V]，前 K-1 个用于验证
        
        参数:
            draft_tokens: Draft 生成的 token 序列
            contrastive_logits: 对比解码后的 logits [B, K, V]
            draft_logits: Draft 模型的原始 logits
            bs: Batch size
            K: 验证步数 (Target 输出的 logits 数量)
            temperature: 采样温度
            top_k: top-k 过滤参数
            top_p: top-p 过滤参数
        """
        # 计算 Target 概率分布 (从 contrastive logits)
        # contrastive_logits: [B, K, V]，前 K-1 个用于验证
        target_scaled = contrastive_logits / temperature
        
        # 应用 top-k 过滤到 target
        if top_k > 0 and top_k < target_scaled.shape[-1]:
            top_k_values, _ = torch.topk(target_scaled, top_k, dim=-1)
            min_top_k = top_k_values[:, :, -1].unsqueeze(-1)
            target_scaled = torch.where(
                target_scaled < min_top_k,
                torch.full_like(target_scaled, float('-inf')),
                target_scaled
            )
        target_probs = torch.softmax(target_scaled, dim=-1)  # [B, K, V]
        
        # 计算 Draft 概率分布 (从 draft_logits)
        # draft_logits 维度可能是 [B, K-1, V] 或 [B, K, V]，取前 K-1 个用于验证
        draft_logits_verify = draft_logits[:, :K-1, :]  # [B, K-1, V]
        draft_scaled = draft_logits_verify / temperature
        
        # 应用相同的 top-k 过滤到 draft
        if top_k > 0 and top_k < draft_scaled.shape[-1]:
            top_k_values, _ = torch.topk(draft_scaled, top_k, dim=-1)
            min_top_k = top_k_values[:, :, -1].unsqueeze(-1)
            draft_scaled = torch.where(
                draft_scaled < min_top_k,
                torch.full_like(draft_scaled, float('-inf')),
                draft_scaled
            )
        draft_probs = torch.softmax(draft_scaled, dim=-1)  # [B, K-1, V]
        
        # draft 生成的 tokens (不包括 verified_id)，取前 K-1 个用于验证
        draft_generated = draft_tokens[:, 1:K].long()  # [B, K-1]
        
        accept_length = torch.zeros(bs, dtype=torch.int32, device=draft_tokens.device)
        verified_id = torch.zeros(bs, dtype=torch.int32, device=draft_tokens.device)
        
        # 对每个序列单独处理
        for i in range(bs):
            accepted = 0
            final_token = None
            
            # 验证 K-1 个位置 (gen_0 到 gen_{K-2})
            for k in range(K - 1):
                # draft token at position k
                draft_token = draft_generated[i, k]
                
                # Target 概率 p(x_d) 和 Draft 概率 q(x_d)
                p_x = target_probs[i, k, draft_token]
                q_x = draft_probs[i, k, draft_token]
                
                # 计算接受概率: min(1, p(x) / q(x))
                # 添加小的 epsilon 防止除零
                accept_prob = torch.clamp(p_x / (q_x + 1e-10), max=1.0)
                
                # 生成均匀随机数
                r = torch.rand(1, device=draft_tokens.device)
                
                if r < accept_prob:
                    # 接受该 token
                    accepted = k + 1
                else:
                    # 拒绝，从修正分布 (p - q)_+ 中采样新 token
                    # 修正分布: max(0, p - q) / sum(max(0, p - q))
                    p_dist = target_probs[i, k]  # [V]
                    q_dist = draft_probs[i, k]   # [V]
                    
                    # 计算修正分布
                    correction = torch.clamp(p_dist - q_dist, min=0.0)
                    correction_sum = correction.sum()
                    
                    if correction_sum > 1e-10:
                        # 从修正分布中采样
                        correction_probs = correction / correction_sum
                        new_token = torch.multinomial(correction_probs, num_samples=1)
                    else:
                        # 如果修正分布为空 (p <= q everywhere)，从 target 分布采样
                        new_token = torch.multinomial(p_dist, num_samples=1)
                    
                    final_token = new_token.squeeze()
                    break
            
            # 设置结果
            if final_token is not None:
                # 在某个位置被拒绝
                accept_length[i] = accepted
                verified_id[i] = final_token
            else:
                # 所有 K-1 个 token 都被接受
                # 使用 bonus token (从 target 分布的最后一个位置采样)
                accept_length[i] = K - 1
                bonus_token = torch.multinomial(target_probs[i, K-1], num_samples=1)
                verified_id[i] = bonus_token.squeeze()
        
        return accept_length, verified_id
    
    def _get_verified_indices(
        self, accept_length: torch.Tensor, bs: int, K: int
    ) -> torch.Tensor:
        """
        计算展平 logits 中 verified token 对应的索引位置。
        
        用途: 从 [B*K, V] 的 logits tensor 中提取每个序列最终确定的 token 的 logits。
        
        索引计算逻辑:
            对于序列 i，如果 accept_length[i] = n:
            - n < K-1: 索引 = i*K + n (第一个不匹配位置，需要修正)
            - n = K-1: 索引 = i*K + (K-1) (全部匹配，使用 Bonus token)
        
        参数:
            accept_length: 每个序列接受的 token 数量 [B]
            bs: Batch size
            K: Target 输出的 logits 数量
        
        Returns:
            verified_indices: 展平索引 [B]，取值范围 [0, B*K)
        
        示例:
            bs=2, K=4
            accept_length = [1, 3]
            验证索引 = [0*4+1, 1*4+3] = [1, 7]
            含义: 序列0接受1个token(索引1为修正位置)，序列1接受3个token(索引7为bonus)
        """
        # 计算每个序列的起始偏移量
        seq_offsets = torch.arange(bs, device=accept_length.device) * K
        
        # 将 accept_length 限制在 [0, K-1] 范围内，以避免索引越界。
        # 当 accept_length == K 时，我们使用位置 K-1 (最后一个 Draft token) 的 logits。
        clamped_length = torch.clamp(accept_length, max=K-1)
        verified_indices = seq_offsets + clamped_length
        return verified_indices
    
    # ========================================================================
    # Utility Methods
    # ========================================================================
    
    # ========================================================================
    # 兼容性接口 (Compatibility Interfaces)
    # ========================================================================
    
    def get_memory_pool(self):
        """
        返回 Target 模型的内存池。
        
        用途: 为了与标准 TpModelWorker 接口兼容，供 Scheduler 调用。
        
        Returns:
            Tuple: (req_to_token_pool, token_to_kv_pool_allocator)
        """
        return self.target_req_to_token_pool, self.target_token_to_kv_pool_allocator
    
    @property
    def model_runner(self):
        """
        返回 Draft 模型的 runner。
        
        用途: 为了与标准接口兼容，供需要访问模型配置的代码调用。
        
        Returns:
            Draft model runner 实例
        """
        return self.draft_model_runner
