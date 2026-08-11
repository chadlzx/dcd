"""
SGLang Engine Wrapper for CoS Framework
Wraps sglang.Engine to be compatible with vllm.LLM interface
"""

import os
import sys
from typing import List, Optional, Union
from dataclasses import dataclass

_LOCAL_SGLANG_PATH = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../../sglang/python")
)
if os.path.exists(_LOCAL_SGLANG_PATH) and _LOCAL_SGLANG_PATH not in sys.path:
    sys.path.insert(0, _LOCAL_SGLANG_PATH)


@dataclass
class Output:
    """Wrapper for generation output to match vllm.CompletionOutput structure"""
    text: str
    token_ids: List[int]
    cumulative_logprob: Optional[float] = None
    logprobs: Optional[List] = None
    finish_reason: Optional[str] = None


@dataclass
class RequestOutput:
    """Wrapper for request output to match vllm.RequestOutput structure"""
    request_id: str
    prompt: str
    prompt_token_ids: List[int]
    outputs: List[Output]
    finished: bool = True
    # Speculative decoding statistics
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None
    spec_verify_ct: Optional[int] = None           # Number of speculative verification rounds
    spec_draft_time_ms: Optional[float] = None     # Total draft time in ms
    spec_verify_time_ms: Optional[float] = None    # Total verify time in ms
    spec_small_time_ms: Optional[float] = None     # Total small model time in ms (for contrastive decoding)
    e2e_latency: Optional[float] = None            # End-to-end latency in seconds
    
    # Detailed per-forward timing statistics
    draft_time_mean_ms: Optional[float] = None     # Mean draft/EAGLE forward time
    draft_time_std_ms: Optional[float] = None      # Std of draft/EAGLE forward time
    verify_time_mean_ms: Optional[float] = None    # Mean verify/target forward time
    verify_time_std_ms: Optional[float] = None     # Std of verify/target forward time
    small_time_mean_ms: Optional[float] = None     # Mean small/amateur forward time (contrastive)
    small_time_std_ms: Optional[float] = None      # Std of small/amateur forward time (contrastive)
    
    @property
    def mean_accepted_length(self) -> Optional[float]:
        """Calculate mean accepted length per speculation round.
        
        Formula: (completion_tokens / spec_verify_ct) - 1
        The -1 accounts for the bonus token added each round.
        """
        if self.completion_tokens is None or self.spec_verify_ct is None:
            return None
        if self.spec_verify_ct == 0:
            return None
        return (self.completion_tokens / self.spec_verify_ct) - 1


def resolve_use_chat_template(
    use_chat_template: Optional[bool], tokenizer_path: str
) -> bool:
    if use_chat_template is not None:
        return use_chat_template

    normalized = tokenizer_path.lower()
    return "instruct" in normalized or normalized.endswith("-it") or "/it" in normalized


class SGLangLLM:
    """
    Wrapper class for sglang.Engine to be compatible with vllm.LLM interface.
    
    This allows sglang-based inference methods to be integrated into the CoS testing framework.
    """
    
    def __init__(
        self,
        model: str,
        tokenizer: Optional[str] = None,
        trust_remote_code: bool = True,
        dtype: str = "auto",
        tensor_parallel_size: int = 1,
        gpu_memory_utilization: float = 0.9,
        max_model_len: Optional[int] = None,
        disable_cuda_graph: bool = False,
        # SGLang specific parameters
        speculative_algorithm: Optional[str] = None,
        speculative_draft_model_path: Optional[str] = None,
        speculative_num_steps: Optional[int] = None,
        speculative_num_draft_tokens: Optional[int] = None,
        speculative_eagle_topk: Optional[int] = None,
        # Contrastive decoding specific parameters
        contrastive_amateur_model_path: Optional[str] = None,
        contrastive_small_model_path: Optional[str] = None,
        contrastive_alpha: Optional[float] = None,
        contrastive_temperature: Optional[float] = None,
        contrastive_mode: Optional[str] = None,
        contrastive_plausibility_threshold: Optional[float] = None,
        use_chat_template: Optional[bool] = None,
        # Additional parameters
        **kwargs
    ):
        """
        Initialize SGLang engine with parameters compatible with vllm.LLM
        
        Args:
            model: Path to the model
            tokenizer: Tokenizer path (optional, defaults to model path)
            trust_remote_code: Whether to trust remote code
            dtype: Data type for model weights
            tensor_parallel_size: Number of GPUs for tensor parallelism
            gpu_memory_utilization: GPU memory utilization ratio
            max_model_len: Maximum model context length
            disable_cuda_graph: Whether to disable CUDA graph
            speculative_algorithm: Speculative decoding algorithm (e.g., "EAGLE3", "CONTRASTIVE")
            speculative_draft_model_path: Path to draft model for speculative decoding
            speculative_num_steps: Number of speculative steps
            speculative_num_draft_tokens: Number of draft tokens per step
            speculative_eagle_topk: Top-k for EAGLE sampling
            contrastive_amateur_model_path: Path to amateur model for contrastive decoding
            contrastive_small_model_path: Legacy alias for contrastive_amateur_model_path
            contrastive_alpha: Alpha parameter for contrastive decoding
            contrastive_temperature: Temperature for contrastive decoding
            contrastive_plausibility_threshold: Plausibility threshold for contrastive decoding
            use_chat_template: Whether to use chat template for prompt formatting
        """
        try:
            import sglang as sgl
        except ImportError:
            raise ImportError(
                "sglang is not installed. Please install it with: pip install sglang"
            )
        
        # Store model path for tokenizer loading
        self.model_path = model
        self.tokenizer_path = tokenizer or model
        amateur_model_path = (
            contrastive_amateur_model_path or contrastive_small_model_path
        )
        if "tinyllama" in self.tokenizer_path.lower():
            if amateur_model_path:
                self.tokenizer_path = amateur_model_path
        self.use_chat_template = resolve_use_chat_template(
            use_chat_template, self.tokenizer_path
        )
        
        # Build engine config
        engine_config = {
            "model_path": model,
            "trust_remote_code": trust_remote_code,
            "dtype": dtype,
            "tp_size": tensor_parallel_size,
            "disable_cuda_graph": disable_cuda_graph,
        }

        if tokenizer is not None:
            engine_config["tokenizer_path"] = tokenizer

        if gpu_memory_utilization is not None:
            engine_config["mem_fraction_static"] = gpu_memory_utilization
        
        # Add optional parameters
        if max_model_len is not None:
            engine_config["context_length"] = max_model_len
        
        # Add speculative decoding parameters
        if speculative_algorithm is not None:
            engine_config["speculative_algorithm"] = speculative_algorithm
        
        if speculative_draft_model_path is not None:
            engine_config["speculative_draft_model_path"] = speculative_draft_model_path
        
        if speculative_num_steps is not None:
            engine_config["speculative_num_steps"] = speculative_num_steps
        
        if speculative_num_draft_tokens is not None:
            engine_config["speculative_num_draft_tokens"] = speculative_num_draft_tokens
        
        if speculative_eagle_topk is not None:
            engine_config["speculative_eagle_topk"] = speculative_eagle_topk
        
        # Add contrastive decoding parameters
        if amateur_model_path is not None:
            engine_config["contrastive_amateur_model_path"] = amateur_model_path
        
        if contrastive_alpha is not None:
            engine_config["contrastive_alpha"] = contrastive_alpha
        
        if contrastive_mode is not None:
            engine_config["contrastive_mode"] = contrastive_mode
        
        if contrastive_temperature is not None:
            engine_config["contrastive_temperature"] = contrastive_temperature
        
        if contrastive_plausibility_threshold is not None:
            engine_config["contrastive_plausibility_threshold"] = contrastive_plausibility_threshold
        
        # Add any additional kwargs
        engine_config.update(kwargs)
        
        print(f"🚀 Initializing SGLang Engine with config:")
        for key, value in engine_config.items():
            print(f"   {key}: {value}")
        
        # Initialize SGLang engine
        self.engine = sgl.Engine(**engine_config)
        self._tokenizer = None
        
        # Store llm_engine for compatibility
        self.llm_engine = self
        
        # Mock model_config for compatibility
        class ModelConfig:
            def __init__(self, max_len):
                self.max_model_len = max_len
        
        self.model_config = ModelConfig(max_model_len or 2048)
    
    def get_tokenizer(self):
        """Get tokenizer instance (lazy loading)"""
        if self._tokenizer is None:
            from transformers import AutoTokenizer
            self._tokenizer = AutoTokenizer.from_pretrained(
                self.tokenizer_path,
                trust_remote_code=True
            )
        return self._tokenizer
    
    def generate(
        self,
        prompts: Union[str, List[str]],
        sampling_params: Optional[object] = None,
        use_tqdm: bool = True,
        response_prefixes: Optional[Union[str, List[str]]] = None,
        **kwargs
    ) -> List[RequestOutput]:
        """
        Generate completions for prompts.
        
        Args:
            prompts: Single prompt or list of prompts
            sampling_params: Sampling parameters (compatible with vllm.SamplingParams)
            use_tqdm: Whether to show progress bar (ignored for single prompt)
            response_prefixes: Optional response prefixes for prefill attack scenarios.
                             Can be a single string or list of strings matching prompts.
            
        Returns:
            List of RequestOutput objects
        """
        # Convert single prompt to list
        if isinstance(prompts, str):
            prompts = [prompts]
        elif isinstance(prompts, list) and prompts and isinstance(prompts[0], dict):
            # Single multi-turn prompt passed as a list of message dicts
            # e.g. [{"role": "user", ...}, {"role": "assistant", ...}, ...]
            prompts = [prompts]
        
        # Handle response_prefixes
        if response_prefixes is None:
            response_prefixes = [""] * len(prompts)
        elif isinstance(response_prefixes, str):
            response_prefixes = [response_prefixes]
        
        # Ensure response_prefixes matches prompts length
        if len(response_prefixes) != len(prompts):
            raise ValueError(f"Length of response_prefixes ({len(response_prefixes)}) must match prompts ({len(prompts)})")
        
        # Extract sampling parameters
        max_tokens = 256
        temperature = 1.0
        top_p = 1.0
        top_k = -1
        stop = None
        
        if sampling_params is not None:
            max_tokens = getattr(sampling_params, 'max_tokens', max_tokens)
            temperature = getattr(sampling_params, 'temperature', temperature)
            top_p = getattr(sampling_params, 'top_p', top_p)
            top_k = getattr(sampling_params, 'top_k', top_k)
            stop = getattr(sampling_params, 'stop', stop)
        
        # Generate for each prompt
        results = []

        # Get tokenizer for chat template
        tokenizer = self.get_tokenizer()

        for idx, (prompt, response_prefix) in enumerate(zip(prompts, response_prefixes)):
            # Apply chat template if enabled
            if self.use_chat_template:
                if isinstance(prompt, list) and prompt and isinstance(prompt[0], dict):
                    # Multi-turn: prompt is already a list of messages
                    messages = prompt
                else:
                    # Single-turn: wrap in user message
                    messages = [{"role": "user", "content": prompt}]
                formatted_prompt = tokenizer.apply_chat_template(
                    messages, 
                    tokenize=False, 
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
            else:
                formatted_prompt = prompt
            
            # Append response prefix if provided (for prefill attacks)
            if response_prefix:
                formatted_prompt = formatted_prompt + response_prefix
            
            print(repr(f"idx:{idx} Prompt:{formatted_prompt}"))
            sys.stdout.flush()
            
            # Use sglang generate method
            response = self.engine.generate(
                prompt=formatted_prompt,
                sampling_params={
                    "max_new_tokens": max_tokens,
                    "temperature": temperature,
                    "top_p": top_p,
                    "top_k": top_k,
                    "stop": stop,
                }
            )
            # breakpoint()
            # Extract generated text and token IDs
            generated_text = response.get("text", "")
            
            print(repr(f"idx:{idx} Response:{generated_text}"))
            sys.stdout.flush()
            # Tokenize to get token IDs (fallback if not provided by engine)
            token_ids = tokenizer.encode(generated_text, add_special_tokens=False)
            
            # Extract meta_info for speculative decoding statistics
            meta_info = response.get("meta_info", {})
            prompt_tokens = meta_info.get("prompt_tokens", None)
            completion_tokens = meta_info.get("completion_tokens", None)
            spec_verify_ct = meta_info.get("spec_verify_ct", None)
            spec_draft_time_ms = meta_info.get("spec_draft_time_ms", None)
            spec_verify_time_ms = meta_info.get("spec_verify_time_ms", None)
            spec_small_time_ms = meta_info.get("spec_small_time_ms", None)
            e2e_latency = meta_info.get("e2e_latency", None)
            
            # Extract detailed per-forward timing statistics
            draft_time_mean_ms = meta_info.get("draft_time_mean_ms", None)
            draft_time_std_ms = meta_info.get("draft_time_std_ms", None)
            verify_time_mean_ms = meta_info.get("verify_time_mean_ms", None)
            verify_time_std_ms = meta_info.get("verify_time_std_ms", None)
            small_time_mean_ms = meta_info.get("small_time_mean_ms", None)
            small_time_std_ms = meta_info.get("small_time_std_ms", None)
            
            # Create output wrapper
            output = Output(
                text=generated_text,
                token_ids=token_ids,
                finish_reason="stop"
            )
            
            # Create request output wrapper with speculative decoding stats
            prompt_token_ids = tokenizer.encode(formatted_prompt, add_special_tokens=False)
            request_output = RequestOutput(
                request_id=f"sglang-{idx}",
                prompt=formatted_prompt,
                prompt_token_ids=prompt_token_ids,
                outputs=[output],
                finished=True,
                prompt_tokens=prompt_tokens or len(prompt_token_ids),
                completion_tokens=completion_tokens or len(token_ids),
                spec_verify_ct=spec_verify_ct,
                spec_draft_time_ms=spec_draft_time_ms,
                spec_verify_time_ms=spec_verify_time_ms,
                spec_small_time_ms=spec_small_time_ms,
                e2e_latency=e2e_latency,
                draft_time_mean_ms=draft_time_mean_ms,
                draft_time_std_ms=draft_time_std_ms,
                verify_time_mean_ms=verify_time_mean_ms,
                verify_time_std_ms=verify_time_std_ms,
                small_time_mean_ms=small_time_mean_ms,
                small_time_std_ms=small_time_std_ms,
            )
            
            results.append(request_output)
        
        return results
    
    def __del__(self):
        """Cleanup engine resources"""
        if hasattr(self, 'engine') and self.engine is not None:
            try:
                self.engine.shutdown()
            except:
                pass


# For backward compatibility, allow importing as LLM
LLM = SGLangLLM
