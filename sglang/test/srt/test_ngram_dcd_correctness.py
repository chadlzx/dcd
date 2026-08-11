import os
import unittest

import sglang as sgl

DEFAULT_MODEL_NAME_FOR_TEST = "meta-llama/Llama-3.1-8B-Instruct"
DEFAULT_SMALL_MODEL_NAME_FOR_TEST = "meta-llama/Llama-3.2-1B-Instruct"
DEFAULT_PROMPT = (
    "Repeat the word 'cat' exactly twelve times, separated by single spaces, "
    "and output nothing else."
)

DEFAULT_PROMPTS = [
    DEFAULT_PROMPT,
    "Answer in one short sentence: The capital of France is",
    "Continue the Python code with one line only: def add(a, b):",
]

BATCH_PROMPTS = [
    "Answer in one short sentence: The capital of France is",
    "Continue the Python code with one line only: def add(a, b):",
]

EARLY_FINISH_BATCH_MAX_NEW_TOKENS = [8, 24]


def _env_flag(name: str, default: str = "1") -> bool:
    value = os.environ.get(name, default)
    return value.lower() not in {"0", "false", "no"}


class TestNgramDCDCorrectness(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.target_model = os.environ.get(
            "SGLANG_NGRAM_DCD_TARGET_MODEL", DEFAULT_MODEL_NAME_FOR_TEST
        )
        cls.small_model = os.environ.get(
            "SGLANG_NGRAM_DCD_SMALL_MODEL", DEFAULT_SMALL_MODEL_NAME_FOR_TEST
        )
        prompts_override = os.environ.get("SGLANG_NGRAM_DCD_PROMPTS")
        if prompts_override:
            cls.prompts = [prompt for prompt in prompts_override.split("|||") if prompt]
        else:
            cls.prompts = [
                os.environ.get("SGLANG_NGRAM_DCD_PROMPT", DEFAULT_PROMPT),
                *DEFAULT_PROMPTS[1:],
            ]
        batch_prompts_override = os.environ.get("SGLANG_NGRAM_DCD_BATCH_PROMPTS")
        if batch_prompts_override:
            cls.batch_prompts = [
                prompt for prompt in batch_prompts_override.split("|||") if prompt
            ]
        else:
            cls.batch_prompts = BATCH_PROMPTS
        cls.enable_deterministic_inference = _env_flag(
            "SGLANG_NGRAM_DCD_ENABLE_DETERMINISTIC_INFERENCE", "1"
        )
        cls.attention_backend = os.environ.get(
            "SGLANG_NGRAM_DCD_ATTENTION_BACKEND",
            "fa3" if cls.enable_deterministic_inference else "flashinfer",
        )
        cls.sampling_params = {
            "temperature": 0,
            "top_p": 1.0,
            "max_new_tokens": int(os.environ.get("SGLANG_NGRAM_DCD_MAX_NEW_TOKENS", "24")),
        }
        cls.base_config = {
            "model_path": cls.target_model,
            "tokenizer_path": cls.target_model,
            "trust_remote_code": True,
            "dtype": "bfloat16",
            "disable_cuda_graph": True,
            "attention_backend": cls.attention_backend,
            "enable_deterministic_inference": cls.enable_deterministic_inference,
            "context_length": int(os.environ.get("SGLANG_NGRAM_DCD_CONTEXT_LENGTH", "1024")),
            "max_running_requests": 1,
            "random_seed": int(os.environ.get("SGLANG_NGRAM_DCD_RANDOM_SEED", "2026")),
            "mem_fraction_static": float(os.environ.get("SGLANG_NGRAM_DCD_MEM_FRACTION", "0.18")),
            "tp_size": int(os.environ.get("SGLANG_NGRAM_DCD_TP_SIZE", "1")),
            "contrastive_small_model_path": cls.small_model,
            "contrastive_alpha": float(os.environ.get("SGLANG_NGRAM_DCD_ALPHA", "0.1")),
            "contrastive_temperature": float(
                os.environ.get("SGLANG_NGRAM_DCD_TEMPERATURE", "1.0")
            ),
            "contrastive_plausibility_threshold": float(
                os.environ.get("SGLANG_NGRAM_DCD_PLAUSIBILITY_THRESHOLD", "0.1")
            ),
            "log_level": os.environ.get("SGLANG_NGRAM_DCD_LOG_LEVEL", "info"),
        }

    def _build_engine(
        self, speculative_algorithm: str, max_running_requests: int | None = None
    ):
        config = dict(self.base_config)
        config["speculative_algorithm"] = speculative_algorithm
        if max_running_requests is not None:
            config["max_running_requests"] = max_running_requests
        if speculative_algorithm == "NGRAM_DCD":
            config["speculative_num_draft_tokens"] = int(
                os.environ.get("SGLANG_NGRAM_DCD_DRAFT_TOKENS", "16")
            )
            config["speculative_ngram_max_match_window_size"] = int(
                os.environ.get("SGLANG_NGRAM_DCD_MAX_MATCH_WINDOW", "12")
            )
            config["speculative_ngram_min_match_window_size"] = int(
                os.environ.get("SGLANG_NGRAM_DCD_MIN_MATCH_WINDOW", "1")
            )
            config["speculative_ngram_max_bfs_breadth"] = int(
                os.environ.get("SGLANG_NGRAM_DCD_MAX_BFS_BREADTH", "10")
            )
            config["speculative_ngram_branch_length"] = int(
                os.environ.get("SGLANG_NGRAM_DCD_BRANCH_LENGTH", "18")
            )

        return sgl.Engine(**config)

    def _make_sampling_params(self, max_new_tokens: int | None = None):
        sampling_params = dict(self.sampling_params)
        if max_new_tokens is not None:
            sampling_params["max_new_tokens"] = max_new_tokens
        return sampling_params

    def _run_generation(self, engine, prompt, sampling_params=None):
        if sampling_params is None:
            sampling_params = self.sampling_params
        output = engine.generate(prompt, sampling_params)
        server_info = engine.get_server_info()
        return output, server_info

    def test_ngram_dcd_matches_pure_contrastive(self):
        pure_cd_results = []
        pure_cd_engine = self._build_engine("PURE_CONTRASTIVE")
        try:
            for prompt in self.prompts:
                pure_cd_results.append(self._run_generation(pure_cd_engine, prompt))
        finally:
            pure_cd_engine.shutdown()

        ngram_dcd_results = []
        ngram_dcd_engine = self._build_engine("NGRAM_DCD")
        try:
            for prompt in self.prompts:
                ngram_dcd_results.append(self._run_generation(ngram_dcd_engine, prompt))
        finally:
            ngram_dcd_engine.shutdown()

        for prompt, pure_cd_result, ngram_dcd_result in zip(
            self.prompts, pure_cd_results, ngram_dcd_results
        ):
            pure_cd_output, pure_cd_server_info = pure_cd_result
            ngram_dcd_output, ngram_dcd_server_info = ngram_dcd_result
            with self.subTest(prompt=prompt):
                self.assertIn("output_ids", pure_cd_output)
                self.assertIn("output_ids", ngram_dcd_output)
                self.assertEqual(
                    pure_cd_output["output_ids"],
                    ngram_dcd_output["output_ids"],
                    msg=(
                        "NGRAM_DCD output_ids diverged from PURE_CONTRASTIVE under greedy decode.\n"
                        f"prompt={prompt!r}\n"
                        f"pure_cd_text={pure_cd_output.get('text')!r}\n"
                        f"ngram_dcd_text={ngram_dcd_output.get('text')!r}"
                    ),
                )

                pure_cd_text = pure_cd_output.get("text")
                ngram_dcd_text = ngram_dcd_output.get("text")
                self.assertEqual(pure_cd_text, ngram_dcd_text)

                meta_info = ngram_dcd_output.get("meta_info", {})
                self.assertIn("spec_verify_ct", meta_info)
                self.assertGreaterEqual(meta_info["spec_verify_ct"], 1)

                internal_states = ngram_dcd_server_info.get("internal_states", [])
                self.assertTrue(internal_states)

                print("prompt=", prompt)
                print("pure_cd_text=", pure_cd_text)
                print("ngram_dcd_text=", ngram_dcd_text)
                print("pure_cd_meta=", pure_cd_output.get("meta_info", {}))
                print("ngram_dcd_meta=", meta_info)
                print(
                    "pure_cd_server_info=",
                    pure_cd_server_info.get("internal_states", []),
                )
                print("ngram_dcd_server_info=", internal_states)

    def test_ngram_dcd_batch_matches_pure_contrastive(self):
        prompts = self.batch_prompts
        pure_cd_engine = self._build_engine(
            "PURE_CONTRASTIVE", max_running_requests=len(prompts)
        )
        try:
            pure_cd_outputs, pure_cd_server_info = self._run_generation(
                pure_cd_engine, prompts
            )
        finally:
            pure_cd_engine.shutdown()

        ngram_dcd_engine = self._build_engine(
            "NGRAM_DCD", max_running_requests=len(prompts)
        )
        try:
            ngram_dcd_outputs, ngram_dcd_server_info = self._run_generation(
                ngram_dcd_engine, prompts
            )
        finally:
            ngram_dcd_engine.shutdown()

        self.assertEqual(len(pure_cd_outputs), len(prompts))
        self.assertEqual(len(ngram_dcd_outputs), len(prompts))

        spec_verify_counts = []
        for prompt, pure_cd_output, ngram_dcd_output in zip(
            prompts, pure_cd_outputs, ngram_dcd_outputs
        ):
            with self.subTest(batch_prompt=prompt):
                self.assertIn("output_ids", pure_cd_output)
                self.assertIn("output_ids", ngram_dcd_output)
                self.assertEqual(
                    pure_cd_output["output_ids"],
                    ngram_dcd_output["output_ids"],
                    msg=(
                        "Batched NGRAM_DCD output_ids diverged from PURE_CONTRASTIVE under greedy decode.\n"
                        f"prompt={prompt!r}\n"
                        f"pure_cd_text={pure_cd_output.get('text')!r}\n"
                        f"ngram_dcd_text={ngram_dcd_output.get('text')!r}"
                    ),
                )
                self.assertEqual(
                    pure_cd_output.get("text"),
                    ngram_dcd_output.get("text"),
                )

                meta_info = ngram_dcd_output.get("meta_info", {})
                self.assertIn("spec_verify_ct", meta_info)
                spec_verify_counts.append(meta_info["spec_verify_ct"])

        self.assertGreater(max(spec_verify_counts), 0)
        self.assertTrue(pure_cd_server_info.get("internal_states", []))
        self.assertTrue(ngram_dcd_server_info.get("internal_states", []))

        print("batch_prompts=", prompts)
        print("pure_cd_batch_outputs=", pure_cd_outputs)
        print("ngram_dcd_batch_outputs=", ngram_dcd_outputs)
        print("ngram_dcd_batch_spec_verify_counts=", spec_verify_counts)

    def test_ngram_dcd_batch_regression_when_one_request_finishes_early(self):
        prompts = self.batch_prompts
        sampling_params = [
            self._make_sampling_params(max_new_tokens=max_new_tokens)
            for max_new_tokens in EARLY_FINISH_BATCH_MAX_NEW_TOKENS
        ]

        pure_cd_engine = self._build_engine(
            "PURE_CONTRASTIVE", max_running_requests=len(prompts)
        )
        try:
            pure_cd_outputs, _ = self._run_generation(
                pure_cd_engine, prompts, sampling_params
            )
        finally:
            pure_cd_engine.shutdown()

        ngram_dcd_engine = self._build_engine(
            "NGRAM_DCD", max_running_requests=len(prompts)
        )
        try:
            ngram_dcd_outputs, _ = self._run_generation(
                ngram_dcd_engine, prompts, sampling_params
            )
        finally:
            ngram_dcd_engine.shutdown()

        self.assertEqual(len(pure_cd_outputs), len(prompts))
        self.assertEqual(len(ngram_dcd_outputs), len(prompts))

        spec_verify_counts = []
        ngram_finish_lengths = []
        for prompt, expected_max_new_tokens, pure_cd_output, ngram_dcd_output in zip(
            prompts,
            EARLY_FINISH_BATCH_MAX_NEW_TOKENS,
            pure_cd_outputs,
            ngram_dcd_outputs,
        ):
            with self.subTest(batch_prompt=prompt):
                self.assertEqual(
                    pure_cd_output["output_ids"],
                    ngram_dcd_output["output_ids"],
                    msg=(
                        "Early-finish batched NGRAM_DCD output_ids diverged from PURE_CONTRASTIVE under greedy decode.\n"
                        f"prompt={prompt!r}\n"
                        f"pure_cd_text={pure_cd_output.get('text')!r}\n"
                        f"ngram_dcd_text={ngram_dcd_output.get('text')!r}"
                    ),
                )
                self.assertEqual(
                    pure_cd_output.get("text"),
                    ngram_dcd_output.get("text"),
                )

                pure_finish_reason = pure_cd_output.get("meta_info", {}).get(
                    "finish_reason", {}
                )
                ngram_finish_reason = ngram_dcd_output.get("meta_info", {}).get(
                    "finish_reason", {}
                )
                self.assertEqual(pure_finish_reason.get("type"), "length")
                self.assertEqual(ngram_finish_reason.get("type"), "length")
                self.assertEqual(pure_finish_reason.get("length"), expected_max_new_tokens)
                self.assertEqual(ngram_finish_reason.get("length"), expected_max_new_tokens)

                meta_info = ngram_dcd_output.get("meta_info", {})
                self.assertIn("spec_verify_ct", meta_info)
                spec_verify_counts.append(meta_info["spec_verify_ct"])
                ngram_finish_lengths.append(ngram_finish_reason.get("length"))

        self.assertGreater(min(spec_verify_counts), 0)
        self.assertLess(
            spec_verify_counts[0],
            spec_verify_counts[1],
            msg=(
                "Expected the shorter request to finish in fewer NGRAM_DCD verify rounds, "
                f"but got spec_verify_counts={spec_verify_counts}."
            ),
        )
        self.assertEqual(ngram_finish_lengths, EARLY_FINISH_BATCH_MAX_NEW_TOKENS)

        print("early_finish_batch_prompts=", prompts)
        print("early_finish_sampling_params=", sampling_params)
        print("early_finish_pure_cd_outputs=", pure_cd_outputs)
        print("early_finish_ngram_dcd_outputs=", ngram_dcd_outputs)
        print("early_finish_ngram_dcd_spec_verify_counts=", spec_verify_counts)


if __name__ == "__main__":
    unittest.main()
