import os
import socket
import subprocess
import sys
import time
import unittest

import requests

from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.srt.utils import kill_process_tree


DEFAULT_MODEL_NAME_FOR_TEST = "meta-llama/Llama-3.1-8B-Instruct"
DEFAULT_SMALL_MODEL_NAME_FOR_TEST = "meta-llama/Llama-3.2-1B-Instruct"
DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH = 600
DEFAULT_PROMPT = "Answer in one short sentence: The capital of France is"
DEFAULT_PROMPTS = [
    DEFAULT_PROMPT,
    "Continue the Python code with one line only: def add(a, b):",
    "Write one short phrase only: The opposite of hot is",
]


def find_available_port(base_port: int) -> int:
    for port in range(base_port, 65536):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            try:
                sock.bind(("127.0.0.1", port))
            except OSError:
                continue
        return port
    raise RuntimeError(f"No available TCP port at or above {base_port}")


def popen_launch_server(
    model: str,
    base_url: str,
    timeout: float,
    other_args: list[str],
    env: dict[str, str],
):
    host, port = base_url.removeprefix("http://").split(":", maxsplit=1)
    command = [
        sys.executable,
        "-m",
        "sglang.launch_server",
        "--model-path",
        model,
        *other_args,
        "--host",
        host,
        "--port",
        port,
    ]
    print(f"command={' '.join(command)}")
    process = subprocess.Popen(command, env=env)
    deadline = time.monotonic() + timeout
    with requests.Session() as session:
        while time.monotonic() < deadline:
            return_code = process.poll()
            if return_code is not None:
                raise RuntimeError(
                    f"Server process exited with code {return_code}; inspect its log"
                )
            try:
                response = session.get(base_url + "/health_generate", timeout=10)
                if response.status_code == 200:
                    return process
            except requests.RequestException:
                pass
            time.sleep(5)
    kill_process_tree(process.pid)
    raise TimeoutError(f"Server failed to start within {timeout} seconds")


class TestNgramDCDServerSmoke(unittest.TestCase):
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
        cls.server_env = dict(os.environ)
        cls.server_env.setdefault("SGLANG_JIT_DEEPGEMM_PRECOMPILE", "false")
        cls.server_env.setdefault("SGLANG_ENABLE_JIT_DEEPGEMM", "false")
        cls.server_env.setdefault("HF_HUB_OFFLINE", "1")
        cls.server_env.setdefault("TRANSFORMERS_OFFLINE", "1")

    def _get_common_server_args(self):
        return [
            "--trust-remote-code",
            "--dtype",
            "bfloat16",
            "--disable-cuda-graph",
            "--context-length",
            os.environ.get("SGLANG_NGRAM_DCD_CONTEXT_LENGTH", "1024"),
            "--tp-size",
            os.environ.get("SGLANG_NGRAM_DCD_TP_SIZE", "1"),
            "--mem-fraction-static",
            os.environ.get("SGLANG_NGRAM_DCD_MEM_FRACTION", "0.18"),
            "--max-running-requests",
            "1",
            "--log-level",
            os.environ.get("SGLANG_NGRAM_DCD_LOG_LEVEL", "warning"),
            "--contrastive-small-model-path",
            self.small_model,
            "--contrastive-alpha",
            os.environ.get("SGLANG_NGRAM_DCD_ALPHA", "0.1"),
            "--contrastive-temperature",
            os.environ.get("SGLANG_NGRAM_DCD_TEMPERATURE", "1.0"),
            "--contrastive-plausibility-threshold",
            os.environ.get("SGLANG_NGRAM_DCD_PLAUSIBILITY_THRESHOLD", "0.1"),
        ]

    def _launch_server(self, speculative_algorithm: str):
        other_args = self._get_common_server_args() + [
            "--speculative-algorithm",
            speculative_algorithm,
        ]
        if speculative_algorithm == "NGRAM_DCD":
            other_args.extend(
                [
                    "--speculative-num-draft-tokens",
                    os.environ.get("SGLANG_NGRAM_DCD_DRAFT_TOKENS", "16"),
                    "--speculative-ngram-min-match-window-size",
                    os.environ.get("SGLANG_NGRAM_DCD_MIN_MATCH_WINDOW", "1"),
                    "--speculative-ngram-max-match-window-size",
                    os.environ.get("SGLANG_NGRAM_DCD_MAX_MATCH_WINDOW", "12"),
                    "--speculative-ngram-max-bfs-breadth",
                    os.environ.get("SGLANG_NGRAM_DCD_MAX_BFS_BREADTH", "10"),
                    "--speculative-ngram-branch-length",
                    os.environ.get("SGLANG_NGRAM_DCD_BRANCH_LENGTH", "18"),
                ]
            )

        base_url = f"http://127.0.0.1:{find_available_port(28000)}"
        process = popen_launch_server(
            self.target_model,
            base_url,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=other_args,
            env=self.server_env,
        )
        return base_url, process

    def _flush_cache(self, base_url: str):
        response = requests.get(base_url + "/flush_cache", timeout=60)
        self.assertEqual(response.status_code, 200, response.text)

    def _generate_once(self, base_url: str, prompt: str):
        response = requests.post(
            base_url + "/generate",
            json={
                "text": prompt,
                "sampling_params": {
                    "temperature": 0,
                    "top_p": 1.0,
                    "max_new_tokens": int(
                        os.environ.get("SGLANG_NGRAM_DCD_MAX_NEW_TOKENS", "24")
                    ),
                },
            },
            timeout=300,
        )
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def _generate_all_prompts(self, base_url: str):
        responses = []
        for prompt in self.prompts:
            self._flush_cache(base_url)
            responses.append(self._generate_once(base_url, prompt))
        return responses

    def test_ngram_dcd_http_matches_pure_contrastive(self):
        pure_cd_base_url, pure_cd_process = self._launch_server("PURE_CONTRASTIVE")
        try:
            pure_cd_responses = self._generate_all_prompts(pure_cd_base_url)
        finally:
            kill_process_tree(pure_cd_process.pid)

        ngram_dcd_base_url, ngram_dcd_process = self._launch_server("NGRAM_DCD")
        try:
            ngram_dcd_responses = self._generate_all_prompts(ngram_dcd_base_url)
            ngram_dcd_server_info = requests.get(
                ngram_dcd_base_url + "/get_server_info", timeout=60
            )
            self.assertEqual(ngram_dcd_server_info.status_code, 200)
        finally:
            kill_process_tree(ngram_dcd_process.pid)

        self.assertEqual(len(pure_cd_responses), len(self.prompts))
        self.assertEqual(len(ngram_dcd_responses), len(self.prompts))

        spec_verify_counts = []
        for prompt, pure_cd_response, ngram_dcd_response in zip(
            self.prompts, pure_cd_responses, ngram_dcd_responses
        ):
            with self.subTest(prompt=prompt):
                self.assertEqual(
                    pure_cd_response["text"],
                    ngram_dcd_response["text"],
                    msg=(
                        "NGRAM_DCD HTTP output diverged from PURE_CONTRASTIVE under greedy decode.\n"
                        f"prompt={prompt!r}\n"
                        f"pure_cd_text={pure_cd_response['text']!r}\n"
                        f"ngram_dcd_text={ngram_dcd_response['text']!r}"
                    ),
                )

                meta_info = ngram_dcd_response.get("meta_info", {})
                self.assertIn("spec_verify_ct", meta_info)
                spec_verify_counts.append(meta_info["spec_verify_ct"])

        self.assertGreater(max(spec_verify_counts), 0)

        server_info = ngram_dcd_server_info.json()
        internal_states = server_info.get("internal_states", [])
        self.assertTrue(internal_states)
        spec_algorithm = internal_states[0]["speculative_algorithm"]
        self.assertIn(
            spec_algorithm,
            [SpeculativeAlgorithm.NGRAM_DCD.value, SpeculativeAlgorithm.NGRAM_DCD.name],
        )

        print("prompts=", self.prompts)
        print("pure_cd_responses=", pure_cd_responses)
        print("ngram_dcd_responses=", ngram_dcd_responses)
        print("ngram_dcd_spec_verify_counts=", spec_verify_counts)
        print("ngram_dcd_server_info=", internal_states)


if __name__ == "__main__":
    unittest.main()
