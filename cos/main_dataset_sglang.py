"""Hydra entrypoint dedicated to SGLang-based evaluations."""

import hydra
from dotenv import load_dotenv
from omegaconf import DictConfig

from main_dataset_common import run_eval
from src.sglang_wrapper import SGLangLLM


class SimpleSamplingParams:
    """Lightweight SamplingParams alternative to avoid vllm dependency."""

    def __init__(self, **kwargs):
        self.max_tokens = kwargs.pop("max_tokens", 256)
        for key, value in kwargs.items():
            setattr(self, key, value)


def build_sglang_llm(cfg):
    print("🚀 Using SGLang engine")
    return SGLangLLM(**cfg.method.llm)


@hydra.main(version_base=None, config_path="configs", config_name="default")
def main(cfg: DictConfig):
    run_eval(
        cfg,
        llm_builder=build_sglang_llm,
        sampling_params_cls=SimpleSamplingParams,
    )


if __name__ == "__main__":
    load_dotenv(override=True)
    main()
