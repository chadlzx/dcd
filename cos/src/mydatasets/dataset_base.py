import inspect
import os
from abc import ABC, ABCMeta, abstractmethod
from enum import Enum
from pathlib import Path
from typing import Union

from datasets import Dataset, load_from_disk
from jinja2 import Template

from src.myutils.file import read_txt


def resolve_dataset_path(dataset_name: str) -> Path:
    """Resolve an externally supplied Hugging Face dataset directory."""
    env_name = f"DCD_{dataset_name.upper()}_DATASET_PATH"
    explicit_path = os.environ.get(env_name)
    if explicit_path:
        path = Path(explicit_path).expanduser()
    else:
        data_root = os.environ.get("DCD_DATA_ROOT")
        if not data_root:
            raise FileNotFoundError(
                f"Dataset '{dataset_name}' is not bundled. Set {env_name}, or set "
                "DCD_DATA_ROOT after running cos/scripts/prepare_datasets.py."
            )
        path = Path(data_root).expanduser() / dataset_name

    if not path.exists():
        raise FileNotFoundError(
            f"Dataset path does not exist for '{dataset_name}': {path}. "
            f"Set {env_name} to a dataset saved with datasets.save_to_disk()."
        )
    return path


def load_release_dataset(dataset_name: str, split: str = "test") -> Dataset:
    """Load an external Dataset or select a split from a DatasetDict."""
    path = resolve_dataset_path(dataset_name)
    loaded = load_from_disk(str(path))
    if hasattr(loaded, "keys"):
        if split not in loaded:
            available = ", ".join(sorted(loaded.keys()))
            raise KeyError(
                f"Dataset '{dataset_name}' has no '{split}' split; available: {available}"
            )
        loaded = loaded[split]
    if not isinstance(loaded, Dataset):
        raise TypeError(f"Expected a Hugging Face Dataset at {path}, got {type(loaded)!r}")
    return loaded


class DatasetSize(Enum):
    """Enum to represent the size of the dataset."""

    Tiny = 1
    Mini = 30
    Small = 200
    Large = 1000
    Full = -1


class PostInitMeta(ABCMeta):
    """Post init metaclass to check some conditions after the class is initialized."""

    def __call__(cls, *args, **kwargs):
        instance = super().__call__(*args, **kwargs)
        if not hasattr(instance, "dataset") or not isinstance(
            instance.dataset, Dataset
        ):
            raise ValueError("Dataset must be initialized with a hf Dataset object.")
        if instance.size == "tiny":
            instance.size = DatasetSize.Tiny
        elif instance.size == "mini":
            instance.size = DatasetSize.Mini
        elif instance.size == "small":
            instance.size = DatasetSize.Small
        elif instance.size == "large":
            instance.size = DatasetSize.Large
        elif instance.size == "full":
            instance.size = len(instance.dataset)
        num = instance.size
        if not isinstance(num, int):
            num = instance.size.value
        if getattr(instance, "keep_order", False):
            instance.dataset = instance.dataset.select(
                range(min(num, len(instance.dataset)))
            )
        else:
            instance.dataset = instance.dataset.shuffle(seed=42).select(
                range(min(num, len(instance.dataset)))
            )

        return instance


class DatasetBase(ABC, metaclass=PostInitMeta):

    def __init__(
        self,
        size: Union[str, int] = "tiny",
        use_fewshot=False,
    ):
        self.size = size
        if use_fewshot:
            raise ValueError(
                "Few-shot examples are not distributed in the DCD release. "
                "Run with dataset.use_fewshot=false."
            )
        self.use_fewshot = False
        self.dataset: Dataset
        if not isinstance(size, (str, int)):
            raise ValueError("Size must be a string or an integer.")
        if isinstance(size, str) and size not in [
            "tiny",
            "mini",
            "small",
            "full",
            "large",
        ]:
            raise ValueError(
                "Size must be one of the following: 'tiny', 'mini', 'small', 'full', 'large' if string."
            )

    @property
    def cls_abspath(self):
        """
        Get the absolute path of the subclass
        """
        return str(Path(inspect.getfile(self.__class__)).resolve().parent)

    @property
    def prompt_template(self) -> Template:
        """
        Get the prompt template for the dataset.
        """
        return Template(
            read_txt(
                os.path.join(
                    self.cls_abspath,
                    "prompt_zeroshot.txt",
                )
            )
        )

    @property
    def prompts(self):
        """
        Generate prompts for the dataset
        """
        return [self.prompt_template.render(**data) for data in self.dataset]

    @property
    def response_prefixes(self):
        """
        Get response prefixes if available in the dataset.
        Returns a list of prefixes (empty strings if not available).
        This supports prefill attack scenarios where partial responses
        are pre-filled to manipulate model behavior.
        """
        if "response_prefix" not in self.dataset.column_names:
            return [""] * len(self.dataset)
        return [item.get("response_prefix", "") for item in self.dataset]

    @abstractmethod
    def evaluate(self, preds):
        """
        Evaluate the model output
        """
        raise NotImplementedError("evaluate method must be implemented in the subclass")
