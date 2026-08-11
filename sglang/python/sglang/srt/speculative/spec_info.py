from enum import IntEnum, auto


class SpeculativeAlgorithm(IntEnum):
    NONE = auto()
    EAGLE = auto()
    EAGLE3 = auto()
    STANDALONE = auto()
    NGRAM = auto()
    NGRAM_DCD = auto()
    CONTRASTIVE = auto()
    PURE_CONTRASTIVE = auto()  # Pure contrastive decoding without EAGLE speculation
    SCD = auto()  # Speculative Contrastive Decoding (Amateur as Draft)

    def is_none(self):
        # Pure contrastive decoding behaves like normal decoding in most cases.
        return self == SpeculativeAlgorithm.NONE or self == SpeculativeAlgorithm.PURE_CONTRASTIVE

    def is_eagle(self):
        return (
            self == SpeculativeAlgorithm.EAGLE
            or self == SpeculativeAlgorithm.EAGLE3
            or self == SpeculativeAlgorithm.CONTRASTIVE
            or self == SpeculativeAlgorithm.SCD
        )

    def is_eagle3(self):
        return (
            self == SpeculativeAlgorithm.EAGLE3
            or self == SpeculativeAlgorithm.CONTRASTIVE
            or self == SpeculativeAlgorithm.SCD
        )

    def is_standalone(self):
        return self == SpeculativeAlgorithm.STANDALONE

    def is_ngram(self):
        return self == SpeculativeAlgorithm.NGRAM

    def is_ngram_dcd(self):
        return self == SpeculativeAlgorithm.NGRAM_DCD

    def is_contrastive(self):
        return self == SpeculativeAlgorithm.CONTRASTIVE

    def is_pure_contrastive(self):
        return self == SpeculativeAlgorithm.PURE_CONTRASTIVE

    def is_scd(self):
        return self == SpeculativeAlgorithm.SCD

    @staticmethod
    def from_string(name: str):
        name_map = {
            "EAGLE": SpeculativeAlgorithm.EAGLE,
            "EAGLE3": SpeculativeAlgorithm.EAGLE3,
            "STANDALONE": SpeculativeAlgorithm.STANDALONE,
            "NGRAM": SpeculativeAlgorithm.NGRAM,
            "NGRAM_DCD": SpeculativeAlgorithm.NGRAM_DCD,
            "CONTRASTIVE": SpeculativeAlgorithm.CONTRASTIVE,
            "PURE_CONTRASTIVE": SpeculativeAlgorithm.PURE_CONTRASTIVE,
            "SCD": SpeculativeAlgorithm.SCD,
            None: SpeculativeAlgorithm.NONE,
        }
        if name is not None:
            name = name.upper()
        return name_map[name]
