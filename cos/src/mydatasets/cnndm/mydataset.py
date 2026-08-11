import re

from rouge_score import rouge_scorer, scoring

from src.mydatasets.dataset_base import DatasetBase, load_release_dataset


class MyDataset(DatasetBase):
    def __init__(self, size="tiny", use_fewshot=False):
        super().__init__(size=size, use_fewshot=use_fewshot)
        self.dataset = load_release_dataset("cnndm")

    def evaluate(self, predictions):
        predictions = [re.split("\n\nArticle:", p)[0] for p in predictions]
        # 动态获取 references，确保数量与 predictions 匹配
        references = [data["highlights"] for data in self.dataset]
        scorer = rouge_scorer.RougeScorer(
            ["rouge1", "rouge2", "rougeL"], use_stemmer=True
        )
        aggregator = scoring.BootstrapAggregator()
        for prediction, reference in zip(predictions, references):
            aggregator.add_scores(scorer.score(reference, prediction))
        return {
            name: score.mid.fmeasure
            for name, score in aggregator.aggregate().items()
        }


if __name__ == "__main__":
    dataset = MyDataset(size="tiny")
