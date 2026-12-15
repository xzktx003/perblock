"""EvalScope 1.4.1 adapter for the standard OpenBookQA main/test split."""

from __future__ import annotations

from evalscope.api.benchmark import BenchmarkMeta, MultiChoiceAdapter
from evalscope.api.dataset import Sample
from evalscope.api.registry import register_benchmark
from evalscope.constants import Tags
from evalscope.utils.multi_choices import MultipleChoiceTemplate


@register_benchmark(
    BenchmarkMeta(
        name="openbookqa",
        pretty_name="OpenBookQA",
        tags=[Tags.REASONING, Tags.MULTIPLE_CHOICE],
        description=(
            "OpenBookQA main configuration from allenai/openbookqa, evaluated "
            "on its test split."
        ),
        dataset_id="allenai/openbookqa",
        subset_list=["main"],
        metric_list=["acc"],
        few_shot_num=0,
        train_split="train",
        eval_split="test",
        prompt_template=MultipleChoiceTemplate.SINGLE_ANSWER,
    )
)
class Qwen35OpenBookQAAdapter(MultiChoiceAdapter):
    """Map OpenBookQA records to EvalScope's multiple-choice sample schema."""

    def record_to_sample(self, record) -> Sample:
        choices = record["choices"]
        if isinstance(choices, dict):
            texts = list(choices["text"])
        else:
            texts = [choice["text"] for choice in choices]
        return Sample(
            input=record["question_stem"],
            choices=texts,
            target=record["answerKey"],
            metadata={"id": record.get("id", "")},
        )
