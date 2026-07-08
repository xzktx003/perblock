# Downstream eval task list (7 tasks; dropped winogrande/hellaswag/piqa — low discriminative power).
EVAL_TASKS="agieval,mmlu,gsm8k,bbh,truthfulqa_mc2,arc_challenge,mathqa"
# LR ablation screen: knowledge + reasoning + math + hard multi-step.
LR_EVAL_TASKS="agieval,mmlu,gsm8k,bbh"
TASKS="$EVAL_TASKS"
