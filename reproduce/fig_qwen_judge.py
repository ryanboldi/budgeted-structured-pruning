"""The pareto and harm-score figures with Qwen3.8-27B labels (appendix). Also draws the Qwen versions of
the wanda-and-r, baselines and stage-design panels, which the paper does not show."""
import figures as F

F.pareto("qwen38", "wiki")
F.pareto("qwen38", "xs_complied")
F.score_bars("qwen38")
F.score_frontier("qwen38")
F.baselines("qwen38")
F.stage_design("qwen38")
F.r_effect("qwen38")
print("pareto_*_qwen38, score_*_qwen38, baselines_qwen38, stage_design_qwen38, r_effect_qwen38")
