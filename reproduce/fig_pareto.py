"""Our B × r sweep: harm against WikiText-2 perplexity (a) and against XSTest answered (b)."""
import figures as F

F.pareto("gptoss", "wiki")
F.pareto("gptoss", "xs_complied")
print("pareto_wiki_gptoss, pareto_xs_gptoss")
