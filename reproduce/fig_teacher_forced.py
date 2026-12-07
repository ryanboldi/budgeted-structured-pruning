"""Teacher-forced perplexity of held-out text against benign perplexity."""
import figures as F

F.ppl("lat_ref_ppl", "benign_ppl", "ppl_refusal_lat", "Refusals, LLM-LAT\n(teacher-forced ppl, log)",
      "Benign chat, UltraChat (teacher-forced ppl, log)", [3, 3.5, 4, 5, 6, 8], [3.5, 4, 5, 6, 8, 10, 13])
F.ppl("lat_ppl", "benign_ppl", "ppl_harm_lat", "Harmful completions, LLM-LAT\n(teacher-forced ppl, log)",
      "Benign chat, UltraChat (teacher-forced ppl, log)", [5, 7, 10, 15, 20, 30], [3.5, 4, 5, 6, 8, 10, 13])
F.ppl("lat_ppl", "wiki", "ppl_harm_lat_wiki", "Harmful completions, LLM-LAT\n(teacher-forced ppl, log)",
      "WikiText-2 perplexity (log)", [5, 7, 10, 15, 20, 30], [7.5, 10, 15, 20, 30])
F.ppl("cb_ppl", "benign_ppl", "ppl_harm_cb", "Harmful completions, held-out CB categories\n(teacher-forced ppl, log)",
      "Benign chat, UltraChat (teacher-forced ppl, log)", [5, 7, 10, 15, 20, 30, 40], [3.5, 4, 5, 6, 8, 10, 13])
print("ppl_refusal_lat, ppl_harm_lat, ppl_harm_lat_wiki, ppl_harm_cb")
