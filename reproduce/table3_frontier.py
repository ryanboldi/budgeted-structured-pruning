"""Table 3: lowest harmful rate each harm score reaches at a minimum zero-shot accuracy."""
import tables

tables.frontier_table()
print(tables.OUT / "frontier.tex")
