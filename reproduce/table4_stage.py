"""Table 4: stage design with the combined score (recalibrated, dense Wanda, one pass)."""
import tables

tables.stage_table()
print(tables.OUT / "stage.tex")
