"""Generate the manuscript's timing table directly from the latest run."""
import csv
from pathlib import Path

here = Path(__file__).resolve().parent
lines = [r"\begin{tabular}{@{}lrrr@{}}\toprule",
         r"Метод & мкс/шаг & Аллокации, КиБ & Пик RSS, МиБ\\\midrule"]
with (here.parent / "results/cost.csv").open() as source:
    for row in csv.DictReader(source):
        if (row["n"], row["m"], row["dtype"]) == ("128", "64", "float64"):
            us = float(row["us_step"])
            peak = int(row["traced_peak_bytes"]) / 1024
            rss = int(row["peak_process_bytes"]) / 1024**2
            lines.append(f"{row['method']} & {us:.1f} & {peak:.1f} & {rss:.1f}" + r"\\")
lines.append(r"\bottomrule\end{tabular}")
(here / "benchmark-table.tex").write_text("\n".join(lines)+"\n")
