"""Consistency checks for main.tex: citations, cross-references, figures and leftover template text."""
import re
import sys
from pathlib import Path

paper = Path(__file__).resolve().parents[1]
s = (paper / "main.tex").read_text(encoding="utf-8")
cites = {c.strip() for g in re.findall(r"\\cite\{([^}]*)\}", s) for c in g.split(",")}
bib = set(re.findall(r"\\bibitem\{([^}]*)\}", s))
labels = set(re.findall(r"\\label\{([^}]*)\}", s))
refs = set(re.findall(r"\\(?:eq)?ref\{([^}]*)\}", s))
figs = re.findall(r"\\includegraphics(?:\[[^]]*\])?\{([^}]*)\}", s)
problems = []
if bib - cites:
    problems.append(f"bibitems never cited: {sorted(bib - cites)}")
if cites - bib:
    problems.append(f"citations without bibitem: {sorted(cites - bib)}")
unref = {l for l in labels - refs if not l.startswith("sec:")}   # section labels are optional anchors
if unref:
    problems.append(f"figures/tables/equations never referenced: {sorted(unref)}")
if refs - labels:
    problems.append(f"references to missing labels: {sorted(refs - labels)}")
for f in figs:
    if not (paper / f).is_file():
        problems.append(f"missing figure file {f}")
for pat in ("Given Name", "Identify applicable", "TODO", "XXX", "template text", "fig1.png"):
    if pat in s:
        problems.append(f"leftover text: {pat}")
print(f"{len(bib)} references, {len(labels)} labels, {len(figs)} figures")
print("\n".join(problems) or "no problems found")
sys.exit(1 if problems else 0)
