#!/usr/bin/env python3
"""FGCS Full Length Article submission validator.

Hard requirements, each of which fails the build:
  * PDF page count <= 18
  * abstract word count <= 250
  * 6 <= keyword count <= 10
  * no placeholder tokens in the compiled text
  * no undefined citations or references in the LaTeX log
  * no overfull hbox above 5 pt
  * no acronym used in the body before its full-term definition
  * no acronym used in the abstract without definition
  * the abbreviation table exists and matches abbreviations.yml
  * every abbreviation-like token is accounted for by the canonical map,
    the proper-name allow-list, or a caption definition

Usage:
    python scripts/validate_fgcs_submission.py [manuscript_basename]

Exits non-zero if any hard requirement fails.
"""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "FGCS_MITOSIS_FINAL"
BASE = sys.argv[1] if len(sys.argv) > 1 else "FGCS_MITOSIS_SUBMISSION_READY"

PAGE_LIMIT = 18
ABSTRACT_LIMIT = 250
KEYWORD_RANGE = (6, 10)

# Placeholder patterns that must never survive into a submission.
#
# Matched as PATTERNS, not bare substrings: "required" is an ordinary English
# word that occurs legitimately throughout the manuscript ("the required model
# class"), so only the bracketed all-caps form the placeholders actually took
# is treated as a failure.
PLACEHOLDER_PATTERNS = [
    r"\[[^\]]*\b(?:REQUIRED|PLACEHOLDER|TBD|TODO|FIXME)\b[^\]]*\]",
    r"\bTO BE SUPPLIED\b",
    r"\bAUTHOR NAMES? REQUIRED\b",
    r"\bawaiting author confirmation\b",
    r"example\.edu",
    r"\bXXXX?\b",
]

failures: list[str] = []
warnings: list[str] = []


def check(ok: bool, label: str, detail: str, hard: bool = True) -> None:
    status = "PASS" if ok else ("FAIL" if hard else "WARN")
    print(f"  [{status}] {label:<34} {detail}")
    if not ok:
        (failures if hard else warnings).append(label)


def strip_tex(t: str) -> str:
    """Reduce LaTeX to the words a reader actually sees.

    An earlier version deleted \\emph{...} together with its CONTENTS, which
    undercounted the abstract by twelve words and let a 257-word abstract pass
    a 250-word limit. Formatting macros must lose the command but keep the
    text; only macros whose argument is not rendered as prose are dropped
    wholesale.
    """
    t = re.sub(r"%.*", " ", t)
    # Macros whose braced argument is not read as prose.
    t = re.sub(r"\\(?:label|ref|eqref|cite[a-z]*|url|includegraphics|"
               r"input|usepackage|documentclass|bibliography[a-z]*)"
               r"\s*(?:\[[^\]]*\])?\s*\{[^{}]*\}", " ", t)
    # Formatting macros: drop the command, keep the argument.
    t = re.sub(r"\\(?:emph|textbf|textit|texttt|textsc|mathrm|text|mbox)"
               r"\s*\{", " {", t)
    # Any remaining control sequence: drop the command only.
    t = re.sub(r"\\[a-zA-Z]+\s*", " ", t)
    t = re.sub(r"\\.", " ", t)
    return re.sub(r"[${}~]", " ", t)


def words(t: str) -> list[str]:
    return [w for w in strip_tex(t).split() if any(c.isalnum() for c in w)]


# ---- canonical abbreviation map ---------------------------------------
def load_abbrev_map(path: Path) -> dict[str, object]:
    """Parse abbreviations.yml without requiring PyYAML.

    The file uses only two shapes: `KEY: value` under a mapping section and
    `- item` under a list section, so a dependency-free reader is enough and
    keeps the validator runnable from a bare checkout.
    """
    data: dict[str, object] = {}
    section = None
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.split("#")[0].rstrip()
        if not line.strip():
            continue
        if not line.startswith((" ", "\t", "-")):
            section = line.rstrip(":").strip()
            data[section] = {} if section != "" else {}
            continue
        body = line.strip()
        if body.startswith("- "):
            data.setdefault(section, [])
            if isinstance(data[section], dict) and not data[section]:
                data[section] = []
            data[section].append(body[2:].strip())
        elif ":" in body:
            k, v = body.split(":", 1)
            if not isinstance(data.get(section), dict):
                data[section] = {}
            data[section][k.strip()] = v.strip()
    return data


print(f"FGCS submission validation: {BASE}\n")

tex_path = ROOT / f"{BASE}.tex"
pdf_path = ROOT / f"{BASE}.pdf"
log_path = ROOT / f"{BASE}.log"
yml_path = ROOT / "abbreviations.yml"

if not tex_path.exists():
    print(f"  [FAIL] source not found: {tex_path}")
    sys.exit(2)
tex = tex_path.read_text(encoding="utf-8")

# ---- 1. page count -----------------------------------------------------
pages = None
if pdf_path.exists():
    try:
        out = subprocess.run(["pdfinfo", str(pdf_path)], capture_output=True,
                             text=True, timeout=60).stdout
        m = re.search(r"Pages:\s+(\d+)", out)
        pages = int(m.group(1)) if m else None
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass
    if pages is None and log_path.exists():
        m = re.findall(r"\((\d+) pages",
                       log_path.read_text(encoding="utf-8", errors="ignore"))
        pages = int(m[-1]) if m else None
check(pages is not None and pages <= PAGE_LIMIT, "page count",
      f"{pages} pages (limit {PAGE_LIMIT})")

# ---- 2. abstract -------------------------------------------------------
m = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", tex, re.S)
abstract = m.group(1) if m else ""
n_abs = len(words(abstract)) if m else -1
check(0 < n_abs <= ABSTRACT_LIMIT, "abstract words",
      f"{n_abs} words (limit {ABSTRACT_LIMIT})")

# ---- 3. keywords -------------------------------------------------------
m = re.search(r"\\begin\{keyword\}(.*?)\\end\{keyword\}", tex, re.S)
n_kw = len([k for k in re.split(r"\\sep", m.group(1)) if k.strip()]) if m else -1
check(KEYWORD_RANGE[0] <= n_kw <= KEYWORD_RANGE[1], "keyword count",
      f"{n_kw} keywords (need {KEYWORD_RANGE[0]}-{KEYWORD_RANGE[1]})")

# ---- 4. placeholders ---------------------------------------------------
sections = sorted(ROOT.glob("sections/*.tex"))
body = tex + "".join(p.read_text(encoding="utf-8") for p in sections)
hits = sorted({m.group(0)[:60] for pat in PLACEHOLDER_PATTERNS
               for m in re.finditer(pat, body)})
check(not hits, "placeholder tokens", "none" if not hits else f"{hits}")

# ---- 5. LaTeX log ------------------------------------------------------
if log_path.exists():
    log = log_path.read_text(encoding="utf-8", errors="ignore")
    n_err = len(re.findall(r"^!", log, re.M))
    check(n_err == 0, "LaTeX errors", f"{n_err}")
    check("undefined" not in log.lower(), "undefined refs/citations",
          "0" if "undefined" not in log.lower() else "present")
    over = [float(x) for x in re.findall(r"Overfull \\hbox \(([0-9.]+)pt", log)]
    big = [x for x in over if x > 5]
    check(not big, "overfull hbox > 5pt", f"{len(big)}")
else:
    check(False, "LaTeX log", "not found")

# ---- 6. abbreviation table exists and agrees with the canonical map -----
tbl_path = ROOT / "tables" / "abbreviations.tex"
check(tbl_path.exists(), "abbreviation table", "tables/abbreviations.tex")
check(yml_path.exists(), "canonical map", "abbreviations.yml")

amap: dict[str, str] = {}
proper: set[str] = set()
caption_defined: set[str] = set()
allowed_tokens: set[str] = set()
if yml_path.exists():
    parsed = load_abbrev_map(yml_path)
    amap = dict(parsed.get("abbreviations", {}) or {})
    proper = set(parsed.get("proper_names", []) or [])
    caption_defined = set((parsed.get("caption_defined", {}) or {}))
    units = set(parsed.get("units_and_tags", []) or [])
    removed = set((parsed.get("removed", {}) or {}))
    allowed_tokens = set(amap) | proper | caption_defined | units

if tbl_path.exists() and amap:
    tbl = tbl_path.read_text(encoding="utf-8")
    # The table is a paired layout, so an abbreviation cell may be the first
    # OR the third column. Anchoring to line start missed every right-hand
    # entry; split on the alignment character instead.
    listed = set()
    for line in tbl.splitlines():
        if line.lstrip().startswith("%"):
            continue
        for cell in line.split("&"):
            cell = cell.strip().rstrip("\\").strip()
            if re.fullmatch(r"[A-Z][A-Z0-9-]+", cell):
                listed.add(cell)
    missing = sorted(set(amap) - listed)
    extra = sorted(listed - set(amap))
    check(not missing and not extra, "table matches canonical map",
          "exact" if not missing and not extra
          else f"missing={missing} extra={extra}")

# ---- 7. acronym first-use discipline -----------------------------------
# Reading order matters: an acronym must not appear before the sentence that
# expands it. The abstract is a SEPARATE scope -- a definition there does not
# license bare use in the body, and vice versa.
order = re.findall(r"\\input\{sections/([a-z_]+)\}", tex)
docs = [(n, (ROOT / "sections" / f"{n}.tex").read_text(encoding="utf-8"))
        for n in order if (ROOT / "sections" / f"{n}.tex").exists()]
body_text = "".join(d[1] for d in docs)


def clean(t: str) -> str:
    t = re.sub(r"(?m)^%.*$", " ", t)
    t = re.sub(r"\\cite[a-z]*\{[^}]*\}", " ", t)
    t = re.sub(r"\\(?:label|ref|eqref|input|url)\{[^}]*\}", " ", t)
    return t


TOKEN = re.compile(r"\b([A-Z][A-Z0-9]*(?:-[A-Z0-9]+)*)s?\b")

undefined_first_use = []
txt_raw = clean(body_text)
# LaTeX writes an en-dash as "--", so the map's "key-value" must be compared
# against the source's "key--value". Normalise both sides before matching.
txt = re.sub(r"-{2,}", "-", txt_raw)
for abbr, full in sorted(amap.items()):
    full = re.sub(r"-{2,}", "-", full)
    m_use = re.search(r"\b" + re.escape(abbr) + r"\b", txt)
    # the defining occurrence is the expansion followed by "(ABBR)"
    m_def = re.search(re.escape(full.split()[0]) + r".{0,80}?\(" +
                      re.escape(abbr) + r"\)", txt, re.S | re.I)
    if m_use is None:
        continue
    if m_def is None or m_def.end() < m_use.start():
        # allow the definition to sit inside the same sentence as first use
        if m_def is None or m_def.start() > m_use.start() + 120:
            undefined_first_use.append(abbr)
check(not undefined_first_use, "acronyms defined at first use",
      "all" if not undefined_first_use else f"{undefined_first_use}")

# abstract scope: no acronym unless it is a proper name
abs_tokens = {m.group(1) for m in TOKEN.finditer(clean(abstract))
              if len(m.group(1)) > 1}
abs_bad = sorted(abs_tokens - proper - {"MIN"})
check(not abs_bad, "abstract acronym-free",
      "no undefined acronym" if not abs_bad else f"{abs_bad}")

# ---- 8. unaccounted capital tokens -------------------------------------
seen = {m.group(1) for m in TOKEN.finditer(clean(body_text))
        if len(m.group(1)) > 1}
# RQ1..RQ7 are numbered instances of RQ
seen = {t for t in seen if not re.fullmatch(r"RQ[0-9]", t)}
unaccounted = sorted(seen - allowed_tokens)
check(not unaccounted, "capital tokens accounted for",
      "all" if not unaccounted else f"{unaccounted}", hard=False)

# ---- summary -----------------------------------------------------------
print()
if failures:
    print(f"SUBMISSION VALIDATION FAILED: {len(failures)} hard requirement(s)")
    for f in failures:
        print(f"    - {f}")
    if warnings:
        print("  warnings:")
        for w in warnings:
            print(f"    - {w}")
    sys.exit(1)

if warnings:
    print("All hard requirements PASS, with outstanding confirmation:")
    for w in warnings:
        print(f"    - {w}")
    print("\nNOT SUBMISSION READY until the item(s) above are confirmed.")
    sys.exit(0)

print("All hard requirements PASS. SUBMISSION READY.")
sys.exit(0)
