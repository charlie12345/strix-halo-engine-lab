#!/usr/bin/env python3
"""Generate the lever registry (include/strix/levers_registry.inc) and its reference (docs/levers/README.md).

One row per STRIX_* switch the engine reads (the env switch census, tools/env_switch_census.py: raw getenv sites,
envcfg / env_* governed reads and `.env = "..."` table rows): name, type, default, tier, doc.

  type     flag | integer | number | bytes | choice | text, from the governed helper that reads it; raw getenv
           sites and strix::levers::raw() reads are "text" (the value is parsed at the read site).
  default  "on" / "off" for governed boolean flags; "site" otherwise (the default lives at the read site).
  tier     "profile" when a lever/profile table exports it (its EXACT/FAST/TURBO column comes from that table at
           run time), "diagnostic" for timing/trace/dump/debug/check switches, otherwise "unclassified".
  doc      first file under docs/, README.md, AGENTS.md, models/ or recipes/ that names it; empty = undocumented.

The reference also lists unreferenced candidates: switches whose name occurs in the tracked tree only at their own
read sites (nothing sets, documents, tests or scripts them). That is a removal candidate, not proof of dead code.

--check fails when either generated file differs from what the tree would generate now.
"""
from __future__ import annotations

import argparse
import importlib.util
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("env_switch_census", HERE / "env_switch_census.py")
census = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(census)  # type: ignore[union-attr]

NAME = census.NAME
HELPER_TYPE = re.compile(
    r'\b(envcfg\s*::\s*[a-z_]+|env_[a-z_0-9]+|levers\s*::\s*raw)\s*(?:<[^;{}()]*>\s*)?\(\s*"(STRIX_[A-Z0-9_]+)"')
DIAGNOSTIC = re.compile(r'_(TIMING|TIMER|TIMERS|TRACE|DUMP|DEBUG|CHECK|PROBE|LOG|VERBOSE|PROFILE_LOG|STATS)(_|$)')


def helper_type(helper: str) -> str:
    h = re.sub(r"\s+", "", helper)
    if h.startswith("envcfg::"):
        h = h[len("envcfg::"):]
        return {"flag": "flag", "integer": "integer", "number": "number", "text": "text",
                "choice": "choice"}.get(h, "text")
    if h == "levers::raw":
        return "text"
    if h.startswith("env_flag"):
        return "flag"
    if "bytes" in h:
        return "bytes"
    if "choice" in h:
        return "choice"
    if "number" in h or "int" in h or "uint" in h or "size" in h or "double" in h:
        return "number"
    return "text"


def tracked_text(root: Path) -> str:
    try:
        files = subprocess.run(["git", "-C", str(root), "ls-files"], capture_output=True, text=True,
                               check=True).stdout.splitlines()
    except (OSError, subprocess.CalledProcessError):
        files = [p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()]
    out = []
    for rel in files:
        if rel.startswith("docs/levers/") or rel == "include/strix/levers_registry.inc" \
                or rel == "tools/env_switch_baseline.txt":
            continue
        path = root / rel
        if path.suffix.lower() in {".png", ".jpg", ".gz", ".bin", ".pdf", ".bundle", ".safetensors"}:
            continue
        try:
            out.append(path.read_text(encoding="utf-8", errors="ignore"))
        except OSError:
            pass
    return "\n".join(out)


def documented_where(root: Path) -> dict[str, str]:
    where: dict[str, str] = {}
    for entry in census.DOC_PATHS:
        path = root / entry
        files = [path] if path.is_file() else sorted(
            p for p in path.rglob("*") if p.suffix in census.DOC_EXT) if path.is_dir() else []
        for file in files:
            rel = file.relative_to(root).as_posix()
            if rel.startswith("docs/levers/"):
                continue
            try:
                text = file.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            for name in NAME.findall(text):
                where.setdefault(name, rel)
    return where


def collect(root: Path):
    raw, governed, defaults, _ = census.scan(root)
    types: dict[str, set[str]] = {}
    table: set[str] = set()
    sites: Counter[str] = Counter()
    for path in census.source_files(root):
        text = path.read_text(encoding="utf-8", errors="ignore")
        if "STRIX_" not in text:
            continue
        code = census.strip_comments(text)
        for helper, name in HELPER_TYPE.findall(code):
            types.setdefault(name, set()).add(helper_type(helper))
            sites[name] += 1
        table.update(census.TABLE.findall(code))
    names = sorted(set(raw) | set(governed) | set(types))
    for name, files in raw.items():
        sites[name] += sum(files.values())
    rows = []
    for name in names:
        t = types.get(name, set())
        if name in raw:
            t = t | {"text"}
        typed = t - {"text"}
        typ = "text" if not typed else next(iter(typed)) if len(typed) == 1 else "mixed"
        side = defaults.get(name, {})
        default = "on" if "on" in side else "off" if "off" in side else "site"
        tier = "profile" if name in table else "diagnostic" if DIAGNOSTIC.search(name) else "unclassified"
        rows.append((name, typ, default, tier))
    return rows, sites


def generate(root: Path) -> tuple[str, str]:
    rows, sites = collect(root)
    where = documented_where(root)
    corpus = tracked_text(root)
    occurrences = Counter(NAME.findall(corpus))
    inc = ["// Generated by tools/levers_registry_gen.py. Do not edit: run the tool after adding or removing a switch.\n",
           "// {name, type, default, tier, doc}; doc is the first reference file, empty = undocumented.\n"]
    for name, typ, default, tier in rows:
        inc.append(f'{{"{name}", "{typ}", "{default}", "{tier}", "{where.get(name, "")}"}},\n')
    undocumented = [r for r in rows if r[0] not in where]
    unreferenced = [r[0] for r in rows if r[0] not in where and occurrences[r[0]] <= max(1, sites[r[0]])]
    md = ["# Lever reference (generated)\n\n",
          "Generated by `tools/levers_registry_gen.py` from the switch census; the same rows are compiled into\n",
          "`include/strix/levers_registry.inc` (`strix::levers::registry()`). Do not edit by hand.\n\n",
          "Read levers through `strix::levers::raw()` (or the governed `strix::envcfg` helpers). The resolved\n",
          "set of the one profile resolver is published in process (`strix::levers::publish`); the environment is an\n",
          "input layer and, until every site is converted, a compatibility export.\n\n",
          f"Switches: {len(rows)}. Undocumented: {len(undocumented)}. Unreferenced candidates: {len(unreferenced)}.\n\n",
          "Columns: type (flag/integer/number/bytes/choice/text/mixed), default (on/off for governed flags, `site` =\n",
          "decided at the read site), tier (`profile` = exported by a lever/profile table, its EXACT/FAST/TURBO\n",
          "column is that table's; `diagnostic`; `unclassified`), doc (first reference, **UNDOCUMENTED** if none).\n\n",
          "## Unreferenced candidates\n\n",
          "Name occurs in the tracked tree only at its read site(s): nothing sets, documents, tests or scripts it.\n",
          "Removal candidates, not proven dead.\n\n"]
    md += [f"- `{n}`\n" for n in unreferenced] or ["- none\n"]
    md += ["\n## All switches\n\n", "| name | type | default | tier | doc |\n", "|---|---|---|---|---|\n"]
    for name, typ, default, tier in rows:
        doc = where.get(name)
        md.append(f"| `{name}` | {typ} | {default} | {tier} | {('`' + doc + '`') if doc else '**UNDOCUMENTED**'} |\n")
    return "".join(inc), "".join(md)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=HERE.parent)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    inc, md = generate(root)
    targets = {root / "include/strix/levers_registry.inc": inc, root / "docs/levers/README.md": md}
    if args.check:
        stale = [str(p.relative_to(root)) for p, text in targets.items()
                 if not p.is_file() or p.read_text(encoding="utf-8") != text]
        if stale:
            print("levers registry: stale " + ", ".join(stale) + "; run tools/levers_registry_gen.py", file=sys.stderr)
            return 1
        print("levers registry: up to date")
        return 0
    for path, text in targets.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8", newline="\n")
    print(f"levers registry: {inc.count(chr(10)) - 2} rows written")
    return 0


if __name__ == "__main__":
    sys.exit(main())
