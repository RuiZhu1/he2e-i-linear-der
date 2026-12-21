#!/usr/bin/env python3
"""Deterministic anti-slop quality gate for Paper 1 (APL Computational Physics).

Inspired by "invert the enforcement ladder": every recurring manuscript, typography,
and plotting hygiene rule is checked deterministically rather than left to prose.

Exit status:
  0  if ALL active checks pass
  1  if ANY check fails
"""

from __future__ import annotations

import argparse
import ast
import re
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

ROOT = Path(__file__).resolve().parents[1]
TEX_PATH = ROOT / "paper" / "manuscript_apl_cp.tex"
LOG_PATH = ROOT / "paper" / "manuscript_apl_cp.log"

EXPECTED_DATA_AVAILABILITY = (
    "The data that support the findings of this study are available from "
    "the corresponding author upon reasonable request."
)

PAPER_FIGURES: Sequence[Tuple[str, str, str]] = (
    (
        "Fig. 1 (benchmarks)",
        "scripts/make_apl_cp_figures.py",
        "figures/fig1_methodology_benchmarks.pdf",
    ),
    (
        "Fig. 2 (3D dissection)",
        "scripts/make_apl_cp_figures.py",
        "figures/fig2_3d_der_dissection_convergence.pdf",
    ),
    (
        "Fig. 3 (cutoffs/Gabor)",
        "scripts/make_apl_cp_figures.py",
        "figures/fig3_cutoffs_and_gabor_3d.pdf",
    ),
    (
        "Fig. 4 (1D/dial)",
        "scripts/make_apl_cp_figures.py",
        "figures/fig4_1d_dimensionality_and_dial.pdf",
    ),
)

# Forbidden raw code/jargon patterns in manuscript_apl_cp.tex prose/tables/captions.
# Underscores allow optional LaTeX escaping (`\_`).
TEX_FORBIDDEN_PATTERNS: Sequence[Tuple[str, re.Pattern[str]]] = (
    ("MPI_Alltoallv", re.compile(r"\bMPI\\?_Alltoallv\b")),
    ("sym_1trans", re.compile(r"\bsym\\?_1trans\b")),
    ("two_trans", re.compile(r"\btwo\\?_trans\b")),
    ("sparse_cheb", re.compile(r"\bsparse\\?_cheb\b")),
    ("complex unknowns", re.compile(r"\bcomplex\s+unknowns\b", re.IGNORECASE)),
    ("unknowns", re.compile(r"\bunknowns\b", re.IGNORECASE)),
    ("unknown*steps", re.compile(r"\bunknown(?:\$|\\|\s)*\\cdot", re.IGNORECASE)),
    ("Unk.", re.compile(r"\bUnk\.")),
    ("unk", re.compile(r"\bunk\b", re.IGNORECASE)),
    ("Qprop", re.compile(r"\bQprop\b", re.IGNORECASE)),
    ("compressed-sparse-row", re.compile(r"\bcompressed[-\s]+sparse[-\s]+row\b", re.IGNORECASE)),
    ("CSR", re.compile(r"\bCSR\b")),
    ("Horner", re.compile(r"\bHorner\b")),
    ("Gershgorin", re.compile(r"\bGershgorin\b")),
    ("Miller", re.compile(r"\bMiller\b")),
    ("intra-NUMA", re.compile(r"\bintra[-\s]+NUMA\b", re.IGNORECASE)),
    ("MPI-IO", re.compile(r"\bMPI[-\s]+IO\b")),
    ("dB-unit", re.compile(r"\bdB\b")),
    ("entanglement-removed", re.compile(r"\b(?:entanglement|von\s+Neumann|linear\s+entropy|reduced\s+density\s+matrix|Schmidt)\b|\\SvN\b|\\Slin\b|P_\{\\mathrm\{(?:BB|BI|II)\}\}", re.IGNORECASE)),
    ("double-period-au", re.compile(r"\\au\s*\$?\.")),
    ("trailing-multiplier-x", re.compile(r"(?:[0-9\}])\s*(?:\\times|×)(?=\s*(?:\$|[\}\)\.,;]|$))")),
)

# Forbidden raw code labels in plotted matplotlib titles/axes/legends/annotations.
PLOT_FORBIDDEN_PATTERNS: Sequence[Tuple[str, re.Pattern[str]]] = (
    ("sym_1trans", re.compile(r"sym\\?_1trans", re.IGNORECASE)),
    ("two_trans", re.compile(r"two\\?_trans", re.IGNORECASE)),
    ("MPI_Alltoallv", re.compile(r"MPI\\?_Alltoallv", re.IGNORECASE)),
    ("qprop2e", re.compile(r"\bqprop2e\b", re.IGNORECASE)),
    ("M unk", re.compile(r"M\s+unk\b", re.IGNORECASE)),
    ("unknown\\cdot", re.compile(r"unknown(?:\$|\s)*\\cdot|unknown\s*·", re.IGNORECASE)),
    ("CSR", re.compile(r"\bCSR\b")),
    ("Horner", re.compile(r"\bHorner\b")),
    ("HMPI", re.compile(r"\bHMPI\b")),
    ("trailing-multiplier-x", re.compile(r"(?:[0-9\}]|\{\.\.\.\})\s*(?:\\times|×)(?=\s*(?:\$|[\}\)\.,;\!]|$|\s+[a-zA-Z]))")),
)

REQUIRED_RCPARAMS_MIN_PT: Dict[str, float] = {
    "axes.titlesize": 8.5,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.5,
}
MIN_LEGEND_OVERRIDE_PT = 9.0
MIN_TICK_OVERRIDE_PT = 8.5


@dataclass
class CheckResult:
    name: str
    passed: bool
    status: str  # PASS | FAIL | SKIP
    summary: str
    details: List[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# LaTeX helpers & checks
# ---------------------------------------------------------------------------

def strip_tex_comments(raw: str) -> str:
    """Strip unescaped LaTeX `%` comments while preserving line count."""
    out_lines: List[str] = []
    for line in raw.splitlines():
        i = 0
        cut = len(line)
        while i < len(line):
            if line[i] == "\\":
                i += 2
                continue
            if line[i] == "%":
                cut = i
                break
            i += 1
        out_lines.append(line[:cut])
    return "\n".join(out_lines) + ("\n" if raw.endswith("\n") else "")


def _blank_preserving_newlines(match: re.Match[str]) -> str:
    return re.sub(r"[^\n]", " ", match.group(0))


def strip_tex_non_prose(comment_free: str) -> str:
    """Mask filenames, bib keys, and cross-reference keys without shifting line numbers."""
    text = comment_free
    for pat in (
        r"\\includegraphics(?:\s*\[[^\]]*\])?\s*\{[^{}]*\}",
        r"\\cite[a-zA-Z]*(?:\s*\[[^\]]*\])*\s*\{[^{}]*\}",
        r"\\(?:eq)?ref\s*\{[^{}]*\}",
        r"\\label\s*\{[^{}]*\}",
        r"\\bibliography(?:style)?\s*\{[^{}]*\}",
        r"\\orcidlink\s*\{[^{}]*\}",
    ):
        text = re.sub(pat, _blank_preserving_newlines, text)
    return text


def line_number_at(text: str, char_idx: int) -> int:
    return text.count("\n", 0, char_idx) + 1


def check_tex_forbidden_tokens(tex_path: Path) -> CheckResult:
    if not tex_path.exists():
        return CheckResult("TeX forbidden tokens", False, "FAIL", f"Missing {tex_path}")
    comment_free = strip_tex_comments(tex_path.read_text(encoding="utf-8"))
    prose = strip_tex_non_prose(comment_free)
    hits: List[str] = []
    for label, pat in TEX_FORBIDDEN_PATTERNS:
        for m in pat.finditer(prose):
            ln = line_number_at(prose, m.start())
            snippet = prose.splitlines()[ln - 1].strip()
            if len(snippet) > 95:
                snippet = snippet[:92] + "..."
            hits.append(f"L{ln}: [{label}] '{m.group(0)}' -> {snippet}")
    if not hits:
        return CheckResult("TeX forbidden tokens", True, "PASS", "0 forbidden code/jargon tokens")
    return CheckResult(
        "TeX forbidden tokens",
        False,
        "FAIL",
        f"{len(hits)} forbidden token hit(s)",
        hits,
    )


def check_tex_kmax_order(tex_path: Path) -> CheckResult:
    if not tex_path.exists():
        return CheckResult("TeX K_max ordering", False, "FAIL", f"Missing {tex_path}")
    comment_free = strip_tex_comments(tex_path.read_text(encoding="utf-8"))
    label_m = re.search(r"\\label\{eq:multipole\}", comment_free)
    if not label_m:
        return CheckResult(
            "TeX K_max ordering",
            False,
            "FAIL",
            r"Missing \label{eq:multipole} in manuscript",
        )
    # Allow K_{\max} inside the equation environment that defines \label{eq:multipole},
    # while strictly rejecting any occurrence before that equation begins.
    before_label = comment_free[: label_m.start()]
    env_starts = list(
        re.finditer(r"\\begin\{(?:equation|align|gather|multline)\*?\}", before_label)
    )
    cutoff_idx = env_starts[-1].start() if env_starts else label_m.start()
    prefix = comment_free[:cutoff_idx]
    kmax_pat = re.compile(r"K_\{?(?:\\max|\\mathrm\{max\})\}?")
    hits: List[str] = []
    for m in kmax_pat.finditer(prefix):
        ln = line_number_at(comment_free, m.start())
        hits.append(f"L{ln}: '{m.group(0)}' appears before Eq. (eq:multipole)")
    if not hits:
        eq_ln = line_number_at(comment_free, label_m.start())
        return CheckResult(
            "TeX K_max ordering",
            True,
            "PASS",
            f"No K_max before eq:multipole (L{eq_ln})",
        )
    return CheckResult(
        "TeX K_max ordering",
        False,
        "FAIL",
        f"{len(hits)} premature K_max use(s) before eq:multipole",
        hits,
    )


def check_tex_urls_and_data_availability(tex_path: Path) -> CheckResult:
    if not tex_path.exists():
        return CheckResult("TeX URL & Data Avail.", False, "FAIL", f"Missing {tex_path}")
    raw = tex_path.read_text(encoding="utf-8")
    comment_free = strip_tex_comments(raw)
    issues: List[str] = []

    for m in re.finditer(r"github\.com", raw, re.IGNORECASE):
        ln = line_number_at(raw, m.start())
        issues.append(f"L{ln}: forbidden GitHub URL reference ('{m.group(0)}')")

    sec_m = re.search(
        r"\\section\*\{DATA AVAILABILITY\}(.*?)(?=\\section\*?\{|\\bibliography\{|\\end\{document\}|\Z)",
        comment_free,
        re.DOTALL,
    )
    if not sec_m:
        issues.append(r"Missing \section*{DATA AVAILABILITY}")
    else:
        body = re.sub(r"\s+", " ", sec_m.group(1)).strip()
        if body != EXPECTED_DATA_AVAILABILITY:
            issues.append(
                f"DATA AVAILABILITY mismatch:\n"
                f"    expected: {EXPECTED_DATA_AVAILABILITY!r}\n"
                f"    found:    {body!r}"
            )

    if not issues:
        return CheckResult(
            "TeX URL & Data Avail.",
            True,
            "PASS",
            "0 github.com URLs; DATA AVAILABILITY verbatim",
        )
    return CheckResult(
        "TeX URL & Data Avail.",
        False,
        "FAIL",
        f"{len(issues)} invariant violation(s)",
        issues,
    )


def check_tex_citation_order(tex_path: Path) -> CheckResult:
    """Verify whole figures (1..4), subpanels (a..d), and tables (I..II) are first cited in order."""
    if not tex_path.exists():
        return CheckResult("Fig/Table cite order", False, "FAIL", f"Missing {tex_path}")
    comment_free = strip_tex_comments(tex_path.read_text(encoding="utf-8"))
    body = re.sub(r"\\caption\{.*?\}", "", comment_free, flags=re.DOTALL)
    refs = re.findall(r"\\ref\{(fig:fig\d|tab:[a-z]+)\}(?:\(([a-d])\)(?:--\(([a-d])\))?)?", body)
    seen_fig: List[str] = []
    seen_tab: List[str] = []
    sub_seen: Dict[str, List[str]] = {}
    for tgt, s1, s2 in refs:
        if tgt.startswith("fig:"):
            if tgt not in seen_fig:
                seen_fig.append(tgt)
            for s in (s1, s2):
                if s:
                    sub_seen.setdefault(tgt, [])
                    if s not in sub_seen[tgt]:
                        sub_seen[tgt].append(s)
        else:
            if tgt not in seen_tab:
                seen_tab.append(tgt)
    issues: List[str] = []
    if seen_fig != ["fig:fig1", "fig:fig2", "fig:fig3", "fig:fig4"]:
        issues.append(f"Whole-figure order {seen_fig} != ['fig:fig1'..'fig:fig4']")
    if seen_tab != ["tab:scaling", "tab:convergence", "tab:cutoffs"]:
        issues.append(f"Table order {seen_tab} != ['tab:scaling', 'tab:convergence', 'tab:cutoffs']")
    for fk in ("fig:fig1", "fig:fig2", "fig:fig3", "fig:fig4"):
        if sub_seen.get(fk) != ["a", "b", "c", "d"]:
            issues.append(f"{fk} subpanel first-cite order {sub_seen.get(fk)} != ['a','b','c','d']")
    if not issues:
        return CheckResult("Fig/Table cite order", True, "PASS", "Figs 1-4 (a-d) & Tables I-III strictly in order")
    return CheckResult("Fig/Table cite order", False, "FAIL", f"{len(issues)} order violation(s)", issues)


def check_latex_log(log_path: Path) -> CheckResult:
    if not log_path.exists():
        return CheckResult(
            "LaTeX compile log",
            True,
            "SKIP",
            f"No log file at {log_path.relative_to(ROOT)} (compile first)",
        )
    text = log_path.read_text(encoding="utf-8", errors="replace")
    overfull: List[str] = []
    undef: List[str] = []
    undef_pat = re.compile(
        r"(?:LaTeX|Package natbib)\s+Warning:.*(?:Citation .* undefined|Reference .* undefined|"
        r"There were undefined (?:references|citations)|multiply-defined labels)",
        re.IGNORECASE,
    )
    for idx, line in enumerate(text.splitlines(), start=1):
        if "Overfull \\hbox" in line:
            overfull.append(f"log L{idx}: {line.strip()}")
        if undef_pat.search(line):
            undef.append(f"log L{idx}: {line.strip()}")
    issues = overfull + undef
    if not issues:
        return CheckResult(
            "LaTeX compile log",
            True,
            "PASS",
            "0 Overfull \\hbox; 0 undefined citation/ref warnings",
        )
    return CheckResult(
        "LaTeX compile log",
        False,
        "FAIL",
        f"{len(overfull)} Overfull \\hbox, {len(undef)} undefined warn(s)",
        issues,
    )


# ---------------------------------------------------------------------------
# AST-based Matplotlib Plotting Script Checks
# ---------------------------------------------------------------------------

def _extract_string_value(node: ast.AST) -> Optional[str]:
    """Return literal or static f-string text for a string expression, else None."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr):
        parts: List[str] = []
        for v in node.values:
            if isinstance(v, ast.Constant) and isinstance(v.value, str):
                parts.append(v.value)
            else:
                parts.append("{...}")
        return "".join(parts)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left = _extract_string_value(node.left)
        right = _extract_string_value(node.right)
        if left is not None or right is not None:
            return (left or "{...}") + (right or "{...}")
    return None


def _extract_numeric_value(node: ast.AST) -> Optional[float]:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return float(node.value)
    return None


def _call_name(call: ast.Call) -> Optional[str]:
    if isinstance(call.func, ast.Attribute):
        return call.func.attr
    if isinstance(call.func, ast.Name):
        return call.func.id
    return None


def _collect_plotted_strings(tree: ast.AST) -> List[Tuple[int, str, str]]:
    """Collect (lineno, context, string_text) flowing into matplotlib labels/titles/text/ticks.

    Strictly ignores comments, docstrings, filenames, JSON keys, subprocess args, and print logs.
    """
    results: List[Tuple[int, str, str]] = []
    seen: Set[Tuple[int, str]] = set()

    def add_str_expr(expr: ast.AST, ctx: str) -> None:
        txt = _extract_string_value(expr)
        if txt is not None:
            key = (getattr(expr, "lineno", 0), txt)
            if key not in seen:
                seen.add(key)
                results.append((key[0], ctx, txt))
            return
        if isinstance(expr, (ast.List, ast.Tuple)):
            for elt in expr.elts:
                add_str_expr(elt, ctx)
        elif isinstance(expr, ast.IfExp):
            add_str_expr(expr.body, ctx)
            add_str_expr(expr.orelse, ctx)

    # First pass: index function parameters that flow into plotted slots so helper calls
    # like `plot_spectrum(ax, camp, title=r"...")` are traced cleanly.
    func_plotted_params: Dict[str, Set[Tuple[int, str]]] = {}

    def scan_scope(scope: ast.AST, param_names: Sequence[str] = ()) -> Set[str]:
        # Local definitions & list appends for 1-hop dataflow
        var_assigns: Dict[str, List[ast.AST]] = {}
        list_appends: Dict[str, List[ast.AST]] = {}
        for_loops: List[ast.For] = []
        tainted_vars: Set[str] = set()
        tainted_list_elem_idx: Dict[str, Set[Optional[int]]] = {}

        for node in ast.walk(scope):
            if node is not scope and isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            if isinstance(node, ast.Assign):
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name):
                        var_assigns.setdefault(tgt.id, []).append(node.value)
            elif isinstance(node, ast.For):
                for_loops.append(node)
            elif isinstance(node, ast.Call):
                cname = _call_name(node)
                if cname == "append" and isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
                    if node.args:
                        list_appends.setdefault(node.func.value.id, []).append(node.args[0])

        def inspect_plot_expr(expr: ast.AST, ctx: str) -> None:
            txt = _extract_string_value(expr)
            if txt is not None:
                add_str_expr(expr, ctx)
                return
            if isinstance(expr, ast.Name):
                tainted_vars.add(expr.id)
            elif isinstance(expr, (ast.List, ast.Tuple)):
                for elt in expr.elts:
                    inspect_plot_expr(elt, ctx)
            elif isinstance(expr, ast.IfExp):
                inspect_plot_expr(expr.body, ctx)
                inspect_plot_expr(expr.orelse, ctx)
            elif isinstance(expr, ast.ListComp):
                # e.g. [b[0] for b in bars]
                if len(expr.generators) == 1:
                    gen = expr.generators[0]
                    if isinstance(gen.iter, ast.Name):
                        idx: Optional[int] = None
                        if (
                            isinstance(expr.elt, ast.Subscript)
                            and isinstance(expr.elt.slice, ast.Constant)
                            and isinstance(expr.elt.slice.value, int)
                        ):
                            idx = expr.elt.slice.value
                        tainted_list_elem_idx.setdefault(gen.iter.id, set()).add(idx)

        for node in ast.walk(scope):
            if not isinstance(node, ast.Call):
                continue
            cname = _call_name(node)
            if not cname:
                continue

            # Direct matplotlib text/axis/title methods
            if cname in {
                "set_title",
                "set_xlabel",
                "set_ylabel",
                "set_zlabel",
                "suptitle",
                "set_label",
                "title",
                "xlabel",
                "ylabel",
                "set_xticklabels",
                "set_yticklabels",
            }:
                if node.args:
                    inspect_plot_expr(node.args[0], cname)
                for kw in node.keywords:
                    if kw.arg in {"label", "xlabel", "ylabel", "labels", "t", "s"}:
                        inspect_plot_expr(kw.value, f"{cname}({kw.arg}=)")

            elif cname in {"text", "figtext"}:
                if len(node.args) >= 3:
                    inspect_plot_expr(node.args[2], cname)
                for kw in node.keywords:
                    if kw.arg == "s":
                        inspect_plot_expr(kw.value, f"{cname}(s=)")

            elif cname == "annotate":
                if node.args:
                    inspect_plot_expr(node.args[0], cname)
                for kw in node.keywords:
                    if kw.arg == "text":
                        inspect_plot_expr(kw.value, "annotate(text=)")

            elif cname == "legend":
                # Positional legend labels: legend(["a", "b"]) or legend(handles, ["a", "b"])
                for arg in node.args:
                    if isinstance(arg, (ast.List, ast.Tuple)):
                        inspect_plot_expr(arg, "legend")
                for kw in node.keywords:
                    if kw.arg in {"labels", "title"}:
                        inspect_plot_expr(kw.value, f"legend({kw.arg}=)")

            # Any call with label=... keyword argument
            for kw in node.keywords:
                if kw.arg == "label":
                    inspect_plot_expr(kw.value, f"{cname}(label=)")

            # Known helper functions whose params flow into plot labels
            if cname in func_plotted_params:
                for pidx, pname in func_plotted_params[cname]:
                    if pidx < len(node.args):
                        inspect_plot_expr(node.args[pidx], f"{cname}({pname})")
                    for kw in node.keywords:
                        if kw.arg == pname:
                            inspect_plot_expr(kw.value, f"{cname}({pname}=)")

        # Resolve 1-hop tainted variable assignments
        for v in list(tainted_vars):
            for val in var_assigns.get(v, []):
                add_str_expr(val, f"var:{v}")

        # Resolve 1-hop tuple unpacking in `for (..., v, ...) in iterable:`
        for loop in for_loops:
            if isinstance(loop.target, (ast.Tuple, ast.List)):
                tainted_indices = [
                    i
                    for i, elt in enumerate(loop.target.elts)
                    if isinstance(elt, ast.Name) and elt.id in tainted_vars
                ]
                if not tainted_indices:
                    continue
                iter_sources: List[ast.AST] = []
                if isinstance(loop.iter, (ast.List, ast.Tuple)):
                    iter_sources.extend(loop.iter.elts)
                elif isinstance(loop.iter, ast.Name):
                    for def_expr in var_assigns.get(loop.iter.id, []):
                        if isinstance(def_expr, (ast.List, ast.Tuple)):
                            iter_sources.extend(def_expr.elts)
                    iter_sources.extend(list_appends.get(loop.iter.id, []))
                for item in iter_sources:
                    if isinstance(item, (ast.Tuple, ast.List)):
                        for tidx in tainted_indices:
                            if tidx < len(item.elts):
                                add_str_expr(item.elts[tidx], f"for_tuple[{tidx}]")

        # Resolve list appends flowing into comprehensions like [b[0] for b in bars]
        for lname, idxs in tainted_list_elem_idx.items():
            sources: List[ast.AST] = list(list_appends.get(lname, []))
            for def_expr in var_assigns.get(lname, []):
                if isinstance(def_expr, (ast.List, ast.Tuple)):
                    sources.extend(def_expr.elts)
            for item in sources:
                for idx in idxs:
                    if idx is None:
                        add_str_expr(item, f"list:{lname}")
                    elif isinstance(item, (ast.Tuple, ast.List)) and idx < len(item.elts):
                        add_str_expr(item.elts[idx], f"list:{lname}[{idx}]")

        return tainted_vars.intersection(param_names)

    # Scan functions first (in definition order) so helper functions register plotted params
    funcs = [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
    for fn in funcs:
        pnames = [a.arg for a in fn.args.args]
        tainted_p = scan_scope(fn, pnames)
        if tainted_p:
            func_plotted_params[fn.name] = {
                (idx, pname) for idx, pname in enumerate(pnames) if pname in tainted_p
            }
    # Second pass over functions & module top-level now that helper signatures are known
    for fn in funcs:
        scan_scope(fn, [a.arg for a in fn.args.args])
    scan_scope(tree, ())

    return sorted(results, key=lambda x: (x[0], x[1]))


def _extract_font_metrics(tree: ast.AST) -> Tuple[Dict[str, float], List[Tuple[int, str, float]], List[Tuple[int, str, float]]]:
    """Extract rcParams font sizes, explicit legend font overrides, and tick_params overrides."""
    rc_fonts: Dict[str, float] = {}
    legend_overrides: List[Tuple[int, str, float]] = []
    tick_overrides: List[Tuple[int, str, float]] = []

    for node in ast.walk(tree):
        # plt.rcParams.update({...})
        if isinstance(node, ast.Call):
            cname = _call_name(node)
            if (
                cname == "update"
                and isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Attribute)
                and node.func.value.attr == "rcParams"
                and node.args
                and isinstance(node.args[0], ast.Dict)
            ):
                for k_node, v_node in zip(node.args[0].keys, node.args[0].values):
                    if isinstance(k_node, ast.Constant) and isinstance(k_node.value, str):
                        num = _extract_numeric_value(v_node)
                        if num is not None and k_node.value in REQUIRED_RCPARAMS_MIN_PT:
                            rc_fonts[k_node.value] = num

            elif cname == "legend":
                for kw in node.keywords:
                    if kw.arg == "fontsize":
                        num = _extract_numeric_value(kw.value)
                        if num is not None:
                            legend_overrides.append((node.lineno, "legend(fontsize=)", num))

            elif cname == "tick_params":
                for kw in node.keywords:
                    if kw.arg == "labelsize":
                        num = _extract_numeric_value(kw.value)
                        if num is not None:
                            tick_overrides.append((node.lineno, "tick_params(labelsize=)", num))

        # plt.rcParams["legend.fontsize"] = 9.0
        elif isinstance(node, ast.Assign):
            for tgt in node.targets:
                if (
                    isinstance(tgt, ast.Subscript)
                    and isinstance(tgt.value, ast.Attribute)
                    and tgt.value.attr == "rcParams"
                    and isinstance(tgt.slice, ast.Constant)
                    and isinstance(tgt.slice.value, str)
                    and tgt.slice.value in REQUIRED_RCPARAMS_MIN_PT
                ):
                    num = _extract_numeric_value(node.value)
                    if num is not None:
                        rc_fonts[tgt.slice.value] = num

                # leg_kw = dict(..., fontsize=...) or {"fontsize": ...}
                if isinstance(tgt, ast.Name) and "leg" in tgt.id.lower():
                    if isinstance(node.value, ast.Call) and _call_name(node.value) == "dict":
                        for kw in node.value.keywords:
                            if kw.arg == "fontsize":
                                num = _extract_numeric_value(kw.value)
                                if num is not None:
                                    legend_overrides.append((node.lineno, f"{tgt.id}(fontsize=)", num))
                    elif isinstance(node.value, ast.Dict):
                        for k_node, v_node in zip(node.value.keys, node.value.values):
                            if isinstance(k_node, ast.Constant) and k_node.value == "fontsize":
                                num = _extract_numeric_value(v_node)
                                if num is not None:
                                    legend_overrides.append((node.lineno, f"{tgt.id}['fontsize']", num))

    return rc_fonts, legend_overrides, tick_overrides


def check_pdfs_exist(root: Path) -> CheckResult:
    issues: List[str] = []
    sizes_kb: List[str] = []
    for fig_lbl, _script_rel, pdf_rel in PAPER_FIGURES:
        pdf_path = root / pdf_rel
        if not pdf_path.exists():
            issues.append(f"{fig_lbl}: missing {pdf_rel}")
            continue
        sz = pdf_path.stat().st_size
        if sz < 1024:
            issues.append(f"{fig_lbl}: {pdf_rel} unexpectedly tiny ({sz} B)")
            continue
        head = pdf_path.read_bytes()[:5]
        if head != b"%PDF-":
            issues.append(f"{fig_lbl}: {pdf_rel} does not start with %PDF- header")
            continue
        sizes_kb.append(f"{fig_lbl}={sz // 1024}KB")
    if not issues:
        return CheckResult("Paper PDFs (Fig 1-4)", True, "PASS", ", ".join(sizes_kb))
    return CheckResult("Paper PDFs (Fig 1-4)", False, "FAIL", f"{len(issues)} PDF error(s)", issues)


def check_panel_alignment(root: Path, tol_pt: float = 0.5) -> CheckResult:
    """Verify exact horizontal (a)-(b), (c)-(d) and vertical (a)-(c), (b)-(d) alignment in PDFs."""
    if shutil.which("pdftotext") is None:
        return CheckResult("Panel (a)-(d) align", True, "SKIP", "pdftotext not available")

    ns = {"x": "http://www.w3.org/1999/xhtml"}
    issues: List[str] = []
    max_err = 0.0

    for fig_lbl, _script_rel, pdf_rel in PAPER_FIGURES:
        pdf_path = root / pdf_rel
        if not pdf_path.exists():
            issues.append(f"{fig_lbl}: missing {pdf_rel}")
            continue
        out = subprocess.check_output(["pdftotext", "-bbox", str(pdf_path), "-"], text=True)
        xml_root = ET.fromstring(out)
        coords: Dict[str, Tuple[float, float]] = {}
        for w in xml_root.findall(".//x:word", ns):
            if w.text in ("(a)", "(b)", "(c)", "(d)") and w.text not in coords:
                coords[w.text] = (float(w.attrib["xMin"]), float(w.attrib["yMin"]))
        missing = [k for k in ("(a)", "(b)", "(c)", "(d)") if k not in coords]
        if missing:
            issues.append(f"{fig_lbl}: missing panel label(s) {missing}")
            continue
        dy_top = abs(coords["(a)"][1] - coords["(b)"][1])
        dy_bot = abs(coords["(c)"][1] - coords["(d)"][1])
        dx_lft = abs(coords["(a)"][0] - coords["(c)"][0])
        dx_rgt = abs(coords["(b)"][0] - coords["(d)"][0])
        max_err = max(max_err, dy_top, dy_bot, dx_lft, dx_rgt)
        if dy_top > tol_pt:
            issues.append(f"{fig_lbl}: (a)-(b) vertical drift {dy_top:.1f} pt > {tol_pt} pt")
        if dy_bot > tol_pt:
            issues.append(f"{fig_lbl}: (c)-(d) vertical drift {dy_bot:.1f} pt > {tol_pt} pt")
        if dx_lft > tol_pt:
            issues.append(f"{fig_lbl}: (a)-(c) horizontal drift {dx_lft:.1f} pt > {tol_pt} pt")
        if dx_rgt > tol_pt:
            issues.append(f"{fig_lbl}: (b)-(d) horizontal drift {dx_rgt:.1f} pt > {tol_pt} pt")

    if not issues:
        return CheckResult(
            "Panel (a)-(d) align",
            True,
            "PASS",
            f"All 4 figures aligned within {max_err:.2f} pt (row & col)",
        )
    return CheckResult(
        "Panel (a)-(d) align",
        False,
        "FAIL",
        f"{len(issues)} alignment drift(s)",
        issues,
    )


def check_plot_script(root: Path, fig_lbl: str, script_rel: str) -> Tuple[CheckResult, CheckResult]:
    script_path = root / script_rel
    if not script_path.exists():
        miss = CheckResult(f"{fig_lbl} labels", False, "FAIL", f"Missing {script_rel}")
        fmiss = CheckResult(f"{fig_lbl} fonts", False, "FAIL", f"Missing {script_rel}")
        return miss, fmiss

    source = script_path.read_text(encoding="utf-8")
    try:
        tree = ast.parse(source, filename=script_rel)
    except SyntaxError as exc:
        err = f"SyntaxError at L{exc.lineno}: {exc.msg}"
        return (
            CheckResult(f"{fig_lbl} labels", False, "FAIL", err),
            CheckResult(f"{fig_lbl} fonts", False, "FAIL", err),
        )

    # 1. Plotted string forbidden tokens + title-free / clean-axis-label journal style
    plotted = _collect_plotted_strings(tree)
    label_hits: List[str] = []
    panel_tag_re = re.compile(r"^\s*(?:\\textbf\{)?\([a-d]\)\}?\s*$")
    axis_clutter_re = re.compile(r"W/cm|400\s*;?\\?mathrm\{nm\}|cycle|threads|ranks|elem\.|sin\^2", re.IGNORECASE)
    for ln, ctx, txt in plotted:
        for tok_name, pat in PLOT_FORBIDDEN_PATTERNS:
            m = pat.search(txt)
            if m:
                label_hits.append(f"{script_rel}:L{ln} ({ctx}) [{tok_name}]: {txt!r}")
        if ctx == "set_title" or ctx.endswith("(title)") or ctx.endswith("(title=)"):
            if not panel_tag_re.match(txt):
                label_hits.append(f"{script_rel}:L{ln} ({ctx}) [verbose subplot title]: {txt!r}")
        if ctx in ("set_xlabel", "set_ylabel") and axis_clutter_re.search(txt):
            label_hits.append(f"{script_rel}:L{ln} ({ctx}) [parameter clutter in axis label]: {txt!r}")

    if not label_hits:
        label_res = CheckResult(
            f"{fig_lbl} labels",
            True,
            "PASS",
            f"0 forbidden tokens across {len(plotted)} plotted string(s)",
        )
    else:
        label_res = CheckResult(
            f"{fig_lbl} labels",
            False,
            "FAIL",
            f"{len(label_hits)} forbidden plotted label(s)",
            label_hits,
        )

    # 2. Enlarged print-legible font thresholds
    rc_fonts, leg_overrides, tick_overrides = _extract_font_metrics(tree)
    font_issues: List[str] = []
    for key, min_pt in REQUIRED_RCPARAMS_MIN_PT.items():
        val = rc_fonts.get(key)
        if val is None:
            font_issues.append(f"{script_rel}: missing rcParams['{key}'] (require >= {min_pt:.1f} pt)")
        elif val < min_pt:
            font_issues.append(f"{script_rel}: rcParams['{key}'] = {val:.1f} pt < {min_pt:.1f} pt")

    for ln, ctx, val in leg_overrides:
        if val < MIN_LEGEND_OVERRIDE_PT:
            font_issues.append(f"{script_rel}:L{ln} {ctx} = {val:.1f} pt < {MIN_LEGEND_OVERRIDE_PT:.1f} pt")

    for ln, ctx, val in tick_overrides:
        if val < MIN_TICK_OVERRIDE_PT:
            font_issues.append(f"{script_rel}:L{ln} {ctx} = {val:.1f} pt < {MIN_TICK_OVERRIDE_PT:.1f} pt")

    if not font_issues:
        min_rc = min(rc_fonts.values()) if rc_fonts else 0.0
        min_leg = min((v for _, _, v in leg_overrides), default=rc_fonts.get("legend.fontsize", 0.0))
        font_res = CheckResult(
            f"{fig_lbl} fonts",
            True,
            "PASS",
            f"base min={min_rc:.1f} pt, legend min={min_leg:.1f} pt",
        )
    else:
        font_res = CheckResult(
            f"{fig_lbl} fonts",
            False,
            "FAIL",
            f"{len(font_issues)} font threshold violation(s)",
            font_issues,
        )

    return label_res, font_res


# ---------------------------------------------------------------------------
# Report formatting & CLI
# ---------------------------------------------------------------------------

def print_table(results: Sequence[CheckResult], verbose: bool = True) -> None:
    col1 = max(len("Check"), max(len(r.name) for r in results))
    col2 = 6
    col3 = max(len("Summary"), max(len(r.summary) for r in results))
    sep = f"+-{'-' * col1}-+-{'-' * col2}-+-{'-' * col3}-+"
    print(sep)
    print(f"| {'Check':<{col1}} | {'Status':<{col2}} | {'Summary':<{col3}} |")
    print(sep)
    for r in results:
        print(f"| {r.name:<{col1}} | {r.status:<{col2}} | {r.summary:<{col3}} |")
    print(sep)

    failed = [r for r in results if not r.passed]
    if verbose and failed:
        print("\nFailure details:")
        for r in failed:
            print(f"\n[{r.name}]")
            for d in r.details:
                print(f"  - {d}")

    n_pass = sum(1 for r in results if r.status == "PASS")
    n_fail = sum(1 for r in results if r.status == "FAIL")
    n_skip = sum(1 for r in results if r.status == "SKIP")
    verdict = "ALL CHECKS PASSED" if n_fail == 0 else "QUALITY GATE FAILED"
    print(f"\nResult: {verdict} ({n_pass} passed, {n_fail} failed, {n_skip} skipped)")


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Deterministic anti-slop quality gate for Paper 1.")
    ap.add_argument("--root", type=Path, default=ROOT, help="Repository root path")
    ap.add_argument("--quiet", action="store_true", help="Print summary table without failure line details")
    args = ap.parse_args(argv)

    root = args.root.resolve()
    tex_path = root / "paper" / "manuscript_apl_cp.tex"
    log_path = root / "paper" / "manuscript_apl_cp.log"

    results: List[CheckResult] = [
        check_tex_forbidden_tokens(tex_path),
        check_tex_kmax_order(tex_path),
        check_tex_urls_and_data_availability(tex_path),
        check_tex_citation_order(tex_path),
        check_latex_log(log_path),
        check_pdfs_exist(root),
        check_panel_alignment(root),
    ]
    for fig_lbl, script_rel, _pdf_rel in PAPER_FIGURES:
        label_res, font_res = check_plot_script(root, fig_lbl, script_rel)
        results.extend([label_res, font_res])

    print_table(results, verbose=not args.quiet)
    return 0 if all(r.passed for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
