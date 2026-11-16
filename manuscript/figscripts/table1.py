"""Build Table 1 from paperdata and rebuilt, archive-verified detector models.

Run: python manuscript/figscripts/table1.py
The TeX fragment needs booktabs, array and tabularx; no scaling is used.
"""
from __future__ import annotations
import csv
from decimal import Decimal, ROUND_HALF_UP, localcontext
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "manuscript/data"))
import paperdata as pd
from table_dem_audit import table_code_shapes_rebuilt, write_provenance

OUT = ROOT / "manuscript/tables"
METHODS = ("BP", "Relay-BP-5", "TEMPO-BP", "TEMPO ensemble")
CODE_ORDER = ("BB144", "BB72", "LP20", "Kasai-96", "Coset-128", "Mitten-540")
CONSTRUCTIONS = {
    "BB144": ("Bivariate bicycle", "bravyi2024high"),
    "BB72": ("Bivariate bicycle", "bravyi2024high"),
    "LP20": ("Lifted product", "cain2026shor"),
    "Kasai-96": ("Affine permutations", "kasai2026orthogonality,zhao2026ultrahigh"),
    "Coset-128": ("Coset based", "aydin2026coset"),
    "Mitten-540": ("Non-Abelian lifted product", "bhardwaj2026highrate"),
}


def display_percent(p):
    """Round display labels to four decimal places, retaining exact API keys."""
    value = Decimal(pd.pct(p).rstrip("%")).quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP)
    return format(value.normalize(), "f") + "%"


def compute_data():
    shapes, bb = table_code_shapes_rebuilt(), pd.bb_accuracy()
    result = []
    for code in CODE_ORDER:
        cells = {(p, m): c for (name, p, m), c in bb.items() if name == code} if code.startswith("BB") else pd.transfer_accuracy(code)
        points = sorted({p for p, m in cells})
        center = points[len(points) // 2]
        meta = pd.CODES[code]
        row = dict(code=code, display_code={"BB144": "gross", "BB72": "[[72,12,6]]"}.get(code, code),
                   construction=CONSTRUCTIONS[code][0], reference_key=CONSTRUCTIONS[code][1],
                   parameters=meta.params, rounds=meta.rounds, **shapes[code],
                   noise_points_percent="; ".join(display_percent(p) for p in points),
                   center_p=center, center_percent=display_percent(center),
                   reused_parameters="from gross code" if code not in ("BB144", "BB72") else "tuned",
                   ensemble_members=meta.members, member_cap=meta.member_cap,
                   metadata_source=pd.METADATA_SOURCES[code])
        for method in METHODS:
            cell = cells[(center, method)]
            row[method + " failures"], row[method + " shots"] = cell.failures, cell.shots
            row[method + " source"] = cell.source
        result.append(row)
    return result


def references():
    """Bibliographic identifiers are metadata, read from F2's structured records."""
    rows = json.loads((ROOT / "manuscript/refs/old_records.json").read_text())
    out = {}
    for key in dict.fromkeys(key for v in CONSTRUCTIONS.values() for key in v[1].split(',')):
        r = next(r for r in rows if r["key"] == key)
        f = r["fields"]
        out[key] = dict(title=f["title"], year=f["year"],
                        author=f["author"].split(" and ")[0].split(",")[0],
                        url=f.get("url") or "https://doi.org/" + f["doi"])
    return out


def make_markdown(rows):
    refs = references()
    columns = ["Code", "Construction and reference", "[[n, k, d]]", "Detectors × fault mechanisms",
               "Noise points, p (%)", "Centre p (%)", *[m + ": failures / shots" for m in METHODS], "Parameters"]
    lines = ["# Table 1. Codes and centre-point results", "", "| " + " | ".join(columns) + " |",
             "| " + " | ".join(["---"] * len(columns)) + " |"]
    for r in rows:
        ref_labels = [f'[{refs[k]["author"]} et al. ({refs[k]["year"]})]({refs[k]["url"]})'
                      for k in r["reference_key"].split(',')]
        marked_code = r["display_code"] + ('†' if different_cohorts(r) else '')
        vals = [marked_code, r['construction'] + '; ' + '; '.join(ref_labels),
                r["parameters"].replace("<=", "≤"), f'{r["detectors"]:,} × {r["fault_mechanisms"]:,}',
                r["noise_points_percent"], r["center_percent"],
                *[f'{r[m + " failures"]:,} / {r[m + " shots"]:,}' for m in METHODS], r["reused_parameters"]]
        lines.append("| " + " | ".join(vals) + " |")
    lines += ["", notes(rows), "", "Numeric cells and exact source selectors: `table1_data.csv`.",
              "", "The TeX fragment uses the F2 bibliography keys recorded in the source CSV.", ""]
    return "\n".join(lines)


NOTES = ("Failures refer to the complete X-memory experiment (any logical observable), not a per-round rate. "
         "The four transfer codes reuse the gross single-path and ensemble parameters. "
         "[[72,12,6]] uses its own size-specific profiles; the gross code is the tuning reference. "
         "Distance bounds and reported static distances are reproduced from the data metadata, not certified circuit distances. "
         "The detector matrix dimensions are rebuilt from the archived centre-point circuits using the experiment's undecomposed DEM settings and verified elementwise against its saved decoder input matrices.")


def different_cohorts(row):
    return len({row[m + ' shots'] for m in METHODS}) > 1


def notes(rows):
    cohorts = []
    for row in rows:
        if different_cohorts(row):
            groups = {}
            for method in METHODS:
                groups.setdefault(row[method + ' shots'], []).append(method)
            cohorts.append(row['display_code'] + ': ' + '; '.join(
                ' and '.join(methods) + f', {shots:,} shots' for shots, methods in groups.items()))
    return NOTES + ' † Different centre-point cohorts: ' + '. '.join(cohorts) + '.'


def tex_escape(s):
    return s.replace("%", r"\%").replace("_", r"\_").replace("&", r"\&")


def make_tex(rows):
    lines = [r"% Generated by manuscript/figscripts/table1.py; do not edit numbers.",
             r"% Requires \usepackage{booktabs,array,tabularx}. Target width: 183 mm.",
             r"\begin{table}[!htbp]", r"\centering",
             r"\makebox[\textwidth][c]{\begin{minipage}{183mm}",
             r"\caption{Codes and centre-point decoding results. Each decoder entry is failures / shots over the complete X-memory experiment.}",
             r"\label{tab:transfer}", r"\begingroup", r"\fontsize{7.5}{9}\selectfont",
             r"\setlength{\tabcolsep}{1.3pt}", r"\renewcommand{\arraystretch}{1.25}",
             r"\begin{tabularx}{183mm}{@{}>{\raggedright\arraybackslash}p{15.3mm}>{\raggedright\arraybackslash}X>{\raggedright\arraybackslash}p{24mm}>{\raggedright\arraybackslash}p{18mm}>{\raggedright\arraybackslash}p{19mm}*{4}{>{\centering\arraybackslash}p{13mm}}>{\raggedright\arraybackslash}p{15mm}@{}}",
             r"\toprule",
             r"Code & Construction / reference & $[[n,k,d]]$ & Detectors $\times$ fault mechanisms & $p$ (\%); centre in bold & BP & \shortstack{Relay-\\BP-5} & \shortstack{TEMPO-\\BP} & \shortstack{TEMPO\\ensemble} & Parameters \\",
             r"\midrule"]
    for r in rows:
        points = r["noise_points_percent"].split("; ")
        ptex = []
        for p in points:
            v = p.rstrip("%")
            ptex.append(r"\textbf{" + v + "}" if p == r["center_percent"] else v)
        params = r["parameters"].replace("<=", r"\leq ")
        p_rows = [", ".join(ptex[i:i+2]) for i in range(0, len(ptex), 2)] if len(ptex) > 3 else ptex
        construction = tex_escape(r["construction"]).replace("Non-Abelian lifted", r"Non-Abelian\newline lifted")
        # Group the name so a leading '[' is not parsed as \\'s optional row spacing.
        mark = r"\textsuperscript{$\dagger$}" if different_cohorts(r) else ""
        vals = ["{" + tex_escape(r["display_code"]) + "}" + mark, construction + r"~\cite{" + r["reference_key"] + "}",
                "$" + params + "$", f'{r["detectors"]:,}' + r" $\times$\newline " + f'{r["fault_mechanisms"]:,}',
                r"\newline ".join(p_rows)]
        for m in METHODS:
            vals.append(r"\shortstack{" + f'{r[m + " failures"]:,}' + r" /\\" + f'{r[m + " shots"]:,}' + "}")
        vals.append(tex_escape(r["reused_parameters"]))
        lines.append(" & ".join(vals) + r" \\")
    lines += [r"\bottomrule", r"\end{tabularx}", r"\par\vspace{3pt}",
              r"\fontsize{7.5}{9}\selectfont " + tex_escape(NOTES) + r"\par\smallskip " +
              tex_escape(notes(rows)[len(NOTES)+1:]).replace('†', r'\textsuperscript{$\dagger$}'),
              r"\endgroup", r"\end{minipage}}", r"\end{table}", ""]
    return "\n".join(lines)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = compute_data()
    write_provenance()
    with (OUT / "table1_data.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    (OUT / "table1.md").write_text(make_markdown(rows))
    (OUT / "table1.tex").write_text(make_tex(rows))
    print("Wrote table1.tex, table1.md, table1_data.csv and table1_dem_provenance.json")


if __name__ == "__main__":
    main()
