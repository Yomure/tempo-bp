"""Read-only S2d reconstruction of figure/table source data and export checks.

Run after rebuilding Fig. 1-5, S1-S4 and Table 1. No figure is redrawn and no
decoder is imported. Every exported field is compared with a fresh source-data
reconstruction; additional API checks separately validate rates and intervals.
"""
from __future__ import annotations
import csv
import hashlib
import importlib
import json
import math
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import pymupdf

ROOT = Path(__file__).resolve().parents[2]
MANUSCRIPT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MANUSCRIPT / "data"))
import paperdata as pd


def compare_rows(path, expected):
    with path.open(newline="") as f:
        actual = list(csv.DictReader(f))
    assert len(actual) == len(expected), (path, len(actual), len(expected))
    for i, (got, want) in enumerate(zip(actual, expected)):
        assert set(got) == set(want), (path, i, got.keys(), want.keys())
        for key, value in want.items():
            a = got[key]
            if isinstance(value, (float, np.floating)):
                if math.isnan(value):
                    # Non-coordinate baseline rows have no gamma/map position.
                    assert key in {"gamma", "centre", "width"} and math.isnan(float(a)), (path, i, key)
                else:
                    assert math.isfinite(value) and math.isclose(float(a), value, rel_tol=2e-12, abs_tol=1e-15), (path, i, key, a, value)
            elif isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_)):
                assert int(a) == value, (path, i, key, a, value)
            else:
                assert a == ("" if value is None else str(value)), (path, i, key, a, value)
    return dict(file=str(path.relative_to(ROOT)), rows=len(expected), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def check_accuracy_rows(tables):
    """Re-read the API independently of the individual figure compute_data functions."""
    bb = pd.bb_accuracy()
    transfer = {name: pd.transfer_accuracy(name) for name in pd.TRANSFER_CODES}
    checked = 0
    for rows in tables.values():
        for r in rows:
            if "failures" not in r or "method" not in r or "p" not in r or "code" not in r:
                continue
            code, p, method = r["code"], pd.pkey(r["p"]), r["method"]
            c = bb[code, p, method] if code.startswith("BB") else transfer[code][p, method]
            assert r["failures"] == c.failures and r["shots"] == c.shots
            low, high = pd.clopper_pearson(c.failures, c.shots)
            y, lo, hi = (float(pd.per_round(x, c.rounds)) for x in (c.failures / c.shots, low, high))
            fields = ("rate", "low", "high") if "low" in r else (("per_round", "ci_low", "ci_high") if "per_round" in r else ("rate_per_round", "ci95_low", "ci95_high"))
            np.testing.assert_allclose([r[k] for k in fields], [y, lo, hi], rtol=2e-12, atol=1e-15)
            for key in ("y_plot", "plotted_rate"):
                if key in r:
                    # r1: zero-count arrows begin at the exact ONE-sided 95% limit.
                    upper = -math.expm1(math.log(.05)/(c.shots*c.rounds))
                    assert math.isclose(r[key], upper if c.failures == 0 else y, rel_tol=1e-13)
            if "upper95_one_sided_per_round" in r and c.failures == 0:
                np.testing.assert_allclose(
                    [r["upper95_one_sided"],r["upper95_one_sided_per_round"]],
                    [-math.expm1(math.log(.05)/c.shots),-math.expm1(math.log(.05)/(c.shots*c.rounds))],
                    rtol=2e-12)
                assert r["plotted_p_percent"] != r["p_percent"]
            if "p99_depth" in r:
                assert r["p99_depth"] == c.p99_depth
            if "maximum_iterations" in r:
                if method == "TEMPO ensemble":
                    cap = pd.CODES[code].member_cap
                elif method == "Relay-BP-5":
                    cap = pd.RELAY5_CAP
                else:
                    from extra_loaders import bb_single_path_caps
                    cap = bb_single_path_caps()[method][0]
                assert r["maximum_iterations"] == cap
            checked += 1
    return checked


def check_empirical(data3, data4):
    acc = pd.bb_accuracy()
    for method in {r["method"] for r in data3["c"]}:
        rows = [r for r in data3["c"] if r["method"] == method]
        c = acc[rows[0]["code"], pd.pkey(rows[0]["p"]), method]
        assert rows[-1]["unconverged"] == c.invalid
        assert all(r["shots"] == c.shots for r in rows)
        assert np.all(np.diff([r["budget"] for r in rows]) > 0)
        assert np.all(np.diff([r["unconverged"] for r in rows]) <= 0)
        for r in rows:
            assert r["fraction"] == r["unconverged"] / r["shots"]
            np.testing.assert_allclose([r["low"], r["high"]], pd.clopper_pearson(r["unconverged"], r["shots"]), rtol=2e-12)
    for r in data3["d"]:
        c = acc[r["code"], pd.pkey(r["p"]), r["method"]]
        np.testing.assert_allclose([r["mean"], r["p99"]], [c.mean_depth, c.p99_depth], rtol=2e-12)
        assert r["median"] <= r["p99"]
        assert r["p99_at_limit"] == (r["p99"] == r["iteration_limit"])
        assert r["p99"] <= r["iteration_limit"]
    timing=pd.bb_timing()
    assert {r["method"] for r in data3["e"]} == {"TEMPO-BP","Relay-BP-1","BP+OSD+CS-10"}
    for r in data3["e"]:
        t=timing[r["code"],r["method"]]
        assert t.is_latency and r["shots"]==t.shots
        np.testing.assert_allclose([r["mean_seconds"],r["mean_ms"]],
                                   [t.mean_seconds,t.mean_seconds*1000],rtol=2e-12)
    curves = data4["fig4_a_survival"]
    for series in {r["series"] for r in curves}:
        rr = [r for r in curves if r["series"] == series]
        assert np.all(np.diff([r["survival"] for r in rr]) <= 0)
        assert all(r["survival"] == r["not_converged"] / r["samples"] for r in rr)
    assert len({r["series"] for r in curves}) == 13
    # Independently recover the twelve selected median-order statistics.
    with np.load(ROOT/"research/mechanism/out/escape_bb144_N40000_H400_R128.npz") as z:
        hard=np.flatnonzero(z["it0"]>100)
        order=np.argsort(np.median(z["T"][hard],axis=1),kind="stable")
        ranks=np.rint(np.linspace(.05,.95,12)*(len(hard)-1)).astype(int)
        expected_ids=set(z["sel"][hard[order[ranks]]].tolist())
        actual_ids={r["syndrome_id"] for r in curves if r["syndrome_id"]>=0}
        assert actual_ids==expected_ids
    for r in data4["fig4_b_width"]:
        assert r["rate"] == r["failures"] / r["shots"]
        assert math.isclose(r["plotted_members"] - r["members"],
                            -.12 if r["arm"] == "replicas" else .12, abs_tol=1e-12)
        np.testing.assert_allclose([r["ci_low"], r["ci_high"]], pd.clopper_pearson(r["failures"], r["shots"]), rtol=2e-12)


def check_transfer_timing(data5):
    """Check all four isolated timing pairs directly against paperdata."""
    rows = data5['fig5_e']
    expected = {(c, m) for c in pd.TRANSFER_CODES for m in ('Relay-BP-5', 'TEMPO-BP')}
    assert {(r['code'], r['method']) for r in rows} == expected and len(rows) == len(expected)
    for code in pd.TRANSFER_CODES:
        timings = pd.timing(code)
        centre = sorted({p for p, _ in pd.transfer_accuracy(code)})[1]
        ratio = timings['Relay-BP-5'].mean_seconds / timings['TEMPO-BP'].mean_seconds
        for r in (r for r in rows if r['code'] == code):
            assert r['p'] == centre
            np.testing.assert_allclose(r['relay_to_tempo_ratio'], ratio, rtol=2e-12)
            expected_label = f'{ratio:.0f}×' if ratio >= 9.95 else f'{ratio:.1f}×'
            assert r['ratio_label'] == expected_label
            t = timings[r['method']]
            assert t.is_latency and r['shots'] == t.shots
            assert r['scope'] == t.scope and r['source'] == t.source
            np.testing.assert_allclose(r['mean_seconds'], t.mean_seconds, rtol=2e-12)


V3_SIZES = {"main_fig2": (183, 112), "main_fig3": (183, 112), "main_fig4": (183, 98),
            "main_fig5": (183, 118), "figS6": (89, 60), "figS7": (89, 60)}


def check_v3():
    """v3 main figures 2-5 and S6/S7: exported tables equal a fresh reconstruction; PDFs/PNGs checked."""
    import mainfig_common as mc
    out = dict(csv=[], artifacts=[])
    for stem in ("main_fig2", "main_fig3", "main_fig4", "main_fig5", "figS6", "figS7"):
        module = importlib.import_module(stem)
        data = module.compute_data()
        for key, rows in data.items():
            if key.startswith("_"):
                continue
            name = (f"{stem}_{key.split('_')[-1]}" if stem == "main_fig4" else f"{stem}_{key}") + ".csv"
            out["csv"].append(compare_rows(mc.DATA / name, rows))
        if stem in ("main_fig2", "main_fig3", "main_fig4"):
            out[f"{stem}_independent_api_points"] = check_accuracy_rows(
                {k: [r for r in v if r.get("method") != "BP+OSD+CS-10"] for k, v in data.items()})
        if stem == "main_fig4":
            osd = [r for r in data["fig5_e"] if r["method"] == "BP+OSD+CS-10"]
            seconds = [float(r["seconds"]) for r in mc.read_csv("fig5_e_osd_shots.csv")]
            assert len(osd) == 1 and osd[0]["shots"] == len(seconds) == 20
            assert math.isclose(osd[0]["mean_seconds"], float(np.mean(seconds)), rel_tol=1e-13)
        out["artifacts"].append(check_artifact(stem, *V3_SIZES[stem]))
    return out


def check_artifact(stem, width=183, height=None):
    pdf = MANUSCRIPT / "figures" / (stem + ".pdf")
    with pymupdf.open(pdf) as doc:
        assert len(doc) == 1
        page = doc[0]
        width_mm = page.rect.width * 25.4 / 72
        height_mm = page.rect.height * 25.4 / 72
        assert abs(width_mm - width) < .001, (stem, width_mm)
        target_height = height if height is not None else {"fig1":62,"fig2":105,"fig3":58,"fig4":108,"fig5":100,
                       "fig5_without_f":100,"figS1":110,"figS2":78,"figS3":74,"figS4":132}[stem]
        assert abs(height_mm-target_height)<.001,(stem,height_mm)
        assert not page.get_images(), f"Raster image in vector figure: {stem}"
        fonts = {f[0]: doc.extract_font(f[0]) for f in page.get_fonts(full=True)}
        assert fonts and all(item[3] for item in fonts.values()), f"Unembedded font: {stem}"
        sizes = [span["size"] for block in page.get_text("dict")["blocks"] if "lines" in block
                 for line in block["lines"] for span in line["spans"]]
        glyph_floor = 5 if stem == "fig2" else 5.7 if stem == "figS2" else 6
        assert min(sizes) >= glyph_floor - .001, (stem, min(sizes))
        for block in page.get_text("dict")["blocks"]:
            if "lines" not in block:
                continue
            for line in block["lines"]:
                for span in line["spans"]:
                    assert page.rect.contains(pymupdf.Rect(span["bbox"])), (stem, span["text"])
    with Image.open(pdf.with_suffix(".png")) as im:
        dpi = im.info.get("dpi")
        assert dpi and all(abs(x - 300) < .01 for x in dpi), (stem, dpi)
        assert abs(im.width - width / 25.4 * 300) < 1
        pixels = im.size
    return dict(file=str(pdf.relative_to(ROOT)), width_mm=width_mm, height_mm=height_mm,pixels=pixels,
                min_glyph_pt=min(sizes), all_fonts_embedded=True, vector_only=True)


def main():
    report = dict(csv=[], artifacts=[])
    report["source_sha256"] = {
        str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in [ROOT / "manuscript/data/paperdata.py", *[ROOT / "manuscript/figscripts" / name
                     for name in ("style.py", "extra_loaders.py", "fig1.py", "fig2.py", "fig3.py", "fig4.py", "fig5.py", "figS1.py", "figS2.py", "figS3.py", "figS4.py", "si_common.py", "table1.py", "table_dem_audit.py", "check_figures.py",
                                  "mainfig_common.py", "main_fig2.py", "main_fig3.py", "main_fig4.py", "main_fig5.py", "figS6.py", "figS7.py")]]
    }
    datasets = {}
    # The API self-test checks committed tables and statistical transformations,
    # and never runs a decoder or rewrites numbers.md.
    pd.self_test(verbose=False)
    for number in (3, 4, 5):
        module = importlib.import_module(f"fig{number}")
        tables = module.compute_data()
        datasets[number] = tables
        for key, rows in tables.items():
            stem = key if key.startswith(f"fig{number}_") else f"fig{number}_{key}"
            report["csv"].append(compare_rows(ROOT / "manuscript/figures/data" / (stem + ".csv"), rows))
        report[f"fig{number}_independent_api_points"] = check_accuracy_rows(tables)
    check_empirical(datasets[3], datasets[4])
    check_transfer_timing(datasets[5])
    for number in (1, 2):
        module = importlib.import_module(f"fig{number}")
        report[f"fig{number}_source_checks"] = module.check_data()
    import figS1, figS2, figS4
    supplements = {"figS1": figS1.compute(), "figS2": figS2.compute()[0], "figS4": figS4.compute()}
    for name, rows in supplements.items():
        report["csv"].append(compare_rows(ROOT / f"manuscript/figures/data/{name}_data.csv", rows))
        for r in rows:
            lo, hi = pd.clopper_pearson(int(r["failures"]), int(r["shots"]))
            if name == "figS4":
                c = pd.bb_accuracy()["BB72", pd.pkey(r["p"]), r["method"]]
                assert (r["failures"], r["shots"]) == (c.failures, c.shots)
                lo, hi = (float(pd.per_round(v, c.rounds)) for v in (lo, hi))
                assert r["mean_depth"] == c.mean_depth and r["p99_depth"] == c.p99_depth
            else:
                assert math.isclose(r["failure_rate"], r["failures"] / r["shots"], rel_tol=1e-12)
            np.testing.assert_allclose([r["ci_low"], r["ci_high"]], [lo, hi], rtol=2e-12)
    report["S1_grids"] = {code: dict(present=rr[0]["grid_present"], planned=rr[0]["grid_expected"],
                                    missing=rr[0]["grid_missing"])
        for code in figS1.sc.CODE_ORDER
        if (rr := [r for r in supplements["figS1"] if r["code"] == code])}
    import figS3
    s3_rows, s3_stats, _, mean_time, _, _ = figS3.compute()
    s3_histogram = figS3.histogram_data(mean_time)
    for key, rows in (("data", s3_rows), ("stats", s3_stats), ("histogram", s3_histogram)):
        report["csv"].append(compare_rows(ROOT / f"manuscript/figures/data/figS3_{key}.csv", rows))
    assert sum(r["count"] for r in s3_histogram) == len(s3_rows)
    for r in s3_rows:
        assert r["mean_convergence_time"] == 1 / r["lambda_full"]
    import table1
    table_rows = table1.compute_data()
    report["csv"].append(compare_rows(ROOT / "manuscript/tables/table1_data.csv", table_rows))
    assert (table1.OUT / "table1.tex").read_text() == table1.make_tex(table_rows)
    assert (table1.OUT / "table1.md").read_text() == table1.make_markdown(table_rows)
    import table_dem_audit
    report["table1_dem"] = table_dem_audit.check_provenance()
    for stem in ("fig1", "fig2", "fig3", "fig4", "fig5", "fig5_without_f", "figS1", "figS2", "figS3", "figS4"):
        report["artifacts"].append(check_artifact(stem))
    v3 = check_v3()
    report["csv"].extend(v3.pop("csv"))
    report["artifacts"].extend(v3.pop("artifacts"))
    report["v3"] = v3
    report["status"] = "PASS"
    report["scope"] = "S2d: Fig. 1-5, S1-S4 and Table 1, plus v3 main_fig2-5, S6, S7; source reconstruction and PDF/PNG checks, no decoder runs"
    path = ROOT / "manuscript/figures/qa/check_figures.json"
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"PASS: {len(report['csv'])} reconstructed CSV tables; {sum(x['rows'] for x in report['csv']):,} rows, plus Fig.1/2 source checks; {len(report['artifacts'])} vector PDF/PNG variants; Table 1.")


def main_v3():
    """Only the v3 figures (``--v3``); writes qa/check_figures_v3.json."""
    report = check_v3()
    report["status"] = "PASS"
    report["scope"] = "manuscript main_fig2-5, S6, S7: exported tables vs fresh reconstruction, API/CP checks, PDF/PNG checks"
    path = MANUSCRIPT / "figures/qa/check_figures_v3.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, default=str) + "\n")
    print(f"PASS (v3): {len(report['csv'])} reconstructed CSV tables; {sum(x['rows'] for x in report['csv']):,} rows; "
          f"{len(report['artifacts'])} vector PDF/PNG variants.")


if __name__ == "__main__":
    main_v3() if "--v3" in sys.argv[1:] else main()
