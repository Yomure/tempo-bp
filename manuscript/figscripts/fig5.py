#!/usr/bin/env python3
"""Fig. 5: transfer across code families, panels a-e; fig5_without_f is a copy.

All measured values are loaded from paperdata or checked archived NPZ data.
Run from any directory with python manuscript/figscripts/fig5.py.
"""
from __future__ import annotations

import csv
from decimal import Decimal, ROUND_HALF_UP
import shutil
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, NullLocator
import numpy as np

HERE = Path(__file__).resolve().parent
MANUSCRIPT = HERE.parent
ROOT = MANUSCRIPT.parent
sys.path.insert(0, str(MANUSCRIPT / 'data'))
import paperdata as pd
import style
from audit_panel_alignment import require_matplotlib_panel_alignment

OUT = MANUSCRIPT / 'figures'
DATA_OUT = OUT / 'data'
QA_OUT = OUT / 'qa'
CODES = ('LP20', 'Kasai-96', 'Coset-128', 'Mitten-540')
METHODS = ('BP', 'Relay-BP-5', 'TEMPO-BP', 'TEMPO ensemble')


def ratio_label(value):
    """Print the requested examples exactly: 118x, 12x, 4.4x, 34x."""
    if value >= 9.95:
        return f'{value:.0f}×'
    return f'{value:.1f}×'


def compute_data():
    """Fresh API-derived arrays, exactly as plotted and exported by this script."""
    tables = {}
    for letter, code in zip('abcd', CODES):
        cells = pd.transfer_accuracy(code)
        rows = []
        p_span_percent = (max(p for p, _ in cells) - min(p for p, _ in cells)) * 100
        for method in METHODS:
            for p in sorted({p for p, m in cells if m == method}):
                c = cells[p, method]
                lo, hi = c.per_round_ci
                # Exact one-sided 95% binomial upper endpoint for zero failures.
                upper95 = float(-np.expm1(np.log(.05) / c.shots)) if c.failures == 0 else 0.
                upper95_per_round = float(pd.per_round(upper95, c.rounds))
                rows.append(dict(panel=letter, code=code, method=method, p=p, p_percent=p*100,
                                 rounds=c.rounds, shots=c.shots, failures=c.failures,
                                 failure_rate=c.rate, rate_per_round=c.per_round,
                                 ci95_low=lo, ci95_high=hi,
                                 upper95_one_sided=upper95,
                                 upper95_one_sided_per_round=upper95_per_round,
                                 plotted_p_percent=p*100 + (.09*p_span_percent if c.failures == 0 else 0),
                                 plotted_rate=upper95_per_round if c.failures == 0 else c.per_round,
                                 upper_limit=int(c.failures == 0), source=c.source))
        tables[f'fig5_{letter}'] = rows
    rows = []
    for code in CODES:
        timing = pd.timing(code)
        centre = sorted({p for p, _ in pd.transfer_accuracy(code)})[1]
        ratio = timing['Relay-BP-5'].mean_seconds / timing['TEMPO-BP'].mean_seconds
        for method in ('Relay-BP-5', 'TEMPO-BP'):
            item = vars(timing[method])
            assert item['is_latency']
            assert item['scope'] in ('single_worker_timing', 'single decoder API')
            assert item['p'] == centre
            rows.append(dict(panel='e', code=code, method=method, p=item['p'],
                             shots=item['shots'], mean_seconds=item['mean_seconds'],
                             relay_to_tempo_ratio=ratio,
                             ratio_label=ratio_label(ratio),
                             scope=item['scope'], source=item['source']))
    assert len(rows) == 2 * len(CODES)
    tables['fig5_e'] = rows
    return tables


def export_data(tables):
    DATA_OUT.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        with (DATA_OUT / f'{name}.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def _decades(ax, axis='y'):
    # Unicode exponent glyphs keep every rendered glyph at the house 6-pt tick size.
    superscript = str.maketrans('-0123456789', '⁻⁰¹²³⁴⁵⁶⁷⁸⁹')
    style.decade_ticks(ax, axis)
    target = ax.yaxis if axis == 'y' else ax.xaxis
    def label(value, _):
        if value <= 0:
            return ''
        power = int(round(np.log10(value)))
        return '10' + str(power).translate(superscript)
    target.set_major_formatter(FuncFormatter(label))
    target.set_minor_locator(NullLocator())


def _transfer_panel(ax, letter, code, rows, limits):
    ax.set_yscale('log')
    ax.set_ylim(*limits)
    _decades(ax)
    xs = sorted({r['p_percent'] for r in rows})
    span = max(xs) - min(xs)
    ax.set_xlim(min(xs)-span*.12, max(xs)+span*.12)
    ax.set_xticks(xs)
    def tick_label(value):
        # Decimal half-up avoids a binary representation turning 0.06875 into 0.0687.
        value = Decimal(str(round(value, 12)))
        return format(value.quantize(Decimal('0.0001'), rounding=ROUND_HALF_UP), '.4f')
    ax.set_xticklabels([tick_label(x) for x in xs])
    for method in METHODS:
        points = [r for r in rows if r['method'] == method]
        x = np.asarray([r['plotted_p_percent'] for r in points])
        y = np.asarray([r['rate_per_round'] for r in points])
        low = np.asarray([r['ci95_low'] for r in points])
        high = np.asarray([r['ci95_high'] for r in points])
        nonzero = y > 0
        line_y = np.where(nonzero, y, np.nan)
        st = style.method_style(method)
        # Concentric observations remain at the true p and rate; the larger circle
        # leaves a visible rim around a coincident ensemble diamond.
        if method == 'TEMPO-BP':
            st['markersize'] = 4.5
        elif method == 'TEMPO ensemble':
            st['markersize'] = 3.1
        if st['marker'] != 'x':
            st.update(markeredgecolor='white', markeredgewidth=.3)
        ax.plot(x, line_y, **st, label=method)
        ax.errorbar(x[nonzero], y[nonzero], yerr=[y[nonzero]-low[nonzero], high[nonzero]-y[nonzero]],
                    fmt='none', color=st['color'], alpha=.6, zorder=st['zorder']-1, elinewidth=.5)
        for index in np.flatnonzero(~nonzero):
            bound = points[index]['plotted_rate']
            # The offset is display-only and is exported alongside the true p.
            ax.annotate('', xy=(x[index], bound/2.5), xytext=(x[index], bound),
                        arrowprops=dict(arrowstyle='-|>', color=st['color'], lw=.8, mutation_scale=8,
                                        shrinkA=0, shrinkB=0), zorder=12)
            ax.plot(x[index], bound, marker='_', markersize=5, color=st['color'],
                    markeredgewidth=.8, linestyle='none', zorder=12)
            ax.annotate(f"0/{points[index]['shots']:,}", (x[index], bound/2.5),
                        xytext=(4, -3), textcoords='offset points', color=st['color'],
                        fontsize=style.TICK_PT, ha='left', va='top')
    params = pd.CODES[code].params.replace('<=', '≤')
    ax.set_title(f'{code}  {params}', loc='center', pad=5)
    ax.set_xlabel('Physical error rate, $p$ (%)')
    ax.set_ylabel('Logical failure rate per round')
    style.panel_letter(ax, letter, dx=-.15, dy=1.04)


def _cost_panel(ax, rows):
    """Horizontal dot plot of the two isolated single-core API timings."""
    ax.set_title('Centre noise point', pad=5)
    means = np.asarray([r['mean_seconds'] for r in rows])
    assert np.all(np.isfinite(means)) and np.all(means > 0)
    lower = 10 ** np.floor(np.log10(means.min() * .7))
    upper = 10 ** np.ceil(np.log10(means.max() * 1.4))
    ax.set_xscale('log')
    ax.set_xlim(lower, upper)
    for pos, code in enumerate(CODES):
        relay = next(r for r in rows if r['code'] == code and r['method'] == 'Relay-BP-5')
        tempo = next(r for r in rows if r['code'] == code and r['method'] == 'TEMPO-BP')
        ax.plot([tempo['mean_seconds'], relay['mean_seconds']], [pos, pos],
                color=style.GREY_MID, lw=.5, zorder=1)
        for row, color in ((relay, style.RELAY), (tempo, style.ACCENT)):
            marker = 's' if row['method'] == 'Relay-BP-5' else 'o'
            ax.plot(row['mean_seconds'], pos, marker=marker, color=color,
                    ms=3.7, mec=color, mfc=color, zorder=4)
        ratio = relay['relay_to_tempo_ratio']
        label = ratio_label(ratio)
        assert label == relay['ratio_label'] == tempo['ratio_label']
        ax.text(np.sqrt(tempo['mean_seconds'] * relay['mean_seconds']), pos + .23,
                label, ha='center', va='top', fontsize=style.LABEL_PT,
                color=style.GREY_DARK)
    ax.set_yticks(range(len(CODES)), list(CODES), fontsize=style.LABEL_PT)
    for label in ax.get_xticklabels():
        label.set_linespacing(1.5)
    for label in ax.get_yticklabels():
        label.set_linespacing(1.5)
    ax.set_ylim(len(CODES) - .25, -.5)
    ax.set_xlabel('Mean time per shot (s)')
    _decades(ax, 'x')
    style.panel_letter(ax, 'e', dx=-.06, dy=1.04)


def render(tables):
    style.apply()
    fig = plt.figure(figsize=(style.W2, 100*style.MM))
    grid = fig.add_gridspec(2, 3, left=.073, right=.988, top=.91, bottom=.085,
                           wspace=.36, hspace=.36)
    axes = [fig.add_subplot(grid[0, i]) for i in range(3)]
    axes.append(fig.add_subplot(grid[1, 0]))
    # Common integer-decade span, centred on the full CI envelope, retains all intervals.
    accuracy_rows = [r for letter in 'abcd' for r in tables[f'fig5_{letter}']]
    low = min(r['ci95_low'] for r in accuracy_rows if r['ci95_low'] > 0)
    high = max(r['ci95_high'] for r in accuracy_rows)
    decades = np.ceil(np.log10(high / low))
    centre = np.sqrt(low * high)
    limits = (centre / 10**(decades/2), centre * 10**(decades/2))
    assert limits[0] < low and limits[1] > high
    for ax, letter, code in zip(axes, 'abcd', CODES):
        _transfer_panel(ax, letter, code, tables[f'fig5_{letter}'], limits)
    cost_ax = fig.add_subplot(grid[1, 1:])
    _cost_panel(cost_ax, tables['fig5_e'])
    axes.append(cost_ax)
    handles = [Line2D([], [], **style.method_style(method), label=method,
                      markersize=4.5 if method == 'TEMPO-BP' else 3.1 if method == 'TEMPO ensemble' else 3.5)
               for method in METHODS]
    fig.legend(handles=handles, loc='upper left', bbox_to_anchor=(grid.left, .989), ncol=len(handles),
               handletextpad=.5, columnspacing=1.3, borderaxespad=0, borderpad=0)
    QA_OUT.mkdir(parents=True, exist_ok=True)
    require_matplotlib_panel_alignment(fig, axes=axes, panel_ids=list('abcde'),
        json_out=QA_OUT / 'fig5_alignment.json',
        overlay_svg=QA_OUT / 'fig5_alignment.svg', strict=True)
    style.save(fig, str(OUT / 'fig5'))
    # Compatibility copy only; the with-f variant is no longer produced.
    shutil.copyfile(OUT / 'fig5.pdf', OUT / 'fig5_without_f.pdf')
    shutil.copyfile(OUT / 'fig5.png', OUT / 'fig5_without_f.png')


def main():
    tables = compute_data()
    export_data(tables)
    render(tables)
    print('Wrote Fig. 5 (a-e) and the compatibility copy fig5_without_f.')


if __name__ == '__main__':
    main()
