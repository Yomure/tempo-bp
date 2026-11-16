"""Fig. 3 — single-path BB accuracy, convergence and latency.

Standalone: python manuscript/figscripts/fig3.py
All measurements come from paperdata, or checksummed saved-return supplements.
``compute_data()`` returns the precise tables consumed by ``draw()`` and exported
as figures/data/fig3_*.csv; the external checker can recompute them independently.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, NullLocator
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent/'data'))
import paperdata as pd
import style
from extra_loaders import bb_single_path_raw, bb_single_path_caps

FIGURES = HERE.parent/'figures'
METHODS = ('TEMPO-BP','Relay-BP-1','BP+OSD+CS-10','Mem-BP','BP')
GROSS = 'BB144'


def compute_data():
    """Return {panel: list[dict]} of all plotted accuracy, depth and timing data."""
    data = {}
    accuracy = pd.bb_accuracy()
    for panel, code in (('a',GROSS),('b','BB72')):
        rows=[]
        for method in METHODS:
            for p in pd.BB_P:
                c=accuracy[code,p,method]
                lo,hi=c.per_round_ci
                rows.append(dict(code=code,p=p,x_percent=p*100,method=method,shots=c.shots,
                                 failures=c.failures,rounds=c.rounds,rate=c.per_round,low=lo,high=hi,
                                 y_plot=hi if c.failures==0 else c.per_round,cohort=c.cohort,source=c.source))
        data[panel]=rows
    raw=bb_single_path_raw(GROSS)
    centre=pd.BB_P[len(pd.BB_P)//2]
    rows=[]
    for method in ('BP','Relay-BP-1','TEMPO-BP'):
        a=raw[centre,method]
        it=a['iterations']; valid=a['valid']; n=len(it)
        # Exact empirical step locations; retain all converged shots regardless of logical class.
        budgets=np.unique(np.r_[1,it[valid & (it>=1)],it.max()]).astype(int)
        sorted_valid=np.sort(it[valid])
        counts=n-np.searchsorted(sorted_valid,budgets,side='right')
        for b,k in zip(budgets,counts):
            lo,hi=pd.clopper_pearson(int(k),n)
            rows.append(dict(code=GROSS,p=centre,method=method,budget=int(b),unconverged=int(k),shots=n,
                             fraction=k/n,low=lo,high=hi,cohort=a['cohort'],source=a['source']))
    data['c']=rows
    rows=[]
    caps=bb_single_path_caps()
    for method in ('TEMPO-BP','Relay-BP-1'):
        cap,cap_source=caps[method]
        for p in pd.BB_P:
            a=raw[p,method]; it=a['iterations']; c=accuracy[GROSS,p,method]
            assert it.max()<=cap
            p99=float(np.quantile(it,.99))
            rows.append(dict(code=GROSS,p=p,x_percent=p*100,method=method,
                             shots=len(it),mean=float(it.mean()),median=float(np.quantile(it,.5)),
                             p99=p99,iteration_limit=cap,p99_at_limit=bool(p99==cap),
                             limit_source=cap_source,
                             cohort=c.cohort,source=a['source']))
    data['d']=rows
    data['e']=[]
    for method in ('TEMPO-BP','Relay-BP-1','BP+OSD+CS-10'):
        t=pd.bb_timing()[GROSS,method]
        assert t.is_latency and t.p==centre
        data['e'].append(dict(code=GROSS,p=t.p,method=method,shots=t.shots,
                                     mean_seconds=t.mean_seconds,mean_ms=t.mean_seconds*1000,
                                     scope=t.scope,note=t.note,source=t.source))
    return data


def _log_axis(ax, which='y'):
    style.decade_ticks(ax,which)
    superscript=str.maketrans('-0123456789','⁻⁰¹²³⁴⁵⁶⁷⁸⁹')
    fmt=FuncFormatter(lambda v,pos: '10'+str(int(round(np.log10(v)))).translate(superscript) if v>0 else '')
    axis=(ax.yaxis if which=='y' else ax.xaxis)
    axis.set_major_formatter(fmt)
    axis.set_minor_locator(NullLocator())


def _accuracy(ax, rows):
    for method in reversed(METHODS):
        r=[x for x in rows if x['method']==method]
        p=np.array([x['x_percent'] for x in r]); y=np.array([x['y_plot'] for x in r])
        lo=np.array([x['low'] for x in r]); hi=np.array([x['high'] for x in r])
        zeros=np.array([x['failures']==0 for x in r])
        kw=style.method_style(method)
        # White edges separate the filled markers in the closely grouped panel b.
        if kw['marker']!='x': kw.update(markeredgecolor='white',markeredgewidth=.3)
        ax.plot(p,y,**kw)
        ax.errorbar(p,y,yerr=np.array([y-lo,hi-y]),fmt='none',color=kw['color'],
                    alpha=.6,elinewidth=.5,zorder=kw['zorder']-.1)
        for x,h in zip(p[zeros],hi[zeros]):
            ax.annotate('',(x,h*.57),(x,h),arrowprops=dict(arrowstyle='-|>',color=kw['color'],lw=.65),zorder=8)
    ax.set_yscale('log');_log_axis(ax)
    ax.set_xticks([p*100 for p in pd.BB_P])
    ax.set_xlim(min(pd.BB_P)*100-.025,max(pd.BB_P)*100+.025)
    ax.set_xlabel('Physical error rate, $p$ (%)')
    ax.set_ylabel('Logical failure rate per round')
    lows=[x['low'] for x in rows if x['low']>0]; highs=[x['high'] for x in rows]
    ax.set_ylim(10**np.floor(np.log10(min(lows))),10**np.ceil(np.log10(max(highs))))


def draw(data, pass_name=None):
    style.apply()
    fig,axes=plt.subplots(1,5,figsize=(style.W2,58*style.MM),
                          gridspec_kw=dict(width_ratios=[1,1,1,1,.85]))
    fig.subplots_adjust(left=.066,right=.987,bottom=.15,top=.85,wspace=.46)
    for ax,letter in zip(axes,'abcde'):
        style.panel_letter(ax,letter,dx=-.06,dy=1.035)
    _accuracy(axes[0],data['a']);_accuracy(axes[1],data['b'])
    common_ylim=(min(axes[0].get_ylim()[0],axes[1].get_ylim()[0]),
                 max(axes[0].get_ylim()[1],axes[1].get_ylim()[1]))
    axes[0].set_ylim(common_ylim);axes[1].set_ylim(common_ylim)
    axes[0].set_title('gross '+pd.CODES[GROSS].params,pad=6)
    axes[1].set_title(pd.CODES['BB72'].params,pad=6)
    centre=data['c'][0]['p']
    axes[2].set_title('gross, $p$ = '+pd.pct(centre),pad=6)
    for method in ('BP','Relay-BP-1','TEMPO-BP'):
        r=[x for x in data['c'] if x['method']==method]
        b=np.array([x['budget'] for x in r]); y=np.array([x['fraction'] for x in r])
        lo=np.array([x['low'] for x in r]);hi=np.array([x['high'] for x in r])
        kw=style.method_style(method)
        mark=np.unique(np.round(np.geomspace(1,len(r),7)-1).astype(int))
        axes[2].step(b,y,where='post',**kw,markevery=mark)
        axes[2].fill_between(b,lo,hi,step='post',color=kw['color'],alpha=.12,lw=0)
    axes[2].set_xscale('log');axes[2].set_yscale('log');_log_axis(axes[2],'x');_log_axis(axes[2])
    axes[2].set_xlim(1,max(r['budget'] for r in data['c'])*1.1)
    axes[2].set_ylim(10**np.floor(np.log10(min(r['low'] for r in data['c'] if r['low']>0))),1.1)
    axes[2].set_xlabel('Iteration budget')
    axes[2].set_ylabel('Fraction of shots not yet converged')
    ax=axes[3]
    ax.set_title('gross',pad=6)
    for method in ('TEMPO-BP','Relay-BP-1'):
        r=[x for x in data['d'] if x['method']==method]
        x=np.array([q['x_percent'] for q in r]);mean=np.array([q['mean'] for q in r])
        p99=np.array([q['p99'] for q in r])
        kw=style.method_style(method)
        ax.plot(x,mean,**{**kw,'linestyle':'-'})
        ax.plot(x,p99,color=kw['color'],linestyle='--',lw=.5,zorder=kw['zorder'])
        capped=[q for q in r if q['p99_at_limit']]
        if capped:
            end=capped[-1]
            ax.plot([q['x_percent'] for q in capped],[q['p99'] for q in capped],
                    marker='_',markersize=5,markeredgewidth=.7,color=kw['color'],linestyle='none')
            ax.text(.03,end['p99'],f"{end['iteration_limit']:,} cap",
                    transform=ax.get_yaxis_transform(),ha='left',va='center',
                    fontsize=style.TICK_PT,color=kw['color'])
    ax.set_yscale('log');_log_axis(ax)
    ax.set_xlabel('Physical error rate, $p$ (%)');ax.set_ylabel('Iterations')
    ax.set_xlim(axes[0].get_xlim());ax.set_xticks([p*100 for p in pd.BB_P])
    ax.set_ylim(min(r['mean'] for r in data['d'])*.55,max(r['p99'] for r in data['d'])*5)
    ax.legend(handles=[Line2D([],[],color=style.GREY_DARK,ls='-',label='mean'),
                       Line2D([],[],color=style.GREY_DARK,ls='--',lw=.5,label='99th percentile')],
              loc='upper left',bbox_to_anchor=(.0,.99),borderpad=0,handlelength=1.3,handletextpad=.4,labelspacing=.15)
    # Reserve the left side of the narrow timing panel for decoder tick labels.
    timing_ax=axes[4]
    box=timing_ax.get_position()
    timing_ax.set_position([box.x0+.035,box.y0,box.width-.035,box.height])
    next(t for t in timing_ax.texts if t.get_text()=='e').set_x(-.95)
    for i,r in enumerate(data['e']):
        kw=style.method_style(r['method'])
        timing_ax.barh(i,r['mean_ms'],color=kw['color'],height=.35,lw=0)
        timing_ax.annotate(f"{r['mean_ms']:.3g}",(r['mean_ms'],i),xytext=(0,8),
                           textcoords='offset points',ha='right',va='bottom',fontsize=style.TICK_PT)
    timing_ax.set_yticks(range(len(data['e'])),[r['method'] for r in data['e']],fontsize=6)
    timing_ax.tick_params(axis='y',length=0,pad=3)
    timing_ax.set_xlabel('Time per shot (ms)',loc='right')
    timing_ax.set_title('gross, $p$ = '+pd.pct(centre),pad=6,loc='right')
    timing_ax.set_xlim(0,max(r['mean_ms'] for r in data['e'])*1.1)
    timing_ax.set_ylim(len(data['e'])-.55,-.45)
    timing_ax.set_xticks(np.arange(0, max(r['mean_ms'] for r in data['e']),20))
    timing_ax.spines['left'].set_visible(False)
    handles=[Line2D([],[],label=m,**style.method_style(m)) for m in METHODS]
    fig.legend(handles=handles,ncol=len(METHODS),loc='upper left',bbox_to_anchor=(.066,.995),
               borderaxespad=0,borderpad=0,columnspacing=1.7,handletextpad=.5)
    fig.canvas.draw()
    from audit_panel_alignment import require_matplotlib_panel_alignment
    FIGURES.mkdir(parents=True,exist_ok=True)
    qa=FIGURES/'qa'/'s2d';qa.mkdir(parents=True,exist_ok=True)
    require_matplotlib_panel_alignment(fig,axes=list(axes),panel_ids=list('abcde'),row_groups=[list('abcde')],
        exemptions=[dict(panels=['e'],checks=['panel-width','horizontal-gutter'],reason='Narrow timing panel reserves space for the requested 6 pt decoder y tick labels')],
        require_panel_labels=True,json_out=qa/'fig3_alignment.json')
    if pass_name:
        fig.savefig(qa/f'fig3_{pass_name}.pdf');fig.savefig(qa/f'fig3_{pass_name}.png',dpi=300)
    style.save(fig,str(FIGURES/'fig3'))


def export_data(data):
    out=FIGURES/'data';out.mkdir(parents=True,exist_ok=True)
    for panel,rows in data.items():
        with (out/f'fig3_{panel}.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--qa-pass')
    args=ap.parse_args()
    data=compute_data();export_data(data);draw(data,args.qa_pass)
    print('Fig. 3:',', '.join(f'{k}={len(v)} rows' for k,v in data.items()))


if __name__=='__main__':
    main()
