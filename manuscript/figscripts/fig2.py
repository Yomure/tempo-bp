#!/usr/bin/env python3
"""Fig. 2: the fixed-field trade-off and one-step look-ahead feedback.

Only frozen source CSVs are read. To refresh them, run the two extract_fig2_*.py
scripts explicitly; rendering never samples or decodes a syndrome.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import beta
from matplotlib.text import OffsetFrom
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
import style
from fig1 import tradeoff

ROOT=Path(__file__).resolve().parents[2]
FIG=ROOT/'manuscript/figures'
DATA=FIG/'data'
QA=FIG/'qa/s2d'
SKILL=Path(os.environ.get('NATURE_FIGURE_SCRIPTS', Path(__file__).resolve().parent))
from audit_panel_alignment import require_matplotlib_panel_alignment

ARMS=['tempo','no_residual_gate','nonnegative','bp','static','blind_decay','always_upper','always_lower']
LABELS=['TEMPO-BP','no residual gate','non-negative range','BP','controller off','blind decay','always hold','always brake']
LABELS_BY_ARM=dict(zip(ARMS,LABELS))
LOOKAHEAD_SUMMARY=ROOT/'research/lookahead_ablation/results/summary.csv'
LOOKAHEAD_LABELS={'current_field':'present field','stale_field':'older field'}
CODE_ALIASES={'gross':'gross','bb144':'gross','[[144,12,12]]':'gross','bb72':'bb72','[[72,12,6]]':'bb72','coset128':'coset128','coset-128':'coset128','coset_128':'coset128'}

def rows(name):
    return list(csv.DictReader((DATA/name).open()))

def num(row,key):
    return float(row[key])

def powers(x,pos):
    e=int(round(np.log10(x)))
    return '10'+str(e).translate(str.maketrans('-0123456789','⁻⁰¹²³⁴⁵⁶⁷⁸⁹'))

def letter(ax,s):
    ax.annotate(s,xy=(0,1),xycoords='axes fraction',xytext=(-2,4),
                textcoords='offset points',fontsize=style.PANEL_PT,
                fontweight='bold',ha='right',va='bottom',annotation_clip=False)

def code_tag(ax):
    provenance=json.loads((DATA/'fig2_trajectory_provenance.json').read_text())
    ax.text(.02,1.02,f'gross, p = {100*provenance["physical_error_rate"]:.1f}%',
            transform=ax.transAxes,fontsize=style.TICK_PT,va='bottom')


def speed_failure(ax):
    """Relocated Fig. 1d, with an independent labelled failure-rate axis."""
    tradeoff(ax,rows('fig2_tradeoff.csv'))
    ax.text(75,.047,'uniform',fontsize=6,color=style.GREY_DARK)
    ax.set_ylabel('Logical failure rate per shot')
    zero=next(r for r in rows('fig2_tradeoff.csv') if r['experiment']=='uniform' and r['gamma'] and num(r,'gamma')==0)
    ax.annotate('γ = 0 (plain BP)',xy=(num(zero,'iter_median'),num(zero,'failure_rate')),
        xytext=(23,.027),fontsize=style.TICK_PT,color=style.GREY_DARK,
        arrowprops=dict(arrowstyle='-',lw=.4,color=style.GREY_MID))
    code_tag(ax)
    ax.tick_params(axis='y',labelleft=True)
    ax.yaxis.set_major_formatter(FuncFormatter(powers))
    letter(ax,'a')

def action_label(ax,x,y,prefix,suffix):
    # A vector arrow keeps Helvetica text intact; its Unicode glyph is absent.
    label=ax.text(x,y,prefix,color=style.GREY_DARK,fontsize=6)
    anchor=OffsetFrom(label,(1,0),'points')
    ax.annotate('',xy=(10,2.2),xycoords=anchor,xytext=(2,2.2),textcoords=anchor,
                arrowprops=dict(arrowstyle='->',lw=.5,color=style.GREY_MID,shrinkA=0,shrinkB=0,mutation_scale=5))
    ax.annotate(suffix,xy=(13,0),xycoords=anchor,fontsize=6,color=style.GREY_DARK,va='bottom')

def response(ax):
    data=rows('fig2_response_parameters.csv')
    lo=num(data[0],'gamma_min'); hi=num(data[0],'gamma_max'); zeta=num(data[0],'zeta')
    ax.axhspan(-zeta,zeta,color=style.GREY_FILL,zorder=0)
    line_rows=rows('fig2_response_lines.csv')
    for index,r in enumerate(data,1):
        intercept=num(r,'intercept'); slope=num(r,'slope')
        old=num(r,'gamma_old'); new=num(r,'gamma_chosen_actual'); raw=num(r,'raw_target_gamma')
        marker='o' if r['role']=='lower' else 's'
        rr=[v for v in line_rows if v['role']==r['role']]
        ax.plot([num(v,'gamma') for v in rr],[num(v,'R_next') for v in rr],color=style.GREY_DARK,ls='-',lw=1)
        target=intercept+slope*raw
        ax.plot([raw,raw],[-1.9,target],color=style.GREY_FILL,lw=.5,zorder=1)
        ax.plot(raw,target,marker='x',color=style.GREY_DARK,ms=3.5,ls='none',zorder=4)
        ax.annotate(f'γ{str(index).translate(str.maketrans("12","₁₂"))}*',(raw,target),xytext=(0,9),textcoords='offset points',color=style.GREY_MID,fontsize=6,ha='left' if raw<lo else 'right')
        ax.plot(old,intercept+slope*old,marker=marker,mfc=style.GREY_DARK,mec='white',mew=.35,ms=4.2,ls='none',zorder=4)
        ax.annotate('',xy=(new,intercept+slope*new),xytext=(old,intercept+slope*old),arrowprops=dict(arrowstyle='->',color=style.ACCENT,lw=1,shrinkA=0,shrinkB=0,mutation_scale=6),zorder=5)
        ax.plot(new,intercept+slope*new,marker=marker,color=style.ACCENT,mec='white',mew=.35,ms=3.5,ls='none',zorder=6)
    ax.text(.12,1.60,'brake',color=style.ACCENT,fontsize=style.TICK_PT)
    ax.text(.65,-1.08,'hold',color=style.ACCENT,fontsize=style.TICK_PT)
    ax.text(.54,.14,'target',color=style.GREY_MID,fontsize=6)
    trans=ax.get_xaxis_transform()
    ax.plot([lo,hi],[0,0],color=style.GREY_DARK,lw=3,transform=trans,clip_on=False,solid_capstyle='butt')
    ax.text((lo+hi)/2,.04,'Γ',ha='center',va='bottom',transform=trans,fontsize=style.TICK_PT)
    ax.set(xlim=(-.5,1.25),ylim=(-1.9,4.6),xlabel='Memory strength, γ',ylabel='Next belief (LLR)')
    ax.text(.03,.95,'Current beliefs > 0',transform=ax.transAxes,fontsize=style.TICK_PT,va='top')
    for xx,marker,text in [(.05,'o','variable 1'),(.52,'s','variable 2')]:
        ax.plot(xx,.82,marker=marker,color=style.GREY_DARK,ms=3,transform=ax.transAxes,ls='none')
        ax.text(xx+.055,.82,text,transform=ax.transAxes,fontsize=style.TICK_PT,va='center')
    ax.text(.03,.72,'grey: previous; red: applied',transform=ax.transAxes,fontsize=style.TICK_PT)
    code_tag(ax)
    ax.set_xticks([lo,hi],['',''])
    for value,suffix in [(lo,'min'),(hi,'max')]:
        ax.annotate(r'$\gamma_{\mathrm{'+suffix+r'}}$',(value,0),xycoords=trans,
            xytext=(0,-6),textcoords='offset points',ha='center',va='top',fontsize=7.5)
    ax.xaxis.labelpad=13
    ax.set_yticks([0,1,2])
    letter(ax,'b')

def trajectory_display_data():
    """The actual drawn coordinates, including the interpolated display exit."""
    raw=rows('fig2_trajectories.csv')
    plotted=[]
    ymax=1e6
    for mode in ('BP','uniform_positive','uniform_negative','TEMPO-BP'):
        rr=[r for r in raw if r['mode']==mode]
        for i,r in enumerate(rr):
            x,y=num(r,'iteration'),num(r,'median_abs_R')
            if mode=='uniform_positive' and y>ymax:
                before=rr[i-1]
                y0=num(before,'median_abs_R');x0=num(before,'iteration')
                assert i>0 and y0<=ymax<y
                crossing=x0+(np.log10(ymax)-np.log10(y0))/(np.log10(y)-np.log10(y0))*(x-x0)
                plotted.append(dict(mode=mode,iteration=crossing,median_abs_R=ymax,interpolated_exit=True))
                break
            plotted.append(dict(mode=mode,iteration=x,median_abs_R=y,interpolated_exit=False))
    return plotted


def trajectory(ax):
    data=rows('fig2_trajectory_display.csv')
    styles={'BP':(style.GREY_DARK,'-','x'),'uniform_positive':(style.GREY_DARK,'--','^'),'uniform_negative':(style.GREY_DARK,':','v'),'TEMPO-BP':(style.ACCENT,'-','o')}
    ends={}
    for mode,(c,ls,m) in styles.items():
        rr=[r for r in data if r['mode']==mode]
        x=np.array([num(r,'iteration') for r in rr]); y=np.array([num(r,'median_abs_R') for r in rr])
        assert np.all(np.isfinite(y)) and np.all(y>0), 'Log amplitude requires finite positive observations'
        ax.plot(x,y,color=c,ls=ls,lw=1)
        ends[mode]=(x[-1],y[-1])
        if mode=='TEMPO-BP':
            ax.plot(x[-1],y[-1],marker=m,color=c,ms=3.5,zorder=5)
        if mode=='uniform_positive':
            assert rr[-1]['interpolated_exit']=='True' and y[-1]==1e6
            crossing=x[-1]
            ax.annotate('',xy=(crossing,1e6),xytext=(crossing-4,5e5),arrowprops=dict(arrowstyle='->',color=c,lw=.7,mutation_scale=6),clip_on=True)
            ax.text(crossing+15,1.5e5,'γ = +0.1\noff scale',fontsize=6,color=c)
    ax.set(yscale='log',xlim=(0,300),ylim=(1,1e6),xlabel='Iteration',ylabel='Median belief magnitude (one shot)')
    ax.yaxis.set_major_locator(FixedLocator([1,1e2,1e4,1e6])); ax.yaxis.set_major_formatter(FuncFormatter(lambda x,p:'1' if x==1 else powers(x,p))); ax.yaxis.set_minor_locator(NullLocator())
    ax.set_xticks([0,100,200,300])
    ax.text(284,300,'BP',fontsize=6,color=style.GREY_DARK,ha='right')
    ax.text(294,8,'γ = −0.1',fontsize=6,color=style.GREY_DARK,ha='right')
    ax.text(210,55,'TEMPO-BP',fontsize=6,color=style.ACCENT)
    ax.annotate('converges',xy=ends['TEMPO-BP'],xytext=(145,4),fontsize=6,color=style.ACCENT,ha='center',arrowprops=dict(arrowstyle='-',lw=.5,color=style.ACCENT,shrinkA=2,shrinkB=3))
    code_tag(ax)
    letter(ax,'c')

def shares(ax):
    data=rows('fig2_control_shares.csv')
    for metric,y,heading in [('actions',.75,'control actions'),('absolute_change',.28,'total change of γ')]:
        low=next(r for r in data if r['metric']==metric and r['category']=='lower')
        rare=next(r for r in data if r['metric']==metric and r['category']=='upper_or_inside')
        p=100*num(low,'share'); q=100*num(rare,'share')
        ax.barh(y,p,height=.12,color=style.GREY_LIGHT,linewidth=0)
        ax.barh(y,q,left=p,height=.12,color=style.ACCENT,linewidth=0)
        ax.text(0,y+.12,heading,fontsize=style.TICK_PT,va='bottom')
        ax.text(0,y-.13,f'{p:.1f}% brake',fontsize=6,va='top',color=style.GREY_DARK)
        text=f'{q:.1f}% hold or inside' if metric=='actions' else f'{q:.1f}%'
        ax.text(100,y-.13,text,fontsize=6,va='top',ha='right',color=style.ACCENT)
    ax.set(xlim=(0,100),ylim=(-.05,1)); ax.set_xticks([]); ax.set_yticks([])
    for spine in ax.spines.values(): spine.set_visible(False)
    letter(ax,'c')

def _column(row, names):
    for name in names:
        if name in row and row[name] not in ('', None):
            return row[name]
    return None


def _cp_per_10000(failures, shots):
    """Exact two-sided 95% Clopper-Pearson interval, per 10,000 shots."""
    k, n = int(failures), int(shots)
    lo = 0.0 if k == 0 else float(beta.ppf(.025, k, n-k+1))
    hi = 1.0 if k == n else float(beta.ppf(.975, k+1, n-k))
    return lo*1e4, hi*1e4


def lookahead_rows():
    """Strictly read the two complete E3 arms; retain their integer counts."""
    raw=list(csv.DictReader(LOOKAHEAD_SUMMARY.open()))
    found=[]
    for original in raw:
        arm=original['arm']
        code=CODE_ALIASES.get(original['code'].lower())
        if arm not in LOOKAHEAD_LABELS or code not in {'gross','bb72','coset128'}:
            continue
        k,n=int(original['failures']),int(original['shots'])
        assert n==10000 and 0<=k<=n and original['partial']=='False'
        lo,hi=_cp_per_10000(k,n)
        # Cohorts have 10,000 shots: the plotted x value is the source count.
        assert k/n*1e4==k
        found.append(dict(arm=arm,code=code,failures=k,shots=n,
            failures_per_10000=k,ci_low=lo,ci_high=hi,label=LOOKAHEAD_LABELS[arm]))
    assert len(found)==6 and len({(r['arm'],r['code']) for r in found})==6
    return found


def ablation_table():
    """All rows plotted in d, ordered by gross-code failure count."""
    by_arm = {}
    for r in rows('fig2_ablation.csv'):
        arm, code = r['arm'], r['code']
        k, n = int(r['failures']), int(r['shots'])
        lo, hi = _cp_per_10000(k, n)
        by_arm.setdefault(arm, {})[code] = dict(
            arm=arm, code=code, failures=k, shots=n,
            failures_per_10000=k/n*1e4, ci_low=lo, ci_high=hi,
            label=LABELS_BY_ARM[arm])
    new_arms = []
    for r in lookahead_rows():
        by_arm.setdefault(r['arm'], {})[r['code']] = dict(r)
        new_arms.append(r['arm'])
    complete = [arm for arm, codes in by_arm.items()
                if {'gross','bb72','coset128'} <= set(codes)]
    ordered = sorted(complete, key=lambda arm: by_arm[arm]['gross']['failures_per_10000'])
    table = []
    for arm in ordered:
        for code in ('gross','bb72','coset128'):
            table.append(by_arm[arm][code])
    return table, any(arm in complete for arm in new_arms)


def ablation(ax):
    table, used = ablation_table()
    arms = list(dict.fromkeys(r['arm'] for r in table))
    positions = {arm: i for i, arm in enumerate(arms)}
    labels = [table[[r['arm'] for r in table].index(arm)]['label'] for arm in arms]
    for arm in arms:
        ax.axhline(positions[arm], color=style.GREY_FILL, lw=.3, zorder=0)
    for code, marker, offset in (('gross','o',-.19), ('bb72','s',0), ('coset128','D',.19)):
        for arm in arms:
            row = next(r for r in table if r['arm'] == arm and r['code'] == code)
            color = style.ACCENT if arm == 'tempo' else style.GREY_DARK
            ax.errorbar(row['failures_per_10000'], positions[arm]+offset,
                        xerr=[[row['failures_per_10000']-row['ci_low']],
                              [row['ci_high']-row['failures_per_10000']]],
                        fmt=marker, color=color,
                        mfc=color, mec='white',
                        ms=3.6, mew=.35,
                        elinewidth=.45, capsize=1.1, capthick=.45, zorder=4)
    ax.set(xscale='log', ylim=(len(arms)-.5, -.5),
           xlabel='Logical failures per 10,000 shots')
    ax.set_yticks(range(len(arms)), labels)
    ax.tick_params(axis='y', length=0, pad=5, labelsize=style.TICK_PT)
    for label in ax.get_yticklabels():
        label.set_linespacing(1.15)
    ax.get_yticklabels()[arms.index('tempo')].set_color(style.ACCENT)
    values = [r['failures_per_10000'] for r in table]
    lo, hi = min(values)*.65, max(values)*1.35
    ax.set_xlim(lo, hi)
    ticks = [t for t in (10,100,1000,10000,100000) if lo < t <= hi]
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v,p:f'{int(v):,}'))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.spines['left'].set_visible(False)
    # Compact code key, one line, above the data.
    for x,text,marker,color in ((.04,'gross',None,style.GREY_DARK),(.31,'[[72,12,6]]','s',style.GREY_DARK),(.67,'Coset-128','D',style.GREY_DARK)):
        if marker:
            ax.plot(x,1.07,marker=marker,ms=3,mfc=color,mec='white',mew=.35,transform=ax.transAxes,clip_on=False)
        else:
            ax.plot(x,1.07,marker='o',ms=3.4,mfc=color,mec=color,transform=ax.transAxes,clip_on=False)
        ax.text(x+.035,1.07,text,fontsize=6,va='center',transform=ax.transAxes)
    letter(ax,'d')


def escape(ax):
    data=rows('fig2_causal_escape.csv')
    for branch,color,ls,marker in [('lower_replacement',style.GREY_DARK,'-','s'),('upper_kept',style.ACCENT,'-','o')]:
        rr=[r for r in data if r['branch']==branch]
        x=np.array([num(r,'step_after_control') for r in rr]); y=np.array([num(r,'belief') for r in rr])
        ax.plot(x,y,color=color,ls=ls,marker=marker,ms=4.3 if branch=='lower_replacement' else 3.3,mec='white',mew=.4,lw=1)
    ax.axhline(0,color=style.GREY_LIGHT,lw=.5,zorder=0)
    last_step=max(num(r,'step_after_control') for r in data)
    ax.axvline(last_step,color=style.GREY_FILL,lw=.7,zorder=0)
    ax.text(1.12,16.7,'action replaced',fontsize=6,color=style.GREY_DARK)
    ax.text(2.20,3.6,'action kept',fontsize=6,color=style.ACCENT)
    for branch,yy,color in [('upper_kept',2.2,style.ACCENT),('lower_replacement',-1.9,style.GREY_DARK)]:
        final=next(r for r in data if r['branch']==branch and num(r,'step_after_control')==last_step)
        ax.text(last_step+.10,yy,f'{num(final,"belief"):.2f}'.replace('-','−'),fontsize=6,color=color,va='center')
    ax.text(.28,.06,'> 0: no fault; ≤ 0: fault',transform=ax.transAxes,fontsize=style.TICK_PT,color=style.GREY_DARK)
    code_tag(ax)
    ax.set(xlim=(.85,4.8),ylim=(-9.5,18.8),xlabel='Iterations after the control step',ylabel='Belief of one variable\n(log-likelihood ratio)')
    ax.set_xticks([1,2,3,4]); ax.set_yticks([-5,0,5,10,15]); ax.yaxis.label.set_linespacing(1.3); letter(ax,'e')

def freeze_display_contract():
    """Export the relocated plane and record allocation without new observations."""
    population=rows('fig1_population.csv')
    tradeoff_rows=[r for r in population if r['experiment'] in ('uniform','map') and r['iter_median']]
    with (DATA/'fig2_tradeoff.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(population[0]))
        writer.writeheader(); writer.writerows(tradeoff_rows)
    controls=rows('fig2_control_shares.csv')
    grouped=[]
    for metric in ['actions','absolute_change']:
        for category,label in [('lower','brake'),('upper_or_inside','hold or inside')]:
            r=next(r for r in controls if r['metric']==metric and r['category']==category)
            grouped.append(dict(metric=metric,category=category,display_label=label,
                                share=num(r,'share'),percent=100*num(r,'share'),
                                shots=int(r['shots']),interval_displayed=False))
    trajectories=rows('fig2_trajectories.csv')
    with (DATA/'fig2_trajectory_display.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=('mode','iteration','median_abs_R','interpolated_exit'))
        writer.writeheader();writer.writerows(trajectory_display_data())
    positive=[r for r in trajectories if r['mode']=='uniform_positive']
    ablation, lookahead_used = ablation_table()
    with (DATA/'fig2_ablation_plot.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=('arm','label','code','failures','shots',
                                            'failures_per_10000','ci_low','ci_high'))
        writer.writeheader(); writer.writerows(ablation)
    input_names=['fig2_response_parameters.csv','fig2_response_lines.csv','fig2_trajectories.csv',
                 'fig2_control_shares.csv','fig2_ablation.csv','fig2_causal_escape.csv','fig2_tradeoff.csv']
    source_sha={n:hashlib.sha256((DATA/n).read_bytes()).hexdigest() for n in input_names}
    if lookahead_used:
        source_sha[str(LOOKAHEAD_SUMMARY.relative_to(ROOT))]=hashlib.sha256(LOOKAHEAD_SUMMARY.read_bytes()).hexdigest()
    display=dict(revision='S2d',source_sha256=source_sha,
                 panel_allocation={'a':'fixed-field speed–failure plane','b':'exact response lines',
                                   'c':'belief-amplitude trajectories','d':'controller ablations',
                                   'e':'single-action example'},
                 panel_a=dict(source='fig1_population.csv',export='fig2_tradeoff.csv',
                              plotted_rows=len(tradeoff_rows),
                              no_convergence_rows_omitted=sum(r['experiment'] in ('uniform','map') and not r['iter_median'] for r in population)),
                 action_shares_quoted_in_text=grouped,
                 panel_d=dict(export='fig2_ablation_plot.csv',
                              rows=len(dict.fromkeys(r['arm'] for r in ablation)),
                              order=list(dict.fromkeys(r['arm'] for r in ablation)),
                              lookahead_summary_used=lookahead_used,
                              lookahead_counts='Unscaled integer counts from rerun present/older-field arms on the same 10000-shot cohorts; the original TEMPO-BP row is retained.',
                              row_offsets={'gross':-.19,'bb72':0,'coset128':.19},
                              lookahead_source=str(LOOKAHEAD_SUMMARY.relative_to(ROOT)) if lookahead_used else None,
                              intervals='Exact two-sided 95% Clopper-Pearson intervals per 10,000 shots.'),
                 panel_c=dict(xlim=[0,300],ylim=[1,1000000],drawn_export='fig2_trajectory_display.csv',
                              all_source_rows_retained=len(trajectories),
                              positive_rows_above_display=int(sum(num(r,'median_abs_R')>1e6 for r in positive)),
                              positive_first_iteration_above_display=min(int(r['iteration']) for r in positive if num(r,'median_abs_R')>1e6),
                              tempo_convergence_iteration=max(int(r['iteration']) for r in trajectories if r['mode']=='TEMPO-BP'),
                              clipping='Only the display window clips amplitudes; all frozen rows remain unchanged. The exit arrow marks the first upper-bound crossing.'),
                 intervals='Panels a and d use exact two-sided 95% Clopper-Pearson intervals. Original Wilson values are retained in fig1_population.csv. Action shares are quoted in the text.',
                 rerun_simulation=False)
    (DATA/'fig2_s2br2_display.json').write_text(json.dumps(display,indent=2)+'\n')

def check_data():
    """Read-only source checks; never sample, replay, decode or rewrite exports."""
    from fractions import Fraction
    from fig1 import check_data as check_fig1
    check_fig1()
    historical=json.loads((DATA/'fig2_s2br1_display.json').read_text())['source_sha256']
    for name,expected in historical.items():
        assert hashlib.sha256((DATA/name).read_bytes()).hexdigest()==expected,(name,'frozen source changed')
    expected_tradeoff=[r for r in rows('fig1_population.csv') if r['experiment'] in ('uniform','map') and r['iter_median']]
    assert rows('fig2_tradeoff.csv')==expected_tradeoff
    params={r['role']:r for r in rows('fig2_response_parameters.csv')}
    for r in rows('fig2_response_lines.csv'):
        p=params[r['role']]
        assert int(r['variable_index'])==int(p['variable_index'])
        expected=(num(p,'L')+num(p,'Q_next'))+num(r,'gamma')*(num(p,'R_current')-num(p,'L'))
        assert np.isclose(num(r,'R_next'),expected,rtol=1e-13,atol=1e-14)
    trajectory_provenance=json.loads((DATA/'fig2_trajectory_provenance.json').read_text())
    trajectories=rows('fig2_trajectories.csv')
    for mode,summary in trajectory_provenance['summaries'].items():
        mode_rows=[r for r in trajectories if r['mode']==mode]
        last=mode_rows[-1]
        assert int(last['iteration'])==summary['iterations']
        assert num(last,'median_abs_R')==summary['final_median_abs_R']
        assert num(last,'max_abs_R')==summary['final_max_abs_R']
        assert all(np.isfinite(num(r,'median_abs_R')) and num(r,'median_abs_R')>0 for r in mode_rows)
    for r in rows('fig2_ablation.csv'):
        source=ROOT/r['source'];n,k=int(r['shots']),int(r['failures'])
        if source.suffix=='.npz':
            with np.load(source,allow_pickle=False) as z:
                assert len(z['valid'])==n and int(np.count_nonzero(~z['valid'].astype(bool)|z['wrong'].astype(bool)))==k
        else:
            with source.open() as f:
                raw=list(csv.DictReader(f))
            code={'bb72':'bb72','coset128':'coset128'}[r['code']]
            src=next(v for v in raw if v['code']==code and v['experiment']=='ablation' and v['arm']==r['arm'])
            assert int(src['shots'])==n and int(src['failures'])==k
    for got,want in zip(rows('fig2_trajectory_display.csv'),trajectory_display_data()):
        assert got['mode']==want['mode'] and (got['interpolated_exit']=='True')==want['interpolated_exit']
        assert num(got,'iteration')==want['iteration'] and num(got,'median_abs_R')==want['median_abs_R']
    assert len(rows('fig2_trajectory_display.csv'))==len(trajectory_display_data())
    expected,_=ablation_table();actual=rows('fig2_ablation_plot.csv')
    assert len(actual)==len(expected)
    for r,want in zip(actual,expected):
        assert set(r)==set(want)
        for key,value in want.items():
            if isinstance(value,(float,int,np.floating)):
                assert np.isclose(float(r[key]),value,rtol=1e-13,atol=1e-13),(key,r[key],value)
            else: assert r[key]==value
    provenance=json.loads((DATA/'fig2_causal_escape_provenance.json').read_text())
    source=ROOT/provenance['source']
    assert hashlib.sha256(source.read_bytes()).hexdigest()==provenance['source_sha256']
    certificate=json.loads(source.read_text())['sample7_all_subsets']['microscopic_certificate']
    for r in rows('fig2_causal_escape.csv'):
        key='low_trace' if r['branch']=='lower_replacement' else 'high_trace'
        step=next(v for v in certificate[key] if v['step']==int(r['step_after_control']))
        value=step['tracked'][r['variable_index']]
        exact=Fraction(int(value['belief_numerator']),2**int(value['belief_exponent']))
        assert num(r,'belief')==value['belief']==float(exact)
        assert r['belief_exact_fraction']==str(exact)
        assert int(r['unsatisfied_checks'])==len(step['invalid_checks'])
        assert int(r['syndrome_valid'])==int(step['valid'])
    return dict(ablation_rows=len(expected)//3,lookahead_rows=len(lookahead_rows()),trajectories=len(trajectories),source_hashes=len(historical))


def build(stem='fig2'):
    style.apply(); FIG.mkdir(exist_ok=True); QA.mkdir(exist_ok=True,parents=True)
    freeze_display_contract()
    fig=plt.figure(figsize=(style.W2,105*style.MM))
    # Physical coordinates keep top-row widths/gutters and all letter offsets equal.
    boxes=[(14,65,42,33),(76,65,42,33),(138,65,42,33),
           (36,10,84,39),(138,10,42,39)]
    axes=[fig.add_axes((x/183,y/105,w/183,h/105),label=label)
          for label,(x,y,w,h) in zip('abcde',boxes)]
    for ax,fn in zip(axes,[speed_failure,response,trajectory,ablation,escape]): fn(ax)
    require_matplotlib_panel_alignment(fig,axes=axes,panel_ids=list('abcde'),row_groups=[['a','b','c'],['d','e']],column_groups=[['c','e']],exemptions=[{'panels':['d'],'checks':['panel-width'],'reason':'Ten controller ablations require a wide bottom-row panel; e is a four-step trace.'}],json_out=QA/f'{Path(stem).name}_alignment.json',overlay_svg=QA/f'{Path(stem).name}_alignment.svg',strict=True)
    style.save(fig,str(FIG/stem))
    result=subprocess.run([sys.executable,str(SKILL/'audit_figure_collisions.py'),str(FIG/f'{stem}.pdf'),'--json-out',str(QA/f'{Path(stem).name}_collisions.json'),'--overlay-pdf',str(QA/f'{Path(stem).name}_collisions.pdf')],capture_output=True,text=True)
    (QA/f'{Path(stem).name}_collision_report.txt').write_text(result.stdout+result.stderr)
    print(result.stdout)
    return result.returncode

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--stem',default='fig2'); args=p.parse_args()
    raise SystemExit(build(args.stem))
