"""Freeze the zoomed Fig. 1b interpolation from saved PCA states; no decoding."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.interpolate import LinearNDInterpolator
from scipy.ndimage import gaussian_filter
from matplotlib.ticker import MaxNLocator

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'manuscript/figures/data'

def build():
    rows = list(csv.DictReader((DATA/'main_fig1_b_trajectories.csv').open()))
    cfg = json.loads((DATA/'main_fig1_b_config.json').read_text())
    xy = np.array([[float(r['pc1']), float(r['pc2'])] for r in rows])
    z = np.array([int(r['unsatisfied_checks']) for r in rows])
    local = np.array([i for i,r in enumerate(rows) if r['decoder'] != 'Relay-BP-1'])
    lo, hi = xy[local].min(axis=0), xy[local].max(axis=0)
    pad = (hi-lo) * cfg['zoom_padding_fraction']
    lo, hi = lo-pad, hi+pad
    x = np.linspace(lo[0], hi[0], cfg['surface_grid_size'])
    y = np.linspace(lo[1], hi[1], cfg['surface_grid_size'])
    xx, yy = np.meshgrid(x,y)
    unique, inverse = np.unique(xy,axis=0,return_inverse=True)
    heights = np.bincount(inverse,weights=z)/np.bincount(inverse)
    raw = LinearNDInterpolator(unique,heights)(xx,yy)
    mask = np.isfinite(raw); sigma = cfg['surface_smoothing_sigma_pixels']
    smoothed = gaussian_filter(np.nan_to_num(raw),sigma) / np.maximum(
        gaussian_filter(mask.astype(float),sigma), np.finfo(float).tiny)
    smoothed[~mask] = np.nan
    assert np.nanmin(smoothed) >= z.min() and np.nanmax(smoothed) <= z.max()
    np.savez_compressed(DATA/'main_fig1_b_surface_zoom.npz', x=x,y=y,height=smoothed,raw_linear_height=raw)
    levels = MaxNLocator(nbins=cfg['contour_bins']).tick_values(z.min(), np.nanmax(smoothed))
    display = dict(zoom_xlim=[lo[0],hi[0]],zoom_ylim=[lo[1],hi[1]],
                   x_ticks=MaxNLocator(nbins=cfg['x_tick_bins']).tick_values(lo[0],hi[0]).tolist()[1:-1],
                   y_ticks=MaxNLocator(nbins=cfg['y_tick_bins']).tick_values(lo[1],hi[1]).tolist()[1:-1],
                   contour_levels=levels.tolist(),label_levels=levels[1:-1:2].tolist(),
                   zoom_rule='Envelope of BP, Mem-BP, TEMPO states, padded by config fraction in each coordinate; full Relay trajectory retained in overview. No states deleted.',
                   outside_zoom_by_decoder={name:sum(not(lo[0]<=float(r['pc1'])<=hi[0] and lo[1]<=float(r['pc2'])<=hi[1]) for r in rows if r['decoder']==name) for name in dict.fromkeys(r['decoder'] for r in rows)})
    (DATA/'main_fig1_b_display.json').write_text(json.dumps(display,indent=2)+'\n')
    report = dict(source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__), DATA/'main_fig1_b_config.json', DATA/'main_fig1_b_trajectories.csv']},
                  artifacts={name:hashlib.sha256((DATA/name).read_bytes()).hexdigest() for name in ['main_fig1_b_surface_zoom.npz','main_fig1_b_display.json']},
                  scope='Display interpolation only; original PCA and all states unchanged; no decoder calls.')
    (DATA/'main_fig1_b_display_provenance.json').write_text(json.dumps(report,indent=2)+'\n')

if __name__ == '__main__':
    build()
