"""Replot the saved demonstration IDs and accepted-state summaries, headlessly."""
import json
from pathlib import Path
import os
# A read-only home is common on hosted headless runners.
os.environ.setdefault('MPLCONFIGDIR', str(Path('.cache/matplotlib').resolve()))
os.environ.setdefault('XDG_CACHE_HOME', str(Path('.cache').resolve()))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

import config as C
from course import frame, midpoints, solids, xyz

OUT = Path('figures')
INK = '#182d42'
COLORS = ['#2866b1','#e68118','#149479','#a1458b','#79a337',
          '#694abd','#d45345','#41a8c4','#ac5e2e','#387485']
GUIDED = '#005bb5'
BASE = '#bd2350'
BLOCK = '#773410'
GATE = '#347667'


def heading(fig, title, caption):
    fig.text(.055, .946, title, fontsize=21, weight='bold', color=INK)
    fig.text(.055, .902, caption, fontsize=11, color='#41546a')


def save(fig, name):
    fig.savefig(OUT/name, dpi=160, facecolor='white')
    plt.close(fig)


def draw_course(ax):
    s = np.linspace(0, 1, C.DISPLAY)
    ax.plot(*frame(s)[0].T, '--', color='#687482', lw=1.2)
    # Radially project sphere directions to the exact sixth-power surface.
    u, v = np.meshgrid(np.linspace(0, 2*np.pi, 33), np.linspace(-np.pi/2, np.pi/2, 21))
    rays = np.stack((np.cos(u)*np.cos(v), np.sin(u)*np.cos(v), np.sin(v)), -1)
    rays /= np.linalg.norm(rays, ord=6, axis=-1, keepdims=True)
    for k, (origin, rotation, size) in enumerate(zip(*solids())):
        mesh = origin + (rays*size) @ rotation.T
        color, opacity = (BLOCK, .68) if k < len(C.OBSTACLES) else (GATE, .35)
        ax.plot_surface(*np.moveaxis(mesh, -1, 0), color=color, alpha=opacity, linewidth=0, shade=False,
                        antialiased=False, zorder=2)
    for phase in np.linspace(0, 1, len(C.SECTORS)+1)[:-1]:
        cross = xyz(phase, np.array([[-C.LIMITS[0], 0], [C.LIMITS[0], 0]]))
        ax.plot(*cross.T, ':', color=INK, lw=2, zorder=4)
        label = xyz(phase, np.array([2.7, 2. if phase == 0 else 1.]))
        ax.text(*label, f'{phase:.0%}', color=INK, ha='center', weight='bold', zorder=6,
                bbox=dict(fc='white', alpha=.85, ec='none', pad=1))
    for point, marker in zip(xyz(np.array([0., 1.]), C.ENDS), ('o', 'X')):
        ax.scatter(*point, marker=marker, s=60, color=INK, edgecolor='white', zorder=7)
    ax.set(xlim=(-13, 13), ylim=(-10, 10), zlim=(0, 6), xlabel='X (m)', ylabel='Y (m)',
           zlabel='Z (m)', zticks=[0, 2, 4, 6])
    ax.set_box_aspect((26, 20, 9), zoom=1.02)
    ax.view_init(elev=40, azim=-32)
    ax.set_yticks([-8,-4,0,4,8])
    ax.tick_params(labelsize=8, pad=0)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_pane_color((.96, .97, .98, .5))



def racing(data, run, letters, caption):
    fig = plt.figure(figsize=(16, 8))
    heading(fig, 'Local demonstrations and paired laps', caption)
    for i, title in enumerate(('Local training curves', 'Weighted flow reconstruction')):
        ax = fig.add_axes([.005+.49*i, .155, .48, .72], projection='3d', computed_zorder=False)
        draw_course(ax)
        fig.text(.25+.49*i, .82, title, ha='center', fontsize=14, weight='bold')
        if i == 0:
            for ids, selected, curves, color in zip(data['trajectory_ids'], data['plot_ids'],
                                                    data['curves'], COLORS):
                for curve in curves[np.isin(ids, selected)]:
                    ax.plot(*curve.T, lw=.9, alpha=.52, color=color, zorder=3)
            handles = [Line2D([], [], color=c, lw=3, label=k) for k,c in zip(letters, COLORS)]
            fig.legend(handles=handles, ncol=5, loc='center', bbox_to_anchor=(.25,.126),
                       title=f"Experts  ·  {data['plot_ids'].shape[1]} trajectories each")
        else:
            ax.plot(*run['guided_path'].T, color=GUIDED, lw=3, zorder=4, label='gPoE + PTZ-CBF')
            ax.plot(*run['unguided_path'].T, color=BASE, lw=1.9, ls='--', zorder=5, label='gPoE')
            fig.legend(*ax.get_legend_handles_labels(), loc='center', bbox_to_anchor=(.74,.126),
                       ncol=2, title='Same source and GP fits')
    handles = [Patch(color=BLOCK, label='Obstacle'), Patch(color=GATE, label='Gate'),
               Line2D([], [], ls='--', color='gray', label='Reference'),
               Line2D([], [], ls=':', color=INK, label='Sector edge')]
    handles.extend(Line2D([], [], marker=m, ls='', color=INK, label=k)
                   for m,k in zip(('o','X'), ('Start','Finish')))
    fig.legend(handles=handles, loc='lower center', ncol=6, bbox_to_anchor=(.5,.008))
    save(fig, '01_racing_trajectories.png')


def summary(run, letters, caption, weights):
    s = 100*midpoints()
    width = 100/C.M
    fig, (top, bottom) = plt.subplots(2, figsize=(14, 9), sharex=True)
    fig.subplots_adjust(left=.085, right=.9, bottom=.095, top=.79, hspace=.23)
    values = run['guided_avg_weights' if weights else 'guided_avg_variances']
    title = 'Effective local fusion weights' if weights else 'Latent GP variance'
    heading(fig, title, 'Guided run   /   trapezoidal mean over FM time 0–1   /   '+caption)
    base = np.zeros_like(s)
    for i, (name, color) in enumerate(zip(letters, COLORS)):
        y = values[:, i]
        if weights:
            top.bar(s, y*100, width, bottom=base, color=color, edgecolor='white', lw=.6)
            base += y*100
        else:
            top.plot(s, y, 'o-', color=color, lw=2, ms=5)
    handles = [Patch(color=c, label=k) for k,c in zip(letters, COLORS)]
    fig.legend(handles=handles, loc='center', bbox_to_anchor=(.48,.85), ncol=len(letters))
    top.set_ylabel('Weight (%)' if weights else 'Variance (standardized velocity²)')
    top.set_ylim(0, 100 if weights else np.nanmax(values)*1.12)
    top.grid(axis='y', alpha=.18)
    cmap = plt.get_cmap('Blues' if weights else 'viridis').copy()
    cmap.set_bad('#d9dee4')
    image = bottom.imshow(values.T, extent=(0,100,len(letters),0), aspect='auto',
                          cmap=cmap, vmin=0, vmax=1 if weights else None, interpolation='none')
    if weights:
        for i, row in enumerate(values.T):
            for x, w in zip(s, row):
                label = '0' if w == 0 else f'{w:.2f}'.lstrip('0')
                bottom.text(x, i+.5, label, ha='center', va='center', fontsize=9,
                            color='white' if w > .56 else INK if w else '#8a99a6')
    else:
        bottom.legend(handles=[Patch(color='#d9dee4', label='Unavailable')],
                      loc='lower right', bbox_to_anchor=(1, 1))
    bottom.set_yticks(np.arange(len(letters))+.5, letters)
    for tick, c in zip(bottom.get_yticklabels(), COLORS):
        tick.set_color(c)
        tick.set_weight('bold')
    bottom.set(xlabel='Circuit progress (%)', ylabel='Expert')
    cax = fig.add_axes([.914, .095, .014, bottom.get_position().height])
    fig.colorbar(image, cax=cax, label='Weight' if weights else 'Latent variance')
    for ax in (top, bottom):
        ax.set_xticks(np.arange(0,101,5))
        ax.set_xlim(0,100)
        for edge in np.linspace(0,100,len(C.SECTORS)+1)[1:-1]:
            ax.axvline(edge, ls='--', color=INK, lw=1.3)
        ax.spines[['top','right']].set_visible(False)
    save(fig, '03_expert_weights.png' if weights else '02_expert_variances.png')


def render(results):
    OUT.mkdir(exist_ok=True)
    payload = json.loads((results/'metrics.json').read_text())
    # Plot-only uses the course settings of the saved experiment.
    for key, value in payload['config'].items():
        setattr(C, key, value)
    stats = next(row for row in payload['runs'] if row['seed'] == 0)
    letters = sorted(''.join(C.SECTORS))
    checks = [('baseline geometry', stats['unguided']['geometry_pass']),
              ('guided geometry', stats['guided']['geometry_pass']),
              ('guidance', stats['guided']['guidance_pass'])]
    caption = 'Seed 0   /   ' + '   ·   '.join(k + (' pass' if ok else ' FAIL') for k, ok in checks)
    plt.rcParams.update({'legend.frameon': False, 'text.color': INK, 'axes.labelcolor': INK,
                         'grid.color': '#dadee4'})
    with np.load(results/'training.npz') as data, np.load(results/'seed_0.npz') as run:
        racing(data, run, letters, caption)
        summary(run, letters, caption, False)
        summary(run, letters, caption, True)
