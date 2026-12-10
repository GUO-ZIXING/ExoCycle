# Release adaptation: use bundled checks and exported numerical inputs.
"""Batch 2 publication figures (Fig. 4, Fig. 5, Fig. S1, Fig. S2) at exact DMKD 174 mm width."""
from evidence import P, models, markets, np, Path
from plots import rows, ink, blue, slate, amber, W
import os, sys, shutil
from datetime import datetime
os.environ['SOURCE_DATE_EPOCH'] = '1796860800'
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
from figure_checks import require_matplotlib_panel_alignment

mpl.rcParams.update({
    'font.family': 'Arial', 'font.size': 8, 'pdf.fonttype': 42, 'svg.fonttype': 'none',
    'svg.hashsalt': 'ExoCycle', 'text.color': ink, 'axes.labelcolor': ink, 'axes.edgecolor': ink,
    'xtick.color': ink, 'ytick.color': ink, 'axes.linewidth': 0.65,
    'axes.spines.right': False, 'axes.spines.top': False,
})

def export(fig, name):
    fig.canvas.draw()
    dest = P / 'exports' / name
    fig.savefig(str(dest) + '.pdf', facecolor='white')
    fig.savefig(str(dest) + '.svg', facecolor='white')
    fig.savefig(P / 'previews' / (name + '.png'), dpi=600, facecolor='white')
    shutil.copyfile(dest.with_suffix('.svg'), P / 'editable' / (name + '.svg'))
    plt.close(fig)

red = '#B2182B'
teal = '#007D69'
grey_line = '#9AA5B1'
grid_col = '#E2E7EC'
shade_col = '#EFF2F5'
light_blue = '#D6EAF6'
light_red = '#F7DDD9'

def style_ax(ax, grid_axis='y'):
    ax.tick_params(length=2.5, width=0.65, pad=2.5, labelsize=7.3)
    ax.set_axisbelow(True)
    if grid_axis:
        ax.grid(axis=grid_axis, lw=0.45, color=grid_col)

def badge(ax, text, bg='#F1F4F7', fg=slate, x=0.985, y=0.96):
    ax.text(x, y, text, transform=ax.transAxes, ha='right', va='top', size=7.0, color=fg,
            bbox=dict(boxstyle='round,pad=0.22', fc=bg, ec='#CBD3DC', lw=0.55))

def panel_title(ax, letter, title, dx=-0.16, dy=1.08):
    ax.text(dx, dy, letter, transform=ax.transAxes, weight='bold', size=9.8, va='bottom', ha='left')
    ax.text(dx + 0.085, dy, title, transform=ax.transAxes, weight='bold', size=8.3, va='bottom', ha='left')

# ================= FIGURE 4: DESIGN ABLATIONS, OPTIMIZATION COUPLING & TRANSFER =================
def fig4_diagnostics():
    fig, axs = plt.subplots(2, 2, figsize=(174/25.4, 126/25.4))
    fig.subplots_adjust(left=0.105, right=0.982, bottom=0.085, top=0.925, wspace=0.33, hspace=0.42)
    a, b, c, d = axs.flat

    # --- Panel a: Lookback dependence (Validation, TimeXer, 5 markets x 2 seeds) ---
    lb = rows('fig4_lookback.csv')
    Ls = [int(r['L']) for r in lb]
    xs = np.arange(len(Ls))
    for m in markets:
        vals = [float(r[m]) for r in lb]
        a.plot(xs, vals, color='#B8C2CC', lw=0.85, marker='o', ms=2.6, zorder=2)
    mean_v = [float(r['mean_mse']) for r in lb]
    a.plot(xs, mean_v, color=blue, lw=1.8, marker='o', ms=4.5, zorder=4, label='5-market mean')
    # Place mean annotations strictly in clear whitespace (no curve or grid crossing)
    pos_a = [(0, -11.3, 'top'), (1, -10.4, 'top'), (2, 0.9, 'bottom'), (3, 2.1, 'bottom')]
    for (xi, ytxt, va), mv in zip(pos_a, mean_v):
        a.text(xi, ytxt, f'{mv:.2f}%'.replace('-', '−'), ha='center', va=va, size=7.1, weight='bold', color=blue)
    a.axhline(0, color='#6B7785', lw=0.7, ls='--', zorder=1)
    a.set(xlim=(-0.30, 3.35), ylim=(-25.5, 7.6), xticks=xs, xticklabels=[str(L) for L in Ls],
          yticks=[-24, -16, -8, 0], xlabel='Lookback length L (hours)', ylabel='Validation ΔMSE (%)')
    style_ax(a, '')
    a.text(0.025, 0.96, 'Validation (TimeXer)', transform=a.transAxes, ha='left', va='top', size=7.0, color='#7A4B00',
           bbox=dict(boxstyle='round,pad=0.22', fc='#F4EFE6', ec='#CBD3DC', lw=0.55))
    panel_title(a, 'a', 'Lookback dependence', dx=-0.22, dy=1.06)
    a.legend([Line2D([0],[0],color=blue,lw=1.8,marker='o',ms=4), Line2D([0],[0],color='#B8C2CC',lw=0.9,marker='o',ms=2.6)],
             ['5-market mean', 'Individual markets'], loc='lower right', frameon=False, fontsize=7.0, handlelength=1.8)

    # --- Panel b: Evaluated controls (Validation DE vs Held-Out Test PatchTST Calendar) ---
    ctrls = rows('fig4_controls.csv')
    ys = [10.4, 9.4, 8.4, 7.4,  5.6, 4.7,  3.5, 2.6,  1.4, 0.5]
    lbls = ['A168', "A' (gated)", "A'+B' (exo+gate)", 's·T (static)',
            'NP · A168', 'NP · Calendar', 'FR · A168', 'FR · Calendar', 'DE · A168', 'DE · Calendar']
    b.axvline(0, color='#6B7785', lw=0.7, ls='--', zorder=1)
    b.axhline(6.5, color='#9AA5B1', lw=0.7, ls=':', zorder=1)
    for y, r, lab in zip(ys, ctrls, lbls):
        v = float(r['mse_pct'])
        is_a = 'A168' in lab
        col = blue if is_a else (amber if 'Calendar' in lab else red)
        mk = 'o' if is_a else ('s' if 'Calendar' in lab else '^')
        if r['lo'] and r['hi']:
            lo, hi = float(r['lo']), float(r['hi'])
            b.plot([lo, hi], [y, y], color=col, lw=1.0, alpha=0.85, zorder=2)
        b.scatter([v], [y], color=col, marker=mk, s=24, zorder=4)
    b.set(xlim=(-14, 19), ylim=(-0.3, 11.4), yticks=ys, yticklabels=lbls, xlabel='Paired ΔMSE vs. baseline (%)')
    style_ax(b, '')
    b.text(18.5, 10.8, 'Validation (DE, TimeXer)', ha='right', va='center', size=6.9, color='#7A4B00', weight='bold')
    b.text(18.5, 5.95, 'Held-out test (PatchTST, 3s)', ha='right', va='center', size=6.9, color=blue, weight='bold')
    panel_title(b, 'b', 'Evaluated design controls', dx=-0.22, dy=1.06)

    # --- Panel c: Exact Q amplitude ratio vs Validation ΔMSE (%) — NO invented optimal band ---
    qdat = rows('fig4_q_amplitude.csv')
    c.axhline(0, color='#6B7785', lw=0.7, ls='--', zorder=1)
    lbl_pos = {'DE': (-0.032, 0.0, 'right'), 'NP': (0.030, -0.1, 'left'), 'BE': (0.0, -1.35, 'center')}
    for m in markets:
        r_a, = [r for r in qdat if r['model']=='CrossLinear' and r['market']==m and r['variant']=='A168']
        r_q, = [r for r in qdat if r['model']=='CrossLinear' and r['market']==m and r['variant']=='qabs']
        xa, ya = float(r_a['amplitude_ratio']), float(r_a['val_mse_pct'])
        xq, yq = float(r_q['amplitude_ratio']), float(r_q['val_mse_pct'])
        if m != 'FR':
            c.annotate('', xy=(xq, yq), xytext=(xa, ya),
                       arrowprops=dict(arrowstyle='->', color='#8E9AA6', lw=0.75, shrinkA=3.5, shrinkB=3.5), zorder=2)
        c.scatter([xa], [ya], color=red, marker='^', s=28, zorder=4)
        c.scatter([xq], [yq], color=teal, marker='D', s=24, zorder=4)
        if m in lbl_pos:
            dx_m, dy_m, ha_m = lbl_pos[m]
            c.text(xa + dx_m, ya + dy_m, f'CL-{m}', size=6.9, color=red, ha=ha_m, va='center')
        na, = [r for r in qdat if r['model']=='NBEATSx' and r['market']==m and r['variant']=='A168']
        nq, = [r for r in qdat if r['model']=='NBEATSx' and r['market']==m and r['variant']=='qabs']
        c.scatter([float(na['amplitude_ratio'])], [float(na['val_mse_pct'])], color=slate, marker='s', s=20, facecolors='white', lw=1.0, zorder=3)
        c.scatter([float(nq['amplitude_ratio'])], [float(nq['val_mse_pct'])], color=amber, marker='o', s=20, zorder=3)
    c.set(xlim=(-0.03, 0.99), ylim=(-7.8, 12.8), yticks=[-5, 0, 5, 10],
          xlabel='Learned Q amplitude ratio  std(Q)/std(T)', ylabel='Validation ΔMSE (%)')
    style_ax(c, '')
    badge(c, 'Val (5 seeds)', bg='#F4EFE6', fg='#7A4B00', x=0.985, y=0.97)
    panel_title(c, 'c', 'Cycle amplitude & lr coupling', dx=-0.22, dy=1.06)
    c.legend([Line2D([0],[0],ls='none',marker='^',ms=5,color=red),
              Line2D([0],[0],ls='none',marker='D',ms=4.5,color=teal),
              Line2D([0],[0],ls='none',marker='s',ms=4.5,color=slate,mfc='white'),
              Line2D([0],[0],ls='none',marker='o',ms=4.5,color=amber)],
             ['CrossLinear A168', 'CrossLinear qabs', 'NBEATSx A168', 'NBEATSx qabs'],
             loc='upper left', frameon=False, fontsize=6.8, handletextpad=0.3, borderaxespad=0.3)

    # --- Panel d: Validation (Mar-Oct) vs Held-Out Test (Winter-incl.) transfer for qabs ---
    tr = rows('fig4_transfer.csv')
    d.axhline(0, color='#6B7785', lw=0.7, ls='--', zorder=1)
    x_pos = np.arange(5)
    off_cl, off_nb = -0.16, 0.16
    for i, m in enumerate(markets):
        rc, = [r for r in tr if r['model']=='CrossLinear' and r['market']==m and r['variant']=='qabs']
        rn, = [r for r in tr if r['model']=='NBEATSx' and r['market']==m and r['variant']=='qabs']
        vc, tc = float(rc['val_mse_pct']), float(rc['test_mse_pct'])
        vn, tn = float(rn['val_mse_pct']), float(rn['test_mse_pct'])
        d.plot([i + off_cl, i + off_cl], [vc, tc], color=teal, lw=1.0, zorder=2)
        d.scatter([i + off_cl], [vc], color=teal, facecolors='white', marker='D', s=26, lw=1.1, zorder=4)
        d.scatter([i + off_cl], [tc], color=teal, marker='D', s=26, zorder=4)
        d.plot([i + off_nb, i + off_nb], [vn, tn], color=amber, lw=1.0, zorder=2)
        d.scatter([i + off_nb], [vn], color=amber, facecolors='white', marker='o', s=26, lw=1.1, zorder=4)
        d.scatter([i + off_nb], [tn], color=amber, marker='o', s=26, zorder=4)
    d.set(xlim=(-0.5, 4.5), ylim=(-6.2, 5.2), xticks=x_pos, xticklabels=markets,
          xlabel='Market', ylabel='qabs ΔMSE vs. baseline (%)')
    style_ax(d, '')
    badge(d, 'Val (open) → Test (filled)', bg='#EDF5FA', fg=blue, x=0.985, y=0.97)
    panel_title(d, 'd', 'Validation-to-test transfer', dx=-0.22, dy=1.06)
    d.legend([Line2D([0],[0],ls='none',marker='D',ms=4.5,color=teal),
              Line2D([0],[0],ls='none',marker='o',ms=4.5,color=amber)],
             ['CrossLinear-qabs', 'NBEATSx-qabs'], loc='lower left', frameon=False, fontsize=6.9, handletextpad=0.3)

    fig.canvas.draw()
    require_matplotlib_panel_alignment(fig, axes=axs.flat, panel_ids=['a','b','c','d'], json_out=P/'qa/fig4_alignment.json')
    export(fig, 'fig4_diagnostics')

# ================= FIGURE 5: HOLIDAY DECOMPOSITION & TRANSPARENT CASE STUDIES =================
def fig5_cases_holidays():
    fig = plt.figure(figsize=(174/25.4, 142/25.4))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.02, 0.98], left=0.088, right=0.985, bottom=0.115, top=0.855, hspace=0.46)
    gs_top = gs[0].subgridspec(1, 5, wspace=0.14)
    gs_bot = gs[1].subgridspec(1, 3, wspace=0.23)
    top_axs = [fig.add_subplot(gs_top[0, i]) for i in range(5)]
    bot_axs = [fig.add_subplot(gs_bot[0, i]) for i in range(3)]

    # --- Top row (Panel a): Exact additive Holiday vs Non-Holiday MSE decomposition (pp) ---
    hdat = rows('fig5_holiday_decomp.csv')
    short_m = ['DLin', 'TXer', 'iTr', 'NBx', 'PTST', 'CLin']
    y_idx = np.arange(len(models))[::-1]
    for j, (ax, m) in enumerate(zip(top_axs, markets)):
        ax.axvline(0, color='#6B7785', lw=0.65, ls='--', zorder=1)
        for yi, model in zip(y_idx, models):
            r, = [x for x in hdat if x['model']==model and x['market']==m]
            nh, ho = float(r['nonholiday_pp']), float(r['holiday_pp'])
            ax.barh(yi + 0.17, nh, height=0.31, color=blue if nh < 0 else '#7C93AA', edgecolor='none', zorder=3)
            ax.barh(yi - 0.17, ho, height=0.31, color=red if ho > 0 else teal, edgecolor='none', zorder=3)
            if r['hol_interval'] == 'above':
                ax.scatter([max(ho, 0) + 0.95], [yi - 0.17], marker='^', s=18, color=red, zorder=5)
            elif r['hol_interval'] == 'below':
                ax.scatter([min(ho, 0) - 0.95], [yi - 0.17], marker='v', s=18, color=teal, zorder=5)
        ax.set(xlim=(-11.5, 9.5), ylim=(-0.6, 5.6), xticks=[-10, 0, 8], yticks=y_idx)
        ax.set_title(f'{m} ({[int(x["n_dates"]) for x in hdat if x["market"]==m][0]}d)', size=7.8, weight='bold', pad=4)
        style_ax(ax, 'x')
        if j == 0:
            ax.set_yticklabels(short_m, fontsize=7.3)
        else:
            ax.set_yticklabels([])
        if j == 2:
            ax.set_xlabel('Additive contribution to Test ΔMSE (percentage points)', size=7.6, labelpad=3)
    fig.text(0.028, 0.968, 'a', weight='bold', size=9.8, va='top', ha='left')
    fig.text(0.052, 0.967, 'Additive test ΔMSE decomposition (non-holiday vs. statutory holidays)',
             weight='bold', size=8.4, va='top', ha='left')
    fig.legend([Rectangle((0,0),1,1,fc=blue), Rectangle((0,0),1,1,fc='#7C93AA'),
                Rectangle((0,0),1,1,fc=red), Rectangle((0,0),1,1,fc=teal),
                Line2D([0],[0],ls='none',marker='^',ms=4.5,color=red),
                Line2D([0],[0],ls='none',marker='v',ms=4.5,color=teal)],
               ['Non-hol. (<0)', 'Non-hol. (>0)', 'Holiday (>0)', 'Holiday (<0)', 'Hol. CI > 0 (5)', 'Hol. CI < 0 (1)'],
               loc='upper center', bbox_to_anchor=(0.535, 0.930), ncol=6, frameon=False, fontsize=6.9, handlelength=1.1, columnspacing=0.95)

    # --- Bottom row (Panels b, c, d): Real 72-hour trajectories (24h rolling mean for display ONLY) ---
    specs = [
        (bot_axs[0], 'fig5_case_typical.csv', 'b', 'Typical · DLinear FR', 'Mon 22', 'Tue 23', 'Wed 24',
         False, 'Median non-hol. · ΔMSE = −0.0093'),
        (bot_axs[1], 'fig5_case_holiday.csv', 'c', 'Extreme hol. · TimeXer NP', 'Sun 31', 'Mon 01*', 'Tue 02',
         True, 'New Year (41.4%) · ΔMSE = +0.1323'),
        (bot_axs[2], 'fig5_case_nonholiday.csv', 'd', 'Extreme non-hol. · CLin DE', 'Sat 28', 'Sun 29', 'Mon 30',
         False, 'Rank-1 non-hol. · ΔMSE = +3.96'),
    ]
    for j, (ax, fn, letter, title, d0, d1, d2, shade_mid, subtitle) in enumerate(specs):
        dat = rows(fn)
        h = np.array([int(r['hour']) for r in dat])
        y = np.array([float(r['truth']) for r in dat])
        base = np.array([float(r['baseline']) for r in dat])
        a168 = np.array([float(r['a168']) for r in dat])
        if shade_mid:
            ax.axvspan(24, 48, color=light_red, lw=0, zorder=0)
        else:
            ax.axvspan(24, 48, color=shade_col, lw=0, zorder=0)
        ax.plot(h, y, color=ink, lw=1.35, label='Observed OT', zorder=4)
        ax.plot(h, base, color=slate, lw=1.0, ls='--', label='Baseline', zorder=3)
        ax.plot(h, a168, color=blue if j == 0 else red, lw=1.25, label='A168', zorder=5)
        if 'qabs' in dat[0]:
            qabs = np.array([float(r['qabs']) for r in dat])
            ax.plot(h, qabs, color=teal, lw=1.15, ls='-.', label='A168-qabs', zorder=5)
        ax.set(xlim=(0, 71), xticks=[0, 24, 48], xticklabels=[d0, d1, d2])
        if j == 0:
            ax.set_ylabel('Standardized price (OT)')
        style_ax(ax, 'y')
        ax.text(-0.16, 1.13, letter, transform=ax.transAxes, weight='bold', size=9.8, va='bottom', ha='left')
        ax.text(-0.04, 1.13, title, transform=ax.transAxes, weight='bold', size=7.8, va='bottom', ha='left')
        ax.text(0.0, 1.03, subtitle, transform=ax.transAxes, size=6.7, color=slate, va='bottom', ha='left')

    fig.text(0.535, 0.060, 'Target day (24-horizon averaged trajectory for visualization only; reported ΔMSE is pointwise)',
             ha='center', va='center', size=7.2, color=slate)
    fig.legend([Line2D([0],[0],color=ink,lw=1.35), Line2D([0],[0],color=slate,lw=1.0,ls='--'),
                Line2D([0],[0],color=blue,lw=1.25), Line2D([0],[0],color=red,lw=1.25),
                Line2D([0],[0],color=teal,lw=1.15,ls='-.')],
               ['Observed OT', 'Baseline', 'A168 (favorable case)', 'A168 (adverse cases)', 'A168-qabs (Panel d)'],
               loc='lower center', bbox_to_anchor=(0.535, 0.005), ncol=5, frameon=False, fontsize=7.0, handlelength=1.8, columnspacing=1.1)

    fig.canvas.draw()
    require_matplotlib_panel_alignment(fig, axes=bot_axs, panel_ids=['b','c','d'], json_out=P/'qa/fig5_alignment.json')
    export(fig, 'fig5_cases_holidays')

# ================= FIG. S1: COMPLETE 30-CELL TEMPORAL UNCERTAINTY FOREST PLOTS =================
def figS1_temporal_forest():
    fig, axs = plt.subplots(1, 2, figsize=(174/25.4, 138/25.4))
    fig.subplots_adjust(left=0.175, right=0.982, bottom=0.075, top=0.895, wspace=0.14)
    dat = rows('figS1_forest.csv')

    ys, ylabs = [], []
    y = 0
    for bi, model in enumerate(models[::-1]):
        for mi, m in enumerate(markets[::-1]):
            ys.append(y)
            ylabs.append(f'{model} · {m}')
            y += 1.0
        y += 0.65
    ys = np.array(ys)
    # Build lookup matching order
    ordered = []
    for model in models[::-1]:
        for m in markets[::-1]:
            ordered.append([r for r in dat if r['model']==model and r['market']==m][0])

    col_map = {'below': blue, 'above': red, 'spans': '#64748B'}
    mk_map = {'below': 'o', 'above': '^', 'spans': 's'}
    for ax, metric, title, letter, xlim in [
        (axs[0], 'mse', 'Test ΔMSE (%) · 95% temporal CI', 'a', (-28.5, 22.5)),
        (axs[1], 'mae', 'Test ΔMAE (%) · 95% temporal CI', 'b', (-19.5, 13.5)),
    ]:
        ax.axvline(0, color='#6B7785', lw=0.75, ls='--', zorder=1)
        # Subtle group dividers between backbones
        for g in range(1, 6):
            sep_y = g * 5.65 - 0.825
            ax.axhline(sep_y, color='#DCE2E8', lw=0.6, zorder=0)
        for yi, r in zip(ys, ordered):
            v = float(r[f'{metric}_pct'])
            lo, hi = float(r[f'{metric}_lo']), float(r[f'{metric}_hi'])
            st = r[f'{metric}_status']
            col = col_map[st]
            ax.plot([lo, hi], [yi, yi], color=col, lw=1.05, zorder=3)
            ax.scatter([v], [yi], color=col, marker=mk_map[st], s=18, zorder=4)
        ax.set(xlim=xlim, ylim=(-0.8, ys[-1] + 0.8), yticks=ys, xlabel=f'Paired {metric.upper()} change (%)')
        style_ax(ax, 'x')
        if metric == 'mse':
            ax.set_yticklabels(ylabs, fontsize=7.0)
            ax.text(-0.10, 1.035, letter, transform=ax.transAxes, weight='bold', size=9.8)
            ax.text(-0.01, 1.035, title, transform=ax.transAxes, weight='bold', size=8.4)
        else:
            ax.set_yticklabels([])
            ax.text(-0.10, 1.035, letter, transform=ax.transAxes, weight='bold', size=9.8)
            ax.text(-0.01, 1.035, title, transform=ax.transAxes, weight='bold', size=8.4)

    fig.legend([Line2D([0],[0],color=blue,lw=1.2,marker='o',ms=4.2),
                Line2D([0],[0],color='#64748B',lw=1.2,marker='s',ms=4.0),
                Line2D([0],[0],color=red,lw=1.2,marker='^',ms=4.5)],
               ['95% interval strictly < 0', '95% interval includes 0', '95% interval strictly > 0'],
               loc='upper center', bbox_to_anchor=(0.56, 0.985), ncol=3, frameon=False, fontsize=7.5, handlelength=1.8)

    fig.canvas.draw()
    require_matplotlib_panel_alignment(fig, axes=axs, panel_ids=['a','b'], json_out=P/'qa/figS1_alignment.json')
    export(fig, 'figS1_temporal_forest')

# ================= FIG. S2: CHRONOLOGICAL 70/10/20 SPLIT COVERAGE =================
def figS2_split_coverage():
    fig, ax = plt.subplots(1, 1, figsize=(174/25.4, 68/25.4))
    fig.subplots_adjust(left=0.095, right=0.985, bottom=0.19, top=0.80)
    dat = rows('figS2_splits.csv')
    def dt(s): return mdates.date2num(datetime.strptime(s[:19], '%Y-%m-%d %H:%M:%S'))

    # Shade winter seasons (Nov 1 -> Mar 1) across 2011..2019 to make Mar-Oct val exclusivity unmistakable!
    clip_left = mdates.date2num(datetime(2011, 1, 1))
    for yr in range(2010, 2019):
        w0 = max(mdates.date2num(datetime(yr, 11, 1)), clip_left)
        w1 = mdates.date2num(datetime(yr + 1, 3, 1))
        ax.axvspan(w0, w1, color='#EEF2F6', lw=0, zorder=0)

    ys = np.arange(len(markets))[::-1]
    for yi, m in zip(ys, markets):
        r, = [x for x in dat if x['market']==m]
        t0, t1 = dt(r['train_start']), dt(r['train_end'])
        v0, v1 = dt(r['val_start']), dt(r['val_end'])
        s0, s1 = dt(r['test_start']), dt(r['test_end'])
        ax.barh(yi, t1 - t0, left=t0, height=0.48, color='#CBD5E1', edgecolor=slate, lw=0.5, zorder=3)
        ax.barh(yi, v1 - v0, left=v0, height=0.48, color='#F5B841', edgecolor='#8A5600', lw=0.65, zorder=4)
        ax.barh(yi, s1 - s0, left=s0, height=0.48, color=blue, edgecolor=ink, lw=0.5, zorder=4)
        # Concise Mar-Oct tag above/inside val bar
        ax.text((v0 + v1)/2, yi + 0.34, 'Mar–Oct', ha='center', va='bottom', size=6.7, color='#7A4B00', weight='bold')

    ax.set_yticks(ys)
    ax.set_yticklabels(markets, fontsize=8.0, weight='bold')
    ax.set_ylim(-0.65, 4.9)
    ax.set_xlim(mdates.date2num(datetime(2010, 12, 1)), mdates.date2num(datetime(2019, 2, 15)))
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    ax.set_xlabel('Calendar year (shaded bands = Nov–Feb winter months)')
    style_ax(ax, '')
    ax.tick_params(axis='y', pad=4.5)
    ax.text(-0.08, 1.15, 'Chronological 70 / 10 / 20 split coverage across all five electricity markets',
            transform=ax.transAxes, weight='bold', size=8.8)
    fig.legend([Rectangle((0,0),1,1,fc='#CBD5E1',ec=slate,lw=0.6),
                Rectangle((0,0),1,1,fc='#F5B841',ec='#8A5600',lw=0.6),
                Rectangle((0,0),1,1,fc=blue,ec=ink,lw=0.6),
                Rectangle((0,0),1,1,fc='#EEF2F6',ec='#CBD5E1',lw=0.5)],
               ['Train (36,691 h)', 'Validation (5,219 origins · Mar–Oct only)', 'Held-out test (10,460 origins · winter-inclusive)', 'Nov–Feb winter'],
               loc='upper center', bbox_to_anchor=(0.535, 0.905), ncol=4, frameon=False, fontsize=7.0, handlelength=1.4, columnspacing=1.1)

    export(fig, 'figS2_split_coverage')

def fig5a_holiday_decomp():
    """Standalone Panel a (additive holiday vs. non-holiday decomposition) when case excerpts are excluded."""
    fig = plt.figure(figsize=(174/25.4, 72/25.4))
    gs_top = fig.add_gridspec(1, 5, left=0.088, right=0.985, bottom=0.16, top=0.72, wspace=0.14)
    top_axs = [fig.add_subplot(gs_top[0, i]) for i in range(5)]
    hdat = rows('fig5_holiday_decomp.csv')
    short_m = ['DLin', 'TXer', 'iTr', 'NBx', 'PTST', 'CLin']
    y_idx = np.arange(len(models))[::-1]
    for j, (ax, m) in enumerate(zip(top_axs, markets)):
        ax.axvline(0, color='#6B7785', lw=0.65, ls='--', zorder=1)
        for yi, model in zip(y_idx, models):
            r, = [x for x in hdat if x['model']==model and x['market']==m]
            nh, ho = float(r['nonholiday_pp']), float(r['holiday_pp'])
            ax.barh(yi + 0.17, nh, height=0.31, color=blue if nh < 0 else '#7C93AA', edgecolor='none', zorder=3)
            ax.barh(yi - 0.17, ho, height=0.31, color=red if ho > 0 else teal, edgecolor='none', zorder=3)
            if r['hol_interval'] == 'above':
                ax.scatter([max(ho, 0) + 0.95], [yi - 0.17], marker='^', s=18, color=red, zorder=5)
            elif r['hol_interval'] == 'below':
                ax.scatter([min(ho, 0) - 0.95], [yi - 0.17], marker='v', s=18, color=teal, zorder=5)
        ax.set(xlim=(-11.5, 9.5), ylim=(-0.6, 5.6), xticks=[-10, 0, 8], yticks=y_idx)
        ax.set_title(f'{m} ({[int(x["n_dates"]) for x in hdat if x["market"]==m][0]}d)', size=7.8, weight='bold', pad=4)
        style_ax(ax, 'x')
        ax.set_yticklabels(short_m if j == 0 else [], fontsize=7.3)
        if j == 2:
            ax.set_xlabel('Additive contribution to Test ΔMSE (percentage points)', size=7.6, labelpad=3)
    fig.text(0.028, 0.955, 'a', weight='bold', size=9.8, va='top', ha='left')
    fig.text(0.052, 0.953, 'Additive test ΔMSE decomposition (non-holiday vs. statutory holidays)',
             weight='bold', size=8.4, va='top', ha='left')
    fig.legend([Rectangle((0,0),1,1,fc=blue), Rectangle((0,0),1,1,fc='#7C93AA'),
                Rectangle((0,0),1,1,fc=red), Rectangle((0,0),1,1,fc=teal),
                Line2D([0],[0],ls='none',marker='^',ms=4.5,color=red),
                Line2D([0],[0],ls='none',marker='v',ms=4.5,color=teal)],
               ['Non-hol. (<0)', 'Non-hol. (>0)', 'Holiday (>0)', 'Holiday (<0)', 'Hol. CI > 0 (5)', 'Hol. CI < 0 (1)'],
               loc='upper center', bbox_to_anchor=(0.535, 0.880), ncol=6, frameon=False, fontsize=6.9, handlelength=1.1, columnspacing=0.95)
    export(fig, 'fig5a_holiday_decomp')

if __name__ == '__main__':
    fig4_diagnostics()
    case_files = ['fig5_case_typical.csv', 'fig5_case_holiday.csv', 'fig5_case_nonholiday.csv']
    if all((P / 'editable' / fn).exists() for fn in case_files):
        fig5_cases_holidays()
    else:
        print('[INFO] Fig. 5 Panels b-d case trajectory CSVs are excluded; rendering standalone Fig. 5a holiday decomposition.')
        fig5a_holiday_decomp()
    figS1_temporal_forest()
    figS2_split_coverage()
    print('Batch 2 figures exported.')
