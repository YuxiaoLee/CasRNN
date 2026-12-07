"""Figures and table for the store-shift-release screen (reads runs/screen/results.npz).

    figs/check1_conversion.png   share of the stored light that leaves shifted, vs
                                 tau_rise / tau_photon: does the dynamics decide the output?
    figs/check2_tcmt_error.png   TCMT spectral error vs tau_rise, per Q and dn:
                                 is the cheap model enough?
    runs/screen/results_table.csv  every number behind both figures
"""
import csv
import os

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import FuncFormatter, LogLocator, NullLocator  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, 'runs', 'screen', 'results.npz')
FIGS = os.path.join(HERE, 'figs')

SURFACE = '#fcfcfb'
TEXT, TEXT2, GRID = '#0b0b0b', '#52514e', '#e4e3df'
SERIES = ('#2a78d6', '#eb6834', '#1baf7a')     # categorical slots 1-3, validated all-pairs
MARKERS = ('o', 's', '^')                      # second channel next to colour

VARIANTS = (('photon', 'TCMT, photon number conserved (textbook)'),
            ('carrier', 'TCMT, U·ω conserved (carriers born at rest)'),
            ('carrier_fit', 'same, mirror delay fitted once per cavity'))


def style(ax):
    ax.set_facecolor(SURFACE)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color(TEXT2)
        ax.spines[s].set_linewidth(0.8)
    ax.tick_params(colors=TEXT2, labelsize=8.5)
    ax.grid(True, which='major', color=GRID, linewidth=0.8, linestyle='-')
    ax.set_axisbelow(True)


def line(ax, x, y, k, label=None):
    ax.plot(x, y, color=SERIES[k], lw=1.8, solid_capstyle='round', solid_joinstyle='round',
            marker=MARKERS[k], ms=6.5, mfc=SERIES[k], mec=SURFACE, mew=1.5, label=label)


def load():
    z = np.load(RES)
    ns = [int(n) for n in z['NS']]
    d = {n: {k[len(f'N{n}_'):]: z[k] for k in z.files if k.startswith(f'N{n}_')} for n in ns}
    return z['DN'], z['TAU_CYCLES'], ns, d


def check1(DN, TAU, ns, d):
    i = list(DN).index(-0.1)
    fig, ax = plt.subplots(figsize=(6.4, 4.0), facecolor=SURFACE)
    style(ax)
    # the curves converge near tau_rise ~ tau_photon, so identity rides the legend and the
    # marker shapes rather than end labels
    for k, n in enumerate(ns):
        x = TAU * d[n]['T0'] / d[n]['tau']
        line(ax, x, d[n]['carrier_converted'][i], k, f'Q = {d[n]["Q"]:.0f}')
    ax.set_xscale('log')
    ax.set_ylim(-0.03, 1.08)
    ax.set_xlabel('pump rise time / photon lifetime', color=TEXT, fontsize=9.5)
    ax.set_ylabel('share of output at the shifted frequency', color=TEXT, fontsize=9.5)
    ax.set_title('Check 1: the shift reaches the output only if the pump rises within τ_photon',
                 color=TEXT, fontsize=10.5, loc='left', pad=22)
    ax.text(0.0, 1.03, 'Lumerical, Δn = −0.1 in the Si defect; ramp starts as the probe leaves',
            transform=ax.transAxes, fontsize=8.5, color=TEXT2, va='bottom')
    ax.legend(frameon=False, fontsize=8.5, labelcolor=TEXT2, loc='lower left')
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, 'check1_conversion.png'), dpi=160, facecolor=SURFACE)


def check2(DN, TAU, ns, d):
    rows = [list(DN).index(-0.3), list(DN).index(-0.03)]
    fig, axes = plt.subplots(len(rows), len(ns), figsize=(3.3 * len(ns) + 0.6, 6.4),
                             sharex=True, sharey='row', facecolor=SURFACE, squeeze=False)
    for r, i in enumerate(rows):
        for c, n in enumerate(ns):
            ax = axes[r, c]
            style(ax)
            for k, (key, label) in enumerate(VARIANTS):
                y = np.maximum(d[n][f'{key}_spec'][i], 1e-5)
                line(ax, TAU, y, k, label if (r, c) == (0, 0) else None)
            ax.set_xscale('log')
            ax.set_yscale('log')
            ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 3.0)))
            ax.yaxis.set_minor_locator(NullLocator())
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{100 * v:g}%'))
            if r == 0:
                ax.set_title(f'Q = {d[n]["Q"]:.0f}  (τ_photon = {d[n]["tau"] * 1e15:.0f} fs)',
                             color=TEXT, fontsize=9.5)
            if c == 0:
                ax.set_ylabel(f'Δn = {DN[i]:g}\nspectral error of TCMT', color=TEXT,
                              fontsize=9.5)
            if r == len(rows) - 1:
                ax.set_xlabel('pump rise time (optical cycles)', color=TEXT, fontsize=9.5)
    fig.suptitle('Check 2: how far quasi-static TCMT is from full-wave Lumerical',
                 x=0.01, ha='left', color=TEXT, fontsize=11)
    wide = len(ns) >= 3
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc='upper left',
               ncol=len(VARIANTS) if wide else 1, bbox_to_anchor=(0.01, 0.955),
               frameon=False, fontsize=8.5, labelcolor=TEXT2)
    fig.tight_layout(rect=(0, 0, 1, 0.91 if wide else 0.82))
    fig.savefig(os.path.join(FIGS, 'check2_tcmt_error.png'), dpi=160, facecolor=SURFACE)


def table(DN, TAU, ns, d):
    path = os.path.join(HERE, 'runs', 'screen', 'results_table.csv')
    with open(path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['Q', 'tau_photon_fs', 'dn', 'tau_rise_cycles', 'tau_rise_over_tau_photon',
                    'converted', 'spec_photon', 'spec_carrier', 'spec_carrier_fit',
                    'energy_photon', 'energy_carrier', 'energy_carrier_fit'])
        for n in ns:
            for i, dn in enumerate(DN):
                for j, tc in enumerate(TAU):
                    w.writerow([f'{d[n]["Q"]:.0f}', f'{d[n]["tau"] * 1e15:.1f}', dn, tc,
                                f'{tc * d[n]["T0"] / d[n]["tau"]:.4g}',
                                f'{d[n]["carrier_converted"][i, j]:.4f}',
                                *(f'{d[n][f"{v}_spec"][i, j]:.5f}' for v, _ in VARIANTS),
                                *(f'{d[n][f"{v}_energy"][i, j]:+.5f}' for v, _ in VARIANTS)])
    return path


def main():
    os.makedirs(FIGS, exist_ok=True)
    DN, TAU, ns, d = load()
    check1(DN, TAU, ns, d)
    check2(DN, TAU, ns, d)
    print(table(DN, TAU, ns, d))


if __name__ == '__main__':
    main()
