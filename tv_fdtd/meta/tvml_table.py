"""Markdown table of test-set medians from runs/tvds/ml/*.json (and baselines.json).

    python tvml_table.py [--split test] [--filter _A]
"""
import argparse
import glob
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, 'runs', 'tvds', 'ml')
CUTS = (50, 100, 200, 300)


def row(name, r):
    cells = []
    for c in CUTS:
        v = r[f'cut{c}']
        cells.append(f'{v["median"]:.3f} / {v["late_median"]:.2f} / {v["spec_median"]:.2f}')
    aft = r['cut100']['after_median']
    return f'| {name} | ' + ' | '.join(cells) + f' | {aft:.3f} |' if aft is not None else ''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--split', default='test')
    ap.add_argument('--filter', default='')
    ap.add_argument('--sub', action='store_true',
                    help='calibrated test subset: TCMT (tcmt.json) vs models (*_sub.json)')
    a = ap.parse_args()
    if a.sub:
        t = json.load(open(os.path.join(RES, 'tcmt.json')))
        print(f'calibrated test subset: {len(t["runs"])} runs on {len(t["geos"])} geometries; '
              f'TCMT needs {t["cal_ps_per_geo"]:.0f} ps of static runs per geometry. Median NMSE / '
              'late NMSE / spectral error per cut; last column as in the full table\n')
        print('| model | ' + ' | '.join(f'cut {c/100:g} ps' for c in CUTS) + ' | 1 ps, step after |')
        print('|---' * (len(CUTS) + 2) + '|')
        for k, r in t['res'].items():
            print(row(k, r))
        for f in sorted(glob.glob(os.path.join(RES, '*_sub.json'))):
            if a.filter in os.path.basename(f):
                r = json.load(open(f))
                print(row(r['tag'], r['sub']))
        return
    print(f'{a.split}: median NMSE / late NMSE / spectral error per cut (0.5, 1, 2, 3 ps); '
          'last column: NMSE at the 1 ps cut on runs whose first carrier step comes after it\n')
    print('| model | ' + ' | '.join(f'cut {c/100:g} ps' for c in CUTS) + ' | 1 ps, step after |')
    print('|---' * (len(CUTS) + 2) + '|')
    b = os.path.join(RES, 'baselines' + a.filter + '.json')
    if os.path.exists(b):
        for k, r in json.load(open(b)).get(a.split, {}).items():
            print(row(k, r))
    for f in sorted(glob.glob(os.path.join(RES, '*.json'))):
        if 'baselines' in f or 'smoke' in f or a.filter not in os.path.basename(f):
            continue
        r = json.load(open(f))
        print(row(f'{r["tag"]} ({r["nparam"]/1e6:.2f} M, {r["ntrain"]} runs)', r[a.split]))


if __name__ == '__main__':
    main()
