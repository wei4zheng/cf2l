"""Reduce the completed simulation runs to simulations/results/counts.csv.

Run this after the four programs formal/code/run.py, supplement/run.py,
confounding/run.py and threshold_smooth/run.py have finished. Each row of the
output gives, for one design and one test, the number of data sets in which an
inverted U was reported and the number of data sets.

Tests: selected and selected_wide are the main version (learners chosen by
cross-validation) with the narrower and the wider search for the breakpoint,
linear and linear_wide use linear adjustment, and two_lines, quadratic and
end_slopes are the comparison procedures. undetermined counts the data sets in
which the main version did not reach a conclusion. agree5 and agree20 count the
data sets in which two random seeds led to the same conclusion.
"""
import argparse
import csv
import importlib.util
import json
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(1, str(HERE.parent))
sys.dont_write_bytecode = True
FAMILIES = {'formal': 24700, 'supplement': 4000, 'confounding': 600, 'threshold_smooth': 2000}
NAMES = dict(split_cv='selected', auto='selected_wide', split_linear='linear',
             cv='selected', cv_auto='selected_wide', linear_auto='linear_wide',
             cv_narrow='selected', cv_wide='selected_wide', linear_narrow='linear',
             linear_wide='linear_wide', linear='linear', two_lines='two_lines',
             quadratic='quadratic', lind_mehlum='end_slopes')
SHAPES = {1: 'threshold_2000', 2: 'smooth_2000', 3: 'threshold_5000', 4: 'smooth_5000'}


def load_confounding():
    spec = importlib.util.spec_from_file_location('confounding_run', HERE/'confounding'/'run.py')
    sys.path.insert(0, str(HERE/'confounding'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def results(family, row, make):
    """Yield (case, test, reported) for one data set."""
    if family == 'formal':
        case = row['group']+'_'+row['g']
        for name, r in row['methods'].items():
            if name in NAMES:
                yield case, NAMES[name], r['hit']
        yield case, 'undetermined', row['methods']['split_cv']['verdict'] == 'undetermined'
        return
    if family == 'threshold_smooth':
        case = SHAPES[row['j']]
        yield case, 'selected', row['original']['cv']['hit']
        yield case, 'linear', row['original']['linear']['hit']
        if 'auto' in row:
            yield case, 'selected_wide', row['auto']['cv']['hit']
        for name in ('two_lines', 'quadratic', 'lind_mehlum'):
            yield case, NAMES[name], row['other'][name]
        return
    m = row['methods']
    if family == 'supplement' and row['group'] == 'S':
        case = f"seeds_{row['g']}"
        for n in (5, 20):
            yield case, f'agree{n}', m[f'cv{n}_1']['verdict'] == m[f'cv{n}_2']['verdict']
        return
    if family == 'supplement':
        case = f"few_clusters_{row['g']}_{row['G']}" if row['group'] == 'T' else 'unobserved_5000'
        for name, r in m.items():
            yield case, NAMES[name], r['hit']
        if row['group'] == 'T':
            return
    else:
        # The paper uses group B, the unobserved confounder with 20,000 observations.
        if row['group'] != 'B':
            return
        case = 'unobserved_20000'
        for name, r in m.items():
            yield case, NAMES[name], r['hit'] if name == 'two_lines' else r['verdict'] == 'inverted_u'
    import numpy as np
    from cf2l import quadratic, lind_mehlum
    data = make(row.get('case', 'V1'), row['n'], 100, np.random.default_rng(row['seed']))
    yield case, 'quadratic', quadratic(*data)['hit']
    yield case, 'end_slopes', lind_mehlum(*data)['hit']


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--output', type=Path, default=HERE/'results'/'counts.csv')
    args = parser.parse_args()
    make = load_confounding().make
    counts = defaultdict(list)
    for family, total in FAMILIES.items():
        paths = sorted((HERE/family/'results'/'rows').glob('*.json'))
        if len(paths) != total:
            raise SystemExit(f'{family}: {len(paths)} of {total} data sets are finished')
        for p in paths:
            for case, name, reported in results(family, json.loads(p.read_bytes()), make):
                counts[case, name].append(bool(reported))
        print(family, total, flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('w', newline='', encoding='utf8') as stream:
        writer = csv.writer(stream)
        writer.writerow(['case', 'test', 'reported', 'data_sets'])
        writer.writerows([case, name, sum(v), len(v)] for (case, name), v in sorted(counts.items()))
