"""Write Table S2 from simulations/results/counts.csv and print the figures quoted in Supplement S2."""
import argparse
import csv
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COLUMNS = ['Scenario', 'n', 'Main version', 'Linear version', 'Two lines', 'Quadratic', 'End slopes']
# Label, sample size and case in counts.csv. The case codes are those of simulations/formal/code/cases.py.
ROWS = [
    ('Inverted U',),
    ('Asymmetric, peak at 0.25', 2000, 'A_G2'),
    ('Asymmetric, peak at 0.25', 5000, 'B_G2'),
    ('Asymmetric, peak at 0.25, 30 clusters', 2000, 'D_C3'),
    ('Wide, peak at 0.78', 5000, 'B_E1'),
    ('Narrow, peak at 0.88', 5000, 'B_P1'),
    ('No inverted U',),
    ('Rise, plateau from 0.40', 2000, 'A_G4'),
    ('Rise, plateau from 0.40', 5000, 'B_G4'),
    ('Logarithmic rise, skewed X', 5000, 'B_K2'),
    ('No effect, mixed nonlinear confounding', 2000, 'A_G8'),
    ('No effect, mixed nonlinear confounding', 5000, 'B_G8'),
    ('No effect, threshold confounding', 2000, 'threshold_2000'),
    ('No effect, threshold confounding', 5000, 'threshold_5000'),
    ('No effect, smooth confounding, not polynomial', 2000, 'smooth_2000'),
    ('No effect, smooth confounding, not polynomial', 5000, 'smooth_5000'),
    ('Failure cases, no effect of X',),
    ('Product of three controls', 2000, 'C_O2'),
    ('Unobserved confounder', 2000, 'C_V1'),
    ('Unobserved confounder', 5000, 'unobserved_5000'),
    ('Unobserved confounder', 20000, 'unobserved_20000'),
]
NOTE = ('Each row rests on 500 or 1000 data sets, except for the row with n = 20,000, which rests on 200. The main version and '
        'the linear version use five random splits, and the other three procedures use the whole data set. The breakpoint is '
        'searched between the 20th and 80th percentiles of X. Figures in parentheses use the wider search range of the analyses '
        'in the main text (Section S2.1, step 3), which runs from about the 6th to the 94th percentile for n = 5000 and from the '
        '5th to the 95th for n = 20,000. In rows with n = 5000 and 1000 data sets, the linear version was run on the first 500. '
        'Two lines is the test of Simonsohn (2018) with clustered standard errors, and end slopes is the test of Lind and '
        'Mehlum (2010). Quadratic requires a significant positive linear term and a significant negative squared term. The '
        'threshold and smooth designs and the rows with an unobserved confounder and n = 5000 or 20,000 were added after the '
        'main run.')
# The combinations without an inverted U to which the pass criteria applied.
LARGE = ['B_'+g for g in ('G4', 'K1', 'K2', 'G8', 'U1', 'R75')]
CRITERIA = (['R_'+g for g in ('R60', 'R70', 'R75', 'R80', 'R85', 'R89', 'Q75', 'N75')]
            + ['A_'+g for g in ('G4', 'K1', 'K2', 'G8', 'U1', 'S1')] + LARGE + ['D_C1', 'D_C2'])


def share(counts, case, test):
    hits, total = counts[case, test]
    return Decimal(100*hits)/total


def shown(counts, case, test):
    value = share(counts, case, test).quantize(Decimal('0.1'), rounding=ROUND_HALF_UP)
    return str(value).removesuffix('.0') if value in (0, 100) else str(value)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT/'paper'/'tables')
    out = parser.parse_args().output
    with (ROOT/'simulations'/'results'/'counts.csv').open(encoding='utf8', newline='') as stream:
        counts = {(r['case'], r['test']): (int(r['reported']), int(r['data_sets'])) for r in csv.DictReader(stream)}
    lines = [COLUMNS]
    for label, *rest in ROWS:
        if not rest:
            lines.append([label]+['']*(len(COLUMNS)-1))
            continue
        n, case = rest
        main = shown(counts, case, 'selected')
        if n >= 5000:
            main += f" ({shown(counts, case, 'selected_wide')})"
        lines.append([label, f'{n:,}', main,
                      *[shown(counts, case, t) for t in ('linear', 'two_lines', 'quadratic', 'end_slopes')]])
    lines += [['']*len(COLUMNS), ['Notes', NOTE]+['']*(len(COLUMNS)-2)]
    out.mkdir(parents=True, exist_ok=True)
    with (out/'TableS2.csv').open('w', newline='', encoding='utf-8-sig') as stream:
        csv.writer(stream).writerows(lines)

    top = max(CRITERIA, key=lambda c: share(counts, c, 'selected'))
    print(f"Combinations without an inverted U: {len(CRITERIA)}, highest rate {shown(counts, top, 'selected')}% ({top})")
    print('Combinations in which every result was undetermined:',
          ', '.join(c for c in CRITERIA if share(counts, c, 'undetermined') == 100))
    top = max(LARGE, key=lambda c: share(counts, c, 'selected_wide'))
    print(f"Wider search, {len(LARGE)} scenarios with n = 5,000: highest rate {shown(counts, top, 'selected_wide')}% ({top})")
    seeds = sorted({case for case, _ in counts if case.startswith('seeds_')})
    for test, splits in (('agree5', 5), ('agree20', 20)):
        values = [share(counts, c, test) for c in seeds]
        print(f'Two seeds agree with {splits} splits: {min(values):.1f}% to {max(values):.1f}% in {len(seeds)} scenarios')
