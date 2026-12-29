"""Write Tables D3, D4, D5, D7, D8, D15, D16 and D17 as CSV files."""
import sys
from pathlib import Path
if __name__ == "__main__" and Path(__file__).name == 'gain_tables.py' and ('--help' in sys.argv or '-h' in sys.argv):
    print('Write Tables D3, D4, D5, D7, D8, D15, D16 and D17 as CSV files.\nUsage: python gain_tables.py')
    raise SystemExit(0)
"""Run with python -I -B. No imports from the original figure directory."""
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from engagement_tables import exposure_panel, publish as publish_panels
import csv
import json
import re

out = Path(__file__).resolve().parent / 'tables'
out.mkdir(exist_ok=True)
root = out.parents[1] / 'analysis'
paths = ('gain/results', 'gain/results2', 'scales/results', 'topics/results')
dash = '—'
holm = 'Holm-adjusted p (one-sided)'
modes = ('all', 'cap')
ys = ('Y1', 'Y2', 'Y3')
names = ('Stay rate', 'Long view', 'Like')
topics = dict(zip('food beauty fashion cars travel home_and_real_estate digital_technology'.split(),
                  ('food','beauty','fashion','automobiles','travel','home and real estate','digital technology')))

def load():
    return [json.loads((root / p / 'results.json').read_bytes()) for p in paths]

def f(x, d=2):
    return dash if x is None else format(x, f'z.{d}f')

def pval(x):
    return '<0.001' if x < .001 else f(x, 3)

def est(x, se, d=2):
    return f'{f(x,d)} ({f(se,d)})'

def ci(bounds, d=2):
    return '[' + ', '.join(f(v,d) for v in bounds) + ']'

def publish(no, title, header, rows, note):
    write_table(no, title, [(None, header, rows)], note)

def write_table(no, title, panels, note):
    width = len(panels[0][1])
    lines = []
    text = [f'# Table D{no}. {title}', '']
    for label, header, rows in panels:
        assert len(header) == width and all(len(row) == width for row in rows)
        if label:
            lines.append([label])
            text.extend(['## '+label, ''])
        lines.extend([header, *rows, []])
        for row in [header, ['---']*width, *rows]:
            text.append('| ' + ' | '.join(map(str,row)) + ' |')
        text.append('')
    lines.append(['Notes', note])
    with (out / f'TableD{no}.csv').open('w', newline='', encoding='utf-8-sig') as file:
        csv.writer(file).writerows(r + ['']*(width-len(r)) for r in lines)
    md = '\n'.join([*text, '*Notes.* '+note, ''])
    md = re.sub(r'(?<![\w.,])\d{4,}\b(?!\.\d)', lambda m: m[0] if m[0]=='2022' else format(int(m[0]),','), md)
    md = re.sub(r'(?<!\w)-(?=\d)', '−', md)
    assert not re.search(r'[\u4e00-\u9fff]|\b(?:O1|cap|LL|LP|GS|effect_shape|ΔM|None|nan)\b', md)

gain_source = root / 'gain_two_segment/results/results.json'
samples = {'common_period':'All videos', 'comparison':'≥10 exposures per mode'}
outcomes = {'Y1':'Difference in stay rates', 'Y2':'Difference in log odds of staying',
            'Y3':'Difference in long view rates'}
methods = {'cv':'Cross-validated', 'linear':'Linear'}
results = {'inverted_u':'Inverted U', 'not_supported':'Not supported', 'undetermined':'Undetermined'}

def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as file:
        return list(csv.reader(file))

def segments():
    original = exposure_panel()
    data = json.loads(gain_source.read_bytes())
    counts = data['counts']
    header = ['Sample','Outcome','Method','Videos','Creators','Combined p','Result',
              'Median breakpoint (s)','Breakpoint range (s)']
    rows = [[samples[t['sample']], outcomes[t['Y']], methods[t['learner']], t['n'], t['authors'],
             f(t['p'],3), results[t['verdict']], f(t['cut_median']), ci(t['cut_range_seconds'])]
            for t in data['tests']]
    note = original[-1][1].replace('The main sample', 'In Panel (a), the main sample').replace(
        'The replication tests', 'In Panel (a), the replication tests').replace(
        'across 20 splits. ', 'across 20 splits. The breakpoint range in Panel (b) gives the smallest and the largest '
        'breakpoint over the 20 splits and is not a confidence interval. ')
    note += (f" In Panel (b), each observation represents one video. Each outcome is the value under algorithmic "
             "exposure minus the value under random exposure for the same video. The full sample covers 22 April "
             f"to 8 May 2022 and includes {counts['videos']:,} videos by {counts['authors']:,} creators. "
             "Both sample splitting and clustering are by creator. Across 20 splits, the combined p-value is "
             "min(1, 2 × median of the split-specific p-values). For each exposure mode, the log odds of staying "
             "use a continuity correction of 0.5 added to both the count of stays and the count of non-stays. "
             "Video controls include upload type, music type, portrait orientation and frame pixel count.")
    write_table(4, 'Two-segment tests of an inverted U',
                [('(a) Exposure level', original[0], original[1:-2]),
                 ('(b) Recommendation gain (video level)', header, rows)], note)

def verify_segments():
    raw = read_csv(out/'TableD4.csv')
    src = exposure_panel()[:-2]
    assert raw[0][0]=='(a) Exposure level' and raw[1:1+len(src)] == src
    start = len(src)+2
    assert raw[start][0]=='(b) Recommendation gain (video level)'
    assert raw[start+1] == 'Sample|Outcome|Method|Videos|Creators|Combined p|Result|Median breakpoint (s)|Breakpoint range (s)'.split('|')
    data = json.loads(gain_source.read_bytes())
    rows = raw[start+2:-2]
    assert len(rows)==len(data['tests'])==8 and all(len(r)==9 for r in raw)
    assert len({(t['sample'],t['Y'],t['learner']) for t in data['tests']})==8
    for i,(row,t) in enumerate(zip(rows,data['tests']),1):
        lo,hi = t['cut_range_seconds']
        assert t['valid_splits']==20
        expected = [samples[t['sample']],outcomes[t['Y']],methods[t['learner']],str(t['n']),
                    str(t['authors']),format(t['p'],'.3f'),results[t['verdict']],
                    format(t['cut_median'],'.2f'),f'[{lo:.2f}, {hi:.2f}]']
        assert row==expected,(i,row,expected)
    counts = data['counts']
    assert f"{counts['videos']:,} videos by {counts['authors']:,} creators" in raw[-1][1]
    a,b = sum(map(len,src)),sum(map(len,rows))
    print(f'Table D4: A {a} cells including header, B {b} cells plus 2 sample counts, mismatches 0')
    return a,b

def edges(b):
    return [round(x[0]) for x in b['bins']] + [round(b['bins'][-1][1])]

def gnotes(b):
    v = list(map(str, edges(b)[:-1]))
    return 'G1 to G10 denote duration groups 1 to 10, which start at approximately '+', '.join(v[:-1])+' and '+v[-1]+' s, respectively. '

def common(b):
    m = b['all']['meta']
    return (gnotes(b) + f"The sample covers 22 April to 8 May 2022 and includes {m['videos_before']:,} videos by "
            f"{m['authors']:,} creators, with {m['R']:,} random and {m['S']:,} algorithmic exposures. "
            "Fixed-effects coefficients measure how much the gain from algorithmic over random exposure differs "
            "from the gain in G1, the reference group, in percentage points (pp). Models include viewer and video "
            "fixed effects and the reduced set of controls. Standard errors in parentheses are clustered by creator. "
            f"After singleton removal, the models use {m['N']:,} exposures under “All exposures” and {b['cap']['meta']['N']:,} "
            "under “Up to 20 per video” (at most 20 exposures per video). For each contrast and exposure limit separately, "
            "the Holm correction covers four outcomes (stay rate, long view, profile visit and like).")

def weighted(g, i, contrast=False):
    key, bounds = ('diff','dci') if contrast else ('b','ci')
    cells = []
    for k, d in enumerate((2,3,3)):
        cells.extend([f(g[key][k][i],d), ci(g[bounds][k][i],d)])
    return cells

def gains(no, b, c):
    stay = no == 3
    g = c['GS']
    keys = ['O1'] if stay else ['G1','G5','G3']
    models = [b[m]['results'][k] for k in keys for m in modes]
    rows = []
    for i in range(10):
        row = [f'G{i+1}']
        if stay:
            row.append(g['nv'][i])
        row.extend('0' if not i else est(r['beta'][i],r['se'][i]) for r in models)
        if stay:
            row.extend([f(100*g['r'][i]), f(100*g['a'][i]), *weighted(g,i)])
        rows.append(row)
    for j, ref in enumerate((1,10)):
        tests = [r[f'six{ref}'] for r in models]
        for label, render in [(f'G6 minus G{ref}', lambda t: est(t['diff'],t['se'])),
                              ('t', lambda t: f(t['t'])), (holm, lambda t: pval(t['holm']))]:
            row = [label] + ([dash] if stay else []) + list(map(render,tests))
            if stay:
                row.extend([dash,dash]+(weighted(g,j,True) if label.startswith('G6') else [dash]*6))
            rows.append(row)
    if stay:
        header = ['Duration group','Videos','Fixed effects, all exposures (pp)','Fixed effects, up to 20 per video (pp)',
                  'Stay rate, random exposure (%)','Stay rate, algorithmic exposure (%)',
                  'Difference (pp)','95% CI (pp)','Rate ratio','95% CI (ratio)','Log-odds difference','95% CI (log odds)']
        note = (common(b) + " The two stay rates and the last three measures use video weights of nₐ × nᵣ / (nₐ + nᵣ), "
                "where nₐ and nᵣ count algorithmic and random exposures per video. Differences subtract the random "
                "value from the algorithmic value. The rate ratio divides the algorithmic rate by the random rate. "
                "These group levels need not equal the fixed-effects estimates relative to G1. "
                f"Confidence intervals (CIs) use {g['reps']:,} bootstrap samples drawn by creator.")
        publish(no,'Recommendation gain in the stay rate by duration group',header,rows,note)
    else:
        header = ['Duration group']+[name+', '+mode+' (pp)' for name in ('Long view','Profile visit','Like')
                                     for mode in ('all exposures','up to 20 per video')]
        publish(no,'Recommendation gain for other engagement measures',header,rows,common(b))


checks=json.loads((root/'content_checks/results/results.json').read_bytes())
two_label='Holm-adjusted p, two-way clustering'
def two_way(keys,j):
    return [pval(checks[k]['two']['tests'][j]['holm']) for k in keys]

def taste(a,b,c):
    fe, log, linear, fit, n = a['L1'], c['LL'], c['LP'], b['L2'], c['L1']
    header = ['Duration group','Exposures','Stay rate (%)','Linear, fixed effects (pp)','Logit coefficient',
              'Average marginal effect (pp)','Linear, same controls as logit model (pp)',
              'Mean taste fit, algorithmic minus random exposure']
    keys=['linear','logit','ame_logit','LP']
    rows=[]
    for i in range(10):
        models=[checks[k]['one'] for k in keys]
        cells=[est(m['beta'][i],m['se'][i],d) for m,d in zip(models,[2,3,2,2])]
        rows.append([f'G{i+1}',n['N'][i],f(n['rate'][i]),*cells,est(fit['beta'][i],fit['se'][i],3)])
    rows.append(['Pooled',dash,dash,est(fe['pool'],fe['pool_se']),dash,dash,dash,dash])
    for j, ref in enumerate((1,10)):
        tests=[checks[k]['one']['tests'][j] for k in keys]+[fit['pair'][j]]
        rows.append([f'G5–G7 minus G{ref}',dash,dash,*[est(t['diff'],t['se'],d) for t,d in zip(tests,[2,3,2,2,3])]])
        rows.append([holm,dash,dash,*[pval(t['holm']) for t in tests]])
        rows.append([two_label,dash,dash,*two_way(keys,j),dash])
    note = (gnotes(b)+f"The staying models use {n['n']:,} random exposures of {n['videos']:,} videos to "
            f"{n['G']:,} viewers. Taste fit ranges from 0 to 1. The first linear model includes viewer and video "
            "fixed effects. The logit model and the second linear model replace these effects with the viewer's earlier "
            "stay rate, the stay rate of the video in other random exposures and date indicators. Both linear models report coefficients in percentage "
            "points (pp), as does the logit model for its average marginal effects. Each contrast uses the equally weighted mean of "
            "the coefficients for G5–G7. Standard errors in parentheses are clustered by viewer, and those of the average "
            "marginal effects come from the delta method. Two-way clustering is by viewer and creator. The last column compares "
            "mean taste fit across exposure modes, uses up to 20 exposures per video per mode and clusters by creator "
            f"(N = {fit['n']:,}); its algorithmic exposures are restricted to 22 April to 8 May 2022, while its random "
            "exposures cover all dates in the main sample. Dashes indicate statistics that do not apply or were not computed.")
    publish(5,'Taste fit and staying under random exposure, by duration group',header,rows,note)

prefixes = ('P2 · five_groups(number1group_equals0)','consumption · right_tail','subsample · overall_gain','consumption×five_groups×algorithm · joint_test',
            'common_period · consumption_category','common_period · seven_categories','pooled · overall_gain_and_difference')

def section(d, prefix):
    table, = [t for t in d['tables'] if t['title'].startswith(prefix)]
    return table['rows']

def select(rows, **filters):
    match, = [r for r in rows if all(r[k]==v for k,v in filters.items())]
    return match

def consumption(b,d):
    groups, tail, overall, joint, sample, categories, pooled = [section(d,p) for p in prefixes]
    limits = edges(b)[::2]
    header = ['Duration group']+[f'{kind}, {name.lower()} (pp)' for kind in ('Consumption-related','Other') for name in names]
    rows = []
    def value(x):
        return est(x['coefficient'],x['SE'])
    cols = [(flag,y) for flag in (1,0) for y in ys]
    for i,(left,right) in enumerate(zip(limits,limits[1:]),1):
        row = [f'Group {i} ({left}–{right} s)']
        for flag,y in cols:
            row.append('0' if i==1 else value(select(groups,C1=flag,Y=y,item=f'G{i}')))
        rows.append(row)
    for ref in (1,5):
        rows.append([f'Group 3 minus Group {ref}',*[value(select(tail,Y=y,item=f'3−{ref}')) for y in ys],
                     *(rows[2][4:] if ref==1 else [dash]*3)])
    rows.append(['Overall gain (all durations)',*[value(select(overall,C1=flag,Y=y,item='algorithm')) for flag,y in cols]])
    notes = ["Each duration group combines two adjacent groups. Bounds are rounded to the nearest second. "
             "Group coefficients measure recommendation gain relative to Group 1 in percentage points (pp), "
             "with standard errors in parentheses. Overall gains come from separate models for each video type."]
    for flag,label in [(1,'consumption-related'),(0,'other')]:
        r = select(sample,C1=flag,S=0)
        s = select(sample,C1=flag,S=1)
        p = select(groups,C1=flag,Y='Y1',item='G2')
        assert r['video']==s['video']==p['video']
        notes.append(f"The {r['video']:,} {label} videos by {p['creator']:,} creators received {r['exposures']:,} random "
                     f"and {s['exposures']:,} algorithmic exposures.")
    cats = [f"{en} ({select(categories,topic=cn)['video']:,})" for cn,en in topics.items()]
    notes.append("Consumption-related topics were "+', '.join(cats[:-1])+', and '+cats[-1]+'.')
    def ptext(x):
        return 'p < 0.001' if x<.001 else 'p = '+pval(x)
    notes.append("For the stay rate in consumption-related videos, the one-sided Holm-adjusted tests yield "
                 +ptext(select(tail,Y='Y1',item='3−1')['Holm'])+" for Group 3 minus Group 1 and "
                 +ptext(select(tail,Y='Y1',item='3−5')['Holm'])+" for Group 3 minus Group 5.")
    tests, gaps = [], []
    for y,name in zip(ys,names):
        t = select(joint,Y=y)
        p = select(pooled,Y=y,item='consumption_minus_other')
        tests.append(f"F({t['df1']}, {t['df2']:,}) = {f(t['F'])} ({ptext(t['p'])}) for {name.lower()}")
        gaps.append(f"{f(p['coefficient'])} {ci([p['lower'],p['upper']])} for {name.lower()}")
    notes.extend(["Joint tests of the interaction between video type, duration group and exposure mode gave "
                  +tests[0]+", "+tests[1]+", and "+tests[2]+".",
                  "Pooled estimates of the difference in overall gain (consumption-related minus other) in pp "
                  "with 95% confidence intervals were "+gaps[0]+", "+gaps[1]+", and "+gaps[2]+".",
                  "The pooled model estimates these contrasts directly, so subtracting the separate estimates in the "
                  "last row gives different values. Dashes indicate unavailable contrasts."])
    publish(7,'Recommendation gain in consumption-related and other videos',header,rows,' '.join(notes))


def verify():
    a,b,c,d = load()
    stats = {}
    tables = {}
    for no in (3,5,7,8):
        with (out/f'TableD{no}.csv').open(encoding='utf-8-sig',newline='') as file:
            raw = list(csv.reader(file))
        rows = tables[no] = raw[1:-2]
        assert raw[-2]==['']*len(raw[0]) and raw[-1][0]=='Notes' and not any(raw[-1][2:])
        assert len(rows)=={3:16,5:17,7:8,8:16}[no]
        assert all(len(row)==len(raw[0])=={3:12,5:8,7:7,8:7}[no] for row in rows)
        expected = {}
        def num(x,prec=2):
            if prec=='p':
                return '<0.001' if x<.001 else format(x,'.3f')
            return format(x,f'z.{prec}f')
        def check(i,j,x,prec=2,se=None,bounds=None):
            s = num(x,prec)
            if se is not None:
                s += ' (' + (dash if se==dash else num(se,prec)) + ')'
            if bounds is not None:
                s = '[' + s + ', ' + num(bounds,prec) + ']'
            assert (i,j) not in expected
            expected[i,j] = s
        starts = [str(round(v[0])) for v in b['bins']]
        note = ['1','10','1','10',*starts]
        if no in (3,8):
            for j,(key,mode) in enumerate(([('O1','all'),('O1','cap')] if no==3 else
                   [('G1','all'),('G1','cap'),('G5','all'),('G5','cap'),('G3','all'),('G3','cap')]),2 if no==3 else 1):
                model = b[mode]['results'][key]
                assert model['beta'][0]==0
                check(0,j,model['beta'][0],0)
                for i in range(1,10):
                    check(i,j,model['beta'][i],se=model['se'][i])
                for i,k in [(10,'six1'),(13,'six10')]:
                    t = model[k]
                    check(i,j,t['diff'],se=t['se'])
                    check(i+1,j,t['t'])
                    check(i+2,j,t['holm'],'p')
            g = c['GS']
            note += ['22','8','2022',g['videos'],g['G'],b['sample']['R_both'],b['sample']['S_both'],
                     '1',b['all']['meta']['N'],b['cap']['meta']['N'],'20','20']
            if no==3:
                for i in range(10):
                    check(i,1,g['nv'][i],0)
                    check(i,4,g['r'][i]*100)
                    check(i,5,g['a'][i]*100)
                for k,j,prec in [(0,6,2),(1,8,3),(2,10,3)]:
                    for i in [*range(10),10,13]:
                        idx = i if i<10 else int(i==13)
                        check(i,j,g['b' if i<10 else 'diff'][k][idx],prec)
                        lo,hi = g['ci' if i<10 else 'dci'][k][idx]
                        check(i,j+1,lo,prec,bounds=hi)
                note += ['1',g['reps']]
        elif no==5:
            l = c['L1']
            for i in range(10):
                check(i,1,l['N'][i],0)
                check(i,2,l['rate'][i])
                check(i,5,c['LL']['ame'][i],se=checks['ame_logit']['one']['se'][i])
            for k,i in enumerate((11,14)):
                t=checks['ame_logit']['one']['tests'][k]
                check(i,5,t['diff'],se=t['se'])
                check(i+1,5,t['holm'],'p')
                for j,key in enumerate(['linear','logit','ame_logit','LP'],3):
                    check(i+2,j,checks[key]['two']['tests'][k]['holm'],'p')
            check(10,3,a['L1']['pool'],se=a['L1']['pool_se'])
            for j,r,prec in [(3,a['L1'],2),(4,c['LL'],3),(6,c['LP'],2),(7,b['L2'],3)]:
                for i,x in enumerate(r['b' if j in (4,6) else 'beta']):
                    check(i,j,x,prec,r['se'][i])
                for k,i in enumerate((11,14)):
                    if 'tests' in r:
                        t = r['tests']
                        check(i,j,t['diff'][k],prec,t['se'][k])
                        check(i+1,j,t['holm'][k],'p')
                    else:
                        t = r['pair'][k]
                        check(i,j,t['diff'],prec,t['se'])
                        check(i+1,j,t['holm'],'p')
            note += [l['n'],l['videos'],l['G'],'0','1','5','7','20',b['L2']['n'],'22','8','2022']
        else:
            def get(prefix):
                return section(d,prefix)
            p2 = get('P2 · five_groups(number1group_equals0)')
            for j in range(1,7):
                check(0,j,0,0)
            for r in p2:
                j = int(r['Y'][1]) + (1-r['C1'])*3
                i = int(r['item'][1])-1
                check(i,j,r['coefficient'],se=r['SE'])
                if i==2 and j>3:
                    check(5,j,r['coefficient'],se=r['SE'])
            for r in get('consumption · right_tail'):
                check({'3−1':5,'3−5':6}[r['item']],int(r['Y'][1]),r['coefficient'],se=r['SE'])
            for r in get('subsample · overall_gain'):
                check(7,int(r['Y'][1])+(1-r['C1'])*3,r['coefficient'],se=r['SE'])
            note = ['1']
            for flag in (1,0):
                v = sorted([r for r in get('common_period · consumption_category') if r['C1']==flag],key=lambda r:r['S'])
                authors, = {r['creator'] for r in p2 if r['C1']==flag}
                note += [v[1]['video'],authors,v[0]['exposures'],v[1]['exposures']]
            counts = {r['topic']:r['video'] for r in get('common_period · seven_categories')}
            note += [counts[k] for k in 'food beauty fashion cars travel home_and_real_estate digital_technology'.split()]
            for r in sorted(get('consumption · right_tail'),key=lambda r:r['item']):
                if r['Y']=='Y1':
                    note += [num(r['Holm'],'p'),'3',r['item'][-1]]
            for r in sorted(get('consumption×five_groups×algorithm · joint_test'),key=lambda r:r['Y']):
                note += [r['df1'],r['df2'],num(r['F']),num(r['p'],'p')]
            note += ['95']
            for r in sorted(get('pooled · overall_gain_and_difference'),key=lambda r:r['Y']):
                if r['item']=='consumption_minus_other':
                    note += [num(r[k]) for k in ('coefficient','lower','upper')]
        pattern = r'<?-?\d+(?:\.\d+)?'
        actual = re.findall(pattern,raw[-1][1].replace(',','').replace('< ', '<'))
        wanted = list(map(str,note))
        errors = []
        count = 0
        for i,row in enumerate(rows):
            for j,cell in enumerate(row[1:],1):
                target = expected.pop((i,j),dash)
                count += len(re.findall(pattern,cell))
                if cell!=target:
                    errors.append((i+2,j+1,cell,target))
        assert not expected
        from itertools import zip_longest
        errors.extend(('note',i,x,y) for i,(x,y) in enumerate(zip_longest(actual,wanted)) if x!=y)
        stats[no] = count,len(actual),len(errors)
        print(f'Table D{no}: body {count}, notes {len(actual)}, total {count+len(actual)}, mismatches {len(errors)}')
        assert not errors, errors
    anchors(tables)
    return stats

def anchors(tables):
    t,u,v,w = (tables[n] for n in (3,5,7,8))
    def points(rows,j,indices):
        return [rows[i][j].split()[0] for i in indices]
    assert t[5][2]=='8.97 (1.12)' and t[9][2].startswith('3.70 (') and t[13][2]=='5.27 (1.05)'
    assert t[5][3].startswith('7.98 (')
    assert points(t,6,[0,5,9])==['19.16','31.93','24.76']
    assert t[10][6:8]==['12.77','[9.83, 15.66]']
    assert [format(float(x),'.2f') for x in points(t,8,[0,5,9])]==['1.80','2.41','2.16']
    assert points(u,4,[*range(10),11,14])=='0.694 0.698 0.703 0.874 0.749 0.880 0.828 0.861 0.898 0.710 0.125 0.109'.split()
    assert points(v,1,[0,1,2,3,4,6])=='0 4.59 8.93 5.32 3.64 5.29'.split()
    assert [w[5][1].split()[0],w[5][3].split()[0],w[9][5].split()[0]]==['10.72','1.33','-1.49']
    print('All anchors passed.')

if __name__ == '__main__':
    a,b,c,d = load()
    gains(3,b,c)
    segments()
    taste(a,b,c)
    consumption(b,d)
    gains(8,b,c)
    verify()
    verify_segments()


import csv
import json
import re
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding='utf-8')
out = Path(__file__).resolve().parent / 'tables'
out.mkdir(exist_ok=True)
root = out.parent.parent / 'analysis'
dash = '—'


def load(path):
    return json.loads((root / path).read_text('utf-8'))


fine_results = load('fine_taste/results/results.json')
fine_gain = load('fine_taste/results_g/results.json')
matched_gain = load('fine_taste/results_g/original_matched.json')
OLD3 = load('gain/results2/results.json')
with (out / 'TableD5.csv').open(encoding='utf-8-sig', newline='') as file:
    table5 = list(csv.reader(file))
table5=[row for row in table5 if row[0]!=two_label]


def f(x, d=2):
    return format(x, f'z.{d}f')


def pval(x):
    return '<0.001' if x < .001 else f(x, 3)


def est(x, se, d=2):
    return f'{f(x, d)} ({f(se, d)})'


def share(pct, interval):
    return [f'{f(p, 1)} [{f(a, 1)}, {f(b, 1)}]' for p, (a, b) in zip(pct, interval, strict=True)]



m2 = fine_results['unrestricted_M2']
L1, L2, LL = m2['L1'], m2['L2'], m2['LL']
header_a = ['Duration group', 'First measure: linear, fixed effects (pp)', 'Finer measure: linear, fixed effects (pp)',
            'First measure: logit coefficient', 'Finer measure: logit coefficient',
            'Finer measure: mean taste fit, algorithmic minus random exposure']
labels = [f'G{i}' for i in range(1, 11)] + ['Pooled', 'G5–G7 minus G1', 'Holm-adjusted p (one-sided)',
                                            'G5–G7 minus G10', 'Holm-adjusted p (one-sided)']
assert [r[0] for r in table5[1:16]] == labels
col_lin, col_logit = (table5[0].index(k) for k in ('Linear, fixed effects (pp)', 'Logit coefficient'))
old_lin = [r[col_lin] for r in table5[1:16]]
old_logit = [r[col_logit] for r in table5[1:16]]


def contrasts(pair, d):
    cells = []
    for x in pair:
        cells += [est(x['diff'], x['se'], d), pval(x['holm'])]
    return cells


new_lin = [est(b, s) for b, s in zip(L1['beta'], L1['se'], strict=True)]
new_lin += [est(L1['pool'], L1['pool'] / L1['t'])] + contrasts(L1['pair'], 2)
new_logit = [est(b, s, 3) for b, s in zip(LL['b'], LL['se'], strict=True)] + [dash] + contrasts(LL['tests'], 3)
new_fit = [est(b, s, 3) for b, s in zip(L2['delta'], L2['se'], strict=True)] + [dash] + contrasts(L2['pair'], 3)
old_sample = fine_gain['matched_M2']['A']['sample']
rows_a = [list(r) for r in zip(labels, old_lin, new_lin, old_logit, new_logit, new_fit, strict=True)]
for label, old, new in [('Viewers', old_sample['viewer'], L1['G']), ('Random exposures', old_sample['random'], L1['N'])]:
    rows_a.append([label, f'{old:,}', f'{new:,}', f'{old:,}', f'{new:,}', dash])


header_b = ['Measure', "Viewer's earlier stay rate computed from", 'G5–G7 minus G1', 'Holm-adjusted p (one-sided)',
            'G5–G7 minus G10', 'Holm-adjusted p (one-sided)']
rows_b = []
for measure, source, key in [('First measure', 'Videos of the pool', 'oldMPure'), ('First measure', 'All videos', 'oldM27K'),
                             ('Finer measure', 'Videos of the pool', 'M2Pure'), ('Finer measure', 'All videos', 'M227K')]:
    row = [measure, source]
    for x in fine_gain['posthoc_logit'][key]['contrast']:
        row += [est(x['difference'], x['se'], 3), pval(x['Holm'])]
    rows_b.append(row)


header_c = ['Measure', 'Estimate', 'Group 6 minus group 1', 'Group 6 minus group 10']
first, finer, joint = 'First measure', 'Finer measure', 'Finer measure with earlier staying in the topic'
inside = 'Within the model of the gain, '
old_l3, S_old, S_new = OLD3['L3']['common_period'], matched_gain['S'], fine_gain['unrestricted_M2']['S']
rows_c = [
    [first, 'Product of coefficient and difference in means', *share(old_l3['pct'], old_l3['interval'])],
    [first, inside + 'linear', *share(S_old['linear']['share'], S_old['linear']['shareinterval'])],
    [first, inside + 'twelve steps', *share(S_old['binned']['share'], S_old['binned']['shareinterval'])],
    [finer, 'Product of coefficient and difference in means', *share(m2['L3']['pct'], m2['L3']['interval'])],
    [finer, 'Product, ten steps', *share(fine_results['unrestricted_binned']['L3']['pct'], fine_results['unrestricted_binned']['L3']['interval'])],
    [finer, inside + 'linear', *share(S_new['linear']['share'], S_new['linear']['shareinterval'])],
    [finer, inside + 'twelve steps', *share(S_new['binned']['share'], S_new['binned']['shareinterval'])],
    [joint, 'Product of coefficients and differences in means', *share(fine_results['unrestricted_joint']['L3']['pct'], fine_results['unrestricted_joint']['L3']['interval'])],
    [joint, inside + 'linear', *share(S_new['joint']['share'], S_new['joint']['shareinterval'])],
]


gain_old, gain_new = matched_gain['gain'], fine_gain['unrestricted_M2']['gain']
same, whole = fine_gain['matched_M2']['S']['linear']['share'], fine_gain['unrestricted_M2']['A']
n = {
    'actual': [f(x) for x in m2['L3']['actual']],
    'viewers': [f"{g['sample']['viewer']:,}" for g in (gain_old, gain_new)],
    'old': [f(x['difference']) for x in gain_old['contrast']],
    'new': [f(x['difference']) for x in gain_new['contrast']],
    'same': [f(x, 1) for x in same],
    'lin': [f(x, 1) for x in whole['linear']['share']],
    'step': [f(x, 1) for x in whole['binned']['share']],
}
note="The first measure uses first-level topic categories and the exposures of the videos of the pool from 8 to 21 April. The finer measure uses second-level topic categories and all videos shown in that period. Both range from 0 to 1. G1 to G10 denote duration groups 1 to 10, defined as in Table D5, and pp denotes percentage points. Panel (a): the linear models include viewer and video fixed effects, and the logit models control for the viewer's earlier stay rate, the stay rate of the video in other random exposures and the date. The average marginal effects belong to the logit models, with standard errors from the delta method. Standard errors in parentheses are clustered by viewer, and by creator in the last column, which uses at most 20 exposures per video and mode. Two-way clustering is by viewer and creator. Contrasts use the equally weighted mean of the coefficients for G5–G7. Panel (b) compares the two measures on the 13,700 viewers for whom the first measure is defined. In the logit model the viewer's earlier stay rate is computed from the videos of the pool, as in Table D5, or from all videos. The panel was added after the results of Panel (a) were known. Panel (c): the product multiplies the coefficient of taste fit in a duration group by the difference in mean taste fit between the two modes and relates it to the differences in the gain of 8.97 and 5.27 percentage points. Within the model of the gain, an index replaces staying as the outcome: taste fit multiplied by the coefficient of its duration group, or the coefficient of its step, with coefficients from the random exposures of the videos in this model. The model uses 13,700 viewers for the first measure (differences in the gain: 8.79 and 4.76 points) and 26,119 viewers for the finer measure (9.08 and 5.23 points). On the 13,700 viewers, the linear estimate for the finer measure was 10.3% and 19.3%. With coefficients from the random exposures of all videos, the estimates for the finer measure were 10.1% and 17.2% (linear) and 13.8% and 18.1% (twelve steps). Ten steps divide taste fit at its 10th to 90th percentiles, and twelve steps also at its 95th and 99th. Earlier staying in the topic is the viewer's stay rate with videos of the topic from 8 to 21 April, smoothed by adding 10 exposures at the viewer's overall stay rate, minus this overall rate, as a percentile rank. Brackets give the 2.5th and 97.5th percentiles of 300 bootstrap samples of creators. For the product, the difference in the gain is held fixed; within the model of the gain, each sample repeats the estimation of the coefficients, the index and the gain, while the taste-fit scores and the cut points of the steps are held fixed. The rows for the first measure within the model of the gain were computed afterwards for comparison. The threshold set in advance for the rise was 30%. Dashes indicate statistics that do not apply."
count = 0


def same_as(name, got, want):
    global count
    if list(got) != list(want):
        sys.exit(f'unexpected_value {name}\n  observed {list(got)}\n  expected {list(want)}')
    count += len(want)


def heads(cells):
    return [c.split(' ')[0] for c in cells]


same_as('A fine_linear', new_lin, (
    '12.69 (0.45)|13.68 (0.45)|14.37 (0.46)|15.04 (0.45)|14.33 (0.45)|14.47 (0.45)|13.84 (0.44)|12.57 (0.43)|'
    '11.38 (0.43)|10.92 (0.43)|13.33 (0.17)|1.52 (0.51)|0.001|3.29 (0.48)|<0.001').split('|'))
same_as('A fine_measure logit contrast', new_logit[11:], ['0.046 (0.037)', '0.106', '0.113 (0.037)', '0.002'])
same_as('A taste_difference', heads(new_fit[:10]), '0.214 0.228 0.219 0.262 0.279 0.277 0.277 0.272 0.272 0.271'.split())
same_as('A taste_contrast 1', new_fit[11:13], ['0.063 (0.010)', '<0.001'])
same_as('A taste_contrast 2', heads(new_fit[13:]), ['0.007', '0.262'])
same_as('A sample', rows_a[15][1:] + rows_a[16][1:], ['13,700', '26,102'] * 2 + [dash] + ['637,037', '1,035,230'] * 2 + [dash])
same_as('B', [c for r in rows_b for c in heads(r[2:])], (
    '0.125 0.006 0.109 0.015 0.138 0.003 0.113 0.014 0.017 0.365 0.081 0.124 -0.008 0.561 0.086 0.100').split())
same_as('C', [c for r in rows_c for c in r[2:]], [
    '5.3 [0.5, 9.5]', '10.4 [2.9, 18.1]', '4.3 [0.3, 9.1]', '12.9 [5.2, 25.0]', '5.4 [0.6, 11.0]', '14.0 [4.9, 28.3]',
    '14.3 [7.3, 20.0]', '19.9 [7.6, 31.3]', '16.5 [8.4, 23.0]', '19.8 [4.8, 33.1]', '11.0 [4.7, 17.6]', '17.2 [5.9, 31.3]',
    '16.1 [8.4, 24.2]', '20.1 [5.4, 36.7]', '15.9 [8.5, 21.9]', '22.8 [10.8, 35.4]', '12.1 [5.2, 18.9]', '19.3 [7.6, 34.6]'])
same_as('notes', [v for k in n for v in n[k]], (
    '8.97 5.27 13,700 26,119 8.79 4.76 9.08 5.23 10.3 19.3 10.1 17.2 13.8 18.1').split())
same_as('bootstrap_draws', [m2['L3']['draws'], fine_results['unrestricted_binned']['L3']['draws'], fine_results['unrestricted_joint']['L3']['draws'], OLD3['L3']['draws'],
                  fine_gain['sampling']['repetitions'], len(matched_gain['sampling'])], [300] * 6)


old_check = fine_gain['posthoc_logit']['oldMPure']
same_as('Table D5 logit review', old_logit[:10], [est(b, s, 3) for b, s in zip(old_check['coefficient'], old_check['SE'], strict=True)])
same_as('Table D5 logit contrast_review', old_logit[11:], rows_b[0][2:])



effects=[checks[k]['one'] for k in ['ame_logit','ame_fineLL']]
header_a[5:5]=['First measure: average marginal effect (pp)','Finer measure: average marginal effect (pp)']
extra=[[est(m['beta'][i],m['se'][i]) for m in effects] for i in range(10)]+[[dash,dash]]
for j in range(2):
    pair=[m['tests'][j] for m in effects]
    extra.extend([[est(t['diff'],t['se']) for t in pair],[pval(t['holm']) for t in pair]])
extra.extend([row[1:3] for row in rows_a[-2:]])
for row,values in zip(rows_a,extra,strict=True):
    row[5:5]=values
for j in (1,0):
    keys=['linear','fine','logit','fineLL','ame_logit','ame_fineLL']
    rows_a.insert(13+2*j,[two_label,*two_way(keys,j),dash])
header_b=['Model']+header_b
rows_b=[
    ['Linear, fixed effects (pp)',first,dash,*contrasts(checks['linear']['one']['tests'],2)],
    ['Linear, fixed effects (pp)',finer,dash,*contrasts(checks['matched_linear_tests'],2)],
    *[['Logit coefficient']+row for row in rows_b],
    ['Average marginal effect (pp)',first,'Videos of the pool',*contrasts(effects[0]['tests'],2)],
    ['Average marginal effect (pp)',finer,'All videos',*contrasts(checks['ame_sameLL']['one']['tests'],2)]
]
title = 'Taste fit measured from first-level and from second-level topic categories'
panels = [('(a) Taste fit and staying under random exposure, by duration group', header_a, rows_a),
          ('(b) Contrasts for the two measures on the same 13,700 viewers', header_b, rows_b),
          ('(c) Share of the difference in the recommendation gain accounted for (%)', header_c, rows_c)]
width = max(len(h) for _, h, _ in panels)
text, lines = [f'# Table D16. {title}', ''], []
for label, header, rows in panels:
    assert all(len(r) == len(header) for r in rows)
    text += ['## ' + label, '']
    text += ['| ' + ' | '.join(r) + ' |' for r in [header, ['---'] * len(header), *rows]] + ['']
    lines += [[label], header, *rows, []]
lines.append(['Notes', note])
md = re.sub(r'(?<!\w)-(?=\d)', '−', '\n'.join([*text, '*Notes.* ' + note, '']))
assert not re.search(r'[\u4e00-\u9fff]|\b(?:None|nan)\b', md)
with (out / 'TableD16.csv').open('w', newline='', encoding='utf-8-sig') as file:
    csv.writer(file).writerows(r + [''] * (width - len(r)) for r in lines)


with (out / 'TableD16.csv').open(encoding='utf-8-sig', newline='') as file:
    back = list(csv.reader(file))
copied = 0
for a,b in zip([row for row in back[2:19] if row[0]!=two_label],table5[1:16],strict=True):
    assert [a[0], a[1], a[3]] == [b[0], b[col_lin], b[col_logit]], (a, b)
    copied += 2
grid_md = [[c.strip() for c in s.strip('|').split('|')] for s in md.splitlines() if s.startswith('| ') and '---' not in s]
grid_csv = [r[:len(h)] for r, h in
            ((r, h) for (_, h, rows), start in zip(panels, (1, 23, 34)) for r in back[start:start + len(rows) + 1])]
assert grid_md == [[re.sub(r'(?<!\w)-(?=\d)', '−', c) for c in r] for r in grid_csv]
import csv
import json
import re
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding='utf-8')
out = Path(__file__).resolve().parent / 'tables'
out.mkdir(exist_ok=True)
source = out.parent.parent / 'analysis/timing/results'
dash = '—'
timing = json.loads((source / 'results.json').read_text('utf-8'))
timing_extra = json.loads((source / 'supplement.json').read_text('utf-8'))
with (out / 'TableD3.csv').open(encoding='utf-8-sig', newline='') as file:
    table3 = list(csv.reader(file))


def f(x, d=2):
    return format(x, f'z.{d}f')


def est(x, se, d=2):
    return f'{f(x, d)} ({f(se, d)})'


def minus(s):
    return re.sub(r'(?<!\w)-(?=\d)', '−', s)



desc = timing['description']
pos, age = desc['variables']['pos'], desc['variables']['age']
assert len(pos['median']) == 20 and len(pos['diff']) == len(age['diff']) == 12
assert all(m == int(m) for m in pos['median'])
header_a = ['Duration group', 'Median position in session, random', 'Median position in session, algorithmic',
            'Mean position, algorithmic minus random', 'Mean days since upload, algorithmic minus random']
labels = [f'G{i}' for i in range(1, 11)] + ['G5–G7 minus G1', 'G5–G7 minus G10']
rows_a = []
for i, label in enumerate(labels):
    med = [f(pos['median'][i], 0), f(pos['median'][i + 10], 0)] if i < 10 else [dash, dash]
    rows_a.append([label, *med, est(pos['diff'][i], pos['se'][i], 1), est(age['diff'][i], age['se'][i], 2)])


header_b = ['Model', 'Controls for timing', 'G6 minus G1', 'G6 minus G10', 'Share of the rise removed (%)',
            'Share of the decline removed (%)']
models = [
    ('None (model of Table D3, common period)', timing['T0'], None),
    ('Position in session (6 steps), time slot (12), days since upload (2 steps)', timing['T1'], None),
    ('Specification 2, with each control interacted with the duration groups', timing['T2'], timing['reduction']['O1']),
    ('Specification 3 plus earlier exposures of the video (5 steps), interacted with the duration groups', timing['T3'], None),
    ('Specification 3 plus calendar day', timing_extra['T2b'], timing_extra['T2b']['O1']),
    ('Specification 5, with position in 9 steps', timing_extra['T2c'], timing_extra['T2c']['O1']),
    ('Specification 6 plus calendar day interacted with the duration groups', timing_extra['T2d'], timing_extra['T2d']['O1']),
]
rows_b = []
for i, (label, model, removed) in enumerate(models, 1):
    o = model['O1']
    assert o['peak'] == 6 and max(range(9), key=lambda k: o['beta'][k]) == 4, label
    assert all(d > 0 and p < .025 for d, p in zip(o['diff'], o['p'], strict=True)), label
    assert (model['N'], model['G']) == (timing['T0']['N'], timing['T0']['G']), label
    share = [dash, dash]
    if removed:

        low, high = zip(*removed['interval'], strict=True)
        for r, l, h in zip(removed['share'], low, high, strict=True):
            assert l < r < h and abs((l + h) / 2 - r) < 1e-9
        for k in (0, 1):
            assert abs(1 - o['diff'][k] / timing['T0']['O1']['diff'][k] - removed['share'][k]) < 1e-7
        share = [f'{f(100 * r, 1)} [{f(100 * l, 1)}, {f(100 * h, 1)}]' for r, l, h in zip(removed['share'], low, high)]
    rows_b.append([str(i), label, *[est(d, s) for d, s in zip(o['diff'], o['contrastSE'], strict=True)], *share])


before, after, creators = (f'{x:,}' for x in (desc['N'], timing['T0']['N'], timing['T0']['G']))
note = (
    'Position in session is the number of videos shown to the viewer in earlier requests of the same session, counted over '
    'all feeds and all videos of the complete log; the videos of one request share the same position, and a pause of more '
    'than 30 min starts a new session. '
    f'Panel (a) uses the {before} exposures of the common period before single observations are removed; standard errors in '
    'parentheses are clustered by creator, and G5–G7 is the equally weighted mean of the three groups. '
    f'Panel (b) uses {after} exposures of videos by {creators} creators. '
    'Specification 1 in this panel reproduces Model 3 (Equation (1)) for the common period. The remaining specifications add controls for '
    'timing to it; all include viewer and video fixed effects, with standard errors clustered by creator. '
    'Position enters in six steps (0, 1–4, 5–9, 10–19, 20–39, 40 or more) or in nine, with the last step divided into '
    '40–79, 80–159, 160–319 and 320 or more. Time slots are six periods of four hours, separately for weekdays and '
    'weekends. Days since upload enter in two steps (up to 14, 15 or more), because all videos of the pool were uploaded '
    'between 9 and 11 April 2022. Earlier exposures of the video are the logarithm of one plus its earlier algorithmic '
    'exposures in the main feed since 8 April among the viewers of the data set, in five steps; they are in part a result '
    "of the algorithm's own choices and were set in advance as a sensitivity analysis only. "
    'The share removed is one minus the ratio of the difference to that of specification 1, with 95% intervals in brackets from '
    'the delta method, clustered by creator; it was computed for specification 3 as specified in advance and for the models added '
    'afterwards. Specifications 2 to 4 were specified before the results were known, with specification 3 as the main one and 25% of the '
    'rise as the threshold for a notable part. Specifications 5 to 7 were added afterwards. In all models the gain was largest in '
    'duration group 6. Dashes indicate statistics that were not computed. G1 to G10 denote duration groups 1 to 10.')


count = 0


def same_as(name, got, want):
    global count
    if list(got) != list(want):
        sys.exit(f'unexpected_value {name}\n  observed {list(got)}\n  expected {list(want)}')
    count += len(want)


same_as('A', [c for i in (0, 5, 9, 10, 11) for c in rows_a[i][1:]], (
    '52|99|78.2 (5.2)|-2.53 (0.15)|52|78|39.1 (3.6)|-2.75 (0.18)|53|71|26.5 (3.1)|-1.79 (0.14)|'
    '—|—|-39.9 (5.7)|-0.10 (0.17)|—|—|11.8 (3.8)|-0.84 (0.17)').split('|'))
same_as('B', [c for r in rows_b for c in r[2:]], (
    '8.97 (1.12)|5.27 (1.05)|—|—|8.83 (1.11)|5.45 (1.04)|—|—|'
    '8.77 (1.10)|5.42 (1.03)|2.2 [-0.3, 4.8]|-2.7 [-7.5, 2.1]|8.77 (1.10)|5.40 (1.03)|—|—|'
    '8.77 (1.10)|5.40 (1.03)|2.3 [-0.2, 4.8]|-2.4 [-7.2, 2.3]|8.63 (1.09)|5.45 (1.02)|3.9 [1.1, 6.6]|-3.3 [-8.5, 1.9]|'
    '8.58 (1.10)|5.41 (1.03)|4.4 [1.3, 7.5]|-2.7 [-8.2, 2.7]').split('|'))
same_as('notes', [before, after, creators], ['1,073,405', '1,073,392', '4,871'])
bins = timing['binned']['bin_mapping']
same_as('bin_count', [len(bins[k]) for k in ('posbin', 'slot', 'agebin', 'heatbin')] + [len(timing_extra['binned']['fine'])], [6, 12, 2, 5, 9])
same_as('nine_bins', timing_extra['pos']['original_bins'], ['0', '1–4', '5–9', '10–19', '20–39', '40–79', '80–159', '160–319', '≥320'])
flat = {c for r in table3 for c in r}
assert {rows_b[0][2], rows_b[0][3]} <= flat, 'model 1 vs Table D3 mismatch'


title = 'Recommendation gain in the stay rate with controls for the timing of exposures'
panels = [('(a) Timing of algorithmic relative to random exposures', header_a, rows_a),
          ('(b) Differences in the recommendation gain with controls for timing (percentage points)', header_b, rows_b)]
width = max(len(h) for _, h, _ in panels)
text, lines, grid = [f'# Table D17. {title}', ''], [], []
for label, header, rows in panels:
    assert all(len(r) == len(header) for r in rows)
    text += ['## ' + label, '']
    text += ['| ' + ' | '.join(r) + ' |' for r in [header, ['---'] * len(header), *rows]] + ['']
    lines += [[label], header, *rows, []]
    grid += [header, *rows]
lines.append(['Notes', note])
md = minus('\n'.join([*text, '*Notes.* ' + note, '']))
assert not re.search(r'[\u4e00-\u9fff]|\b(?:None|nan)\b(?! \(model)', md)
with (out / 'TableD17.csv').open('w', newline='', encoding='utf-8-sig') as file:
    csv.writer(file).writerows(r + [''] * (width - len(r)) for r in lines)


with (out / 'TableD17.csv').open(encoding='utf-8-sig', newline='') as file:
    back = list(csv.reader(file))
back = [r for r in back if sum(map(bool, r)) > 2]
assert [[minus(c) for c in r if c] for r in back] == [[minus(c) for c in r] for r in grid]
grid_md = [[c.strip() for c in s.strip('|').split('|')] for s in md.splitlines()
           if s.startswith('| ') and '---' not in s]
assert grid_md == [[minus(c) for c in r] for r in grid]

# Topic adjustment, alternative outcomes and the peak of the gain
sys.path.insert(0,str(Path(__file__).resolve().parent))
R=checks
GROUPS=[f'G{k}' for k in range(1,11)]
DASH=dash
def count(n):return str(int(n))
def num(x,d=2):return f(x,d)
def ci(pair,d=2):return f'[{num(pair[0],d)}, {num(pair[1],d)}]'
cols = ["base", "A1", "A2", "A3h", "A4base", "A4"]
head = ["Duration group", "No adjustment (Table D3)", "First-level categories", "Second-level categories",
        "First-level categories and other attributes", "16 categories, no adjustment", "16 categories, first-level categories"]
body = [[GROUPS[k]] + [est(R[c]["one"]["beta"][k], R[c]["one"]["se"][k]) for c in cols] for k in range(1, 10)]
for n, t in enumerate(("G6 minus G1", "G6 minus G10")):
    q = [R[c]["one"]["tests"][n] for c in cols]
    body += [[t] + [est(x["diff"], x["se"]) for x in q], ["t"] + [num(x["t"]) for x in q]]
for n, t in enumerate(("Share of the rise removed (%)", "Share of the decline removed (%)")):
    body.append([t] + [f"{num(100 * R[c]['removed_share'][n], 1)} {ci([100 * x for x in R[c]['share_ci'][n]], 1)}"
                       if "removed_share" in R[c] else DASH for c in cols])
body += [["Categories"] + [count(R[c]["categories"]) if "categories" in R[c] else DASH for c in cols]]
body += [[t] + [count(R[c][k]) for c in cols] for t, k in [("Exposures", "N"), ("Videos", "videos"), ("Creators", "creators")]]
part_a = ("## (a) Recommendation gain with adjustment for topics, relative to duration group 1 (percentage points)\n\n".strip("# \n"),head,body)
head = ["Measure of staying", "Adjustment for topics", "Per video", "G6 minus G1", "t", "t, two-way", "G6 minus G10", "t",
        "t, two-way", "Exposures"]
body = []
for label, topic, per, key in [("Platform's indicator", "None", "All", "base"), ("Platform's indicator", "None", "Up to 20", "cap"),
                               ("Platform's indicator", "First-level", "All", "A1"), ("Recorded playing time", "None", "All", "C1"),
                               ("Recorded playing time", "None", "Up to 20", "C1cap")]:
    row = [label, topic, per]
    for n in range(2):
        q = R[key]["one"]["tests"][n]
        row += [est(q["diff"], q["se"]), num(q["t"]), num(R[key]["two"]["tests"][n]["t"]) if "two" in R[key] else DASH]
    body.append(row + [count(R[key]["N"])])
part_b = ("## (b) Two measures of staying and two ways of clustering\n\n".strip("# \n"),head,body)
body = [[t, est(q["diff"], q["se"]), ci(q["ci"]), pval(q["p2"])] for t, q in
        zip(["G6 minus G5", "G6 minus G7", "Mean of G5–G7 minus G1", "Mean of G5–G7 minus G10"], R["F"]["one"]["tests"], strict=True)]
part_c = ('(c) Duration groups around the peak of the recommendation gain', ['Contrast','Difference (pp)','95% CI','p (two-sided)'],body)
publish_panels(15,'Checks on recommendation gain',[part_a,part_b,part_c],'G1 to G10 denote duration groups 1 to 10, defined as in Table D3. All models are versions of Model 3 (Equation (1)), with viewer and video fixed effects, for the exposures from 22 April to 8 May 2022. Standard errors in parentheses are clustered by creator. Differences are in percentage points (pp). Panel (a): the adjustment adds interactions of the indicator for algorithmic exposure with the topic categories of the videos, where missing values count as a category. The other attributes are upload type, format, resolution, type of music and number of hashtags in the title, which was set to the median for 59 videos without a title. The last two columns use the videos of the 16 first-level categories with at least five videos in each of duration groups 1, 6 and 10. The share removed is one minus the ratio of the difference to that without adjustment for the same videos, with 95% intervals in brackets from the delta method, clustered by creator. Panel (b): “Up to 20” retains at most 20 exposures per video. The recorded playing time counts an exposure as a stay when it exceeds 7 s. Two-way clustering is by viewer and creator. Panel (c) uses Model 3 (Equation (1)) with all exposures; the p-values are not adjusted for multiple comparisons. CI denotes the confidence interval. Dashes indicate statistics that do not apply or were not computed.')
