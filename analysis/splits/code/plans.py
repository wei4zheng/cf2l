import sys
if __name__ == '__main__':
    print('Usage: python analysis/splits/code/plans.py Library module. Use prep.py and test.py in this directory.')
    sys.exit(0)
from common import *
from statistics import median
names={'video':'video','show':'Likes with exposure','log_rate':'log_rate','caption':'Caption length','S':'S','R':'R','valid':'Valid plays'}
def jobs():
    for d in names:
        for l in (['cv'] if d.endswith('_log') else ['cv','linear']):
            for g in ['narrow','wide']:
                if (d=='log_rate' and g=='narrow') or (d.endswith('_log') and g=='wide'):continue
                yield d,g,l
def seed(d,g):
    return 20270501 if d.endswith('_unique') or d=='log_rate' or (d=='show' and g=='wide') else 20270201
def tag(d,g,l):return ' '.join([names[d],g,l])
def path(d,g,l):return O/f'{d}_{g}_{l}.json'
def merge(rows):
    n=len(rows)
    e=sum(all(r[s]['flag']!='insufficient' for s in ('left','right')) for r in rows)
    r2=median(r['r2_x'] for r in rows)
    p=None if 3*e<2*n or r2>.8 else min(1.,2*median(r['p'] for r in rows))
    return dict(p=p,decision='undetermined' if p is None else 'inverted_u' if p<.05 else 'not_shown',eligible=e,r2_x=r2)
def unpack(v):
    return [dict(r,r2_x=x) for r,x in zip(v['splits'],v['r2_x_splits'],strict=True)]
