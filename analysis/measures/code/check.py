import sys
if __name__ == '__main__' and '--help' in sys.argv:
    print('Usage: python analysis/measures/code/check.py Generate duration bins and sample counts from the KuaiRand cache.')
    sys.exit(0)
# Column keys in the local KuaiRand files.
CREATOR_KEY = 'author_id'
VIDEO_KEY = 'video_id'

import sys,importlib.util,json
from pathlib import Path
sys.dont_write_bytecode=True
root=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('kuai',root.parent/'kuai/code/run.py')
k=importlib.util.module_from_spec(spec)
spec.loader.exec_module(k)
k.smoke=False
k.out=root/'results'
k.out.mkdir(exist_ok=True)
pd,np=k.pd,k.np
seed=20270601
v,trim=k.design(pd.read_pickle(k.cache/'largeA.pkl'),'X1',10)
a=k.counts(v)
for name in 'RS':
 d=pd.read_pickle(k.cache/f'large{name}.pkl')
 a[name]=int(d[VIDEO_KEY].isin(v[VIDEO_KEY]).sum())
b=k.dataset('B','X1','Ya','base')[0]
r=dict(seed=seed,A=a,B=k.counts(b),trim=trim,bins=v.groupby('bin').X1.agg(['min','max']).values)
def save():
 k.save(k.out/'check.json',r)
 print((k.out/'check.json').read_text('utf8'))
if [a['videos'],a['authors'],a['R'],a['S'],b[CREATOR_KEY].nunique(),b[VIDEO_KEY].nunique()]!=[6786,5846,1062742,976978,1996,51158]:
 save()
 sys.exit(1)
r['counts']=[s for s in json.loads((k.root/'results/prepared.json').read_text('utf-8-sig'))[k.archive.name]['headers']['statistic'] if s.endswith('_cnt')]
r['music']=v.music_type.value_counts(dropna=False).to_dict()
r['categories']=v.first_level_category_id.value_counts(dropna=False).head(8).to_dict()
save()
