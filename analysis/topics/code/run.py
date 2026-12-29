"""Estimate consumption contrasts for Table D7 and Figure D4."""
import sys
from pathlib import Path
if __name__ == "__main__" and Path(__file__).name == 'run.py' and ('--help' in sys.argv or '-h' in sys.argv):
    print('Estimate consumption contrasts for Table D7 and Figure D4.\nUsage: python run.py [--smoke]')
    raise SystemExit(0)
_module = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(Path(__file__).resolve().parent), str(_module.parents[1])]
for _folder in ['cache', 'results', 'results_smoke']:
    (_module / _folder).mkdir(parents=True, exist_ok=True)
import sys
from pathlib import Path
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parent))
import analysis as aq
from analysis import *
def consumer():
    v=B[B.both]
    table('common_period · consumption_category',raw(G,['C1'],Y[:3]))
    table(f'common_period · seven_categories N={v.C1.sum()}',[dict(topic=k,video=sum(v.topic==k)) for k in cats])
    five=['G2','G3','G4','G5']
    co=[];contr=[];tot=[]
    for c in [1,0]:
        d=G[G.C1==c]
        fit=model('P2 '+str(c),d,'five')(five+['algorithm'])
        for y,o in fit.items():
            co.extend(dict(C1=c,Y=y,**o.row(k)) for k in five)
            if c:
                rows=[dict(Y=y,**o.row('3−1',[0,1,0,0,0],True)),dict(Y=y,**o.row('3−5',[0,1,0,-1,0],True))]
                if y=='Y1':
                    holm(rows)
                    up,down=[t['coefficient']>0 and t['Holm']<.025 for t in rows]
                    rule='consumption_rise_then_fall' if up and down else 'rise, no_fall' if up else 'undetermined'
                contr+=rows
        tot.extend(dict(C1=c,Y=y,**o.row('algorithm')) for y,o in model('grouped_gain',d,'total')(['algorithm']).items())
    table('P2 · five_groups(number1group_equals0)',co)
    table('consumption · right_tail',contr)
    table('subsample · overall_gain',tot)
    rows=[]
    for y,o in model('joint',G,'joint')(five+['base'+str(j) for j in range(2,6)]+['algorithm','consumption_difference']).items():
        F0=o.b[:4]@np.linalg.solve(o.V[:4,:4],o.b[:4])/4
        rows.append(dict(Y=y,F=F0,df1=4,df2=o.df,p=stats.f.sf(F0,4,o.df),**o.meta))
    table('consumption×five_groups×algorithm · joint_test',rows)
    table('pooled · overall_gain_and_difference',[dict(Y=y,**o.row(k,w)) for y,o in model('pooled_gain',G,'pooled')(['algorithm','consumption_difference']).items() for k,w in [('consumption',[1,1]),('other',[1,0]),('consumption_minus_other',[0,1])]])
    return dict(title='B1 · '+rule,rows=contr[:2])
def render():
    payload=json.loads(json.dumps(T,default=lambda x:x.tolist()),parse_constant=lambda _:None)
    save(O/'results.json',dict(smoke=smoke,validation=checkdata,tables=payload))
split=pd.read_csv(C/'split.csv')
Dauth=aq.Dauth=split.author_id[split.half=='D']
Cauth=aq.Cauth=split.author_id[split.half=='C']
B=pd.read_pickle(C/'video.pkl')
if smoke:
    Dauth=aq.Dauth=Dauth.iloc[:300]
    adsample=np.random.default_rng(20270601).permutation(np.unique(B.author_id[B.video_type=='AD']))[:300]
    keep=B.author_id.isin(Dauth)
    B=B[(B.random&B.author_id.isin(Cauth))|keep|B.author_id.isin(adsample)&B.video_type.eq('AD')].copy()
    B['both'] &= B.author_id.isin(Dauth)
B=aq.B=features(B)
L=aq.L=logs(B[B.both|(B.random&B.author_id.isin(Dauth))|B.AD.eq(1)])
G=aq.G=L[L.video_id.isin(B.index[B.both])].copy()
G['C1']=G.video_id.map(B.C1)
if not smoke:assert (G.video_id.nunique(),sum(G.S==0),sum(G.S==1))==(5465,861598,211807)
T.insert(1,consumer())
render()
print('OK',len(T))
