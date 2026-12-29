import sys
from pathlib import Path
if __name__ == "__main__" and "--help" in sys.argv:
    print("Usage: python logs.py    Check play times and compute paired curves.")
    raise SystemExit(0)
sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchmark import *
P=root.parent/'data/KuaiRand/Pure/KuaiRand-Pure/data'
fine=root/'fine_taste'
au=read(root/'scales/results/results.json')
ay=read(fine/'results/results.json')
def logs():
    cols='user_id video_id is_click tab date play_time_ms duration_ms'.split()
    vids=pd.unique(v)
    frames=[]
    for mode in ['random','standard']:
        for path in sorted(P.glob('log_'+mode+'*.csv')):
            for q in pd.read_csv(path,usecols=cols,chunksize=150000):
                frames.append(q[(q.tab==1)&q.video_id.isin(vids)])
    z=pd.concat(frames,ignore_index=True)
    for col,x in zip(cols,[u,v,Y[:,0]]):np.testing.assert_array_equal(z[col],x)
    assert not z.isna().any().any()
    np.testing.assert_array_equal(z.date,np.load(fine/'cache/dates.npy'))
    short=z.duration_ms<=7000
    play=np.where(short,z.play_time_ms>=z.duration_ms,z.play_time_ms>7000)
    np.save(cache/'play.npy',play)
    a=dict(N=len(z),checked=cols[:3],short_rows=short.sum(),short_videos=z.video_id[short].nunique(),min_ms=z.duration_ms.min(),common_short=short.iloc[both].sum())
    for name,j in [('random',R),('algorithmic',np.arange(n,len(v)))]:
        def cell(i):
            x=Y[i,0].astype(bool)
            y=play[i]
            return dict(N=len(i),click=x.mean(),play=y.mean(),only_click=(x&~y).mean(),only_play=(y&~x).mean(),agree=(x==y).mean())
        a[name]=[cell(j[binid[j]==k]) for k in range(10)]+[cell(j)]
    print(a['short_rows'],a['random'][-1],a['algorithmic'][-1])
    save(cache/'C2.json',a)
def curves():
    t=pd.DataFrame(dict(video=v[both],creator=D.auth[both],g=binid[both],random=both<n,y=Y[both,0]))
    tab=t.groupby(['video','creator','g','random']).y.agg(['size','sum']).unstack().dropna()
    nr,na,cr,ca=[tab[col][flag].to_numpy(float) for col in ['size','sum'] for flag in [True,False]]
    g=tab.index.get_level_values('g').to_numpy(int)
    ids,j=np.unique(tab.index.get_level_values('creator'),return_inverse=True)
    G=len(ids)
    w=nr*na/(nr+na)
    def sums(x):return np.bincount(g,x,minlength=10)
    def weighted(freq):
        z=w*freq[j]
        return np.array([sums(z*x)/sums(z) for x in (cr/nr,ca/na)])
    rr,aa=weighted(np.ones(G))
    b=100*(aa-rr)
    old=au['GS']
    for x,y in [(b,old['b'][0]),(rr,old['r']),(aa,old['a'])]:np.testing.assert_array_equal(x,y)
    rng=np.random.default_rng(20270703)
    d=np.array([weighted(np.bincount(rng.integers(G,size=G),minlength=G)) for _ in range(500)])
    lo,hi=np.percentile(d*100,[2.5,97.5],axis=0)
    ru,au0=sums(cr)/sums(nr),sums(ca)/sums(na)
    save(cache/'D.json',dict(N=len(t),videos=len(tab),creators=G,nv=sums(None),nr=sums(nr),na=sums(na),r=100*rr,a=100*aa,diff=b,lo=lo,hi=hi,plain_r=100*ru,plain_a=100*au0,plain_diff=100*(au0-ru),seed=20270703,reps=500,exact=True))
    print('D exact',b)
if __name__=='__main__':
    print(ay.keys())
    logs()
    curves()