import sys
from pathlib import Path
if __name__ == "__main__" and "--help" in sys.argv:
    print("Usage: python gain.py    Estimate adjusted gains and topic coverage.")
    raise SystemExit(0)
sys.path.insert(0, str(Path(__file__).resolve().parent))
from infer import *
first=pd.read_pickle(W/'cache/category.pkl')[0].fillna(-1).astype(int)
second=np.load(fine/'cache/secondary_video.npy',mmap_mode='r')
captions=pd.read_csv(root.parent/'data/KuaiRand/kuairand_video_captions.csv',
                     nrows=20000,usecols=['final_video_id','caption'])
captions=captions.drop_duplicates('final_video_id').set_index('final_video_id')
hashtags=captions.caption.astype('string').str.count(r'#[^\s#@]+').astype(float)
hashtags=hashtags.reindex(pd.read_csv(P/'video_features_basic_pure.csv',usecols=['video_id']).video_id)
sample=hashtags.loc[np.unique(v[both])]
assert sample.isna().sum()==59
nt=hashtags.fillna(sample.median())
cat=first.loc[v].to_numpy()
videos,j=np.unique(v[both],return_index=True)
tab=pd.crosstab(cat[both[j]],binid[both[j]]).reindex(columns=range(10),fill_value=0)
tab.index.name='first_level_category_id'
keep=tab.index[(tab[[0,5,9]]>=5).all(axis=1)]
def coverage():
    tab.rename(columns=lambda k:'G'+str(k+1)).to_csv(out/'topic_coverage.csv',encoding='utf-8-sig')
    p=tab/tab.sum()
    q={}
    for k,l in [(0,5),(5,9),(0,9)]:
        x=tab[[k,l]]
        y=x[(x>=5).all(axis=1)]
        q[f'G{k+1}/G{l+1}']=dict(categories=len(y),shares=(y.sum()/x.sum()).values,pooled=y.values.sum()/x.values.sum(),tv=abs(p[k]-p[l]).sum()/2)
    save(cache/'coverage.json',dict(pairs=q,counts=tab.values,category=tab.index.values,common=len(keep),total=len(videos),missing_titles=sample.isna().sum(),secondary_total=len(np.unique(second[second>=0]))))
    print(q,len(keep))
def partial(z,h,d,s,topic):
    # Video means and within-video centered mode by topic are orthogonal.
    U,V=incidence(h),incidence(d)
    graph=U@V.T
    f=s-np.bincount(d,s)[d]/np.bincount(d)[d]
    T=sparse.csr_matrix((f,(ids(topic),np.arange(len(h)))))
    norm=np.asarray(T.multiply(T).sum(1)).ravel()
    T=T[norm>0]
    K=sparse.vstack([V,T],format='csr')
    den=np.r_[np.diff(V.indptr),norm[norm>0]][:,None]
    nu=np.diff(U.indptr)[:,None]
    cross=U@K.T
    back=cross.T.tocsr()
    us,ks=U@z,K@z
    x=us/nu
    for step in range(500):
        y=(ks-back@x)/den
        dx=(us-cross@y)/nu-x
        err=abs(dx).max()
        if err<1e-10:break
        x+=dx
    else:raise ArithmeticError(err)
    z-=K.T@y
    z-=x[h]
    return ferank(graph)+T.shape[0],dict(categories=T.shape[0],steps=step+1,error=err)
def run(key,rows,topic=None,extra=False,two=False,alt=False):
    i,h,d=prune(rows)
    z=pdesign(i,[0])
    if alt:z[:,-1]=play[i]
    s=i>=n
    if extra:
        ix,parts=D.parts[0]
        a=np.column_stack([x[ix[i]] for x in parts]+[nt.loc[v[i]].values])
        z=np.column_stack([z[:,:-1],a*s[:,None],z[:,-1]])
        del a
    if topic is None:
        step,err,graph=project(z,h,d)
        rank=ferank(graph)
        meta=dict(steps=step,error=err)
    else:
        rank,meta=partial(z,h,d,s,topic[i])
    q,score=linear(i,z,rank,'gain',two)
    q.update(meta,before=len(rows),removed=len(rows)-len(i),rankFE=rank)
    if key in ('base','cap'):
        old=ref['all' if key=='base' else 'cap']['results']['O1']
        for col in ('beta','se'):np.testing.assert_allclose(q['one'][col],old[col],atol=1e-8)
    if topic is not None:
        old='A4base' if key=='A4' else 'base'
        a=read(cache/(old+'.json'))
        assert q['N']==a['N'] and q['creators']==a['creators']
        b0=gainW@a['one']['beta']
        b1=gainW@q['one']['beta']
        grad=(np.load(cache/(old+'.npy'))*(b1/b0)-score@gainW.T)/b0
        se=np.sqrt((grad**2).sum(0))
        frac=1-b1/b0
        q.update(removed_share=frac,share_se=se,share_ci=frac[:,None]+se[:,None]*stdtrit(q['creators']-1,.975)*np.array([-1,1]),
                 verdict=('small share explained by topic mix' if frac[0]<.30 else 'partial explanation with a within-topic inverted U') if q['one']['passed'] else 'inverted U not separable from topic mix')
        print(key,frac,q['share_ci'])
    if key in ('base','A4base'):np.save(cache/(key+'.npy'),score@gainW.T)
    emit(key,q)
if __name__=='__main__':
    coverage()
    overlap=both[np.isin(cat[both],keep)]
    capped=np.r_[cap(r),cap(S)]
    for key,rows,topic in [('base',both,None),('cap',capped,None),('A1',both,cat),('A2',both,second[v]),('A3h',both,cat),('A4base',overlap,None),('A4',overlap,cat),('C1',both,None),('C1cap',capped,None)]:
        if len(sys.argv)==1 or key in sys.argv:run(key,rows,topic,key=='A3h',key in ['base','cap','A1'],key.startswith('C'))