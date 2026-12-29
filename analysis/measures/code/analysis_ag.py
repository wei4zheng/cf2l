import sys
if __name__ == '__main__':
    print('Usage: python analysis/measures/code/analysis_ag.py Library module. Use run_full.py in this directory.')
    sys.exit(0)
# Column keys in the local KuaiRand files.
CREATOR_KEY = 'author_id'
VIDEO_KEY = 'video_id'
VIEWER_KEY = 'user_id'

from prepare import *
# Missing codes use the string nan. Map every code in the sample.
MUSIC={}
cats=[39,3,20,12,9]
groups=['active','other','early','late']+[str(i) for i in cats]+['rest']
def delta(r,i,j):
    b,V=r['beta'],np.asarray(r['cov'])
    d=b[i]-b[j]
    se=np.sqrt(max(0,V[i,i]+V[j,j]-2*V[i,j]))
    return dict(diff=d,se=se,t=d/se if se else None)
def masks(d,median):
    active=d.user_active_degree.replace([-124,'-124','UNKNOWN',''],np.nan)
    reg=d.register_days.where(d.register_days>=0)
    cat=pd.to_numeric(d.first_level_category_id,errors="coerce")
    m=dict(active=active.eq('full_active').fillna(False),early=reg.le(median),late=reg.gt(median),rest=~cat.isin(cats))
    m['other']=~m['active']
    for i in cats:m[str(i)]=cat.eq(i)
    if MUSIC:
        a=d.music_type.fillna('nan').map(MUSIC)
        assert a.isin(['present','absent']).all()
        m.update(music=a.eq('present'),silent=a.eq('absent'))
    return m,dict(active_missing=active.isna().sum(),registration_missing=reg.isna().sum(),users_missing=d[VIEWER_KEY][reg.isna()].nunique())
def viewers():
    a,b=[frame(l+'all') for l in 'RS']
    u=pd.concat([d[[VIEWER_KEY,'register_days']] for d in [a,b]]).drop_duplicates()
    assert u[VIEWER_KEY].is_unique
    median=u.register_days.where(u.register_days>=0).median()
    out=dict(median=median,users=len(u),missing_users=(~u.register_days.ge(0)).sum())
    for key in ['Rall','Sall','Rcap','Scap']:
        d=frame(key)
        out[key]=masks(d,median)[1]
    save('viewers',out)
def empty(d):
    msg=('smoke' if small else '')+'empty_bin_not_estimable'
    def check(f,j,part):
        h=np.where(np.bincount(f.bin,minlength=10)==0)[0]+1
        if len(h):return dict(status=msg,split=j,half=part,bins=h)
    r=check(d,0,'full_group')
    if r:return r
    ids=np.unique(d[CREATOR_KEY])
    rng=k.rng(20270401)
    for j in range(1,51):
        h=d[CREATOR_KEY].isin(rng.permutation(ids)[:len(ids)//2])
        r=check(d[h],j,'selection') or check(d[~h],j,'evaluation')
        if r:return r
def curve(key,group):
    d=frame(key)
    z=get(key+'Z')
    if group.startswith('O'):y=get(key+group)
    else:
        m=masks(d,read(O/'viewers.json')['median'])[0][group].values
        d=d[m]
        z=z[m]
        y=d.is_click.to_numpy(float)
    bad=empty(d) if not group.startswith('O') else None
    if bad and not bad['split']:return dict(n=len(d),**bad)
    X=matrix(d,z)
    del z
    c=d[CREATOR_KEY].values
    r,s=fit(X,y,c)
    r.update(columns=read(C/(key[1:]+'.json'))['columns'],shape_seed=20270401,cap_seed=20270401,d61=delta(r,5,0))
    if key.startswith('S') and not group.startswith('O'):
        r.update(author=np.unique(c),score=s[:,5]-s[:,0])
    if bad:r.update(bad)
    else:
        try:
            shape=k.shape(X,y,c,reps=50)
            shape['split_se']=shape.pop('se')
            r.update(shape)
        except ValueError as e:
            if 'empty_bin' not in str(e):raise
            r.update(empty(d))
    return r
def tail_controls(d,control):
    def dum(s,n=None,m=0):
        s=s.astype('string').fillna('NA')
        f=s.value_counts()
        keep=f[f>=m].index[:n] if n else f[f>=m].index
        return pd.get_dummies(s.where(s.isin(keep),'other'),drop_first=True,dtype=float)
    ok=(d.server_height>0)&(d.server_width>0)
    cols='topics cover_len X2 past_like past_show past_n age'.split()+(['exposure'] if control else [])
    z=pd.concat([dum(d.first_level_category_id,20),dum(d.upload_type,None,int(len(d)*.01)),dum(d.music_type),pd.DataFrame(dict(vert=(d.server_height>d.server_width).astype(float),pix=np.log((d.server_height*d.server_width).where(ok)).fillna(13.7),miss=(~ok).astype(float))),d[cols].apply(lambda s:s.fillna(s.median()))],axis=1).to_numpy(float)
    z-=z.mean(0)
    z=z[:,z.std(0)>0]
    return z/z.std(0)
def video(key):
    y,x,z,c=inputs(key)
    d=frame('B')[get(key+'mask')].reset_index(drop=True)
    r=fit(np.c_[np.eye(20)[d.twenty],z],y,c,20)[0]
    r['columns']=read(C/(key+'.json'))
    X=np.c_[np.eye(9)[d['tail']],tail_controls(d,key.endswith('_control'))]
    tail=fit(X,y,c,9,True)[0]
    r.update(tail=tail,contrast=delta(tail,8,7))
    if key=='like_total' and not small:
        t=r['contrast']
        r['matched']=round(t['diff'],3)==-.277 and round(t['t'],2)==-3.40
    return r
def within(key):
    y,x,z,c=inputs(key)
    d=frame('B')[get(key+'mask')]
    names=read(C/(key+'.json'))
    out={}
    for fe in [False,True]:
        keep=[j for j,n in enumerate(names) if not(fe and n.startswith('past_'))]
        X=matrix(d,z[:,keep])
        Y=y
        if fe:
            a=pd.DataFrame(np.c_[X,y])
            a=(a-a.groupby(c).transform('mean')).values
            X,Y=a[:,:-1],a[:,-1]
        r=fit(X,Y,c,fe=len(np.unique(c)) if fe else 0)[0]
        i=np.argmax(r['beta'][:10])
        r.update(peak=i+1,first=delta(r,i,0),last=delta(r,i,9),columns=[names[j] for j in keep])
        out['FE' if fe else 'base']=r
    return out
def boot(X,y,c,p,i,j,ratio):
    # The first p columns form the baseline. Both models share creator weights.
    g=k.groups(c)
    G=g.max()+1
    order=np.argsort(g)
    ends=np.r_[0,np.cumsum(np.bincount(g))]
    a,b=np.triu_indices(X.shape[1]+1)
    packed=np.empty((G,len(a)))
    for l in range(G):
        h=order[ends[l]:ends[l+1]]
        z=np.column_stack((X[h],y[h]))
        packed[l]=(z.T@z)[a,b]
    rng=k.rng(seed)
    weights=np.array([np.bincount(rng.integers(G,size=G),minlength=G) for _ in range(500)],float)
    diffs=[]
    mat=np.empty((X.shape[1]+1,)*2)
    for row in weights@packed:
        mat[a,b]=mat[b,a]=row
        def one(n):
            beta=np.linalg.pinv(mat[:n,:n],hermitian=True,rcond=1e-15 if ratio else 1e-12)@mat[:n,-1]
            return beta[i]-beta[j]
        d,e=one(p),one(X.shape[1])
        diffs.append(1-e/d if ratio else d-e)
    assert np.isfinite(diffs).all()
    return dict(seed=seed,draws=diffs,ci=np.quantile(diffs,[.025,.975]))
def m2(name):
    q=name+'_total'
    a,b=[read(O/f'video_{name}_{m}.json')['contrast'] for m in ['total','control']]
    if abs(a['t'])<1.96:return dict(status='no_interpretable_difference')
    y,x,z,c=inputs(q)
    d=frame('B')[get(q+'mask')].reset_index(drop=True)
    X=np.c_[np.eye(9)[d['tail']],tail_controls(d,True)]
    return dict(ratio=1-b['diff']/a['diff'],**boot(X,y,c,X.shape[1]-1,8,7,True))

def propensities(r):
    median=videos().X1.median()
    a=r.groupby([VIEWER_KEY,r.X1.gt(median)]).is_click.agg(['mean','size']).unstack()
    b=r.groupby(VIEWER_KEY).is_click.mean()
    u=(a['mean'][True]-a['mean'][False]).where(a['size'].ge(10).all(axis=1))
    return pd.DataFrame(dict(A=u,B=b))
def profile():
    r,s=frame('Rall'),frame('Sall')
    ab=propensities(r)
    ab.to_pickle(C/'ab.pkl')
    result=dict(median=videos().X1.median(),users_A=ab.A.count(),users_B=ab.B.count())
    for key,d in [('R',r),('S',s)]:
        v=k.viewer(d)
        q=v[['register_days','follow_user_num','fans_user_num']].copy()
        q['full_active']=v.user_active_degree.eq('full_active').fillna(False).astype(float)
        if key=='S':
            q=q.assign(A=d[VIEWER_KEY].map(ab.A),B=d[VIEWER_KEY].map(ab.B))
            result.update(S_A=q.A.count(),S_B=q.B.count(),S_users_A=d[VIEWER_KEY][q.A.notna()].nunique())
            h=q.A.notna()
            y=q.A[h].values
            c=d[CREATOR_KEY][h].values
            x=d.bin[h].values
            a=fit(np.eye(10)[x],y,c)[0]
            b=fit(np.c_[np.ones(len(x)),x+1],y,c,2)[0]
            result.update(decile=a,contrast=delta(a,9,0),trend=dict(beta=b['beta'][1],t=b['beta'][1]/b['se'][1]))
        z=q.groupby(d.bin).mean()
        z[['avg','median']]=d.groupby(['bin',VIDEO_KEY]).size().groupby(level=0).agg(['mean','median'])
        result[key]=z.to_dict('list')
    return result
def m1(mode):
    key='S'+mode
    d=frame(key).join(pd.read_pickle(C/'ab.pkl'),on=VIEWER_KEY)
    h=d.A.notna()
    d=d[h]
    y,c=d.is_click.to_numpy(float),d[CREATOR_KEY].values
    X=matrix(d,get(key+'Z')[h.values])
    p=X.shape[1]
    if len(d)<1000:
        ext=np.c_[X,d.B,d.A,d.A*(d.X1-d.X1.mean())]
        ranks=[np.linalg.matrix_rank(a) for a in [X,ext]]
        if max(ranks)>=len(d):
            return dict(status='zero_residual_df_not_estimable',n=len(d),ranks=ranks,decision='supplementary' if mode=='cap' else 'not_estimable')
    r=fit(X,y,c)[0]
    X=np.c_[X,d.B,d.A,d.A*(d.X1-d.X1.mean())]
    s=fit(X,y,c)[0]
    a,b=[delta(f,5,0)['diff'] for f in [r,s]]
    res=boot(X,y,c,p,5,0,False)
    ratio=1-b/a
    lo,hi=res['ci']
    verdict='supplementary' if mode=='cap' else ('met' if ratio>=.30 and (lo>0 or hi<0) else 'not_met')
    return dict(base=r,extra=s,original=a,adjusted=b,change=a-b,ratio=ratio,decision=verdict,center=d.X1.mean(),**res)
def compute(t):
    if t=='viewers':return viewers()
    if t=='profile':return save(t,profile())
    name,arg=t.split('_',1)
    if name=='curve':v=curve(*arg.split('_'))
    else:v=dict(video=video,within=within,attenuation=m2,matching=m1)[name](arg)
    save(t,v)
def holm(values):
    x=np.asarray(values)
    i=np.argsort(x)
    y=np.empty(len(x))
    y[i]=np.minimum(1,np.maximum.accumulate(x[i]*np.arange(len(x),0,-1)))
    return y
def adjust(mode):
    out={}
    for l in 'RS':
        keys=[f'curve_{l}{mode}_O{i}' for i in range(2,10)]
        raw=[read(O/(q+'.json')) for q in keys]
        vals=holm([r[p] for r in raw for p in ['p_first','p_last']]).reshape(-1,2)
        for key,(a,b) in zip(keys,vals):
            out[key]=dict(first=a,last=b,shape=['undetermined','rise_only','fall_only','rise_then_fall'][int(a<.05)+2*int(b<.05)])
    save('Holm_'+mode,out)
def comparisons(mode):
    out={}
    for a,b in [('active','other'),('early','late')]+[(str(i),'rest') for i in cats]+([('music','silent')] if MUSIC else []):
        x,y=[read(O/f'curve_S{mode}_{q}.json') for q in [a,b]]
        if 'score' not in x or 'score' not in y:
            out[a+'-'+b]=dict(status=('smoke' if small else '')+'empty_bin_not_estimable')
            continue
        def scores(r):return pd.Series(r['score'],index=r['author'])
        u=scores(x).sub(scores(y),fill_value=0)
        se=np.linalg.norm(u)
        diff=x['d61']['diff']-y['d61']['diff']
        out[a+'-'+b]=dict(diff=diff,se=se,p=2*k.t.sf(abs(diff/se),len(u)-1),G=len(u))
    valid=[r for r in out.values() if 'p' in r]
    for r,p in zip(valid,holm([r['p'] for r in valid])):r['holm']=p
    save('comparisons_'+mode,out)
