import sys
if __name__ == '__main__' and '--help' in sys.argv:
    print('Usage: python analysis/measures/code/describe.py Summarize the main and video samples for Table 1.')
    sys.exit(0)
# Column keys in the local KuaiRand files.
CREATOR_KEY = 'author_id'
VIDEO_KEY = 'video_id'
VIEWER_KEY = 'user_id'

from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from ag import frame, get, np, save

def describe():
    out = {}
    v=frame('Rall').drop_duplicates(VIDEO_KEY)
    assert len(v)==6786
    x=v.X1
    out['duration'] = [len(x),x.mean(),x.std(),*x.quantile([.01,.25,.5,.75,.99])]
    out['exposures'] = {}
    for l in 'RS':
        for m in ('cap','all'):
            key=l+m
            d=frame(key)
            frequency=d.groupby(VIDEO_KEY).size()
            out['exposures'][key] = dict(n=len(d), viewers=d[VIEWER_KEY].nunique(),
                mean_per_video=frequency.mean(),median_per_video=frequency.median(),
                videos=d[VIDEO_KEY].nunique(), creators=d[CREATOR_KEY].nunique(),
                means=[get(key+'O'+str(i)).mean() for i in range(1,10)])
    # Agreement of the long-view indicator with a playing time of 18 seconds or the full length (Supplement S1).
    out['long_view_rule'] = {}
    for key in ('Sall','Rall'):
        d=frame(key)
        out['long_view_rule'][key]=float(((get(key+'O3')>=np.minimum(18,d.X1.to_numpy()))==(get(key+'O2')==1)).mean())
    out['video'] = {}
    actions=['like','comment','share','follow']
    b=frame('B')
    assert len(b)==51158
    for k,label in zip(['X1',*actions,'show'],['Duration (s)','Likes','Comments','Shares','Follows','Exposures']):
        a=b.X1 if k=='X1' else np.log1p(b[k+'_cnt'])
        out['video'][k] = [a.count(),a.mean(),a.std(),a.median()]
    save('descriptives',out)

if __name__=='__main__':describe()
