import sys
if __name__ == '__main__' and '--help' in sys.argv:
    print('Usage: python details/engagement_figures.py Write Figures D6 to D9 from aggregate results.')
    sys.exit(0)
import os, sys, tempfile
from pathlib import Path
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
out=Path(__file__).resolve().parent
sys.path.insert(0,str(out))
from engagement_tables import G,H,read,groups,logs,np
out=out/'figures'
out.mkdir(exist_ok=True)
number={3:6,4:9,5:8,7:7}
tmp=tempfile.TemporaryDirectory(dir=out,prefix='.tmp')
os.environ['MPLCONFIGDIR']=tmp.name
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import findfont,FontProperties
from matplotlib.text import Text
from matplotlib.textpath import TextPath
from matplotlib.transforms import ScaledTranslation
from matplotlib.ticker import MaxNLocator
font='Palatino Linotype'
font_path=findfont(FontProperties(family=font),fallback_to_default=False)
assert all(mpl.font_manager.get_font(font_path).get_char_index(c) for c in (0x2212,0x2019))
mpl.rcParams.update({'font.family':font,'font.size':9,'mathtext.fontset':'custom',
    **{'mathtext.'+k:font for k in ['rm','it','bf']},'axes.linewidth':.6,
    'axes.spines.top':False,'axes.spines.right':False,'axes.axisbelow':True,
    'grid.color':'#E6E6E6','grid.linewidth':.45,'lines.linewidth':1.3,
    'xtick.major.size':2.6,'ytick.major.size':2.6,'xtick.major.width':.6,
    'ytick.major.width':.6,'xtick.major.pad':3,'ytick.major.pad':3,
    'legend.frameon':False,'pdf.fonttype':42,'axes.unicode_minus':True})
orange,blue,gray='#D4601C','#2E6FB7','#555555'
xlabel='Video duration (s), lower end of each group'
stay='Stay rate (%)'
def layout(n,w,h,rows,cols,margins):
    global fig,axes,num
    num=n
    fig,aa=plt.subplots(rows,cols,figsize=(w/2.54,h/2.54),dpi=200,squeeze=False)
    axes=list(aa.flat)
    W,L=np.array([w,h])*72/2.54
    l,r,b,t,gap,v=margins
    dx=(W-l-r-gap*(cols-1))/cols
    dy=(L-b-t-v*(rows-1))/rows
    for j,a in enumerate(axes):
        i,k=divmod(j,cols)
        a.set_position([(l+k*(gap+dx))/W,(b+(rows-i-1)*(dy+v))/L,dx/W,dy/L])
        a.grid(axis='y')
        a.bounds_y=[]
        if n==6:
            a.set_xticks([1,5,10,15,20])
            a.set_xlim(.5,20.5)
        else:
            a.set_xticks(range(1,11),[str(x) if n!=5 or i%2==0 else '' for i,x in enumerate(groups)],fontsize=8 if n in (2,4,5,7) else 9)
            a.set_xlim(.48,10.52)
        if n!=3:
            label='('+chr(97+j)+')'
            if n==4:label+=' Feed '+['1 (main recommendation feed)','0','2','4'][j]
            a.annotate(label,(0,1),xycoords='axes fraction',xytext=(0,5),textcoords='offset points',va='bottom')
    fig.text(.5,4/L,'Video duration, 20 equal-sized groups' if n==6 else xlabel,ha='center',va='bottom')
    return axes
def line(a,r,kind='S',factor=100,label=None,err=True):
    col,mark,ls={'S':(orange,'o','-'),'R':(blue,'s','-'),'P':(gray,'^','--'),
        'total':(gray,'','-'),'control':('#8C8C8C','','--'),'show':(gray,'','-'),'extra':(gray,'','--')}[kind]
    y=np.array(r['mean'])*factor
    x=np.arange(1,len(y)+1)
    if num==3:x=x+(-.055 if kind=='S' else .055)
    e=np.array(r['se'])*factor*1.96 if err else np.zeros_like(y)
    a.bounds_y.extend([min(y-e),max(y+e)])
    if err:a.vlines(x,y-e,y+e,color=col,lw=.78)
    a.plot(x,y,ls,marker=mark,ms=3.1 if num!=5 else 2.7,mew=.3,color=col,label=label)
def legend(a,offset=1.01,loc='lower center'):
    a.legend(loc=loc,bbox_to_anchor=(.5,offset),borderaxespad=0,borderpad=.15,handlelength=2,handletextpad=.6,labelspacing=.3)
def inside_legend(a,x,y,loc):
    compact=(num==6)
    a.legend(loc=loc,bbox_to_anchor=(x,y),bbox_transform=a.transData,
             frameon=not compact,framealpha=1,edgecolor='none',facecolor='white',
             borderaxespad=0,borderpad=0 if compact else .25,handlelength=1.7,
             handletextpad=.5,labelspacing=.12 if compact else .3)
def scale(a,title,fixed=None,ticks=None):
    a.set_ylabel(title,labelpad=5)
    lo,hi=min(a.bounds_y),max(a.bounds_y)
    if fixed:
        a.set_yticks(np.linspace(*fixed,5))
        a.set_ylim(*fixed)
    else:
        span=hi-lo
        for bins in [5,6,4,7]:
            limits=lo-.09*span,hi+.09*span
            auto_ticks=MaxNLocator(nbins=bins,steps=[1,1.5,2,2.5,3,4,5,6,8,10]).tick_values(*limits)
            auto_ticks=auto_ticks[(auto_ticks>=limits[0])&(auto_ticks<=limits[1])]
            if 4<=len(auto_ticks)<=6:break
        assert 4<=len(auto_ticks)<=6
        a.set_yticks(auto_ticks)
        a.set_ylim(*limits)
    if ticks is not None:
        a.set_yticks(ticks)
    for label in a.get_yticklabels():
        label.set_va('baseline')
        ink=TextPath((0,0),label.get_text(),prop=label.get_fontproperties()).get_extents()
        shift=-(ink.ymin+ink.ymax)/2
        label.set_transform(label.get_transform()+ScaledTranslation(0,shift/72,fig.dpi_scale_trans))
    low,high=a.get_ylim()
    assert low<lo<=hi<high
    print(number[num],round(low,3),round(high,3),len(a.get_yticks()))
def save():
    fig.align_ylabels()
    fig.canvas.draw()
    rend=fig.canvas.get_renderer()
    for a in axes:
        np.testing.assert_allclose(a.bbox.size,axes[0].bbox.size)
        for y,label in zip(a.get_yticks(),a.get_yticklabels()):
            ink=TextPath((0,0),label.get_text(),prop=label.get_fontproperties()).get_extents()
            baseline=label.get_transform().transform(label.get_position())[1]
            tick=a.transData.transform((0,y))[1]
            assert abs((baseline-tick)*72/fig.dpi+(ink.ymin+ink.ymax)/2)<=.15
        leg=a.get_legend()
        if leg and num==7:
            box=leg.get_window_extent(rend)
            assert a.bbox.contains(*box.min) and a.bbox.contains(*box.max)
            for ln in a.lines:
                assert not ln.get_transform().transform_path(ln.get_path()).intersects_bbox(box.padded(5),filled=False)
    seen=[]
    for t in fig.findobj(Text):
        if not t.get_visible() or not t.get_text().strip():continue
        box=t.get_window_extent(rend)
        if box.width==0:continue
        assert fig.bbox.contains(*box.min) and fig.bbox.contains(*box.max),(num,t,box)
        for b,s in seen:assert not box.overlaps(b),(num,t,s)
        seen.append((box,t))
    for ext in ['pdf','png']:
        if ext=='png':
            # Agg rounds baselines to pixels. Compensate half a pixel at 600 dpi.
            for a in axes:
                for label in a.get_yticklabels():
                    label.set_transform(label.get_transform()+ScaledTranslation(0,-.5/600,fig.dpi_scale_trans))
        fig.savefig(out/f'FigureD{number[num]}.{ext}',dpi=600, metadata={"CreationDate": None} if ext == "pdf" else None)
    plt.close(fig)

a=layout(3,15,6.5,1,1,(38,9,35,37,0,0))[0]
for s,k,label in [('K','S','Replication sample, 2.09 million other videos'),('P','P','Main sample, 6786 videos')]:
    r=read(H,s+'_S_cap_O1')
    assert r['cluster']==('viewer' if s=='K' else 'creator')
    line(a,r,k,label=label)
legend(a,1.045)
scale(a,stay)
save()
for a,t in zip(layout(4,15,10,2,2,(42,8,35,22,52,40)),'1024'):
    line(a,read(H,f'tab{t}_S_cap_O1'))
    scale(a,stay if t=='1' else 'Click rate (%)',ticks=[42,45,48,51] if t=='1' else None)
save()
for j,a in enumerate(layout(5,17,9,2,4,(48,6,34,33,29,39))):
    i,k=divmod(j,4)
    l='SR'[i]
    if not k:a.annotate(logs[l]+' exposure',(0,.5),xycoords='axes fraction',xytext=(-32,0),textcoords='offset points',rotation=90,va='center',ha='center')
    if not i:a.annotate(['Long view (%)','Watch time (s)','Completion (%)','Like (%)'][k],(.5,1),xycoords='axes fraction',xytext=(0,18),textcoords='offset points',ha='center',va='bottom')
    line(a,read(G,f'curve_{l}cap_O{k+2}'),l,1 if k==1 else 100)
    scale(a,'',ticks={1:[10,20,30,40],2:[0,10,20,30],3:[1,2,3,4],6:[0,4,8,12]}.get(j))
save()
a,b=layout(7,15,6.5,1,2,(55,8,35,23,48,0))
r=read(G,'profile')
d=r['decile']
np.testing.assert_allclose(d['mean'],r['S']['A'],atol=1e-13,rtol=0)
se=np.sqrt(np.diag(d['cov']))
np.testing.assert_allclose(se,d['se'],rtol=1e-11)
line(a,dict(mean=r['S']['A'],se=se))
scale(a,"Viewers’ relative tolerance for\nlong videos (percentage points)")
r=read(G,'matching_all')
line(b,r['base'],label='Baseline controls',err=False)
line(b,r['extra'],'extra',label='Adding viewer propensities',err=False)
scale(b,stay,(46,59),[46,50,54,58])
inside_legend(b,5.5,46.35,'lower center')
save()
tmp.cleanup()
