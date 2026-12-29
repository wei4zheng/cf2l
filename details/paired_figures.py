import sys
from pathlib import Path
if __name__ == "__main__" and "--help" in sys.argv:
    print("Usage: python paired_figures.py    Draw Figures D1 and D10 from stored summaries.")
    raise SystemExit(0)
sys.path.insert(0, str(Path(__file__).resolve().parent))
import os, tempfile, json
out=Path(__file__).resolve().parent/'figures'
out.mkdir(exist_ok=True)
root=out.parents[1]/'analysis'
tmp=tempfile.TemporaryDirectory(dir=out,prefix='.tmp')
for key in ('TMP','TEMP','TMPDIR','MPLCONFIGDIR'):
    os.environ[key]=tmp.name
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import numpy as np
groups=[8,15,25,41,63,81,100,129,169,232]
def read(p):
    return json.loads(p.read_bytes())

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
        a.tick_params(labelsize=8)
        if n==6:
            a.set_xticks([1,5,10,15,20])
            a.set_xlim(.5,20.5)
        else:
            a.set_xticks(range(1,11),groups)
            a.set_xlim(.48,10.52)
        label='('+chr(97+j)+')'
        a.annotate(label,(0,1),xycoords='axes fraction',xytext=(0,5),textcoords='offset points',va='bottom')
    fig.text(.5,4/L,'Video duration, 20 equal-sized groups' if n==6 else xlabel,ha='center',va='bottom')
    return axes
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
    print(num,round(low,3),round(high,3),len(a.get_yticks()))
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
        if leg and num in (6,7):
            box=leg.get_window_extent(rend)
            assert a.bbox.contains(*box.min) and a.bbox.contains(*box.max)
            if num==6:
                assert box.ymax<a.transData.transform((0,7.8))[1]
            for ln in a.lines:
                assert not ln.get_transform().transform_path(ln.get_path()).intersects_bbox(box.padded(5),filled=False)
        for t in a.texts:
            if t.get_text().endswith('exposure'):
                box=t.get_window_extent(rend).padded(3)
                assert a.bbox.contains(*box.min) and a.bbox.contains(*box.max),(t,box,a.bbox)
                for ln in a.lines:
                    assert not ln.get_transform().transform_path(ln.get_path()).intersects_bbox(box.padded(5),filled=False),t
                for bars in a.collections:
                    for path in bars.get_paths():
                        assert not bars.get_transform().transform_path(path).intersects_bbox(box,filled=False),t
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
        fig.savefig(out/f"FigureD{1 if num==2 else 10}.{ext}",dpi=600, metadata={"CreationDate": None} if ext == "pdf" else None)
    plt.close(fig)

def old_curve(k):
    r=read(root/f'measures/results/curve_{k}cap_O1.json')
    y=np.array(r['mean'])*100
    e=np.array(r['se'])*100*1.96
    return y,y-e,y+e

def figure2():
    data=[np.array(x) for x in read(root/'content_checks/results/curves.json').values()]
    panels=layout(2,15,11,2,2,(37,8,35,22,46,38))
    for p,a,series,lim in zip('abcd',panels,['S','R','SR','SR'],[(40,56),(10,26),(10,65),(10,65)]):
        for k in series:
            col,mark,title=(orange,'o','Algorithmic exposure') if k=='S' else (blue,'s','Random exposure')
            i=(2 if p=='d' else 0)+int(k=='S')
            y,lo,hi=old_curve(k) if p in 'ab' else [x[i] for x in data]
            x=np.arange(1,11)
            a.bounds_y.extend([min(lo),max(hi)])
            a.vlines(x,lo,hi,color=col,lw=.78)
            a.plot(x,y,'-',marker=mark,ms=3.1,mew=.3,color=col)
            if p in 'cd':
                if k=='S':
                    a.text(2.14,58.8,'Algorithmic\nexposure',ha='center',va='center',color=col,linespacing=1,bbox=dict(facecolor='white',edgecolor='none',pad=1.2))
                else:
                    a.text(7.4,31 if p=='c' else 26,title,ha='center',va='center',color=col,bbox=dict(facecolor='white',edgecolor='none',pad=1.2))
        scale(a,stay,lim,range(10,61,10) if p in 'cd' else None)
    save()

def s1():
    keys=['Group','ln(1 + likes)','ln(1 + likes) adjusted for exposures','ln(1 + exposures)']
    monthly=read(root/'platform_totals/results/results.json')['monthly']
    rows=[dict(zip(keys,[j+1]+[format(monthly[k]['mean'][j],'.8f')
                              for k in ('like_total','like_control','show')])) for j in range(20)]
    a,b=layout(6,15,6.5,1,2,(40,8,35,23,51,0))
    x=[int(r['Group']) for r in rows]
    assert x==list(range(1,21))
    for ax,key,ls,col,label in zip([a,a,b],keys[1:],['-','--','-'],[gray,'#8C8C8C',gray],
                                   ['Total','Controlling for exposures',None]):
        y=[float(r[key]) for r in rows]
        ax.bounds_y.extend([min(y),max(y)])
        ax.plot(x,y,ls,color=col,label=label)
    inside_legend(a,10.5,7.65,'center')
    scale(a,keys[1],(7.51,8.69),[7.6,7.8,8,8.2,8.4,8.6])
    scale(b,keys[3])
    save()

if __name__=='__main__':
    try:
        figure2()
        s1()
    finally:
        tmp.cleanup()
