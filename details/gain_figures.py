"""Write Figures D2 to D5 as PDF and PNG files."""
import sys
from pathlib import Path
if __name__ == "__main__" and Path(__file__).name == 'gain_figures.py' and ('--help' in sys.argv or '-h' in sys.argv):
    print('Write Figures D2 to D5 as PDF and PNG files.\nUsage: python gain_figures.py (run gain_tables.py first)')
    raise SystemExit(0)
import os, tempfile
from pathlib import Path
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
out = Path(__file__).resolve().parent / 'figures'
out.mkdir(exist_ok=True)
import csv, json
import numpy as np
tmp=tempfile.TemporaryDirectory(dir=out,prefix='.tmp')
os.environ['MPLCONFIGDIR']=tmp.name
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import findfont,FontProperties
from matplotlib.text import Text
from matplotlib.textpath import TextPath
from matplotlib.transforms import ScaledTranslation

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
gain = 'Recommendation gain relative to\ngroup 1 (percentage points)'
root = out.parents[1] / 'analysis'
paths = ('gain/results', 'gain/results2', 'scales/results', 'topics/results')
A,B,C,D = [json.loads((root/p/'results.json').read_bytes()) for p in paths]
groups = [str(round(x[0])) for x in B['bins']]
assert groups == '8 15 25 41 63 81 100 129 169 232'.split()
ranges = '8–25 25–63 63–100 100–169 169–510'.split()
p2, = [t['rows'] for t in D['tables'] if t['title'].startswith('P2 · five_groups(number1group_equals0)')]

def layout(n,w,h,rows,cols,margins,titles):
    global fig, axes, num, table, counts
    num=n
    counts=np.zeros(4,dtype=int)
    with (out.parent/'tables'/f'TableD{[3,5,7,8][n-3]}.csv').open(encoding='utf-8-sig',newline='') as f:
        table=list(csv.reader(f))
    fig,aa=plt.subplots(rows,cols,figsize=(w/2.54,h/2.54),dpi=600,squeeze=False)
    axes=list(aa.flat)
    W,L=np.array([w,h])*72/2.54
    l,r,b,t,gap,v=margins
    dx=(W-l-r-gap*(cols-1))/cols
    dy=(L-b-t-v*(rows-1))/rows
    for j,a in enumerate(axes):
        i,k=divmod(j,cols)
        a.set_position([(l+k*(gap+dx))/W,(b+(rows-i-1)*(dy+v))/L,dx/W,dy/L])
        a.grid(axis='y')
        labels=ranges if n==5 else groups
        a.set_xticks(range(1,len(labels)+1),[s if n!=6 or m%2==0 else '' for m,s in enumerate(labels)],fontsize=8)
        a.set_xlim(.48,len(labels)+.52)
        a.annotate(('('+chr(97+j)+') '+titles[j]).strip(),(0,1),xycoords='axes fraction',
                   xytext=(0,5),textcoords='offset points',va='bottom')
    fig.text(.5,4/L,'Video duration (s)' if n==5 else xlabel,ha='center',va='bottom')
    return axes

def verify(line,bars,ref,col,offset,base,weighted):
    x,y=line.get_data()
    seg=np.array(bars.get_segments())
    np.testing.assert_allclose(x,np.arange(1,len(y)+1)+offset)
    np.testing.assert_allclose(seg[:,:,0],np.repeat(x[base:,None],2,axis=1))
    def check(kind,ok):
        counts[kind]+=1
        if not ok:
            counts[3]+=1
            raise ValueError((num,col,i,point,cell,kind))
    def same(v,s):
        return format(v,'z.'+str(len(s.partition('.')[2]))+'f')==s
    for i,point in enumerate(y):
        row=table[i+1]
        assert row[0]==(f'Group {i+1} ({ranges[i]} s)' if num==5 else f'G{i+1}')
        cell=row[col]
        val,err=ref[i]
        check(0,abs(point-val)<1e-12)
        check(1,same(point,cell.split()[0]))
        if i<base:
            assert point==0 and cell=='0'
            continue
        lo,hi=seg[i-base,:,1]
        expected=err if weighted else (val-1.96*err,val+1.96*err)
        for actual,target in zip((lo,hi),expected):
            check(0,abs(actual-target)<1e-12)
        if weighted:
            for actual,s in zip((lo,hi),row[col+1].strip('[]').split(', ')):
                check(1,same(actual,s))
        else:
            b,se=cell.rstrip(')').split(' (')
            check(1,same((hi-lo)/3.92,se))

            half=lambda s: .5*10**(-len(s.partition('.')[2]))
            for actual,sign in [(lo,-1),(hi,1)]:
                check(2,abs(actual-(float(b)+sign*1.96*float(se)))<=half(b)+1.96*half(se)+1e-12)

def series(a,ref,col,style=0,label=None,offset=0,base=1,weighted=False):
    color,marker,ls=[('#555555','o','-'),('#8C8C8C','^','--'),('#2E6FB7','s','-')][style]
    x=np.arange(1,len(ref)+1)+offset
    y=np.array([r[0] for r in ref])
    e=np.array([r[1] for r in ref[base:]])
    low,high=e.T if weighted else (y[base:]-1.96*e,y[base:]+1.96*e)
    bars=a.vlines(x[base:],low,high,color=color,lw=.78)
    line,=a.plot(x,y,ls,marker=marker,ms=2.45 if num==3 and label else 3.1,mew=.3,color=color,label=label)
    verify(line,bars,ref,col,offset,base,weighted)

def model(r,key='beta'):
    return list(zip(r[key],r['se'],strict=True))

def scale(a,title,limits,ticks):
    a.set_ylabel(title,labelpad=5)
    a.set_yticks(ticks)
    a.set_ylim(*limits)
    assert 4<=len(ticks)<=6 and limits[0]<=min(ticks)<max(ticks)<=limits[1]
    if limits[0]<=0<=limits[1]:
        a.axhline(0,color='black',ls='--',lw=.6,zorder=1.7)
    for label in a.get_yticklabels():
        label.set_va('baseline')
        ink=TextPath((0,0),label.get_text(),prop=label.get_fontproperties()).get_extents()
        shift=-(ink.ymin+ink.ymax)/2
        label.set_transform(label.get_transform()+ScaledTranslation(0,shift/72,fig.dpi_scale_trans))

xlabel='Video duration (s), lower end of each group'

def save():
    fig.align_ylabels()
    fig.canvas.draw()
    rend=fig.canvas.get_renderer()
    legends=[leg.get_window_extent(rend) for leg in fig.findobj(mpl.legend.Legend)]
    for box in legends:
        assert fig.bbox.contains(*box.min) and fig.bbox.contains(*box.max)
    for j,a in enumerate(axes):
        np.testing.assert_allclose(a.bbox.size,axes[0].bbox.size)
        np.testing.assert_allclose(a.bbox.y0,axes[2 if num==3 and j>=2 else 0].bbox.y0)
        if num==3:
            np.testing.assert_allclose(a.bbox.x0,axes[j%2].bbox.x0)
        for ln in a.lines:
            path=ln.get_transform().transform_path(ln.get_path())
            for box in legends:
                assert not path.intersects_bbox(box.padded(2*fig.dpi/72),filled=False)
        for coll in a.collections:
            for seg in coll.get_segments():
                pts=a.transData.transform(seg)
                assert all(a.bbox.contains(*p) for p in pts), (num,j,seg)
                for box in legends:
                    assert not mpl.path.Path(pts).intersects_bbox(box.padded(5),filled=False)
    seen=[]
    for t in fig.findobj(Text):
        if not t.get_visible() or not t.get_text().strip():continue
        box=t.get_window_extent(rend)
        if box.width==0:continue
        assert fig.bbox.contains(*box.min) and fig.bbox.contains(*box.max),(num,t,box)
        for b,s in seen:assert not box.overlaps(b),(num,t,s)
        seen.append((box,t))
    print(num,'JSON, CSV, endpoint bounds, mismatches:',*counts)
    for ext in ['pdf','png']:
        if ext=='png':
            for a in axes:
                for label in a.get_yticklabels():
                    label.set_transform(label.get_transform()+ScaledTranslation(0,-.5/600,fig.dpi_scale_trans))
        fig.savefig(out/f'FigureD{num-1}.{ext}',dpi=600, metadata={"CreationDate": None} if ext == "pdf" else None)
    plt.close(fig)

def draw():
    a,b,c,d=layout(3,15,11.4,2,2,(49,7,35,32,54,39),['']*4)
    for j,(mode,label) in enumerate(zip(['all','cap'],['All exposures','Up to 20 exposures per video'])):
        series(a,model(B[mode]['results']['O1']),2+j,j,label,[-.095,.095][j])
    a.legend(loc='lower right',bbox_to_anchor=(1,1.035),borderaxespad=0,borderpad=0,
             handlelength=1.7,handletextpad=.5,labelspacing=.18)
    scale(a,gain,(-2.5,12.5),[0,3,6,9,12])
    for j,ax in enumerate([b,c,d]):
        series(ax,list(zip(C['GS']['b'][j],C['GS']['ci'][j],strict=True)),6+2*j,base=0,weighted=True)
    scale(b,'Difference in stay rates\n(percentage points)',(15,36),[16,20,24,28,32,36])
    scale(c,'Ratio of stay rates',(1.6,2.6),[1.6,1.8,2,2.2,2.4,2.6])
    scale(d,'Difference in log odds',(.7,1.6),[.8,1,1.2,1.4,1.6])
    save()

    a,b=layout(4,15,6.5,1,2,(50,8,35,23,56,0),['',''])
    series(a,model(A['L1']),3,2,base=0)
    series(b,model(C['LL'],'b'),4,2,base=0)
    taste='Difference in staying by taste fit\n'
    scale(a,taste+'(percentage points)',(4,12),[4,6,8,10,12])
    scale(b,taste+'(log odds)',(.58,1.02),[.6,.7,.8,.9,1])
    save()

    a,b=layout(5,15,7,1,2,(50,9,35,39,32,0),['Stay rate','Long view'])
    for j,ax in enumerate(axes):
        for k,label in enumerate(['Consumption-related videos','Other videos']):
            ref=[(0,None)]
            for i in range(2,6):
                r,=[r for r in p2 if r['Y']==f'Y{j+1}' and r['C1']==1-k and r['item']==f'G{i}']
                ref.append((r['coefficient'],r['SE']))
            series(ax,ref,1+j+3*k,k,label,[-.08,.08][k])
        scale(ax,gain if not j else '',(-1.5,16),[0,4,8,12,16])
    fig.legend(*a.get_legend_handles_labels(),loc='upper center',ncol=2,borderaxespad=.85,borderpad=0)
    save()

    a,b,c=layout(6,17,6.5,1,3,(50,7,35,23,34,0),['Long view','Profile visit','Like'])
    for j,key in enumerate(['G1','G5','G3']):
        series(axes[j],model(B['all']['results'][key]),1+2*j)
    scale(a,gain,(-2,14),[0,3,6,9,12])
    scale(b,'',(-.55,2.1),[-.5,0,.5,1,1.5,2])
    scale(c,'',(-2.2,.2),[-2,-1.5,-1,-.5,0])
    save()

if __name__=='__main__':
    try:
        draw()
    finally:
        tmp.cleanup()
