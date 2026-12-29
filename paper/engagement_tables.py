import sys
if __name__ == '__main__' and '--help' in sys.argv:
    print('Usage: python paper/engagement_tables.py Write the engagement CSV tables from aggregate results.')
    sys.exit(0)
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
from pathlib import Path
import json, csv, ast, re, statistics
import numpy as np
out=Path(__file__).resolve().parent
root=out.parent/'analysis'
out=out/'tables'
G,H,T=[root/n/'results' for n in ['measures','replication','splits']]
def read(d,n):
    return json.loads((d/(n+'.json')).read_bytes())

modes={'cap':'Up to 20','all':'All'}
logs={'R':'Random','S':'Algorithmic'}
outcomes=['','Stay rate','Long view','Watch time','Completion','Like','Comment','Share','Follow','Any interaction']
groups=[8,15,25,41,63,81,100,129,169,232]
sub=['active','other','early','late','39','3','20','12','9','rest']
actions=['like','comment','share','follow']
platform={'valid_play':'Valid plays','long_time_play':'Long views','complete_play':'Completions','play':'Plays','show':'ln(1 + exposures)','like':'Likes'}
def cuts(r):
    assert len(r['rows'])==20
    v=[x['test_cut'] for x in r['rows']]
    return [min(v),statistics.median(v),max(v)]
dash='—'
def f(x,d=2):
    return dash if x is None else f'{x:.{d}f}'
def pct(x,d=1):return f(x*100,d)
def pval(x):return '<0.001' if x<.001 else f(x,3)
def val(i,x):return f(x) if i==3 else pct(x,2 if i>=5 else 1)
def metric(i):return outcomes[i]+(' (s)' if i==3 else ' (%)')
def verdict(r):
    s=r.get('shape',r.get('status'))
    if 'not_estimable' in s:return 'Not estimable'
    return {'rise_then_fall':'Rise then fall','rise_only':'Rise only','fall_only':'Fall only','undetermined':'Inconclusive'}[s]
def interval(v,fn=pct):return '['+', '.join(map(fn,v))+']'
def publish(no,title,panels,note):
    fname=out/('Table'+str(no))
    title=f'Table {no}. '+title
    text=['# '+title,'']
    lines=[]
    for label,h,rows in panels:
        if label:text+=['## '+label,''];lines.append([label])
        assert all(v is not None for row in rows for v in row)
        rows=[list(map(str,r)) for r in rows]
        assert rows and all(len(r)==len(h) for r in rows),label
        h=list(map(str,h))
        for r in [h,['---']*len(h),*rows]:text.append('| '+' | '.join(r)+' |')
        text.append('')
        lines.extend([h,*rows,[]])
    text.append('*Notes.* '+note)
    lines.append(['Notes',note])
    width=max(map(len,lines))
    lines=[r+['']*(width-len(r)) for r in lines]
    md='\n'.join(text)+'\n'
    md=re.sub(r'(?<![\w.,])\d{4,}\b(?!\.\d)',lambda m:format(int(m[0]),','),md)
    md=re.sub(r'(?<!\w)-(?=\d)','−',md)
    assert not re.search(r'[\u4e00-\u9fff]|\b(?:O[1-9]|cap|tab|nan)\b',md)
    with fname.with_suffix('.csv').open('w',newline='',encoding='utf-8-sig') as file:csv.writer(file).writerows(lines)
    with fname.with_suffix('.csv').open(newline='',encoding='utf-8-sig') as file:assert list(csv.reader(file))==lines
    print(no,len(lines))
gh=[f'G{i}' for i in range(1,11)]
gnotes='G1 to G10 denote duration groups 1 to 10, which start at approximately 8, 15, 25, 41, 63, 81, 100, 129, 169 and 232 s, respectively. '
limit='“Up to 20” retains at most 20 exposures per video. '
monthly=read(root/'platform_totals/results','results')['monthly']
def one():
    stats=read(G,'descriptives')
    panels=[]
    count,*duration=stats['duration']
    panels.append(('(a) Main sample, one observation per video',['Measure','Videos','Mean','SD','P1','P25','P50','P75','P99'],
        [['Duration (s)',count,*map(f,duration)]]))
    rows=[]
    for l in logs:
        for m in modes:
            key=l+m
            d=stats['exposures'][key]
            reference=read(H,'sample_P')[l]['cap' if m=='cap' else 'after']
            assert [d[x] for x in ('n','viewers','videos','creators')]==list(reference.values())
            assert d['n']==read(G,'exposure_sample')[l]['rows' if m=='all' else 'cap']
            rows.append([logs[l],modes[m],d['n'],d['viewers'],*[val(i,v) for i,v in enumerate(d['means'],1)]])
    panels.append(('(b) Main sample, exposure-level means',['Exposure','Per video','Exposures','Viewers',*map(metric,range(1,10))],rows))
    rows=[]
    rows=[]
    for k,label in zip(['X1',*actions,'show'],['Duration (s)','Likes','Comments','Shares','Follows','Exposures']):
        count,*summary=monthly['desc'][k]
        rows.append([label if k=='X1' else 'ln(1 + '+label.lower()+')',count,*map(f,summary)])
    publish('S12','Monthly totals',[('', ['Measure','Videos','Mean','SD','Median'],rows)],'Likes, comments, shares, follows and exposures are numbers for one month. SD denotes the sample standard deviation.')
    rows=[]
    for m in modes:
        r=read(H,'sample_K')['S']['cap' if m=='cap' else 'after']
        means=[]
        for i in range(1,5):
            a=read(H,f'K_S_{m}_O{i}')['raw']
            assert sum(a['counts'])==r['n']
            means.append(val(i,np.average(a['mean'],weights=a['counts'])))
        rows.append([modes[m],*[r[k] for k in ('n','users','videos','authors')],*means])
    panels.append(('(c) Replication sample, algorithmic exposure',['Per video','Exposures','Viewers','Videos','Creators',*map(metric,range(1,5))],rows))
    publish(1,'Descriptive statistics',panels,limit+'The main sample uses KuaiRand-Pure. The replication sample excludes main-sample videos from the main recommendation feed of KuaiRand-1K. SD denotes the sample standard deviation, and P1 to P99 denote percentiles. The stay rate uses the platform’s indicator (Section 3.2). Watch time is top-coded at the 99th percentile of each full log. Completion requires a watch time at least as long as the video. Any interaction includes likes, comments, shares and follows. Interaction percentages use two decimals.')
def curves():
    for m in modes:
        rows=[]
        for i in [1,2,3,4,5,9]:
            for l in logs:
                n=f'curve_{l}{m}_O{i}'
                r=read(G,n)
                h=read(G,'Holm_'+m)[n] if i!=1 else r
                rows.append([metric(i),logs[l],*[val(i,x) for x in r['mean']],verdict(h),*[pval(h[k if i!=1 else 'p_'+k]) for k in ['first','last']]])
        title='Adjusted engagement by duration group, '+('up to 20 exposures per video' if m=='cap' else 'all exposures')
        publish(2 if m=='cap' else 'S3',title,[('', ['Outcome','Exposure',*gh,'Pattern','Rise p','Fall p'],rows)],gnotes+'Estimates use the full set of controls. Stay rate uses unadjusted p-values and the original classification. All other classifications and p-values use the Holm correction. Watch time is in seconds. Like and any interaction are percentages with two decimals. Other percentages use one decimal.')
def exposure_panel():
    rows=[]
    def add(d,n,sample,l,i,c,method):
        r=read(d,n)
        size=r.get('n',read(G,'exposure_sample')[l]['cap'])
        rows.append([sample,logs[l],outcomes[i],c,{'cv':'Cross-validated','linear':'Linear'}[method],size,pval(r['p']),{'inverted_u':'Inverted U','not_shown':'Not supported','undetermined':'Undetermined'}[r['decision']],f(cuts(r)[1])])
    for i in [1,2,3,4,5,9]:
        for l in logs:
            for t in ('cv','linear'):add(T if i==1 else G,f'{l}_wide_{t}' if i==1 else f'test_{l}capO{i}_{t}','Main',l,i,'Creator',t)
    for c in ['viewer','author']:
        for t in ('cv','linear'):add(H,f'test_{c}_{t}','Replication','S',1,("Creator" if c=="author" else c.title()),t)
    header=['Sample','Exposure','Outcome','Cluster','Method','Exposures','Combined p','Result','Median breakpoint (s)']
    note='The main sample retains up to 20 exposures per video. Breakpoints are the median of the actual test thresholds across 20 splits. Combined p-values refer to the joint rise-then-fall test without Holm adjustment. “Inverted U” indicates support for both a positive initial slope and a negative final slope. “Not supported” means the joint test did not establish both conditions. “Undetermined” means the test could not yield a decision. The replication tests use a subsample of 300,000 exposures.'
    return [header,*[list(map(str,row)) for row in rows],[],['Notes',note]]
def four():
    labels=dict(zip(sub,['Fully active','Other viewers','Shorter tenure','Longer tenure',*['Category '+q for q in sub[4:9]],'Other categories']))
    a=[];b=[]
    for k in sub:
        a.append([labels[k],*[verdict(read(G,f'curve_{l}{m}_{k}')) for l in logs for m in modes]])
    for m in modes:
        for k,r in read(G,'comparisons_'+m).items():
            b.append([modes[m],' minus '.join(labels[t].lower() if i else labels[t] for i,t in enumerate(k.split('-'))),pct(r['diff'],2),pct(r['se'],2),pval(r['holm'])])
    publish('S4','Stay rates across viewer and video subgroups',[('(a) Duration patterns',['Subgroup',*[logs[l]+', '+modes[m].lower() for l in logs for m in modes]],a),('(b) Algorithmic exposure, between-subgroup differences in the group 6 minus group 1 contrast',['Per video','Comparison','Difference (pp)','SE (pp)','Holm p'],b)],limit+f'Shorter tenure includes viewers registered for at most {int(read(G,"viewers")["median"]):,} days. Category numbers identify platform content categories. Other categories exclude all five listed categories. Panel (a) uses original stay-rate classifications. An empty group in a split precludes classification. Panel (b) reports percentage points and Holm-adjusted p-values. The abbreviation pp denotes percentage points, and SE denotes the standard error.')
def five():
    r=read(H,'rules')
    assert r['algorithmic']=='replicated' and r['random']=='insufficient_sample'
    panels=[]
    def results(samples,measures,by_feed=False):
        rows=[]
        for tag,label in samples.items():
            for m in modes:
                for i in measures:
                    z=read(H,f'{tag}_S_{m}_O{i}')
                    rows.append([label,modes[m],'Click rate (%)' if by_feed and i==1 else metric(i),*[val(i,x) for x in z['mean']],z['peak'],verdict(z['test'])])
        return rows
    h=['Per video','Outcome',*gh,'Peak group','Pattern']
    panels.append(('(a) Algorithmic exposure in the main recommendation feed',['Sample',*h],results({'K':'Replication','P':'Main'},range(1,5))))
    panels.append(('(b) Replication criteria',['Exposure','Criterion','Result','Evidence'],[
        ['Algorithmic','Rise then fall with a peak in groups 4–8','Replicated',f"Peak in group {r['S_peak']}"],
        ['Random','No detectable rise with at least 20,000 exposures','Inconclusive',f"Only {r['R_n']:,} exposures"]]))
    feeds={'tab'+t:'Feed '+t for t in '1024'}
    tabs=read(H,'sample_K')['tabs']
    panels.append(('(c) Replication sample by feed, all algorithmic exposures',['Feed','Exposures','Click rate (%)','Zero watch time (%)'],[[label,tabs[t]['n'],pct(tabs[t]['click']),pct(tabs[t]['zero'])] for t,label in zip('1024',feeds.values())]))
    panels.append(('(d) Adjusted means by feed',['Feed',*h],results(feeds,[1,3],by_feed=True)))
    publish('S6','Replication and variation across feeds',panels,limit+gnotes+'Feed 1 is the main recommendation feed. Panels (a) and (d) use reduced controls and original, unadjusted pattern tests. Click rate is the percentage of exposures flagged as clicks by the platform. It equals the stay rate in Feed 1 and may have a different meaning in other feeds. The algorithmic replication criterion uses up to 20 exposures per video.')
def six():
    header=['Measure','Videos',*gh,'Pattern']
    for sample in ['P','K']:
        rows=[]
        for k in list(platform)[:5]:
            z=monthly['platform'][sample+'_'+k]
            fn=(lambda x:f(x,3)) if k=='show' else pct
            shape=['Inconclusive','Rise only','Fall only','Rise then fall'][int(z['p_first']<.05)+2*int(z['p_last']<.05)]
            rows.append([platform[k]+(' (%)' if k!='show' else ''),z['n'],*map(fn,z['mean']),shape])
        if sample=='P':
            main=rows
        else:
            publish('S13','Platform measures in the video sample',[('',header,rows)],'G1 to G10 denote the duration groups of the main text, which start at approximately 8, 15, 25, 41, 63, 81, 100, 129, 169 and 232 s, respectively. The table uses the 50,233 videos of the video sample whose duration lies within the range of the main sample. Plays of each kind are divided by exposures for the 50,232 videos with at least 20 exposures in the month. Values are adjusted means. Patterns come from the shape test of the main text without Holm adjustment.')
    b=[]
    for l in logs:
        for m in modes:b.append([logs[l],modes[m],*map(pct,read(H,'agree_'+l+m)['seven'])])
    publish('S7','Platform measures',[('(a) Adjusted platform measures',header,main),
        ('(b) Exposures with more than 7 s of viewing (%)',['Exposure','Per video',*gh],b)],"“Up to 20” retains at most 20 exposures per video. G1 to G10 denote duration groups 1 to 10, which start at approximately 8, 15, 25, 41, 63, 81, 100, 129, 169 and 232 s, respectively. Panel (a) uses the platform's statistics for one month, which cover all feeds. The platform reports averages over records, one for each day and feed, and the monthly numbers are these averages multiplied by the number of records. Plays of each kind are divided by exposures; every video had at least 20 exposures in the month. Patterns come from the shape test without Holm adjustment. Panel (b) gives unadjusted shares of the exposures in the main recommendation feed with a recorded playing time of more than 7 s.")
def seven():
    rows=[]
    for a in actions+['show']:
        r=[('ln(1 + '+a+'s)') if a!='show' else platform['show']]
        for m in ['total','control','rate']:
            if a=='show' and m!='total':r.extend([dash,dash]);continue
            q=monthly['show' if a=='show' else f'{a}_{m}']['contrast']
            r.extend([f(q['diff'],3) if m!='rate' else pct(q['diff'],2),f(q['t'])])
        z=monthly[a+'_total'] if a!='show' else {}
        r.extend([pct(z['attenuation']),interval(z['ci'])] if 'attenuation' in z else [dash,dash])
        rows.append(r)
    edge=monthly['edges']
    publish('S14','Engagement and exposure in the upper tail of video duration',[('', ['Outcome','Total difference','Total t','Adjusted difference','Adjusted t','Rate difference (pp)','Rate t','Attenuation (%)','95% CI (%)'],rows)],f'The contrast compares videos lasting at least {f(edge[8])} s with those lasting {f(edge[7])} to under {f(edge[8])} s. Adjusted estimates additionally control for ln(1 + exposures). Rates divide the monthly numbers by exposures for videos with at least 20 exposures in the month. Rate differences use percentage points (pp). Attenuation equals one minus the adjusted difference divided by the total difference. Its interval uses 500 bootstrap samples of creators. Dashes indicate inapplicable estimates or an absolute total t below 1.96. CI denotes the confidence interval.')
def eight():
    r=read(H,'ad_duration')
    panels=[('(a) Duration percentiles of advertising videos (s)',['1K sample','Videos',*['P'+str(round(x*100)) for x in r['q']]],[
        ['All ads',r['n'],*map(f,r['all'])],['With algorithmic exposure',r['seen'],*map(f,r['S'])]]),
        ('(b) Observed duration ranges in the 1K sample',['Group','Minimum (s)','Maximum (s)'],[[j,*map(f,v)] for j,v in enumerate(r['bins'],1)])]
    rows=[]
    for s in ['tab1','allTabs']:
        for m in modes:
            for i in [1,3,4,5]:
                z=read(H,f'ad{s}_S_{m}_'+('like' if i==5 else 'O'+str(i)))
                rows.append(['Feed 1' if s=='tab1' else 'All feeds',modes[m],metric(i),z['n'],*[val(i,x) for x in z['mean']],verdict(z['test'])])
    panels.append(('(c) Adjusted means under algorithmic exposure in 1K',['Feed','Per video','Outcome','Exposures',*gh[:5],'Pattern'],rows))
    rows=[]
    ads=read(root/'platform_totals/results','ads')['month']
    for k,key,digits in [('show','exposure',3),('valid_play','valid',1),('like','like',2)]:
        rows.append([platform[k]+(' (%)' if k!='show' else ''),ads['N'],*[f(x,digits) for x in ads[key]]])
    panels.append(('(d) Unadjusted platform measures in 1K, one month',['Measure','Videos',*gh[:5]],rows))
    r=read(H,'adpure')
    rows=[]
    for l in logs:
        for t in ['short','long']:
            z=r[l][t]
            rows.append([logs[l],t.title(),r[t],z['n'],*[val(i,x) for i,x in zip([1,3,4],z['means'])]])
    panels.append(('(e) Main recommendation feed in Pure',['Exposure','Duration','Videos in group','Exposures',metric(1),metric(3),metric(4)],rows))
    rows=[]
    for j,i in enumerate([1,3,4]):
        fn=f if i==3 else pct
        rows.append([outcomes[i]+(' (s)' if i==3 else ' (pp)'),fn(r['difference'][j]),interval([v[j] for v in r['interval']],fn)])
    panels.append(('(f) Difference in long–short contrasts, algorithmic minus random exposure in Pure',['Outcome','Difference','95% CI'],rows))
    publish('S11','Advertising videos across all positive durations',panels,'“Up to 20” retains at most 20 exposures per video. 1K denotes KuaiRand-1K and Pure denotes KuaiRand-Pure. G1 to G5 denote five duration groups, ordered by duration, with ties broken by video identifier. Feed 1 is the main recommendation feed. Patterns in Panel (c) come from the shape test of the main text without Holm adjustment. Like percentages use two decimals. Panel (d) reports the logarithm of the exposures in one month and the rates of valid plays and likes per exposure. In Pure, short videos last at most 121.65 s. The intervals in Panel (f) use a bootstrap over videos. Differences in rates are in percentage points (pp). CI denotes the confidence interval, and P1 to P99 denote percentiles.')
def supplementary():
    rows=[]
    for a,label in [('valid','Valid plays (%)'),('like_total','ln(1 + likes)'),('show',platform['show'])]:
        result=monthly['valid_play' if a=='valid' else a]
        for k in ['base','FE']:
            r=result[k]
            fn=pct if a=='valid' else lambda x:f(x,3)
            rows.append([label,'Baseline' if k=='base' else 'Creator fixed effects',result['n'],*map(fn,r['mean' if k=='base' else 'beta'][:10]),r['peak'],*[v for j in ['first','last'] for v in (fn(r[j]['diff']),f(r[j]['t']))]])
    publish('S15','Comparisons within creators in the video sample',[('', ['Outcome','Model','Videos',*gh,'Peak','Peak minus G1','t vs. G1','Peak minus G10','t vs. G10'],rows)],'G1 to G10 denote ten duration groups, from the shortest to the longest videos. The baseline rows give adjusted means. The rows with creator fixed effects give deviations within creators, with group coefficients constrained to sum to zero. The peak is the group with the largest value. Valid plays are divided by exposures for videos with at least 20 exposures in the month. Differences in rates are in percentage points. A dash indicates a comparison of a group with itself.')
    r=read(G,'profile')
    panels=[]
    labels={'register_days':'ln(1 + days registered)','follow_user_num':'ln(1 + accounts followed)','fans_user_num':'ln(1 + followers)','full_active':'Fully active (%)','avg':'Mean exposures per video','median':'Median exposures per video','A':'Relative tolerance (pp)','B':'Baseline stay rate (%)'}
    rows=[]
    for l in logs:
        for k,v in r[l].items():
            fn=pct if k in ['full_active','B'] else (lambda x:pct(x,2)) if k=='A' else (lambda x:f(x,3)) if k in list(labels)[:3] else f
            rows.append([logs[l],labels[k],*map(fn,v)])
    panels.append(('(a) Viewer characteristics and exposure counts',['Exposure','Measure',*gh],rows))
    panels.append(('(b) Coverage of viewer propensities',['Measure','Random viewers','Algorithmic viewers','Algorithmic exposures'],[['Relative tolerance',r['users_A'],r['S_users_A'],r['S_A']],['Baseline stay rate',r['users_B'],dash,r['S_B']]]))
    panels.append(('(c) Relative tolerance under algorithmic exposure',['Contrast','Estimate (pp)','t'],[['Group 10 minus group 1',pct(r['contrast']['diff'],2),f(r['contrast']['t'])],['Linear trend per group',pct(r['trend']['beta'],2),f(r['trend']['t'])]]))
    a=[];b=[]
    for m in modes:
        z=read(G,'matching_'+m)
        for k in ['base','extra']:a.append([modes[m],'Baseline controls' if k=='base' else 'Adding viewer propensities',*map(pct,z[k]['mean'])])
        b.append([modes[m],*[pct(z[k],2) for k in ['original','adjusted','change']],pct(z['ratio']),interval(z['ci'],lambda x:pct(x,2)),{'not_met':'Criterion unmet','supplementary':'Supplementary','met':'Criterion met'}[z['decision']]])
    panels.extend([('(d) Adjusted stay rates under algorithmic exposure (%)',['Per video','Model',*gh],a),('(e) Change in the group 6 minus group 1 contrast',['Per video','Baseline (pp)','Adjusted (pp)','Reduction (pp)','Reduction (%)','95% CI (pp)','Assessment'],b)])
    publish('S5','Viewer characteristics and matching by video duration',panels,limit+gnotes+f'Viewer propensities use random exposures. Relative tolerance is the difference in stay rates above versus at or below {f(r["median"])} s, requiring at least ten exposures on each side. Baseline stay rate uses all random exposures per viewer. A dash denotes an unreported count. The extended model adds both propensities and the interaction of relative tolerance with centered duration. The criterion requires a reduction of at least 30% and a 95% creator bootstrap interval excluding zero. Differences use percentage points (pp). CI denotes the confidence interval.')

def fixed_effects():
    directory=root/'fixed_effects'/'results'
    a=[read(directory,f'K{i}_cap_O1') for i in range(4)]
    b=[read(directory,f'P{i}_all_O1') for i in 'RS12']
    def coefficients(models):
        return [[gh[i],*[f"{100*r['beta'][i]:z.2f} ({100*r['se'][i]:z.2f})" for r in models]] for i in range(1,10)]
    def count(models,key):
        return [format(r['meta'][key],',') for r in models]
    rows=coefficients(a)
    rows.append(['Highest group',*[r['peak'] for r in a]])
    for i,(g,test) in enumerate([(1,'rise'),(10,'fall')]):
        rows.append([f'Highest group minus G{g}',*[format(100*r[f'peak{g}']['diff'],'z.2f') for r in a]])
        rows.append([f'p ({test})',*[pval(r['p'][i]) for r in a]])
    rows.extend([['Classification',*map(verdict,a)],['Exposures',*count(a,'n')],['Creators',*count(a,'authors')]])
    panels=[('(a) Replication sample, algorithmic exposure, at most 20 exposures per video',
             ['Duration group','No fixed effects','Viewer','Creator','Viewer and creator'],rows)]
    rows=coefficients(b)
    rows.append(['Highest group',b[0]['peak'],b[1]['peak'],b[2]['max9'],b[3]['max9']])
    rows.append(['Classification',*map(verdict,b[:2]),dash,dash])
    for g in (1,10):
        stats=[r[f'six{g}'] for r in b[2:]]
        rows.append([f'G6 minus G{g} (t)',dash,dash,*[f"{100*x['diff']:z.2f} ({x['t']:z.2f})" for x in stats]])
    rows.append(['Exposures',*count(b,'n')])
    panels.append(('(b) Main sample, all exposures',
                   ['Duration group','Random exposure, viewer FE','Algorithmic exposure, viewer FE','Algorithmic minus random, viewer FE','Algorithmic minus random, viewer and video FE'],rows))
    publish(6,'Stay rate by duration group with viewer, creator and video fixed effects',panels,
            f"Coefficients are differences from duration group 1 in percentage points, with standard errors in parentheses. All models use the reduced set of controls. In Panel (a), standard errors are clustered by viewer and p-values come from the shape test with viewers as the unit of splitting; the models with creator fixed effects exclude {a[3]['meta']['removed']:,} singleton exposures. In Panel (b), standard errors are clustered by creator. Columns 3 and 4 report the interaction of the duration groups with an indicator for algorithmic exposure in the pooled logs; with video fixed effects, the main effects of the duration groups are absorbed. FE = fixed effects. A dash indicates that the entry does not apply. G1 to G10 denote duration groups 1 to 10.")

if __name__=='__main__':
    out.mkdir(exist_ok=True)
    one()
    curves()
    four()
    five()
    six()
    seven()
    eight()
    supplementary()
    fixed_effects()
