import sys
if __name__ == '__main__':
    print('Usage: python analysis/fixed_effects/code/report.py Library module. Use run_full.py in this directory.')
    sys.exit(0)
from jobs import *
def rule(a,primary):
    out=dict(model=a['model'],mode=a['mode'],use='primary' if primary else 'supplementary')
    if a['model']=='K3':
        good=a['shape']=='rise_then_fall' and 4<=a['peak']<=8
        out.update(shape=a['shape'],peak=a.get('peak'),decision='rise_then_fall_within_viewer_and_creator' if good else 'not_met')
    elif 'six1' in a:
        p,q=a['six1']['p'],a['six10']['p']
        out.update(p_first=p,p_last=q,decision=('gain_rises_then_falls' if q<.025 else 'gain_rises_only') if p<.025 else 'not_met')
    else:out.update(decision='empty_bin_not_estimable')
    return out

def report():
    rows={m+'_'+mode+'_'+key:get(m+'_'+mode+'_'+key) for m in models for mode in modes for key in (['O1','O2','O3','O4'] if m[0]=='K' else ['O1','O3'])}
    rules={name:rule(rows[model+'_'+mode+'_O1'],len(name)==2) for name,model,mode in [('F1','K3','cap'),('F1_all','K3','all'),('F2','P2','all'),('F2_cap','P2','cap')]}
    save('rules',dict(within_cap=rules['F1'],within_all=rules['F1_all'],gain_all=rules['F2'],gain_cap=rules['F2_cap'],smoke=smoke))
