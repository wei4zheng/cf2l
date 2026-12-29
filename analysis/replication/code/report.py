import sys
if __name__ == '__main__':
    print('Usage: python analysis/replication/code/report.py Library module. Use run_full.py in this directory.')
    sys.exit(0)
from analysis_ah import *
def get(name):return read(O/(name+'.json')) if exists(name) else {}
def rules():
    s,r=[get('K_'+l+'_cap_O1') for l in 'SR']
    n=get('sample_K')['R']['after']['n']
    a=s['test']['shape']
    b=r['test']['shape']
    peak=s.get('peak')
    one='replicated' if a=='rise_then_fall' and peak in range(4,9) else 'not_replicated'
    two='insufficient_sample' if n<20000 else 'inconsistent' if b in ['rise_then_fall','rise_only'] else 'no_rise_under_random_exposure_as_in_Pure'
    save('rules',dict(algorithmic=one,S_shape=a,S_peak=peak,random=two,R_n=n,R_shape=b))
