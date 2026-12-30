"""DEV-F metadata firewall and paired pilot planning. Requires curated metadata, no network."""
from pathlib import Path
import math, itertools as it, statistics as s, json,sys,re,hashlib,random
from datetime import date
from collections import defaultdict
SEEDS={42,101,202,303,404}
def require(x,msg):
    if not x:raise ValueError(msg)
def groups(panel,lock):
    """Schematic custody API. Component tokens computed externally by the blinded curator."""
    require(all(lock.get(k) is True for k in ('exclusion_set_complete','transitive_closure','sequence_rc_fragment_screen','families_and_clans_screen','template_off','frozen_before_outcomes')),'incomplete custody checks')
    cut=lock['last_model_exposure']
    require(isinstance(cut,dict) and cut and all(cut.values()),'unknown training cutoff')
    cutoff=max(map(date.fromisoformat,cut.values()))
    lim=max(cutoff,date(2024,12,31))
    seen={};ids=set();counts=defaultdict(int)
    for row in panel:
        role=row['role']
        require(role in ('excluded','dev_f','confirm_3d','confirm_ret','reserve_3d','reserve_ret'),'invalid role')
        require(set(row)<=set('role id component release unseen experimental'.split()),'bad fields, possible outcome')
        t=row['component'];i=row['id']
        require(isinstance(t,str) and t and isinstance(i,str) and i and i not in ids,'missing or duplicate id')
        ids.add(i)
        if t in seen:
            require(role==seen[t]=='excluded','component overlap')
        seen[t]=role
        if role!='excluded':
            require(row['unseen'] is True,'prior inspection')
            dt=date.fromisoformat(row['release'])
            if role in ('confirm_3d','reserve_3d'):
                require(dt>lim and dt.year<=2026 and row['experimental'] is True,'release/type conflict')
            elif role=='dev_f':
                require(2022<=dt.year<=2024 and row['experimental'] is True,'DEV-F scope')
            else:require(dt>cutoff,'retrieval pre-cutoff')
        counts[role]+=1
    require(all(counts.get(r,0)>0 for r in ['excluded','dev_f','confirm_3d','confirm_ret']),'empty panel')
    return dict(counts)
def pilot(rows):
    """Balanced independent groups, two masked arms, 5 seeds and two repeats of the same complete run."""
    table={};meta={}
    for row in rows:
        g=row['id']; a=row['blind_arm']; k=row['seed']; rr=row['run']
        key=(g,k,rr,a)
        require(key not in table and k in SEEDS and rr in (1,2) and a in ('X','Y'),'missing/duplicate')
        require((row['n_samples'],row['cycles'])==(5,10),'unequal budget')
        h=row['feature_hash']
        require(meta.setdefault((g,a,k),h)==h and h,'features changed during identical-seed replay')
        val=row['top1_tm']
        require(0<=val<=1 and math.isfinite(val),'invalid TM')
        table[key]=val
    ids=sorted({t[0] for t in table})
    require(len(ids)>=2 and len(rows)==20*len(ids),'incomplete design')
    # delta=g + seed(g) + e(g,seed,run). Replicates are NOT new sample units.
    D={g:[[table[g,k,r,'X']-table[g,k,r,'Y'] for r in (1,2)] for k in sorted(SEEDS)] for g in ids}
    rvar=s.mean(s.variance(p) for ds in D.values() for p in ds)
    ms=s.mean(s.variance(map(s.mean,ds)) for ds in D.values())
    between=s.variance(s.mean(map(s.mean,ds)) for ds in D.values())
    v_s=ms-rvar/2
    v_g=between-ms/5
    v_plan=max(0,v_g)+max(0,v_s)/5+rvar/5
    same={a:math.sqrt(s.mean((table[g,k,1,a]-table[g,k,2,a])**2/2 for g in ids for k in SEEDS)) for a in ('X','Y')}
    return dict(n=len(ids),same_rerun_sd=same,group_var_raw=v_g,seed_var_raw=v_s,paired_repeat_var=rvar,
                primary_paired_sd=math.sqrt(v_plan),direct_sd=s.stdev(s.mean(v[0] for v in ds) for ds in D.values()))
def sanity():
    p=[dict(role=r,id=str(i),component=str(i),release='2023-07-01' if r=='dev_f' else '2026-04-01',experimental=True,unseen=True) for i,r in enumerate(['excluded','dev_f','confirm_3d','confirm_ret','reserve_3d','reserve_ret'])]
    l=dict.fromkeys(('exclusion_set_complete','transitive_closure','sequence_rc_fragment_screen','families_and_clans_screen','template_off','frozen_before_outcomes'),True)
    l['last_model_exposure']={'masked_model':'2024-12-31'}
    groups(p,l)
    tests=0
    def reject(fn,*args):
        nonlocal tests
        try:fn(*args)
        except ValueError:tests+=1;return
        raise AssertionError('missing rejection')
    for rule in [dict(component='0'),dict(component='1'),dict(component='5'),dict(release='2021-07-21'),dict(experimental=False),dict(unseen=False),dict(tm=.45),dict(id='1')]:
        reject(groups,p[:2]+[{**p[2],**rule}]+p[3:],l)
    reject(groups,p,{**l,'last_model_exposure':dict(a=None)})
    reject(groups,p,{**l,'transitive_closure':False})
    rr=random.Random(55161)
    a=[dict(id=g,blind_arm=t,seed=k,run=r,n_samples=5,cycles=10,feature_hash=str(g)+t,top1_tm=.5+rr.uniform(-.02,.02)) for g,t,k,r in it.product(range(8),'XY',sorted(SEEDS),(1,2))]
    pilot(a)
    back=pilot([{**x,'blind_arm':'X' if x['blind_arm']=='Y' else 'Y'} for x in a])
    assert back['primary_paired_sd']==pilot(a)['primary_paired_sd']
    for rule in [dict(n_samples=10),dict(seed=2),dict(feature_hash='other'),dict(top1_tm=float('nan'))]:
        reject(pilot,[{**a[0],**rule}]+a[1:])
    reject(pilot,a[1:]);reject(pilot,a+[a[0]])
    print('SYNTHETIC ONLY. Balanced design and arm symmetry passed. Rejected',tests,'invalid inputs.')
    for n in [40,59,60,76,93,100,124,156,165,200]:
        prob=lambda p:(1-p)**n
        print(n,*(f'{x:.6f}' for x in [1-.05**(1/n),1-.8**(1/n),prob(.001),prob(.005),prob(.01)]))
if __name__=='__main__':sanity()
