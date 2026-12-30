"""Frozen §86 W2 development candidate. No target labels, no annotation database, no tuning."""
import time
def parents(raw):
    return {int(r.partition(b'\t')[0]) for r in raw.splitlines()}
def mad(a,b):
    assert len(a)==len(b) and a
    return sum(abs(x-y) for x,y in zip(a,b))/len(a)
def seeds(raw):
    out=[]
    for row in raw.splitlines(True):
        r=row.split(b'\t');v=float(r[3]);x,y,l=map(int,r[4:7])
        if .001<v<=.05 and (abs(x-y)+1)*2>=l:out.append(row)
    return b''.join(out)
def decide(h,p):
    prior=h.db(p/'aln_1')
    x,y=h.core.parts(p)
    assert prior.keys()==x.keys()==y.keys()
    detail={}
    for k in sorted(prior):
        n=len(parents(prior[k]));m=mad(x[k],y[k])
        detail[k]=dict(u01=n,pmad1=m,early=(n>=10 and (m<=3.5 or n>=4000)))
    return prior,detail
def prefilter(h,d,p,queries,stopped):
    t=time.monotonic()
    fixed,q2,heads=h.core.plan(p)
    assert all(int(v.split()[0])==i//2 for i,v in heads.items())
    off={k for k in q2 if k//2 in stopped}
    fixed-=off
    active=set(q2)-fixed-off
    if active:
        q=p/'active'
        for suffix,m in [('',q2),('_h',heads)]:h.write_db(h.add(q,suffix),{k:m[k] for k in active},h.add(queries,suffix))
    d.note(stage='pack2',wall=time.monotonic()-t,skipped=sorted(stopped),fixed=sorted(fixed),active=sorted(active))
    if active:
        d.cmd('gpu2','ungappedprefilter',2,[q,h.split,p/'unfiltered2'])
        d.cmd('subtract2','subtractdbs',2,[p/'unfiltered2',p/'aln_double_1',p/'pref_active'])
    t=time.monotonic()
    current=h.db(p/'pref_active') if active else {}
    assert current.keys()==active
    if fixed:
        current.update({k:b'' for k in off})
        current,_=h.core.reduce_pref(p,fixed,current)
        for k in off:del current[k]
    assert set(current)==set(q2)-off
    h.write_db(p/'pref_2',current,p/'pref_1')
    d.note(stage='merge_pref2',wall=time.monotonic()-t,reused_strands=len(fixed))
    return fixed
def cutoff(h,d,p,q,queries,strand,policy):
    pref=p/'pref_2';raw=p/'aln_tmp_double_2';wide=p/'r2wide'
    compact=(policy=='on' or (policy=='auto' and d.n<=15)) and any(h.db(pref).values())
    target=d.sub('subc2',h.split,pref,'chunk') if compact else h.split
    def align(tag,out,threshold):
        d.cmd(tag,'rnaalign',2,[queries,target,pref,out],{'-e':threshold,'--db-size':h.NTS if compact else 0})
    align('align2',wide,.05)
    t=time.monotonic()
    selected,ties=h.wf.r2_selected(p,q,wide)
    if not ties:h.write_db(raw,selected,wide)
    d.note(stage='classify',wall=time.monotonic()-t,ties=ties)
    if ties:align('exact_retry',raw,.001)
    d.offset(2,q,queries,strand,raw,p/'off2',True,wide,ties)
    t=time.monotonic()
    h.wf.merge(p/'aln_1',p/'off2',p/'resDB')
    d.note(stage='merge_parent2',wall=time.monotonic()-t)
    return ties
def interleave(keys,qlen):
    # Two adjacent strand records per query. Spread heavy parents across five-strand OMP blocks.
    # First place the longest ones every five queries, then use the intervening blocks.
    pos=[j for start in (0,3,1,4,2) for j in range(start,len(keys),5)]
    out=[None]*len(keys)
    for idx,k in zip(pos,sorted(keys,key=lambda k:(-qlen[k],k))):out[idx]=k
    assert sorted(out)==sorted(keys)
    return out
def subset(h,dst,src,order,headers=True):
    for suffix in (['','_h'] if headers else ['']):
        orig=h.add(src,suffix);m=h.db(orig)
        h.write_db(h.add(dst,suffix),{i:m[k] for i,k in enumerate(order)},orig)
def build_p2(h,d,p,q,prior,decision):
    t=time.monotonic()
    strict=h.db(p/'resDB');weak=h.db(p/'w0weak');prof1=h.db(p/'profile_1')
    assert strict.keys()==prior.keys()==weak.keys()==decision.keys()
    seed={};boot=[]
    for k in sorted(prior):
        info=decision[k]
        if info['early']:
            assert strict[k]==prior[k] and not weak[k]
            continue
        base=parents(prior[k]);end=parents(strict[k]);assert base<=end
        n=len(end);new=len(end-base)
        info.update(n_strict=n,u2_new=new,w0_rows=len(weak[k].splitlines()))
        if n>=1000:
            assert not weak[k];continue
        if new:seed[k]=strict[k]
        elif n<50:
            w=seeds(weak[k])
            if w:
                boot.append(k);seed[k]=strict[k]+w;info['bootstrap_rows']=len(w.splitlines())
    active=sorted(seed)
    out={k:b'' for k in strict}
    if active:
        subset(h,p/'prof1_sub',p/'profile_1',active)
        h.write_db(p/'seed_aln',{i:seed[k] for i,k in enumerate(active)},p/'resDB')
    d.note(stage='select_p2',wall=time.monotonic()-t,selected=active,bootstrap=boot)
    order=[]
    if active:
        target=d.sub('subp2',h.G,p/'seed_aln','src')
        d.cmd('profile2','result2profile',1,[p/'prof1_sub',target,p/'seed_aln',p/'profile_2'],{'--cov':0,'-e':.05})
        h.wf.new_dtype(p/'profile_2',2)
        t=time.monotonic()
        updated=h.db(p/'profile_2')
        assert len(active)==len(updated)
        remap={k:i for i,k in enumerate(active)}
        for i,k in enumerate(active):
            decision[k]['pmad2']=mad(updated[i],prof1[k])
        qs=h.db(q)
        order=interleave([k for k in active if decision[k]['pmad2']>=1.5],{k:len(qs[k].strip()) for k in qs})
        if order:
            subset(h,p/'qsub',q,order)
            subset(h,p/'p2_reordered',p/'profile_2',[remap[k] for k in order])
            pref=h.db(p/'pref_2');used=h.db(p/'aln_tmp_double_2');todo={}
            for i,k in enumerate(order):
                for strand in (0,1):
                    sk=2*k+strand
                    omit={l.partition(b'\t')[0] for l in used[sk].splitlines()}
                    todo[2*i+strand]=b''.join(l for l in pref[sk].splitlines(True) if l.partition(b'\t')[0] not in omit)
            h.write_db(p/'remaining',todo,p/'pref_2')
        d.note(stage='compact_p2',wall=time.monotonic()-t,order=order)
        if order:
            d.cmd('p2_strand','splitstrand',2,[p/'p2_reordered',p/'p2_strand'])
            d.cmd('p2_split','splitsequence',2,[p/'p2_strand',p/'p2_split'])
            compact=d.n<=15 and h.add(p/'subc2','.index').is_file()
            if d.n<=15 and any(todo.values()):assert compact
            d.cmd('align_p2','rnaalign',2,[p/'p2_split',p/'subc2' if compact else h.split,p/'remaining',p/'aln_p2'],{'-e':.05,'--db-size':h.NTS if compact else 0,'--realign':0})
            d.run('offset_p2',[h.F,'fast-offset',p/'qsub',p/'p2_split',h.G,h.split,p/'aln_p2',p/'off_p2_sub',
                '--sideidx',h.side,'--riboseek',h.R,'--realign-query-db',p/'p2_strand','--threads',8,'--io-threads',8,
                '--scratch',h.Z/'scratch','-e',.05])
            hits=h.db(p/'off_p2_sub')
            assert len(hits)==len(order)
            for i,k in enumerate(order):out[k]=hits[i]
    t=time.monotonic()
    h.write_db(p/'off_p2',out,p/'resDB')
    h.write_db(p/'weak',{k:out[k]+weak[k] for k in strict},p/'resDB')
    h.put(p/'decisions.json',dict(by_query=decision,active=active,bootstrap=boot,order=order))
    d.note(stage='merge_overlay',wall=time.monotonic()-t)
def final_round(h,d,p,q,orig,policy):
    t=time.monotonic()
    prior,detail=decide(h,p)
    stopped={k for k,v in detail.items() if v['early']}
    d.note(stage='early_stop',wall=time.monotonic()-t,skipped=sorted(stopped),inputs=detail)
    if len(stopped)==len(prior):
        t=time.monotonic()
        h.write_db(p/'resDB',prior,p/'aln_1')
        for f in ('weak','w0weak','off_p2','off2'):h.write_db(p/f,{k:b'' for k in prior},p/'aln_1')
        h.put(p/'decisions.json',dict(by_query=detail,active=[],bootstrap=[],order=[]))
        d.note(stage='finish_early',wall=time.monotonic()-t)
        return set(),0
    strand,queries=h.wf.split(d,p,orig,2)
    fixed=prefilter(h,d,p,queries,stopped)
    ties=cutoff(h,d,p,q,queries,strand,policy)
    build_p2(h,d,p,q,prior,detail)
    return fixed,ties
