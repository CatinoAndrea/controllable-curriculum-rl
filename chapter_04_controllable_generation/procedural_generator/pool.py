"""Feasibility routing, round-robin across compatible generators; unique topologies."""
import concurrent.futures,multiprocessing,time,collections
from .generators import make,eligible
from .metrics import matches

def one(job):
    action,family,seed=job
    for j in range(2048):
        try:r=make(family,action,seed+j)
        except ValueError:continue
        if matches(r,action):
            return dict(r,proposal_attempts=j+1,generator_family=family)
    raise RuntimeError('Generator failed '+family+' '+str(action))

def generate(action,round_id,excluded,workers=4,count=2000):
    assert 1<=count<=2000 and 1<=workers<=16
    t=time.monotonic();seen=set(excluded);rows=[];cursor=0;attempts=0
    families=eligible(action)
    stats={g:dict(valid=0,attempts=0,duplicates=0) for g in families}
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('spawn')) as ex:
        while len(rows)<count:
            n=min(128,count-len(rows))
            jobs=[(action,families[(cursor+i)%len(families)],780100000000+round_id*1000000000+(cursor+i)*2048) for i in range(n)]
            for job,r in zip(jobs,ex.map(one,jobs,chunksize=4)):
                f=job[1];attempts+=r['proposal_attempts'];stats[f]['attempts']+=r['proposal_attempts']
                if r['topology_sha256'] not in seen:
                    assert matches(r,action)
                    seen.add(r['topology_sha256']);rows.append(r);stats[f]['valid']+=1
                else:stats[f]['duplicates']+=1
            cursor+=n
            if cursor>max(10000,count*40):raise RuntimeError('topology exhaustion '+str(stats))
    return rows,dict(seconds=time.monotonic()-t,proposals=attempts,candidate_slots=cursor,
                     unique=len(rows),workers=workers,family_stats=stats)

def generate_mixed(actions,action_ids,round_id,excluded,workers=4):
    assert len(action_ids)==2000 and 1<=workers<=16
    t=time.monotonic();seen=set(excluded);rows=[None]*len(action_ids)
    counters=collections.Counter();families=[];stats={};cursor=0
    for idx in action_ids:
        act=actions[idx];fs=eligible(act)
        f=fs[counters[idx]%len(fs)];counters[idx]+=1;families.append(f)
    pending=list(range(len(rows)))
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('spawn')) as ex:
        while pending:
            retry=[]
            for offset in range(0,len(pending),128):
                slots=pending[offset:offset+128]
                jobs=[]
                for slot in slots:
                    act=actions[action_ids[slot]];f=families[slot]
                    jobs.append((act,f,780100000000+round_id*1000000000+cursor*2048))
                    cursor+=1
                for slot,job,row in zip(slots,jobs,ex.map(one,jobs,chunksize=4)):
                    act,f,_=job;key=str(action_ids[slot])+":"+f
                    st=stats.setdefault(key,dict(valid=0,attempts=0,duplicates=0))
                    st['attempts']+=row['proposal_attempts']
                    if row['topology_sha256'] in seen:
                        st['duplicates']+=1;retry.append(slot);continue
                    assert matches(row,act)
                    seen.add(row['topology_sha256']);rows[slot]=dict(row,action_id=action_ids[slot]);st['valid']+=1
            pending=retry
            if cursor>80000:raise RuntimeError('mixed topology exhaustion '+str(stats))
    assert all(x is not None for x in rows)
    assert [x['action_id'] for x in rows]==list(action_ids)
    assert len({x['topology_sha256'] for x in rows})==2000
    assert not ({x['topology_sha256'] for x in rows}&set(excluded))
    return rows,dict(seconds=time.monotonic()-t,proposals=sum(v['attempts'] for v in stats.values()),candidate_slots=cursor,
                     unique=len(rows),workers=workers,family_stats=stats,action_counts=dict(counters))
