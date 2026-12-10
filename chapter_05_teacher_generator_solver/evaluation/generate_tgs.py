"""Frozen balanced TGS benchmark. Geometry only; independent proposal namespace."""
from pathlib import Path
import argparse
import collections, concurrent.futures, hashlib, json, os, random, time, multiprocessing
from chapter_04_controllable_generation.procedural_generator.generators import eligible
from chapter_04_controllable_generation.procedural_generator.pool import one
from chapter_04_controllable_generation.procedural_generator.metrics import matches
from chapter_04_controllable_generation.procedural_generator.metrics import bfs, connected_components_and_metrics
from chapter_04_controllable_generation.procedural_generator.configuration import validate_actions, source_hashes
MASTER=2026112910000000
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def valid(r,a):
    b=r['board'];assert len(b)==13 and all(len(row)==13 for row in b)
    assert all(v in (1,2,3,4) for row in b for v in row)
    st=[(y,x) for y,row in enumerate(b) for x,v in enumerate(row) if v==3]
    goal=[(y,x) for y,row in enumerate(b) for x,v in enumerate(row) if v==4]
    assert len(st)==len(goal)==1 and 0<=r['agent_dir']<=3
    dist=bfs(b,st[0]);assert goal[0] in dist and dist[goal[0]]==r['actual']['shortest_path']
    assert hashlib.sha256(bytes(int(v==2) for row in b for v in row)).hexdigest()==r['topology_sha256']
    assert matches(r,a)
def plan(actions, levels_per_property):
    targets=collections.defaultdict(list)
    for a in actions:targets[a['metric']].append(a)
    out={}
    for metric,acts in targets.items():
        q,rem=divmod(levels_per_property,len(acts))
        for i,a in enumerate(acts):
            n=q+(i<rem)
            fs=eligible(a);fq,fr=divmod(n,len(fs))
            out[a['id']]={f:fq+(j<fr) for j,f in enumerate(fs)}
    return out
def convert_dataset(p):
    import numpy as np
    manifest=json.loads((p/"manifest.json").read_text());n=manifest["level_count"]
    assert digest(p/'levels.jsonl')==manifest['jsonl_sha256']
    walls=np.empty((n,13,13),bool);start=np.empty((n,2),np.uint32);goal=start.copy();direction=np.empty(n,np.uint8);seen=set();counts=collections.Counter();actions=np.empty(n,np.int16);families=[]
    for i,line in enumerate((p/'levels.jsonl').open()):
     r=json.loads(line);assert r['env_id']==i
     b=np.array(r['board']);assert b.shape==(13,13);assert set(np.unique(b))<=set([1,2,3,4])
     w=b==2; s=np.argwhere(b==3);g=np.argwhere(b==4);assert s.shape==g.shape==(1,2)
     h=hashlib.sha256(w.astype(np.uint8).tobytes()).hexdigest();assert h==r['topology_sha256'] and h not in seen;seen.add(h)
     walls[i]=w;start[i]=s[0,::-1];goal[i]=g[0,::-1];direction[i]=r['agent_dir'];assert direction[i]<4
     counts[r['metric']]+=1;actions[i]=r['action_id'];families.append(r['generator_family'])
    assert len(seen)==n and counts==manifest['metric_counts'] and len(set(actions))==48
    f=p/'levels.npz';tmp=p/'levels.tmp.npz';np.savez_compressed(tmp,wall_maps=walls,agent_positions=start,goal_positions=goal,agent_directions=direction)
    os.replace(tmp,f)
    with np.load(f) as z:
     assert np.array_equal(z['wall_maps'],walls) and np.array_equal(z['agent_positions'],start) and np.array_equal(z['goal_positions'],goal) and np.array_equal(z['agent_directions'],direction)
    tmp=p/'strata.tmp.npz'
    np.savez_compressed(tmp,action_id=actions,generator_family=np.array(families))
    os.replace(tmp,p/'strata.npz')
    marker=p/'conversion_manifest.json'
    tmp=marker.with_suffix('.tmp')
    tmp.write_text(json.dumps(dict(levels_npz_sha256=digest(f),strata_sha256=digest(p/'strata.npz'),original_manifest_sha256=digest(p/'manifest.json'),jsonl_sha256=manifest['jsonl_sha256'],count=n),indent=2))
    os.replace(tmp,marker)
    print('CONVERSION_OK',digest(f),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--seed',type=int,default=MASTER)
    parser.add_argument('--levels-per-property',type=int,default=20000)
    parser.add_argument('--workers',type=int,default=8)
    args=parser.parse_args()
    if args.levels_per_property < 17 or args.workers < 1:
        parser.error('At least 17 levels per property and one worker are required')
    work=Path(os.environ.get("CURRICULUM_WORK_DIR","/work"))
    OUT=args.output or work/"chapter_05/datasets/tgs100k"
    DATA=args.data or work/"chapter_04/datasets/seed7802"
    master=args.seed
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/"conversion_manifest.json").exists():raise FileExistsError("Dataset already completed: "+str(OUT))
    manifest=json.loads((DATA/'manifest.json').read_text());actions=validate_actions(manifest['actions'])
    quotas=plan(actions,args.levels_per_property);total=5*args.levels_per_property
    assert sum(sum(x.values()) for x in quotas.values())==total
    assert digest(DATA/'excluded_topologies.json')==manifest['excluded_sha256']
    frozen=set(json.loads((DATA/'excluded_topologies.json').read_text()))
    contract=dict(data_sha256=digest(DATA/'manifest.json'),levels_per_property=args.levels_per_property,master_seed=master,generator_source_sha256=source_hashes(),benchmark_source_sha256=digest(Path(__file__)))
    marker=OUT/'generation_contract.json'
    if marker.exists():
        if json.loads(marker.read_text())!=contract:raise ValueError('Output belongs to a different generation contract')
    else:
        if any(OUT.iterdir()):raise FileExistsError('Refusing to reuse a non-empty dataset directory')
        marker.write_text(json.dumps(contract,indent=2))
    seen=set(frozen); rows=[]; stats=[]
    # most constrained ribbon strata first, without changing quotas
    order=sorted(actions,key=lambda a:(0 if a['metric']=='shortest_path' else 1,-a['target'] if a['metric']=='shortest_path' else a['id']))
    started=time.monotonic()
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers,mp_context=multiprocessing.get_context("spawn")) as ex:
        for a in order:
            aid=a['id']; fpath=OUT/f'action_{aid:02d}.jsonl'
            if fpath.exists():
                chosen=[json.loads(line) for line in fpath.read_text().splitlines()]
                assert collections.Counter(r['generator_family'] for r in chosen)==collections.Counter(quotas[aid])
                for r in chosen:assert r['topology_sha256'] not in seen;valid(r,a);seen.add(r['topology_sha256'])
                rows+=chosen;stats.append(dict(action_id=aid,metric=a['metric'],target=a['target'],families=dict(collections.Counter(r['generator_family'] for r in chosen)),resumed=True));print('RESUME_ACTION',aid,len(chosen),len(rows),flush=True);continue
            chosen=[]; actionstats={}
            for fi,(family,quota) in enumerate(quotas[aid].items()):
                count=0; cursor=0; rejected=0; proposals=0
                while count<quota:
                    n=min(128,quota-count+32)
                    jobs=[(a,family,master+aid*10**10+fi*10**9+(cursor+j)*2048) for j in range(n)]
                    for r in ex.map(one,jobs,chunksize=4):
                        proposals+=r['proposal_attempts']
                        if count==quota:continue
                        if r['topology_sha256'] in seen:rejected+=1;continue
                        valid(r,a);seen.add(r['topology_sha256'])
                        chosen.append(dict(r,action_id=aid,split='tgs100k'));count+=1
                    cursor+=n
                    if cursor>max(100000,quota*100):raise RuntimeError(('topology exhaustion',aid,family,count,quota))
                actionstats[family]=dict(accepted=count,candidate_jobs=cursor,rejected_duplicate=rejected,proposals=proposals)
            tmp=fpath.with_suffix('.tmp')
            tmp.write_text(''.join(json.dumps(r,separators=(',',':'))+'\n' for r in chosen));os.replace(tmp,fpath)
            rows+=chosen;stats.append(dict(action_id=aid,metric=a['metric'],target=a['target'],families=actionstats))
            print('ACTION_DONE',aid,a['metric'],a['target'],len(chosen),'TOTAL',len(rows),'seconds',round(time.monotonic()-started,1),flush=True)
    assert len(rows)==len({r['topology_sha256'] for r in rows})==total
    assert not frozen.intersection(r['topology_sha256'] for r in rows)
    # Independent deterministic shuffle so contiguous chunks have mixed geometry.
    random.Random(master+999).shuffle(rows)
    for i,r in enumerate(rows):r['env_id']=i
    f=OUT/'levels.jsonl';tmp=f.with_suffix('.tmp')
    tmp.write_text(''.join(json.dumps(r,separators=(',',':'))+'\n' for r in rows));os.replace(tmp,f)
    info=dict(name='TGS100k',master_seed=master,shuffle_seed=master+999,level_count=len(rows),topology_unique=True,excluded_frozen_count=len(frozen),frozen_exclusion_sha256=digest(DATA/'excluded_topologies.json'),training_manifest_sha256=digest(DATA/'manifest.json'),jsonl_sha256=digest(f),action_quotas=quotas,metric_counts=dict(collections.Counter(r['metric'] for r in rows)),generator_counts=dict(collections.Counter(r['generator_family'] for r in rows)),actions=actions,source_sha256={Path(__file__).name:digest(Path(__file__)),**source_hashes()},generation_stats=stats,notes=['Uniform over five metric groups, then equal integer quotas per target, then compatible generators.','One controlled property per level; remaining properties emerge under original generators.','No performance-conditioned selection. Topology uniqueness within dataset and frozen exclusions; no guarantee of disjointness from every transient training pool; not OOD.'])
    (OUT/'manifest.json').write_text(json.dumps(info,indent=2))
    convert_dataset(OUT)
    print('GENERATION_COMPLETE',info['metric_counts'],info['generator_counts'],info['jsonl_sha256'],flush=True)
if __name__=='__main__':main()
