"""Evaluate structural controllability without a Teacher, Solver or plots."""
import argparse
import hashlib
import json
import os
import random
import time
from pathlib import Path
from .configuration import ACTIONS, digest, load_actions, source_hashes
from .generators import eligible, make
from .metrics import SIZE, CELLS, bfs, connected_components_and_metrics, matches
from .pool import one

def measure(row, action):
    board=row["board"]
    if len(board)!=SIZE or any(len(r)!=SIZE for r in board):
        raise ValueError("Unexpected board size")
    if any(v not in (1,2,3,4) for r in board for v in r):
        raise ValueError("Unexpected tile")
    start=[(y,x) for y,r in enumerate(board) for x,v in enumerate(r) if v==3]
    goal=[(y,x) for y,r in enumerate(board) for x,v in enumerate(r) if v==4]
    valid_endpoints=len(start)==len(goal)==1 and 0<=row["agent_dir"]<=3
    path=bfs(board,start[0]).get(goal[0]) if valid_endpoints else None
    structure=connected_components_and_metrics(board)
    actual=dict(shortest_path=path,cycles=structure["cycles"],dead_ends=structure["dead"],
                junctions=structure["degree3"],wall_density=structure["wall_density"])
    topology=bytes(int(v==2) for r in board for v in r)
    digest=hashlib.sha256(topology).hexdigest()
    if digest!=row["topology_sha256"] or actual!=row["actual"]:
        raise ValueError("Generated metadata does not match the measured geometry")
    return dict(actual=actual,reachable=path is not None,connected=structure["regions"]==1,
                topology_sha256=digest,matched=path is not None and matches(dict(actual=actual),action))

def record(f,payload):
    f.write(json.dumps(payload,separators=(",",":"))+"\n")

def evaluate(output,seed,actions_path,raw_count,request_count,pair_count):
    actions=load_actions(actions_path)
    output.mkdir(parents=True,exist_ok=False)
    if raw_count<1 or request_count<2 or pair_count<0:
        raise ValueError("Positive call counts and at least two exact requests required")
    with (output/"raw_proposals.jsonl").open("x") as raw, \
         (output/"matched_requests.jsonl").open("x") as exact, \
         (output/"diversity_pairs.jsonl").open("x") as pairs:
        for a in actions:
            aid=a["id"]; families=eligible(a)
            for fi,family in enumerate(families):
                for i in range(raw_count):
                    z=seed+aid*10**10+fi*10**9+i*4096
                    meta=dict(action_id=aid,metric=a["metric"],target=a["target"],family=family,seed=z,index=i)
                    started=time.monotonic()
                    try:
                        row=make(family,a,z)
                    except (ValueError,RuntimeError) as err:
                        record(raw,dict(meta,returned=False,matched=False,error=str(err),seconds=time.monotonic()-started))
                        continue
                    record(raw,dict(meta,returned=True,seconds=time.monotonic()-started,
                                    random_draws=row.get("random_draws"),**measure(row,a)))
            masks=[]
            for i in range(request_count):
                family=families[i%len(families)]
                z=seed+10**13+aid*10**10+i*4096
                meta=dict(action_id=aid,metric=a["metric"],target=a["target"],family=family,seed=z,index=i)
                started=time.monotonic()
                try:
                    row=one((a,family,z))
                except RuntimeError as err:
                    record(exact,dict(meta,returned=False,matched=False,error=str(err),seconds=time.monotonic()-started))
                    continue
                measurement=measure(row,a)
                if not measurement["matched"]:
                    raise ValueError("Target matching failed")
                record(exact,dict(meta,returned=True,seconds=time.monotonic()-started,
                                  proposal_attempts=row["proposal_attempts"],
                                  random_draws=row.get("random_draws"),**measurement))
                masks.append((i,bytes(int(v==2) for r in row["board"] for v in r)))
            rng=random.Random(seed+2*10**13+aid)
            if len(masks)>=2:
                for i in range(pair_count):
                    (ia,x),(ib,y)=rng.sample(masks,2)
                    diff=sum(u!=v for u,v in zip(x,y))
                    record(pairs,dict(action_id=aid,pair=i,first_request=ia,second_request=ib,
                                      different_wall_cells=diff,wall_difference=diff/CELLS))
            print("Evaluated action",aid,flush=True)
    (output/"manifest.json").write_text(json.dumps(dict(seed=seed,action_config_sha256=digest(actions_path),
        raw_proposals_per_family=raw_count,matched_requests_per_action=request_count,
        diversity_pairs_per_action=pair_count,source_sha256=source_hashes()),indent=2)+"\n")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path)
    p.add_argument("--actions",type=Path,default=ACTIONS)
    p.add_argument("--seed",type=int,default=810000000000)
    p.add_argument("--raw-proposals",type=int,default=128)
    p.add_argument("--requests",type=int,default=96)
    p.add_argument("--pairs",type=int,default=256)
    a=p.parse_args()
    output=a.output or Path(os.environ.get("CURRICULUM_WORK_DIR","/work"))/"chapter_04/evaluations"/f"seed{a.seed}"
    evaluate(output,a.seed,a.actions,a.raw_proposals,a.requests,a.pairs)

if __name__=="__main__":
    main()
