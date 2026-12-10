"""Geometry-only feasibility calibration for the 48-action Generator."""
import argparse
import json
import os
from pathlib import Path
from .configuration import ACTIONS, load_actions, validate_actions, source_hashes
from .spanning_tree import ALGOS
from .geometry import proposal
from .generators import eligible

def calibrate(output, seed):
    actions=load_actions()
    output.mkdir(parents=True,exist_ok=False)
    unconditional={}
    with (output/"proposals.jsonl").open("x") as f:
        for ai,algo in enumerate(ALGOS):
            rows=[]
            for i in range(256):
                r=proposal(algo,seed+ai*100000+i)
                rows.append(r["actual"])
                f.write(json.dumps(dict(algorithm=algo, seed=r["seed"], actual=r["actual"],
                                        topology_sha256=r["topology_sha256"], conditioning=None))+"\n")
            unconditional[algo]=rows
        for a in actions:
            metric,target=a["metric"],a["target"]
            if metric in ("dead_ends","junctions"):
                hits={algo:sum(x[metric]==target for x in rows) for algo,rows in unconditional.items()}
            elif metric=="shortest_path" and target<=50:
                n=32 if target<=42 else 96
                hits={}
                for ai,algo in enumerate(ALGOS):
                    hits[algo]=0
                    for i in range(n):
                        z=seed+1000000+ai*100000+a["id"]*1000+i
                        r=proposal(algo,z,metric,target)
                        hits[algo]+=r["actual"][metric]==target
                        f.write(json.dumps(dict(algorithm=algo, seed=z, action_id=a["id"],
                            metric=metric,target=target, actual=r["actual"],
                            topology_sha256=r["topology_sha256"],matched=r["actual"][metric]==target))+"\n")
            else:
                continue  # direct construction: cycles, long ribbon paths and wall density
            best=max(ALGOS,key=lambda algo:hits[algo])
            if not hits[best]:
                raise RuntimeError(f"No empirical exact hit for {metric}={target}; choose another calibration seed")
            a["algorithm"]=best
            a["compatible_generators"]=list(eligible(a))
    validate_actions(actions)
    (output/"actions.json").write_text(json.dumps(actions,indent=2)+"\n")
    (output/"manifest.json").write_text(json.dumps(dict(seed=seed,algorithms=ALGOS,
        unconditioned_per_algorithm=256,short_path_proposals_per_algorithm=32,
        long_tree_path_proposals_per_algorithm=96,source_sha256=source_hashes()),indent=2)+"\n")
    print("Calibrated 48 structural requests:",output/"actions.json")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,default=70000000)
    p.add_argument("--output",type=Path)
    a=p.parse_args()
    output=a.output or Path(os.environ.get("CURRICULUM_WORK_DIR","/work"))/"chapter_04/calibration"/f"seed{a.seed}"
    calibrate(output,a.seed)

if __name__=="__main__":
    main()
