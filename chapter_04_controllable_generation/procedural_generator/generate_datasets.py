"""Generate independent FEEDBACK and locked TEST maps from the 48-action configuration."""
import argparse
import os
import json
from pathlib import Path
from .pool import one
from .metrics import matches
from .configuration import ACTIONS, digest, load_actions, source_hashes

def generate(output, seed, action_config=ACTIONS):
    actions=load_actions(action_config)
    output.mkdir(parents=True,exist_ok=False)
    seen=set()
    splits={}
    for si,name in enumerate(("feedback","test")):
        rows=[]
        for action in actions:
            for rep in range(3):
                families=action["compatible_generators"]
                for trial in range(100):
                    candidate_seed=seed*100000000+si*10000000000+action["id"]*10000000+rep*100000+trial*4096
                    row=one((action,families[trial%len(families)],candidate_seed))
                    if row["topology_sha256"] not in seen:
                        break
                else:
                    raise RuntimeError(f"Unable to generate a unique map for action {action['id']}")
                assert matches(row,action)
                seen.add(row["topology_sha256"])
                rows.append(dict(row,action_id=action["id"],rep=rep,split=name))
        p=output/(name+".json")
        p.write_text(json.dumps(rows,separators=(",",":")))
        splits[name]={"n":len(rows),"sha256":digest(p)}
    exclusions=output/"excluded_topologies.json"
    exclusions.write_text(json.dumps(sorted(seen),separators=(",",":")))
    manifest=dict(experiment="controllable_tgs",actions=actions,splits=splits,
        excluded_sha256=digest(exclusions),test_locked=True,replay=False,
        pool_size=2000,selected=256,ppo_actors_selected=256,shortest_path_max=88,
        seed=seed,action_config_sha256=digest(action_config),generator_source_sha256=source_hashes(),
        sampling="without replacement, permutation of 256 selected levels per PPO update")
    (output/"manifest.json").write_text(json.dumps(manifest,indent=2))
    print("Prepared",len(seen),"unique FEEDBACK/TEST maps",flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path)
    p.add_argument("--actions",type=Path,default=ACTIONS)
    p.add_argument("--seed",type=int,default=7802)
    a=p.parse_args()
    output=a.output or Path(os.environ.get("CURRICULUM_WORK_DIR","/work"))/"chapter_04/datasets"/f"seed{a.seed}"
    generate(output,a.seed,a.actions)
