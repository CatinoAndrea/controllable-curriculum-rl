"""Train a TGS Solver using a selected structural curriculum policy."""
import argparse
import json
import os
from pathlib import Path
import time

ROOT=Path(__file__).resolve().parent
REPO=ROOT.parent
METHODS=("uniform","teacher","teacher_replay","uniform_replay","uniform_mixed",
         "uniform_mixed_replay","flat_adaptive_replay")

def source_hashes():
    from .storage import digest
    from chapter_04_controllable_generation.procedural_generator.configuration import source_hashes as generator_hashes
    paths=[*ROOT.glob("*.py"),*ROOT.glob("configs/**/*.yaml"),
           *(REPO/"extra_experiments").glob("*.py"),*(REPO/"extra_experiments").glob("*/experiment.yaml"),
           *(REPO/"vendor/jaxued").rglob("*.py"),REPO/"Dockerfile",REPO/"requirements.txt"]
    for name in ("model.py","train_utils.py"):
        paths.append(REPO/"chapter_02_curriculum_curation/learning_bands/training"/name)
    return {**{str(p.relative_to(REPO)):digest(p) for p in sorted(paths)},**generator_hashes()}

def main():
    import yaml
    defaults=yaml.safe_load((ROOT/"configs/curriculum.yaml").read_text())
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--method",choices=METHODS,required=True)
    p.add_argument("--data",type=Path)
    p.add_argument("--output",type=Path)
    p.add_argument("--seed",type=int,default=defaults["seed"])
    p.add_argument("--max-updates",type=int,default=defaults["max_updates"])
    p.add_argument("--interval",type=int,default=defaults["interval"])
    p.add_argument("--entropy-coef",type=float,default=defaults["entropy_coef"])
    p.add_argument("--generator-workers",type=int,default=defaults["generator_workers"])
    p.add_argument("--resume",action="store_true")
    p.add_argument("--stop-after-operations",type=int,default=0,help="Return at a committed operation boundary")
    a=p.parse_args()
    if not 0<=a.seed<2**31 or a.max_updates<1 or a.interval<1 or not 0<=a.entropy_coef<=.03 or not 1<=a.generator_workers<=16 or a.stop_after_operations<0:
        p.error("Invalid seed, training budget, interval, entropy or worker count")
    work=Path(os.environ.get("CURRICULUM_WORK_DIR","/work")).resolve()
    a.data=(a.data or work/"chapter_04/datasets/seed7802").resolve()
    group="chapter_05" if a.method in METHODS[:3] else "extra_experiments"
    a.output=(a.output or work/group/"training"/a.method/f"seed{a.seed}").resolve()
    path=ROOT/"configs/methods"/(a.method+".yaml") if a.method in METHODS[:3] else REPO/"extra_experiments"/a.method/"experiment.yaml"
    method=yaml.safe_load(path.read_text())
    if method["method"]!=a.method or method["teacher"] not in ("uniform","adaptive","flat_adaptive"):
        p.error("Invalid method configuration")
    if method["mixed_targets"] and method["teacher"]=="adaptive":
        p.error("Mixed pools use uniform or flat adaptive target selection")
    if method["teacher"]=="flat_adaptive" and not method["mixed_targets"]:
        p.error("Flat adaptive policy requires mixed targets")
    run(a,method)

def run(args,method):
    import jax
    import jax.numpy as jnp
    import numpy as np
    from flax import serialization
    from .solver import setup,make_step,reset_runner
    from .teacher import LearnabilityTeacher,UniformTeacher
    from extra_experiments.policies import FlatAdaptiveTeacher
    from .rollouts import make_screen,make_evaluator,records
    from .replay import ReplayBuffer
    from .curriculum import competence,refresh,permute_levels
    from .storage import RunStorage,digest
    from chapter_04_controllable_generation.procedural_generator.configuration import validate_actions
    from chapter_04_controllable_generation.procedural_generator.evaluate_generator import measure
    if not all(d.platform=="gpu" for d in jax.devices()):
        raise RuntimeError("TGS PPO requires a GPU backend")
    data=args.data
    manifest=json.loads((data/"manifest.json").read_text())
    actions=validate_actions(manifest["actions"])
    if set(manifest["splits"])!={"feedback","test"} or not manifest["test_locked"]:
        raise ValueError("Expected independent FEEDBACK and TEST")
    for name,entry in manifest["splits"].items():
        if entry["n"]!=144 or digest(data/(name+".json"))!=entry["sha256"]:
            raise ValueError("Invalid dataset: "+name)
    if digest(data/"excluded_topologies.json")!=manifest["excluded_sha256"]:
        raise ValueError("Invalid topology exclusions")
    if manifest["pool_size"]!=2000 or manifest["selected"]!=256:
        raise ValueError("Invalid curriculum dimensions")
    excluded=set(json.loads((data/"excluded_topologies.json").read_text()))
    feedback=json.loads((data/"feedback.json").read_text())
    def check_split(rows):
        if len(rows)!=144 or len({r["topology_sha256"] for r in rows})!=144:
            raise ValueError("Invalid split size or topology uniqueness")
        for a in actions:
            selected=[r for r in rows if r["action_id"]==a["id"]]
            if len(selected)!=3 or not all(measure(r,a)["matched"] and r["topology_sha256"] in excluded for r in selected):
                raise ValueError("Invalid split action")
    check_split(feedback)
    # Inspect identities only; TEST outcomes remain unobserved until final evaluation.
    test_identities=json.loads((data/"test.json").read_text())
    check_split(test_identities)
    feedback_hashes={x["topology_sha256"] for x in feedback}
    test_hashes={x["topology_sha256"] for x in test_identities}
    if feedback_hashes & test_hashes or excluded != feedback_hashes | test_hashes:
        raise ValueError("FEEDBACK and TEST must be disjoint and match the exclusion set")
    del test_identities
    env,net,ts,c=setup(args.seed,args.max_updates,args.entropy_coef)
    step=make_step(env,net,c); evaluator=make_evaluator(env,net); screener=make_screen(env,net,10)
    contract=dict(method=method,seed=args.seed,interval=args.interval,max_updates=args.max_updates,
                  entropy_coef=args.entropy_coef,generator_workers=args.generator_workers,
                  dataset_sha256=digest(data/"manifest.json"),sources=source_hashes(),ppo=c)
    store=RunStorage(args.output,contract,args.resume)
    if args.resume:
        s=store.state; ts=serialization.from_bytes(ts,s["solver"])
    else:
        cls={"adaptive":LearnabilityTeacher,"uniform":UniformTeacher,"flat_adaptive":FlatAdaptiveTeacher}[method["teacher"]]
        s=dict(seq=0,round=0,update=0,phase="before",teacher=cls(actions,seed=760074+args.seed),
               solver=serialization.to_bytes(ts),key=np.asarray(jax.random.PRNGKey(760170+args.seed)),
               seen=excluded,ppo_steps=0,screen_episodes=0,screen_actor_steps=0,
               pool_generation_seconds=0.,feedback_episodes=0,final_episodes=0,elapsed=0.,
               replay_episodes=0,replay_actor_steps=0,real_replay_slots=0,fallback_replay_slots=0)
        if method["replay"]:
            s.update(replay_buffer=ReplayBuffer(None,None),replay_rng=np.random.default_rng(args.seed),
                     replay_key=np.asarray(jax.random.PRNGKey(990170+args.seed)))
        store.initial(s)
    rounds=(args.max_updates+args.interval-1)//args.interval
    milestones={(i*args.max_updates+5)//6 for i in range(1,7)}
    t0=time.monotonic(); initial_elapsed=s["elapsed"]; operations=0
    while s["phase"]!="complete":
        s["seq"]+=1;store.begin(s)
        phase=s["phase"];r=s["round"];teacher=s["teacher"]
        event=dict(phase=phase,round=r,update=s["update"])
        if phase=="before":
            cached=s.pop("feedback_cache",None)
            if cached is not None:
                assert cached["update"]==s["update"]
                s["before"]=cached["observation"]
                event.update(observation=s["before"],reused_feedback_from_previous_after=True)
            else:
                results=records(feedback,ts.params,evaluator,20,r)
                s["before"]=competence(teacher,feedback,results)
                s["feedback_episodes"]+=len(results)*10
                event.update(results=results,observation=s["before"])
            s["phase"]="select"
        elif phase=="select":
            event.update(refresh(s,method,ts,env,screener,args.generator_workers))
            s["round_end"]=min((r+1)*args.interval,args.max_updates)
            s["phase"]="train"
        elif phase=="train":
            key=jnp.asarray(s["key"]);key,sk=jax.random.split(key,2)
            levels=permute_levels(s,sk)
            runner=reset_runner(ts,key,levels,env,s["update"])
            got,metrics=step((runner,levels),None);jax.block_until_ready(got[0].params)
            ts=got[0];s["key"]=np.asarray(got[-1]);s["update"]+=1;s["ppo_steps"]+=65536
            assert int(ts.step)==c["NUM_MINIBATCHES"]*c["UPDATE_EPOCHS"]*s["update"]
            losses={k:float(v) for k,v in metrics["loss_info"].items()}
            assert all(np.isfinite(x) for x in losses.values())
            assert all(np.all(np.isfinite(x)) for x in jax.tree_util.tree_leaves(ts.params))
            s["phase"]="after" if s["update"]==s["round_end"] else "train"
            event.update(losses=losses,ppo_steps=s["ppo_steps"],completed_update=s["update"])
        elif phase=="after":
            results=records(feedback,ts.params,evaluator,21,r)
            after=competence(teacher,feedback,results)
            reward=teacher.macro(after)-teacher.macro(s["before"])
            s["feedback_episodes"]+=10*len(results)
            s["feedback_cache"]=dict(update=s["update"],observation=after)
            s["round"]+=1
            s["phase"]="final" if s["round"]==rounds else "before"
            event.update(results=results,observation=after,reward=reward)
        elif phase=="final":
            assert s["update"]==args.max_updates
            if digest(data/"test.json")!=manifest["splits"]["test"]["sha256"]:
                raise RuntimeError("TEST changed during training")
            test=json.loads((data/"test.json").read_text())
            check_split(test)
            assert not ({x["topology_sha256"] for x in feedback}&{x["topology_sha256"] for x in test})
            results=records(test,ts.params,evaluator,40,0)
            s["final_episodes"]+=10*len(results);s["phase"]="complete";event.update(results=results)
        else:raise RuntimeError(phase)
        s["elapsed"]=initial_elapsed+time.monotonic()-t0
        s["solver"]=serialization.to_bytes(ts)
        store.commit(s,event,ts.params,milestones)
        print(json.dumps(dict(seq=s["seq"],round=s["round"],update=s["update"],phase=s["phase"],elapsed=s["elapsed"])),flush=True)
        operations+=1
        if args.stop_after_operations and operations>=args.stop_after_operations and s["phase"]!="complete":
            return
    store.finish(s)

if __name__=="__main__":
    main()
