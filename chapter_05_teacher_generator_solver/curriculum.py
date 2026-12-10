"""Target requests, exact geometry pools, and learnability selection."""
from collections import Counter
import time
import numpy as np
import jax
import jax.numpy as jnp
from chapter_04_controllable_generation.procedural_generator.metrics import matches
from chapter_04_controllable_generation.procedural_generator.pool import generate, generate_mixed
from extra_experiments.policies import sample_pool
from .rollouts import stack, screen
from .teacher import rank
from .replay import select as select_replay

def competence(teacher, rows, results):
    assert len(rows)==len(results)==len(teacher.actions)*3
    per=[[] for _ in teacher.actions]
    for row,res in zip(rows,results):
        assert row["map_sha256"]==res["map_sha256"]
        per[row["action_id"]].append(res["p"])
    assert all(len(x)==3 for x in per)
    return teacher.observation([float(np.mean(x)) for x in per])

def refresh(state, method, ts, env, screener, workers):
    teacher=state["teacher"]; round_id=state["round"]
    started=time.monotonic()
    if method["mixed_targets"]:
        action_ids,probs=sample_pool(teacher,state["before"])
        pool,pool_stats=generate_mixed(teacher.actions,action_ids,round_id,state["seen"],workers=workers)
        assert all(matches(x,teacher.actions[i]) for x,i in zip(pool,action_ids))
        event=dict(action_ids=action_ids,target_probabilities=probs,
                   candidate_target_counts=dict(Counter(action_ids)))
    else:
        action=teacher.choose(state["before"]); a=teacher.actions[action]
        pool,pool_stats=generate(a,round_id,state["seen"],workers=workers,count=2000)
        assert all(matches(x,a) for x in pool)
        event=dict(action=a)
    assert len(pool)==2000 and len({x["topology_sha256"] for x in pool})==2000
    assert not (state["seen"] & {x["topology_sha256"] for x in pool})
    screening,actor_steps=screen(pool,ts.params,screener,30,round_id,10,batch=16)
    if method["replay"]:
        state["selected_levels"],ranks,metrics=select_replay(state,pool,screening,ts,env,screener)
        for key in ("replay_episodes","replay_actor_steps"):
            state[key]+=metrics[key]
        state["real_replay_slots"]+=int(metrics["replay/real_used_count"])
        state["fallback_replay_slots"]+=int(metrics["replay/fallback_used_count"])
        event["replay"]=metrics
    else:
        ranks=rank(screening,10,256)
        state["selected_levels"]=jax.tree_util.tree_map(np.asarray,stack([pool[i] for i in ranks]))
    if method["mixed_targets"]:
        event["fresh_target_counts"]=dict(Counter(action_ids[i] for i in ranks))
    state["screen_episodes"]+=2000*10
    state["screen_actor_steps"]+=actor_steps
    state["pool_generation_seconds"]+=pool_stats["seconds"]
    event.update(teacher_choice=teacher.last_choice,pool=pool,screen_successes=screening,
                 selected_indices=ranks,generation=pool_stats,screen_actor_steps=actor_steps,
                 elapsed_screen_and_generation=time.monotonic()-started)
    return event

def permute_levels(state, key):
    selected=jax.tree_util.tree_map(jnp.asarray,state["selected_levels"])
    permutation=jax.random.permutation(key,256)
    return jax.tree_util.tree_map(lambda x:x[permutation],selected)
