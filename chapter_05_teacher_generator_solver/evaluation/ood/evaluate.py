"""Evaluate a Solver on the nine OOD families using family-specific horizons."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import jax
import jax.numpy as jnp
from jaxued.environments import Maze
from chapter_02_curriculum_curation.learning_bands.training.model import ActorCritic
from chapter_02_curriculum_curation.learning_bands.training.train_utils import load_params
from .definitions import FAMILIES, identity_hashes, record_to_level, verify_references

def _family_batch_function(network, parameters, height: int, width: int, horizon: int):
    """Build one jitted batched rollout scan for a complete family batch."""
    import distrax
    import jax
    import jax.numpy as jnp
    from jaxued.environments import Maze
    from chapter_02_curriculum_curation.learning_bands.training.model import ActorCritic
    env = Maze(max_height=height, max_width=width, agent_view_size=5, normalize_obs=True, fully_obs=False)
    env_params = env.default_params.replace(max_steps_in_episode=horizon)

    def batch(keys, levels):
        episode_keys = jax.vmap(lambda key: jax.random.split(key, 2))(keys)
        reset_keys, action_stream_keys = (episode_keys[:, 0], episode_keys[:, 1])
        obs, state = jax.vmap(env.reset_to_level, in_axes=(0, 0, None))(reset_keys, levels, env_params)
        batch_size = keys.shape[0]
        hidden = ActorCritic.initialize_carry((batch_size,))
        alive0 = jnp.ones((batch_size,), dtype=jnp.bool_)
        done0 = jnp.zeros((batch_size,), dtype=jnp.bool_)
        success0 = jnp.zeros((batch_size,), dtype=jnp.bool_)
        terminal0 = jnp.zeros((batch_size,), dtype=jnp.int32)

        def select_alive(new, old, alive):

            def select(a, b):
                mask = alive.reshape((alive.shape[0],) + (1,) * (a.ndim - 1))
                return jnp.where(mask, a, b)
            return jax.tree_util.tree_map(select, new, old)

        def step(carry, step_index):
            obs, state, hidden, previous_done, alive, success, terminal_step, rng = carry
            split_keys = jax.vmap(lambda key: jax.random.split(key, 3))(rng)
            next_rng, action_keys, env_keys = (split_keys[:, 0], split_keys[:, 1], split_keys[:, 2])
            model_input = jax.tree_util.tree_map(lambda value: value[None, ...], (obs, previous_done))
            next_hidden, policy, value = network.apply(parameters, model_input, hidden)
            logits = policy.logits_parameter().squeeze(axis=0)
            value = value.squeeze(axis=0)
            actions = jax.vmap(lambda action_logits, key: distrax.Categorical(logits=action_logits).sample(seed=key))(logits, action_keys)
            next_obs, next_state, rewards, dones, _ = jax.vmap(env.step, in_axes=(0, 0, 0, None))(env_keys, state, actions, env_params)
            terminal_now = alive & dones
            success = success | alive & (rewards > 0)
            terminal_step = jnp.where(terminal_now, step_index + 1, terminal_step)
            next_alive = alive & ~dones
            obs = select_alive(next_obs, obs, alive)
            state = select_alive(next_state, state, alive)
            hidden = select_alive(next_hidden, hidden, alive)
            return ((obs, state, hidden, dones, next_alive, success, terminal_step, next_rng), None)
        initial = (obs, state, hidden, done0, alive0, success0, terminal0, action_stream_keys)
        final, _ = jax.lax.scan(step, initial, jnp.arange(horizon), length=horizon)
        success, terminal_step = (final[5], final[6])
        return (success, jnp.where(terminal_step == 0, horizon, terminal_step))
    return jax.jit(batch)

def _expand_family_episodes(records: list[dict], rollout_seeds_by_index: dict[int, list[int]]):
    """Repeat level records in rollout order; deterministic host-side expansion."""
    expanded = []
    for record in records:
        seeds = rollout_seeds_by_index.get(int(record['index']), [])
        expected = FAMILIES[record['family']]['rollouts_per_level']
        if len(seeds) != expected:
            raise ValueError(f"{record['family']} level {record['index']} needs {expected} rollout seeds, got {len(seeds)}")
        for rollout_index, seed in enumerate(seeds):
            expanded.append({'record': record, 'rollout_seed': int(seed), 'rollout_index': rollout_index, 'episode_key': f"{record['family']}:{record['level_sha256']}:{int(seed)}"})
    return expanded

def _policy_metrics(rows):
    n = len(rows)
    successes = sum((bool(r['success']) for r in rows))
    success_steps = [r['terminal_step'] for r in rows if r['success']]
    mean = lambda values: float(sum(values) / len(values)) if values else None
    return {'successes': successes, 'failures': n - successes, 'episodes': n, 'solved_rate': successes / n if n else None, 'mean_steps_successes': mean(success_steps), 'mean_steps_capped_overall': mean([r['terminal_step'] for r in rows])}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--dataset-dir",type=Path,required=True)
    p.add_argument("--output-dir",type=Path,required=True)
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--label",required=True)
    p.add_argument("--rollout-master-seed",type=int,default=940950)
    a=p.parse_args()
    if jax.default_backend()!="gpu":raise RuntimeError("GPU evaluation required")
    if a.output_dir.exists() and any(a.output_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty output: {a.output_dir}")
    a.output_dir.mkdir(parents=True,exist_ok=True)

    manifest_path=a.dataset_dir/"manifest.json"
    manifest=json.loads(manifest_path.read_text())
    if not manifest["families"]:raise ValueError("No OOD families")
    if manifest["references_sha256"]!=verify_references():raise ValueError("OOD source identity mismatch")
    records=[]
    for family,meta in manifest["families"].items():
        path=a.dataset_dir/meta["file"]
        if family not in FAMILIES or hashlib.sha256(path.read_bytes()).hexdigest()!=meta["sha256"]:
            raise ValueError("Invalid OOD dataset family: "+family)
        lines=path.read_text().splitlines()
        if len(lines)!=meta["levels"] or len(lines)!=FAMILIES[family]["n_levels"]:
            raise ValueError("Invalid OOD family size")
        for line in lines:
            row=json.loads(line)
            assert row["family"]==family
            level=record_to_level(row)
            assert identity_hashes(level)==(row["level_sha256"],row["topology_sha256"])
            records.append(row)

    action_dim=Maze(max_height=13,max_width=13,agent_view_size=5,normalize_obs=True,fully_obs=False).action_space(None).n
    network=ActorCritic(action_dim)
    params=jax.tree_util.tree_map(jax.lax.stop_gradient,load_params(a.checkpoint))

    excluded={}
    rows=[]
    seed_seq=np.random.SeedSequence(a.rollout_master_seed)
    family_names=sorted({row["family"] for row in records})
    all_families=sorted(FAMILIES)
    family_seeds={name:child for name,child in zip(all_families,seed_seq.spawn(len(all_families)))}

    for family in family_names:
        meta=FAMILIES[family]
        family_records=[]
        seeds_by_index={}
        for record in records:
            if record["family"]!=family:
                continue
            if record.get("excluded_from_scoring",False):
                excluded[family]=excluded.get(family,0)+1
                continue
            family_records.append(record)
            seed_rng=np.random.default_rng(np.random.SeedSequence([
                *family_seeds[family].generate_state(4).tolist(),int(record["index"])
            ]))
            seeds_by_index[int(record["index"])]=[
                int(v) for v in seed_rng.integers(
                    0,2**31-1,size=meta["rollouts_per_level"],dtype=np.int64
                )
            ]
        expanded=_expand_family_episodes(family_records,seeds_by_index)
        if not expanded:
            continue
        level_batch=jax.tree_util.tree_map(
            lambda *values:jnp.stack(values),
            *(record_to_level(item["record"]) for item in expanded),
        )
        key_batch=jax.vmap(jax.random.PRNGKey)(
            jnp.asarray([item["rollout_seed"] for item in expanded],dtype=jnp.uint32)
        )
        runner=_family_batch_function(network,params,meta["height"],meta["width"],meta["horizon"])
        success,steps=runner(key_batch,level_batch)
        success=np.asarray(success); steps=np.asarray(steps)
        for idx,item in enumerate(expanded):
            record=item["record"]
            rows.append({
                "family":family,"suite":record["suite"],
                "level_sha256":record["level_sha256"],
                "generation_seed":record["generation_seed"],
                "rollout_seed":item["rollout_seed"],
                "rollout_index":item["rollout_index"],
                "episode_key":item["episode_key"],
                "policy":a.label,
                "success":bool(success[idx]),
                "terminal_step":int(steps[idx]),
                "horizon":meta["horizon"],
            })
        print(f"OOD_FAMILY_DONE {a.label} {family} episodes={len(expanded)}",flush=True)

    (a.output_dir/"episodes.jsonl").write_text(
        "".join(json.dumps(row,sort_keys=True,separators=(",",":"))+"\n" for row in rows)
    )

    summary={
        "schema_version":1,
        "label":a.label,
        "training_seed":a.seed,
        "rollout_master_seed":a.rollout_master_seed,
        "checkpoint_sha256":hashlib.sha256(a.checkpoint.read_bytes()).hexdigest(),
        "dataset_manifest_sha256":hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "families":{},"aggregates":{},
    }
    for family in family_names:
        chosen=[r for r in rows if r["family"]==family]
        if not chosen:
            continue
        summary["families"][family]={
            "suite":FAMILIES[family]["suite"],
            "excluded_prefab_collisions":excluded.get(family,0),
            **_policy_metrics(chosen),
        }

    suite_names=sorted({FAMILIES[f]["suite"] for f in family_names})
    for suite in suite_names:
        chosen=[r for r in rows if r["suite"]==suite]
        if chosen:
            summary["aggregates"][suite]={
                "families_included":sorted({r["family"] for r in chosen}),
                **_policy_metrics(chosen),
            }

    summary["aggregates"]["overall"]={
        "families_included":sorted({r["family"] for r in rows}),
        **_policy_metrics(rows),
    }

    (a.output_dir/"summary.json").write_text(json.dumps(summary,indent=2,sort_keys=True)+"\n")
    print(json.dumps({"label":a.label,"rollout_master_seed":a.rollout_master_seed,"aggregates":summary["aggregates"]},indent=2),flush=True)


if __name__=="__main__":
    main()
