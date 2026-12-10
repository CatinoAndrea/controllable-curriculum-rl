"""G12 continuation runtime, matched curricula, checkpoints and evaluations."""
import fcntl
import json
import math
import os
from pathlib import Path
import threading
import time

from determinism import configure
configure()  # direct private-module invocation also fails if JAX was imported too early
import jax
import jax.numpy as jnp
import numpy as np
from flax import serialization

from protocol import DOMAINS, FIELDS, freeze_curriculum, identity_record, paired_statistics, sha
from search import descendants
from validation import code_signature, signature_digest, validate_experiment
from train_utils import save_params
from storage import Journal, atomic


def record(level):
    return {name: np.asarray(getattr(level, name)).tolist() for name in FIELDS}


def from_record(r, template):
    return template.replace(**{name: jnp.asarray(r[name], dtype=getattr(template, name).dtype)
                               for name in FIELDS})


def digest(tree):
    h = __import__('hashlib').sha256()
    for path, value in jax.tree_util.tree_flatten_with_path(tree)[0]:
        a = np.asarray(value)
        h.update(str(path).encode()); h.update(str(a.dtype).encode())
        h.update(str(a.shape).encode()); h.update(a.tobytes())
    return h.hexdigest()


def key(seed, domain, cycle, index, fingerprint):
    k = jax.random.fold_in(jax.random.PRNGKey(seed), DOMAINS[domain])
    k = jax.random.fold_in(k, cycle)
    k = jax.random.fold_in(k, index)
    for i in range(0, 64, 8):
        k = jax.random.fold_in(k, int(fingerprint[i:i+8], 16))
    return k


def json_value(v):
    if isinstance(v, dict):
        return {str(k): json_value(x) for k, x in v.items()}
    if isinstance(v, (tuple, list)):
        return [json_value(x) for x in v]
    if isinstance(v, Path):
        return str(v)
    if hasattr(v, 'shape'):
        return json_value(np.asarray(v).tolist())
    if isinstance(v,float) and not math.isfinite(v):
        return None
    return v


class EpisodeEngine:
    def __init__(self, env, network, carry, c, io):
        self.env, self.network, self.c, self.io = env, network, c, io
        self.horizon = int(env.default_params.max_steps_in_episode)
        self.compiled = {}
        self.policy = None
        self.policy_sha256 = None
        self.key_owners = {}

        def one(params, rng, level):
            rng, reset = jax.random.split(rng)
            obs, state = env.reset_to_level(reset, level, env.default_params)
            hidden = carry((1,))

            def step(state_, _):
                rng, hidden, obs, state, done, active, success, physical = state_
                rng, ka, ke = jax.random.split(rng, 3)
                inputs = (jax.tree_util.tree_map(lambda x: x[None, None], obs), done.reshape(1, 1))
                hidden, pi, _ = network.apply(params, inputs, hidden)
                action = pi.sample(seed=ka).reshape(())
                obs, state, reward, done, _ = env.step(ke, state, action, env.default_params)
                success = success | (active & (reward > 0))
                return (rng, hidden, obs, state, done, active & ~done, success,
                        physical + done.astype(jnp.int32)), None

            final, _ = jax.lax.scan(step, (rng, hidden, obs, state, jnp.asarray(False),
                                         jnp.asarray(True), jnp.asarray(False), jnp.asarray(0)),
                                    None, length=self.horizon)
            return final[6], ~final[5], final[7]

        self.fn = jax.jit(jax.vmap(one, in_axes=(None, 0, 0)))

    def episodes(self, params, r, domain, cycle, index, n, template):
        fingerprint = identity_record(r)
        base = key(self.c['seed'], domain, cycle, index, fingerprint)
        keys = jnp.stack([jax.random.fold_in(base, i) for i in range(n)])
        # JAX parameter trees are immutable. Cache only the identical tree object;
        # new PPO outputs get a new digest. This removes redundant device transfers.
        if self.policy is not params:
            self.policy, self.policy_sha256 = params, digest(params)
        desc = dict(policy=self.policy_sha256, level=fingerprint, domain=domain, cycle=cycle,
                    index=index, n=n, keys=np.asarray(keys).tolist(), horizon=self.horizon)
        owner = (domain, cycle, index, fingerprint, n, self.policy_sha256)
        for words in desc['keys']:
            words = tuple(words)
            if words in self.key_owners and self.key_owners[words] != owner:
                raise RuntimeError('PRNG collision/overlap across episode domains')
            self.key_owners[words] = owner

        def execute():
            level = from_record(r, template)
            successes = physical = 0
            compile_seconds = 0.
            began = time.monotonic()
            for start in range(0, n, self.c['episode_chunk']):
                self.io.guard()
                ks = keys[start:start+self.c['episode_chunk']]
                repeated = jax.tree_util.tree_map(lambda x: jnp.repeat(x[None], len(ks), axis=0), level)
                if len(ks) not in self.compiled:
                    t = time.monotonic()
                    self.compiled[len(ks)] = self.fn.lower(params, ks, repeated).compile()
                    compile_seconds += time.monotonic()-t
                s, complete, p = jax.device_get(self.compiled[len(ks)](params, ks, repeated))
                if not complete.all():
                    # Result is journaled as incomplete, then source falls back outside call.
                    return dict(n=int(complete.sum()), successes=int(s.sum()), incomplete=True,
                                keys=desc['keys'], actor_steps=n*self.horizon)
                successes += int(s.sum()); physical += int(p.sum())
            return dict(n=n, successes=successes, p=successes/n, L_screen=(successes/n)*(1-successes/n),
                        keys=desc['keys'], physical_episodes=physical, actor_steps=n*self.horizon,
                        compile_seconds=compile_seconds, seconds=time.monotonic()-began)

        name = f'episodes/{domain}/{cycle}/{index}/{fingerprint}/{n}'
        return self.io.journal.call(name, desc, execute, self.io.guard)


class RunIO:
    def __init__(self, config):
        self.c = validate_experiment(config)
        self.config = config
        c = self.c
        backend = os.environ.get('JAX_PLATFORMS','cuda')
        if backend not in ('cuda','cpu'):
            raise RuntimeError('Use JAX_PLATFORMS=cuda or cpu')
        if jax.config.read('jax_enable_x64'):
            raise RuntimeError('G12 requires float32')
        for field in ('checkpoint','test_set'):
            c[field] = str(Path(c[field]).expanduser().resolve())
        self.out = Path(c['output']).expanduser().resolve()
        c['output'] = str(self.out)
        self.out.mkdir(parents=True,exist_ok=True)
        self.verify_inputs()
        devices = jax.devices()
        if len(devices) != 1:
            raise RuntimeError('Expose exactly one JAX device')
        self.lock = (self.out/'active.lock').open('a')
        fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        import jaxlib
        signature = code_signature()
        manifest = dict(config=config,code=signature,code_sha256=signature_digest(signature),
                        devices=list(map(str,devices)),jax=jax.__version__,jaxlib=jaxlib.__version__,
                        seed_domains=DOMAINS,deterministic_math=configure(),
                        checkpoint_sha256=sha(c['checkpoint']),heldout_sha256=sha(c['test_set']),
                        status='STARTED',command=__import__('sys').argv)
        self.input_hashes = {field: sha(c[field]) for field in ('checkpoint','test_set')}
        if c['arm']=='MUTATION':
            self.verify_control(manifest)
        path = self.out/'manifest.json'
        if path.exists():
            if not c.get('resume',False):
                raise RuntimeError('Output already has a run; choose a new directory')
            old = json.loads(path.read_text())
            for name in ('config','code_sha256','checkpoint_sha256','heldout_sha256'):
                old_value,new_value = old[name],manifest[name]
                if name == 'config':
                    old_value=json.loads(json.dumps(old_value))
                    new_value=json.loads(json.dumps(new_value))
                    old_value['experiment']['resume']=new_value['experiment']['resume']=False
                    if new_value['experiment']['total_seconds'] < old_value['experiment']['total_seconds']:
                        raise ValueError('Resume wall-time limit cannot decrease')
                    old_value['experiment']['total_seconds']=new_value['experiment']['total_seconds']
                if old_value != new_value:
                    raise RuntimeError('Resume provenance differs: '+name)
            if (self.out/'exit.json').exists():
                raise RuntimeError('Completed run cannot resume')
            self.started=old['started']
            if c['total_seconds'] != old['config']['experiment']['total_seconds']:
                old['config']['experiment']['total_seconds']=c['total_seconds']
                self.json_write('manifest.json',old)
        else:
            if c.get('resume',False):
                raise RuntimeError('Cannot resume without manifest')
            unexpected=[x.name for x in self.out.iterdir() if x.name not in ('active.lock','hydra')]
            if unexpected:
                raise RuntimeError('Output not empty: '+','.join(unexpected))
            self.started=time.time()
            manifest['started']=self.started
            self.json_write('manifest.json',manifest)
        self.deadline=self.started+int(c['total_seconds'])
        self.journal=Journal(self.out/'ledger.sqlite')
        self.mutex = threading.Lock()
        for name in ('checkpoints', 'curricula', 'evaluations'):
            (self.out/name).mkdir(exist_ok=True)

    def verify_inputs(self):
        for field in ('checkpoint','test_set'):
            if not Path(self.c[field]).expanduser().is_file():
                raise FileNotFoundError('Supply a valid '+field+': '+str(self.c[field]))
        for field, checksum_key in (("checkpoint", "checkpoint_sha256"), ("test_set", "test_sha256")):
            expected = self.c.get(checksum_key) or getattr(self, "input_hashes", {}).get(field)
            if expected and sha(self.c[field]) != expected:
                raise RuntimeError(field + " hash mismatch")

    def guard(self):
        if time.time() >= self.deadline:
            raise TimeoutError('Configured wall-time limit reached; inspect the operation journal before resuming')

    def json_write(self, name, value):
        atomic(self.out/name, json.dumps(json_value(value), indent=2, sort_keys=True, allow_nan=False).encode())

    def json_line(self, name, value):
        with (self.out/name).open('a') as stream:
            stream.write(json.dumps(json_value(value), sort_keys=True, allow_nan=False)+'\n')
            stream.flush()

    def bind(self, env, network, carry):
        self.engine = EpisodeEngine(env, network, carry, self.c, self)

    def warm_params(self, template, loaded):
        if jax.tree_util.tree_structure(template) != jax.tree_util.tree_structure(loaded):
            raise RuntimeError('Initial policy tree structure mismatch')
        if any(a.shape != b.shape or a.dtype != b.dtype for a, b in zip(
                jax.tree_util.tree_leaves(template), jax.tree_util.tree_leaves(loaded))):
            raise RuntimeError('Initial policy parameter shape/dtype mismatch')
        return loaded

    def curriculum(self, cycle, params, pool, pool_fn, rng):
        self.guard()
        def sample():
            t = time.monotonic()
            result = jax.device_get(pool_fn(rng, params))
            return dict(result=result, seconds=time.monotonic()-t, actor_steps=25000*self.config['ROLLOUT_STEPS'])
        result = self.journal.call(f'pool/{cycle}', dict(policy=digest(params), rng=np.asarray(rng).tolist()), sample, self.guard)
        l, levels, p, ids, raw_l, raw_p, raw_levels = result['result']
        # Critically, the SFL raw generator is independent of the policy.
        # Hash ALL 25k unranked, unfiltered original Levels in their original
        # order. Scores/top1000 are ALLOWED to diverge after policies diverge.
        if int(np.asarray(raw_levels.wall_map).shape[0]) != 25000:
            raise RuntimeError('Raw SFL sampling must contain exactly 25000 levels')
        raw_pool_levels_sha256 = digest(raw_levels)
        raw_sampling_rng = np.asarray(rng).tolist()
        if self.c['arm'] == 'MUTATION':
            control_dir = os.environ.get('G12_CONTROL_OUTPUT_DIR')
            if not control_dir:
                raise RuntimeError('Set G12_CONTROL_OUTPUT_DIR for matched mutation')
            reference_path=Path(control_dir).expanduser().resolve()/'curricula'/f'C0_{cycle}.json'
            if not reference_path.is_file():
                raise FileNotFoundError(str(reference_path))
            reference = json.loads(reference_path.read_text())
            if (reference.get('raw_pool_levels_sha256') != raw_pool_levels_sha256 or
                    reference.get('raw_sampling_rng') != raw_sampling_rng):
                raise RuntimeError(
                    f'SFL raw 25000 sampling mismatch cycle {cycle}: STOP before mutation')
        c0 = [record(jax.tree_util.tree_map(lambda x: x[i], levels)) for i in range(1000)]
        p = list(map(float, np.asarray(p))); l_host = list(map(float, np.asarray(l)))
        c0_desc = dict(levels=c0, p=p, L=l_host, original_pool_indices=np.asarray(ids).tolist(),
                       raw_pool_levels_sha256=raw_pool_levels_sha256,
                       raw_sampling_rng=raw_sampling_rng,
                       pool_seconds=result['seconds'], pool_actor_steps=result['actor_steps'])
        self.journal.call(f'C0/{cycle}', c0_desc, lambda: c0_desc, self.guard)
        self.json_write(f'curricula/C0_{cycle}.json', c0_desc)
        if self.c['arm'] == 'CONTROL':
            # No BFS gate, no finite-score gate, no deduplication or rewrite.
            return jnp.asarray(l), jax.device_put(levels)
        template = jax.tree_util.tree_map(lambda x: x[0], levels)

        def mutate(source, position):
            def rng_factory(stage, fingerprint):
                words = [int(fingerprint[i:i+8], 16) for i in range(0, 64, 8)]
                return np.random.default_rng(np.random.SeedSequence(
                    [self.c['seed'], DOMAINS['proposal'], cycle, position, stage]+words))
            def screen(candidate, node, n):
                return self.engine.episodes(params, candidate, 'screen', cycle, position*32+node, n, template)
            return descendants(source, rng_factory, screen, self.guard, edits_per_stage=6)

        frozen, audit = self.journal.call(f'freeze/{cycle}', dict(C0=c0_desc, policy=digest(params)),
                                         lambda: freeze_curriculum(c0, p, l_host, mutate), self.guard)
        self.json_write(f'curricula/C1_{cycle}.json', dict(frozen=frozen, audit=audit))
        # C1 is already committed to journal and disk; statistics cannot decide membership.
        stats = paired_statistics(frozen, audit, lambda r, i, role, n:
            self.engine.episodes(params, r, 'statistics', cycle, i*2+(role == 'final'), n, template))
        self.json_write(f'evaluations/statistics_{cycle}.json', stats)
        changed = [json.loads(r) for r in frozen]
        c1 = jax.tree_util.tree_map(lambda *x: jnp.stack(x), *[from_record(r, template) for r in changed])
        return jnp.asarray(l), c1  # original L retained as metadata; never rank final scores

    def train_block(self, fn, runner_state_instances, cycle):
        runner, levels = runner_state_instances
        signature = dict(runner=digest((runner[0].params, runner[0].opt_state, runner[1:])),
                         curriculum=digest(levels), cycle=cycle)
        def execute():
            t = time.monotonic()
            (result, instances), metrics = jax.device_get(fn(runner_state_instances))
            jax.effects_barrier()
            return dict(runner=serialization.to_state_dict(result), curriculum=instances,
                        metrics=metrics, seconds=time.monotonic()-t)
        result = self.journal.call(f'ppo-block/{cycle}', signature, execute, self.guard)
        restored = serialization.from_state_dict(runner, result['runner'])
        atomic(self.out/'checkpoints'/f'state_{cycle}.msgpack', serialization.msgpack_serialize(dict(
            runner=result['runner'], curriculum=serialization.to_state_dict(result['curriculum']),
            provenance=signature, local_update=int(restored[-2]), global_update=self.c['global_start']+int(restored[-2]))))
        self.save_policy(restored[0].params, f"model_u{self.c['global_start']+int(restored[-2]):05d}.safetensors")
        return (restored, result['curriculum']), result['metrics']

    def prefab_eval(self, cycle, runner, rng, fn):
        descriptor = dict(policy=digest(runner[0].params), rng=np.asarray(rng).tolist(),
                          levels=self.config['env']['EVAL_LEVELS'],
                          attempts=self.config['env']['EVAL_NUM_ATTEMPTS'])
        result = self.journal.call(f'post-update-prefab-eval/{cycle}', descriptor,
                                   lambda: jax.device_get(fn()), self.guard)
        return jax.device_put(result)  # retain original JAX aggregation, not NumPy mean

    def heldout(self, runner, update):
        from dataset import load_levels
        dataset = load_levels(Path(self.c['test_set']))
        if len(dataset.agent_dir) != 10000:
            raise RuntimeError('Held-out count mismatch')
        template = jax.tree_util.tree_map(lambda x: x[0], dataset)
        successes = 0
        level_successes = []
        for i in range(10000):
            r = record(jax.tree_util.tree_map(lambda x: x[i], dataset))
            result = self.engine.episodes(runner[0].params, r, 'heldout', update, i, 10, template)
            if result['n'] != 10:
                raise RuntimeError('Incomplete held-out episode')
            successes += result['successes']
            level_successes.append(int(result['successes']))
        self.json_write(f'evaluations/heldout_{update}.json', dict(update=update, global_update=self.c['global_start']+update, n=100000,
                         successes=successes, p=successes/100000, successes_per_level=level_successes,
                         checkpoint_params_sha256=digest(runner[0].params),
                         protocol='10 independent first-terminal episodes per level; shared keys by update across arms'))

    def checkpoint_outer(self, rng, runner, cycle):
        self.json_write(f'checkpoints/outer_{cycle}.json', dict(outer_rng=np.asarray(rng),
                        inner_rng=np.asarray(runner[-1]), update=int(runner[-2]),
                        policy_sha256=digest(runner[0].params), optimizer_sha256=digest(runner[0].opt_state)))

    def verify_control(self, manifest):
        control_dir = os.environ.get("G12_CONTROL_OUTPUT_DIR")
        if not control_dir:
            raise ValueError("Set G12_CONTROL_OUTPUT_DIR to the matched completed CONTROL run")
        directory = Path(control_dir).expanduser().resolve()
        other = json.loads((directory/"manifest.json").read_text())
        if json.loads((directory/"exit.json").read_text()).get("status") != "COMPLETED":
            raise ValueError("CONTROL must be completed")
        for field in ("checkpoint_sha256", "heldout_sha256", "code_sha256"):
            if other[field] != manifest[field]:
                raise ValueError("CONTROL identity differs: " + field)
        a, b = json.loads(json.dumps(other["config"])), json.loads(json.dumps(manifest["config"]))
        if a["experiment"]["arm"] != "CONTROL":
            raise ValueError("Reference must be CONTROL")
        for x in (a, b):
            for field in ("arm", "output", "resume", "total_seconds", "checkpoint", "test_set", "checkpoint_sha256", "test_sha256"):
                x["experiment"].pop(field, None)
        if a != b:
            raise ValueError("CONTROL and MUTATION must use matching scientific configuration")

    def log_training(self, metrics):
        with self.mutex:
            self.json_line("training_metrics.jsonl", metrics)

    def log_evaluation(self, metrics):
        local = int(metrics["update_count"])
        self.json_write(f"evaluations/prefab_u{self.c['global_start']+local:05d}.json",
                        dict(local_update=local, global_update=self.c["global_start"]+local,
                             metrics=metrics))

    def save_policy(self, params, name):
        path = self.out / "checkpoints" / name
        tmp = path.with_suffix(".tmp")
        save_params(params, str(tmp))
        if path.exists():
            if sha(path) != sha(tmp):
                tmp.unlink()
                raise RuntimeError("Checkpoint differs from committed output: " + str(path))
            tmp.unlink()
        else:
            with tmp.open('rb') as f:
                os.fsync(f.fileno())
            os.replace(tmp, path)
            fd=os.open(path.parent,os.O_RDONLY)
            try: os.fsync(fd)
            finally: os.close(fd)

    def finish(self, runner):
        self.verify_inputs()
        self.save_policy(runner[0].params, "model.safetensors")
        self.json_write("exit.json", dict(status="COMPLETED", exit_code=0, finished=time.time()))

def prepare(config):
    return RunIO(config)
