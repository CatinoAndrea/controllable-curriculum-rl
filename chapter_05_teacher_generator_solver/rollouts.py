"""TGS FEEDBACK/TEST and screening rollouts (independent first episodes)."""
import hashlib
import jax,jax.numpy as jnp,numpy as np
from chapter_02_curriculum_curation.learning_bands.training.model import ActorCritic
from jaxued.environments.maze import Level

def as_level(r):
    b=np.asarray(r['board'])
    sy,sx=np.argwhere(b==3)[0];gy,gx=np.argwhere(b==4)[0]
    assert np.count_nonzero(b==3)==np.count_nonzero(b==4)==1
    dr=int(r.get('agent_dir',0))
    assert dr in (0,1,2,3)
    return Level(wall_map=jnp.asarray(b==2),agent_pos=jnp.array([sx,sy],jnp.uint32),goal_pos=jnp.array([gx,gy],jnp.uint32),agent_dir=jnp.asarray(dr,jnp.uint8),width=13,height=13)

def stack(rows):return jax.tree_util.tree_map(lambda *xs:jnp.stack(xs),*[as_level(r) for r in rows])

def make_evaluator(env,net):
    @jax.jit
    def evaluate(params,key,level):
        levels=jax.tree_util.tree_map(lambda x:jnp.repeat(x[None],10,axis=0),level)
        key,rkey=jax.random.split(key)
        obs,es=jax.vmap(env.reset_to_level,in_axes=(0,0,None))(jax.random.split(rkey,10),levels,env.default_params)
        def step(carry,_):
            obs,es,h,done,alive,success,count,key=carry
            key,ak,ek=jax.random.split(key,3)
            h,pi,_=net.apply(params,(jax.tree_util.tree_map(lambda x:x[None],obs),done[None]),h)
            acts=pi.sample(seed=ak).squeeze(0)
            obs,es,r,done,_=jax.vmap(env.step,in_axes=(0,0,0,None))(jax.random.split(ek,10),es,acts,env.default_params)
            success=success|(alive&(r>0));count=count+(alive&done);alive=alive&~done
            return (obs,es,h,done,alive,success,count,key),None
        final,_=jax.lax.scan(step,(obs,es,ActorCritic.initialize_carry((10,)),jnp.zeros(10,bool),jnp.ones(10,bool),jnp.zeros(10,bool),jnp.zeros(10,jnp.int32),key),None,length=250)
        return final[5],final[6]
    return evaluate

def records(rows,params,evaluator,domain,round_id):
    results=[]
    for r in rows:
        h=r['map_sha256'];key=jax.random.PRNGKey(760070)
        for word in [domain,round_id]+[int(h[i:i+8],16) for i in range(0,64,8)]:key=jax.random.fold_in(key,word)
        wins,counts=map(np.asarray,evaluator(params,key,as_level(r)))
        assert wins.shape==counts.shape==(10,) and np.all(counts==1)
        results.append(dict(map_sha256=h,episodes=10,successes=int(wins.sum()),p=float(wins.mean()),episode_counts=counts.tolist(),domain=domain,round=round_id,physical_actor_steps=2500))
    return results


def make_screen(env, net, episodes):

    @jax.jit
    def evaluate(params, levels, keys):
        levels = jax.tree_util.tree_map(lambda x: jnp.repeat(x, episodes, axis=0), levels)
        keys = jax.vmap(lambda k: jax.random.split(k, episodes))(keys).reshape((-1, 2))
        n = keys.shape[0]
        split = jax.vmap(lambda k: jax.random.split(k, 2))(keys)
        keys = split[:, 0]
        obs, es = jax.vmap(env.reset_to_level, in_axes=(0, 0, None))(split[:, 1], levels, env.default_params)

        def step(carry, _):
            obs, es, h, done, alive, wins, counts, keys = carry
            split = jax.vmap(lambda k: jax.random.split(k, 3))(keys)
            h, pi, _ = net.apply(params, (jax.tree_util.tree_map(lambda x: x[None], obs), done[None]), h)
            acts = jax.vmap(jax.random.categorical)(split[:, 1], pi.logits_parameter()[0])
            obs, es, reward, done, _ = jax.vmap(env.step, in_axes=(0, 0, 0, None))(split[:, 2], es, acts, env.default_params)
            wins = wins | alive & (reward > 0)
            counts = counts + (alive & done)
            alive = alive & ~done
            return ((obs, es, h, done, alive, wins, counts, split[:, 0]), None)
        final, _ = jax.lax.scan(step, (obs, es, ActorCritic.initialize_carry((n,)), jnp.zeros(n, bool), jnp.ones(n, bool), jnp.zeros(n, bool), jnp.zeros(n, jnp.int32), keys), None, length=250)
        return (final[5].reshape((-1, episodes)), final[6].reshape((-1, episodes)))
    return evaluate

def screen(rows, params, evaluator, domain, round_id, episodes, batch=16):
    successes = []
    physical = 0
    for offset in range(0, len(rows), batch):
        chunk = rows[offset:offset + batch]
        real = len(chunk)
        padded = chunk + [chunk[-1]] * (batch - real)
        keys = np.array([np.frombuffer(hashlib.sha256(f"7601:{domain}:{round_id}:{r['map_sha256']}".encode()).digest()[:8], dtype='<u4') for r in padded])
        wins, counts = map(np.asarray, evaluator(params, stack(padded), jnp.asarray(keys)))
        assert wins.shape == counts.shape == (batch, episodes) and np.all(counts == 1)
        successes.extend(wins[:real].sum(axis=1).astype(int).tolist())
        physical += batch * episodes * 250
    return (successes, physical)
