"""Evaluate eight canonical JaxUED mazes with 1,000 first episodes each."""
import argparse, hashlib, json
from pathlib import Path
import jax
import numpy as np
from jaxued.environments.maze import Level
from chapter_02_curriculum_curation.learning_bands.training.train_utils import load_params
from ..solver import setup
from ..rollouts import make_screen

NAMES=('SixteenRooms','SixteenRooms2','Labyrinth','LabyrinthFlipped','Labyrinth2','StandardMaze','StandardMaze2','StandardMaze3')

def fingerprint(levels):
    records = []
    for i, n in enumerate(NAMES):
        w = np.asarray(levels.wall_map[i], dtype=np.bool_)
        st = np.asarray(levels.agent_pos[i], dtype=np.uint32)
        gl = np.asarray(levels.goal_pos[i], dtype=np.uint32)
        dr = int(levels.agent_dir[i])
        h = int(levels.height[i])
        wd = int(levels.width[i])
        assert w.shape == (13, 13) and (h, wd) == (13, 13)
        assert not w[st[1], st[0]] and (not w[gl[1], gl[0]]) and (dr in range(4))
        digest = hashlib.sha256(w.tobytes() + st.tobytes() + gl.tobytes() + bytes([dr, h, wd])).hexdigest()
        records.append(dict(name=n, wall_count=int(w.sum()), start=st.tolist(), goal=gl.tolist(), direction=dr, sha256=digest))
    return records

def score(params, screener, levels, name, rollout_seed):
    wins_all = []
    for rep in range(10):
        key = jax.random.fold_in(jax.random.PRNGKey(rollout_seed), rep)
        keys = jax.random.split(key, len(NAMES))
        wins, counts = map(np.asarray, screener(params, levels, keys))
        assert wins.shape == counts.shape == (8, 100)
        assert np.all(counts == 1), ('first episode must end exactly once', name, np.unique(counts, return_counts=True))
        wins_all.append(wins)
        print('BATCH', name, rep + 1, 'of10', 'rates', np.stack(wins_all, axis=1).mean(axis=(1, 2)).round(3).tolist(), flush=True)
    wins = np.concatenate(wins_all, axis=1)
    assert wins.shape == (8, 1000)
    return wins

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--seed",type=int,required=True,help="Training seed")
    p.add_argument("--rollout-seed",type=int,default=20261030)
    p.add_argument("--label",required=True)
    a=p.parse_args()
    if jax.default_backend()!="gpu":raise RuntimeError("GPU evaluation required")
    if a.output.exists():raise FileExistsError(a.output)
    levels=Level.load_prefabs(NAMES)
    fingerprint(levels)

    env,net,_,_=setup(a.seed)
    assert int(env.default_params.max_steps_in_episode)==250
    screener=make_screen(env,net,100)
    wins=score(load_params(a.checkpoint),screener,levels,a.label,a.rollout_seed)
    assert wins.shape==(8,1000)

    a.output.mkdir(parents=True,exist_ok=False)
    np.savez_compressed(a.output/"jaxued8_wins.npz",wins=wins.astype(np.uint8),names=np.array(NAMES))
    rates=wins.mean(axis=1)
    payload={
        "label":a.label,"training_seed":a.seed,"rollout_seed":a.rollout_seed,
        "checkpoint_sha256":hashlib.sha256(a.checkpoint.read_bytes()).hexdigest(),
        "names":list(NAMES),"wins":[int(x) for x in wins.sum(axis=1)],
        "rates":[float(x) for x in rates],"macro_win":float(rates.mean()),
        "episodes_per_prefab":1000,
        "protocol":"canonical eight JaxUED prefabs, 1000 stochastic first episodes per prefab"
    }
    (a.output/"jaxued8.json").write_text(json.dumps(payload,indent=2))
    print(json.dumps(payload,indent=2),flush=True)


if __name__=="__main__":
    main()
