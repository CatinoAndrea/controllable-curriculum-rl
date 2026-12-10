"""Committed-operation recovery and generated training outputs."""
import hashlib
import fcntl
import json
import os
import pickle
from pathlib import Path

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def encode(data):
    return json.dumps(data,default=lambda x:x.tolist() if hasattr(x,"tolist") else float(x),
                      allow_nan=False,separators=(",",":")).encode()

def sync_directory(path):
    fd=os.open(path,os.O_RDONLY)
    try: os.fsync(fd)
    finally: os.close(fd)

def write_new(path,data):
    with path.open("xb") as f:
        f.write(data);f.flush();os.fsync(f.fileno())
    sync_directory(path.parent)

def atomic_new(path,data):
    if path.exists(): raise FileExistsError(path)
    tmp=path.with_name(path.name+".tmp")
    write_new(tmp,data)
    os.replace(tmp,path);sync_directory(path.parent)

def ensure_output(path,data):
    if path.exists():
        if path.read_bytes()!=data:raise RuntimeError("Output differs from committed result: "+str(path))
    else:atomic_new(path,data)

class RunStorage:
    def __init__(self, path, contract, resume):
        self.root=Path(path).resolve()
        self.pending=self.root/"pending.json"
        if resume:
            if not self.root.is_dir():
                raise FileNotFoundError(self.root)
        else:
            self.root.mkdir(parents=True,exist_ok=False)
        self.lock=(self.root/"active.lock").open("a")
        fcntl.flock(self.lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        if resume:
            if json.loads((self.root/"manifest.json").read_text())!=contract:
                raise ValueError("Resume requires identical configuration, inputs and source code")
            files=sorted((self.root/"states").glob("state_*.pkl"),key=lambda p:int(p.stem.split("_")[1]))
            if not files:raise RuntimeError("No committed training state")
            self.state=pickle.loads(files[-1].read_bytes())
            if self.pending.exists():
                seq=json.loads(self.pending.read_text())["seq"]
                if seq>self.state["seq"]:
                    raise RuntimeError("Uncommitted operation; refusing to repeat it")
                self.pending.unlink();sync_directory(self.root)
        else:
            for name in ("states","events","checkpoints"):
                (self.root/name).mkdir()
            atomic_new(self.root/"manifest.json",encode(contract))
            self.state=None

    def initial(self,state):
        atomic_new(self.root/"states/state_000000.pkl",pickle.dumps(state))

    def begin(self,state):
        write_new(self.pending,encode(dict(seq=state["seq"],phase=state["phase"])))

    def save_policy(self,params,name):
        from chapter_02_curriculum_curation.learning_bands.training.train_utils import save_params
        import jax
        import numpy as np
        path=self.root/"checkpoints"/name
        if path.exists(): raise FileExistsError(path)
        tmp=path.with_name(path.name+".tmp")
        save_params(jax.tree_util.tree_map(np.asarray,params),str(tmp))
        with tmp.open("rb") as f:os.fsync(f.fileno())
        os.replace(tmp,path);sync_directory(path.parent)

    def commit(self,state,event,params,milestones):
        if event["phase"]=="train" and state["update"] in milestones:
            self.save_policy(params,f"model_u{state['update']:05d}.safetensors")
        seq=state["seq"]
        atomic_new(self.root/"events"/f"event_{seq:06d}_{event['phase']}.json",encode(event))
        atomic_new(self.root/"states"/f"state_{seq:06d}.pkl",pickle.dumps(state))
        self.pending.unlink();sync_directory(self.root)
        for p in sorted((self.root/"states").glob("state_*.pkl"),key=lambda p:int(p.stem.split("_")[1]))[:-2]:p.unlink()
        sync_directory(self.root/"states")

    def finish(self,state):
        # Derived output views contain only committed evaluation records, not cross-run analysis.
        events=self.root/"events"
        feedback=[]
        for p in sorted([*events.glob("*_before.json"),*events.glob("*_after.json")]):
            e=json.loads(p.read_text())
            if "results" in e:feedback.append(encode(e))
        final=list(events.glob("*_final.json"))
        if len(final)!=1:raise RuntimeError("Expected one committed TEST evaluation")
        ensure_output(self.root/"feedback.jsonl",b"\n".join(feedback)+b"\n")
        ensure_output(self.root/"test.json",final[0].read_bytes())
        last=self.root/"checkpoints"/f"model_u{state['update']:05d}.safetensors"
        ensure_output(self.root/"checkpoints/model.safetensors",last.read_bytes())
        fields=("update","round","ppo_steps","screen_episodes","screen_actor_steps",
                "feedback_episodes","final_episodes","pool_generation_seconds","elapsed",
                "replay_episodes","replay_actor_steps","real_replay_slots","fallback_replay_slots")
        contract=json.loads((self.root/"manifest.json").read_text())
        result={k:state[k] for k in fields}
        result.update(method=contract["method"]["method"],seed=contract["seed"],
                      max_updates=contract["max_updates"],interval=contract["interval"],
                      entropy_coef=contract["entropy_coef"])
        ensure_output(self.root/"COMPLETE.json",encode(result))
