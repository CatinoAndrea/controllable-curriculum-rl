"""Load and validate the 48-action structural interface."""
import hashlib
import json
from pathlib import Path
from .generators import eligible
from .spanning_tree import ALGOS

ACTIONS = Path(__file__).with_name("configs") / "actions.json"
TARGETS = (
    ("shortest_path", (6,10,14,18,22,26,30,34,38,42,46,50,56,64,72,80,88)),
    ("cycles", (0,2,4,6,8,10,12,14,16,18,20)),
    ("dead_ends", (2,4,6,8,10,12)),
    ("junctions", (4,6,8,10,12,14,16,18)),
    ("wall_density", (0.15,0.25,0.30,0.35,0.45,0.50)),
)

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def validate_actions(actions):
    expected=[(m,i,b,z) for i,(m,values) in enumerate(TARGETS) for b,z in enumerate(values)]
    if not isinstance(actions,list) or len(actions)!=len(expected):
        raise ValueError("Expected 48 actions")
    for idx,(a,(m,i,b,z)) in enumerate(zip(actions,expected)):
        if (a["id"],a["metric"],a["metric_id"],a["bin"],a["target"])!=(idx,m,i,b,z):
            raise ValueError("Invalid action identity: "+str(a))
        algorithm=a["algorithm"]
        if m=="wall_density":
            valid=algorithm=="iid-walls-conditioned-count"
        elif m=="shortest_path" and z>50:
            valid=algorithm=="path_ribbon"
        elif m=="cycles":
            valid=algorithm=="backtracker"
        else:
            valid=algorithm in ALGOS
        if not valid or tuple(a["compatible_generators"])!=eligible(a):
            raise ValueError("Incompatible construction route: "+str(a))
    return actions

def load_actions(path=ACTIONS):
    return validate_actions(json.loads(Path(path).read_text()))

def source_hashes():
    root=Path(__file__).resolve().parent
    paths=list(root.glob("*.py"))+list((root/"configs").glob("*.json"))
    return {"chapter_04_controllable_generation/procedural_generator/"+str(p.relative_to(root)):digest(p)
            for p in sorted(paths)}
