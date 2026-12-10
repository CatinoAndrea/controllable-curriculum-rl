"""One target-conditioned spanning-tree proposal."""
import hashlib
import random
from .spanning_tree import tree_edges, rasterize
from .metrics import choose_endpoints, connected_components_and_metrics

BACKGROUND={'cycles':list(range(11)), 'shortest_path':list(range(6,43)), 'orientation':[0]}

def proposal(algorithm,seed,metric=None,target=None):
    rng=random.Random(seed)
    # Unconditional nuisance draws, before applying the one intervention.
    loops=rng.choice(BACKGROUND['cycles']); path=rng.choice(BACKGROUND['shortest_path'])
    bg={'cycles':loops,'shortest_path':path}
    if metric=='cycles':loops=target
    if metric=='shortest_path':path=target
    edges=tree_edges(algorithm,rng)
    board=rasterize(edges,loops,rng)
    actual_path=choose_endpoints(board,path,rng,source_count=10000)
    m=connected_components_and_metrics(board)
    assert m['regions']==1 and m['cycles']==loops
    # A junction is a cell with degree >= 3.
    actual=dict(shortest_path=actual_path,cycles=m['cycles'],dead_ends=m['dead'],junctions=m['degree3'])
    raw=bytes(v for row in board for v in row)
    topo=bytes(int(v==2) for row in board for v in row)
    return dict(board=board,actual=actual,algorithm=algorithm,seed=seed,background=bg,
                map_sha256=hashlib.sha256(raw).hexdigest(),topology_sha256=hashlib.sha256(topo).hexdigest())
