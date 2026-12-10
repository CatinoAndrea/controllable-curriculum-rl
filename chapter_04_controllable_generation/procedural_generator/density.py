"""Solvable random Bernoulli-like wall maps with one *controlled* density.

Samples an exact number of uniformly distributed wall cells, equivalent to
Bernoulli(d) conditioned on the count, then selects reachable endpoints.
All other geometric properties are emergent, not target constraints.
"""
import hashlib
import random
from collections import deque
from .metrics import connected_components_and_metrics

SIZE=13
CELLS=SIZE*SIZE
DENSITIES=(0.15,0.25,0.30,0.35,0.45,0.50)

def neighbors(x,y):
    return ((a,b) for a,b in ((x-1,y),(x+1,y),(x,y-1),(x,y+1)) if 0<=a<SIZE and 0<=b<SIZE)

def components(walls):
    visited=set()
    comps=[]
    for y in range(SIZE):
        for x in range(SIZE):
            if (x,y) in walls or (x,y) in visited:continue
            comp=[];stack=[(x,y)];visited.add((x,y))
            while stack:
                cur=stack.pop()
                comp.append(cur)
                for nxt in neighbors(*cur):
                    if nxt not in walls and nxt not in visited:
                        visited.add(nxt);stack.append(nxt)
            comps.append(comp)
    return comps

def bfs(walls,start):
    distance={start:0};queue=deque([start])
    while queue:
        cur=queue.popleft()
        for nxt in neighbors(*cur):
            if nxt not in walls and nxt not in distance:
                distance[nxt]=distance[cur]+1;queue.append(nxt)
    return distance

def sample(target, seed):
    """One iid-wall realization conditioned on wall count; retry if unsolvable.

    The min start→goal path >=4 is a sampling quality gate, not a new teacher
    parameter. A connected component of >=12 cells ensures meaningful games.
    A rejection fallback is NOT allowed, to keep the data distribution explicit.
    """
    assert target in DENSITIES,(target,DENSITIES)
    rng=random.Random(int(seed))
    wall_count=round(target*CELLS)
    spaces=[(x,y) for y in range(SIZE) for x in range(SIZE)]
    for draw in range(4096):
        wall=set(rng.sample(spaces,wall_count))
        comps=[c for c in components(wall) if len(c)>=12]
        if not comps:continue
        # Choose component proportionally to number of available start cells;
        # not always largest component, allowing disconnected incidental rooms.
        comp=rng.choices(comps,weights=[len(c) for c in comps])[0]
        agent=rng.choice(comp)
        distances=bfs(wall,agent)
        goals=[pos for pos in comp if distances.get(pos,0)>=4]
        if not goals:continue
        goal=rng.choice(goals)
        board=[[2 if (x,y) in wall else 1 for x in range(SIZE)] for y in range(SIZE)]
        board[agent[1]][agent[0]]=3
        board[goal[1]][goal[0]]=4
        direction=rng.randrange(4)
        # The wall map intentionally excludes start/goal since they were open.
        topo=bytes(int(board[y][x]==2) for y in range(SIZE) for x in range(SIZE))
        raw=bytes(v for row in board for v in row)+bytes([direction])
        metrics=connected_components_and_metrics(board)
        actual=dict(wall_density=wall_count/CELLS,
                    shortest_path=distances[goal],
                    cycles=metrics['cycles'],dead_ends=metrics['dead'],
                    junctions=metrics['degree3'])
        return dict(board=board,actual=actual,algorithm='iid-walls-conditioned-count',
                    metric='wall_density',target=target,seed=int(seed),
                    agent_dir=direction,random_draws=draw+1,
                    map_sha256=hashlib.sha256(raw).hexdigest(),
                    topology_sha256=hashlib.sha256(topo).hexdigest(),
                    proposal_attempts=draw+1)
    raise RuntimeError('Solvable conditioned-density rejection exhausted 4096 draws: '+str(target))
