"""Spanning-tree maze construction on a 6 x 6 logical grid."""
import random
from .metrics import SIZE

N = 6
ALGOS = ('backtracker', 'prim', 'kruskal')

def neighbors(i):
    y,x=divmod(i,N)
    return [yy*N+xx for yy,xx in ((y-1,x),(y+1,x),(y,x-1),(y,x+1))
            if 0<=yy<N and 0<=xx<N]

def canonical(a,b):
    return (min(a,b),max(a,b))

def tree_edges(algorithm: str, rng: random.Random):
    if algorithm not in ALGOS:
        raise ValueError(f"unknown algorithm: {algorithm}")
    edges=[]
    if algorithm == 'kruskal':
        candidates=[(i,j) for i in range(N*N) for j in neighbors(i) if i<j]
        rng.shuffle(candidates)
        parent=list(range(N*N))
        def find(x):
            while x!=parent[x]:
                parent[x]=parent[parent[x]]
                x=parent[x]
            return x
        for a,b in candidates:
            pa,pb=find(a),find(b)
            if pa!=pb:
                parent[pa]=pb
                edges.append((a,b))
                if len(edges)==N*N-1:
                    break
    elif algorithm == 'prim':
        start=rng.randrange(N*N)
        visited={start}
        frontier=[(start,j) for j in neighbors(start)]
        while frontier:
            index=rng.randrange(len(frontier))
            a,b=frontier.pop(index)
            if b in visited:
                continue
            visited.add(b)
            edges.append(canonical(a,b))
            frontier.extend((b,j) for j in neighbors(b) if j not in visited)
    elif algorithm == 'backtracker':
        start=rng.randrange(N*N)
        visited={start}
        active=[start]
        while active:
            index=len(active)-1
            a=active[index]
            cand=[j for j in neighbors(a) if j not in visited]
            if cand:
                b=rng.choice(cand)
                edges.append(canonical(a,b))
                visited.add(b)
                active.append(b)
            else:
                active.pop(index)
    assert len(edges)==N*N-1 and len(set(edges))==N*N-1, (algorithm,len(edges))
    return edges

def rasterize(edges, extra_loops, rng):
    tree=set(map(lambda p:canonical(*p),edges))
    grid=[[2]*SIZE for _ in range(SIZE)]
    for i in range(N*N):
        y,x=divmod(i,N)
        grid[2*y+1][2*x+1]=1
    for a,b in tree:
        ya,xa=divmod(a,N)
        yb,xb=divmod(b,N)
        grid[ya+yb+1][xa+xb+1]=1
    potential=[(i,j) for i in range(N*N) for j in neighbors(i)
               if i<j and (i,j) not in tree]
    assert len(potential)==25
    rng.shuffle(potential)
    if not 0<=extra_loops<=25:
        raise ValueError('extra_loops must be 0..25')
    for a,b in potential[:extra_loops]:
        ya,xa=divmod(a,N)
        yb,xb=divmod(b,N)
        grid[ya+yb+1][xa+xb+1]=1
    return grid
