"""Structural measurements and exact target matching on 13 x 13 mazes."""
from collections import deque

SIZE = 13
CELLS = SIZE * SIZE

def connected_components_and_metrics(grid):
    free=lambda y,x: 0<=y<SIZE and 0<=x<SIZE and grid[y][x]!=2
    positions=[(y,x) for y in range(SIZE) for x in range(SIZE) if free(y,x)]
    degree={}
    for y,x in positions:
        degree[(y,x)]=sum(free(yy,xx) for yy,xx in ((y-1,x),(y+1,x),(y,x-1),(y,x+1)))
    pending=set(positions)
    comps=0
    while pending:
        comps+=1
        queue=[pending.pop()]
        while queue:
            y,x=queue.pop()
            for v in ((y-1,x),(y+1,x),(y,x-1),(y,x+1)):
                if v in pending:
                    pending.remove(v)
                    queue.append(v)
    strict_crosses=sum(
        all(free(yy,xx) for yy,xx in ((y,x),(y-1,x),(y+1,x),(y,x-1),(y,x+1)))
        and all(grid[yy][xx]==2 for yy,xx in ((y-1,x-1),(y-1,x+1),(y+1,x-1),(y+1,x+1)))
        for y,x in positions if 1<=y<SIZE-1 and 1<=x<SIZE-1)
    walls=sum(v==2 for row in grid for v in row)
    cycles=sum(degree.values())//2-len(positions)+comps
    return dict(regions=comps,dead=sum(deg==1 for deg in degree.values()),
                junction=strict_crosses,cycles=cycles,
                wall_density=walls/(SIZE*SIZE),walls=walls,
                degree3=sum(deg>=3 for deg in degree.values()))

def bfs(grid,start):
    seen={start:0}
    queue=deque([start])
    while queue:
        y,x=queue.popleft()
        for yy,xx in ((y-1,x),(y+1,x),(y,x-1),(y,x+1)):
            p=(yy,xx)
            if 0<=yy<SIZE and 0<=xx<SIZE and grid[yy][xx]!=2 and p not in seen:
                seen[p]=seen[y,x]+1
                queue.append(p)
    return seen

def choose_endpoints(grid,target_path,rng,source_count=15):
    positions=[(y,x) for y in range(SIZE) for x in range(SIZE) if grid[y][x]==1]
    sources=rng.sample(positions,min(source_count,len(positions)))
    candidates=[]
    for a in sources:
        distances=bfs(grid,a)
        for b,distance in distances.items():
            if b!=a:
                candidates.append((abs(distance-target_path),rng.random(),a,b,distance))
    _,_,a,b,d=min(candidates)
    grid[a[0]][a[1]]=3
    grid[b[0]][b[1]]=4
    return d

def matches(row,action):
    if action['metric']=='wall_density':
        return abs(row['actual']['wall_density']-action['target'])<=.5/CELLS+1e-10
    return row['actual'][action['metric']]==action['target']
