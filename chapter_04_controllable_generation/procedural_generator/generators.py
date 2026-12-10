"""Feasibility-routed complementary procedural families, no solver dependency."""
import random,hashlib
from .metrics import connected_components_and_metrics,bfs
from .geometry import proposal
from .density import sample as density_sample

def finalize(board,algorithm,seed,metric,target,direction=0):
    a=next((y,x) for y in range(13) for x in range(13) if board[y][x]==3)
    g=next((y,x) for y in range(13) for x in range(13) if board[y][x]==4)
    path=bfs(board,a).get(g)
    if path is None:raise ValueError('disconnected')
    z=connected_components_and_metrics(board)
    actual=dict(shortest_path=path,cycles=z['cycles'],dead_ends=z['dead'],junctions=z['degree3'],wall_density=z['wall_density'])
    raw=bytes(v for row in board for v in row)+bytes([direction])
    topo=bytes(int(v==2) for row in board for v in row)
    return dict(board=board,actual=actual,algorithm=algorithm,seed=seed,metric=metric,target=target,
                agent_dir=direction,map_sha256=hashlib.sha256(raw).hexdigest(),
                topology_sha256=hashlib.sha256(topo).hexdigest())

def ribbon(seed,metric,target):
    rng=random.Random(seed)
    l0,l2,l6,l10=(rng.randrange(4) for _ in range(4))
    r0,r4,r8,r12=(12-rng.randrange(4) for _ in range(4))
    intervals=((l0,r0),(l2,r0),(l2,r4),(l6,r4),(l6,r8),(l10,r8),(l10,r12))
    if any(l>=r for l,r in intervals):raise ValueError('degenerate')
    path=[]
    for i,(lo,hi) in enumerate(intervals):
        y=2*i
        xs=range(lo,hi+1) if i%2==0 else range(hi,lo-1,-1)
        path.extend((y,x) for x in xs)
        if i<6:path.append((y+1,hi if i%2==0 else lo))
    reflect=rng.randrange(2);rot=rng.randrange(4)
    def transform(y,x):
        if reflect:x=12-x
        for _ in range(rot):y,x=x,12-y
        return y,x
    path=[transform(y,x) for y,x in path]
    idx={p:i for i,p in enumerate(path)}
    assert len(idx)==len(path)
    for i,(y,x) in enumerate(path):
        for q in ((y-1,x),(y+1,x),(y,x-1),(y,x+1)):
            if q in idx:assert abs(idx[q]-i)==1
    if len(path)<=target:raise ValueError('path too short')
    off=rng.randrange(len(path)-target)
    a,g=path[off],path[off+target]
    b=[[2]*13 for _ in range(13)]
    for y,x in path:b[y][x]=1
    b[a[0]][a[1]]=3;b[g[0]][g[1]]=4
    return finalize(b,'path_ribbon',seed,metric,target,rng.randrange(4))

def rooms(seed,metric,target):
    rng=random.Random(seed);b=[[2]*13 for _ in range(13)]
    centers=[]
    for _ in range(rng.randint(2,5)):
        h=rng.randint(2,5);w=rng.randint(2,5)
        y=rng.randint(0,13-h);x=rng.randint(0,13-w)
        for yy in range(y,y+h):
            for xx in range(x,x+w):b[yy][xx]=1
        centers.append((y+h//2,x+w//2))
    def carve(a,c):
        y,x=a;yy,xx=c
        if rng.randrange(2):
            while y!=yy:b[y][x]=1;y+=1 if yy>y else -1
            while x!=xx:b[y][x]=1;x+=1 if xx>x else -1
        else:
            while x!=xx:b[y][x]=1;x+=1 if xx>x else -1
            while y!=yy:b[y][x]=1;y+=1 if yy>y else -1
        b[yy][xx]=1
    for a,c in zip(centers,centers[1:]):carve(a,c)
    for _ in range(rng.randrange(3)):carve(rng.choice(centers),rng.choice(centers))
    p=[(y,x) for y in range(13) for x in range(13) if b[y][x]==1]
    a=rng.choice(p);dist=bfs(b,a)
    goals=[q for q,v in dist.items() if (v==target if metric=='shortest_path' else v>=4)]
    if not goals:raise ValueError('no matching goal')
    g=rng.choice(goals);b[a[0]][a[1]]=3;b[g[0]][g[1]]=4
    return finalize(b,'rooms_corridors',seed,metric,target,rng.randrange(4))

def eligible(action):
    m,t=action['metric'],action['target']
    if m=='wall_density':return ('iid',)
    if m=='shortest_path':
        return ('ribbon',) if t>50 else (('struct:'+action['algorithm'],'ribbon','rooms') if t<=20 else ('struct:'+action['algorithm'],'ribbon'))
    return ('struct:'+action['algorithm'],)

def make(family,action,seed):
    m,t=action['metric'],action['target']
    if family=='ribbon':return ribbon(seed,m,t)
    if family=='rooms':return rooms(seed,m,t)
    if family=='iid':return density_sample(t,seed)
    if family.startswith('struct:'):
        r=proposal(family.split(':',1)[1],seed,m,t)
        r['actual']['wall_density']=sum(v==2 for row in r['board'] for v in row)/169
        return dict(r,metric=m,target=t,agent_dir=0)
    raise ValueError(family)
