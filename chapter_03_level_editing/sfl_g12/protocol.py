"""G12 level identities, eligibility, replacement and independent evaluations."""

from collections import deque

import hashlib, json, math

from pathlib import Path

from copy import deepcopy
import struct

FIELDS = ('wall_map', 'agent_pos', 'goal_pos', 'agent_dir', 'width', 'height')

DOMAINS = dict(proposal=81003, screen=81004, statistics=81006, heldout=81007)

def selected_positions(p, learnability):
    """All eligible original positions, in unchanged original L/tie order."""
    if len(p) != 1000 or len(learnability) != 1000:
        raise ValueError('Expected exactly 1000 indexed positions')
    # NaNs retain original SFL semantics but cannot nominate a G12 source.
    # Original JAX success is float32. Match comparison constants in that dtype:
    # measured 6/10 is 0.6000000238418579 on host and must remain IN-band.
    f32 = lambda x: struct.unpack('f', struct.pack('f', x))[0]
    low, high = f32(0.4), f32(0.6)
    eligible = [i for i, value in enumerate(p)
                if math.isfinite(value) and (f32(value) < low or f32(value) > high)]
    if any(not math.isfinite(learnability[i]) for i in eligible):
        raise ValueError('Nonfinite eligible original learnability; STOP')
    return sorted(eligible, key=lambda i: (-learnability[i], i))


def mutation_cost(eligible_positions, changed_positions):
    """Per-refresh episode budget; shortfalls may consume fewer screenings.

    Confirmation is post-freeze and only for changed positions (source + final).
    These counts are planning bounds, not measured runtime or executed episodes.
    """
    if any(type(n) is not int for n in (eligible_positions, changed_positions)) or not (
            0 <= changed_positions <= eligible_positions <= 1000):
        raise ValueError('Expected 0 <= changed <= eligible <= 1000 integer positions')
    screens = eligible_positions * 32 * 10
    confirmation = changed_positions * 2 * 100
    return dict(eligible_positions=eligible_positions, changed_positions=changed_positions,
                screening_episodes_upper_bound=screens,
                confirmation_episodes_required=confirmation,
                total_episodes_upper_bound=screens + confirmation)


def freeze_curriculum(c0, p, learnability, mutate):
    """No union, admission or ranking: exactly one replacement at its source index."""
    if len(c0) != 1000:
        raise ValueError('Expected 1000 C0 positions')
    c1 = deepcopy(c0)
    chosen = selected_positions(p, learnability)
    provenance = [identity_record(r) for r in c0]
    events = []
    for position in chosen:
        result = mutate(deepcopy(c0[position]), position)
        if result['reason'] is None:
            c1[position] = deepcopy(result['replacement'])
        events.append(dict(position=position, source_sha256=provenance[position],
                           original_p=p[position], original_L=learnability[position],
                           result=result, final_sha256=identity_record(c1[position])))
    # Immutable tuple of canonical JSON identities: callers must commit before stats.
    frozen = tuple(json.dumps(r, sort_keys=True, separators=(',', ':')) for r in c1)
    hashes = [identity_record(r) for r in c1]
    duplicate_positions = {h: [i for i, value in enumerate(hashes) if value == h]
                           for h in sorted(set(hashes)) if hashes.count(h) > 1}
    changed = sum(before != after for before, after in zip(provenance, hashes))
    return frozen, dict(selected=chosen, c0_sha256=provenance, c1_sha256=hashes,
                        events=events, duplicate_positions=duplicate_positions,
                        cost=mutation_cost(len(chosen), changed))


def paired_statistics(frozen, audit, evaluate):
    """Post-freeze only, descriptive; evaluate receives explicit independent role."""
    rows = []
    for event in audit['events']:
        if event['source_sha256'] == event['final_sha256']:
            continue
        i = event['position']
        source = event['result']['source']
        final = json.loads(frozen[i])
        before = evaluate(source, i, 'source', 100)
        after = evaluate(final, i, 'final', 100)
        for counts in (before, after):
            if counts['n'] != 100:
                raise ValueError('Incomplete independent statistical confirmation')
        a, b = before['successes'], after['successes']
        rows.append(dict(position=i, source=before, final=after,
                         source_L=unbiased(a, 100), final_L=unbiased(b, 100),
                         source_frontier=40 <= a <= 60, final_frontier=40 <= b <= 60))
    return dict(rows=rows, delta_mean_L=sum(r['final_L']-r['source_L'] for r in rows)/1000,
                delta_frontier_fraction=sum(int(r['final_frontier'])-int(r['source_frontier'])
                                            for r in rows)/1000,
                coverage='changed indexed positions only; unchanged terms cancel',
                full_curriculum_frontier='not estimated')

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()

def identity_record(r):
    # Canonical full Level identity independent of dtype/device.
    return hashlib.sha256(json.dumps(r, sort_keys=True, separators=(',', ':')).encode()).hexdigest()

def unbiased(successes, n):
    if n <= 1 or not 0 <= successes <= n:
        raise ValueError('Invalid Bernoulli counts')
    return successes*(n-successes)/(n*(n-1))

def valid_record(r):
    """Endpoint and BFS validity; border is protected by the editor, not invented."""
    walls=r['wall_map']; w=int(r['width']); h=int(r['height'])
    if w != 13 or h != 13 or len(walls)!=h or any(len(row)!=w for row in walls):
        return False
    ax,ay=map(int,r['agent_pos']); gx,gy=map(int,r['goal_pos'])
    if not (0<=ax<w and 0<=ay<h and 0<=gx<w and 0<=gy<h): return False
    if walls[ay][ax] or walls[gy][gx] or (ax,ay)==(gx,gy): return False
    seen={(ax,ay)}; q=deque(seen)
    while q:
        x,y=q.popleft()
        if (x,y)==(gx,gy): return True
        for a,b in ((x-1,y),(x+1,y),(x,y-1),(x,y+1)):
            if 0<=a<w and 0<=b<h and not walls[b][a] and (a,b) not in seen:
                seen.add((a,b));q.append((a,b))
    return False
