"""Established row-major EMPTY/WALL proposal, exact persistent depth6/depth12 G12.

NumPy SeedSequence/default_rng supplied by runtime. No accelerator dependency here.
Equivalent to extend/edit_sequence masking endpoints, border and used cells, then
choice(len(cells), edits_per_stage, replace=False); validity checked after every flip.
"""
from copy import deepcopy
from protocol import identity_record, valid_record


class IncompleteScreen(RuntimeError):
    pass


def descendants(source, rng_factory, evaluate, guard=lambda: None, edits_per_stage=6):
    if edits_per_stage != 6:
        raise ValueError("G12 requires exactly 6 toggles per stage")
    nodes, seen = [], {identity_record(source)}
    stats = dict(attempts=0, invalid=0, duplicates=0, shortfall=0)

    def fallback(reason):
        return dict(source=source, replacement=source, reason=reason,
                    nodes=nodes, stats=stats)

    # Connectivity is a constraint on each EDITED prefix, not a new source gate.
    # An unsolvable source can become valid on its first wall removal. Geometry
    # or a blocked protected endpoint cannot be repaired by this operator.
    walls = source['wall_map']
    geometry = (source['width'] == source['height'] == 13 and len(walls) == 13
                and all(len(row) == 13 for row in walls))
    endpoints_in_bounds = all(len(p) == 2 and all(0 <= v < 13 for v in p)
                             for p in (source['agent_pos'], source['goal_pos']))
    if not geometry or not endpoints_in_bounds:
        return fallback('source_geometry_uneditable; original retained')
    ax, ay = source['agent_pos']; gx, gy = source['goal_pos']
    if walls[ay][ax] or walls[gy][gx] or (ax, ay) == (gx, gy):
        return fallback('source_protected_endpoints_uneditable; original retained')
    endpoints = {tuple(source['agent_pos']), tuple(source['goal_pos'])}

    def children(parent, count, stage):
        level = source if parent is None else nodes[parent]['Level']
        used = set() if parent is None else set(map(tuple, nodes[parent]['used']))
        rng = rng_factory(stage, identity_record(level))
        cells = [(r, c) for r in range(1, 12) for c in range(1, 12)
                 if (c, r) not in endpoints and (r, c) not in used]
        if len(cells) < edits_per_stage:
            return None
        result = []
        for child in range(count):
            for attempt in range(512):
                guard()
                stats['attempts'] += 1
                candidate = deepcopy(level)
                trace = []
                ok = True
                for index in rng.choice(len(cells), edits_per_stage, replace=False):
                    r, c = cells[int(index)]
                    old = bool(candidate['wall_map'][r][c])
                    candidate['wall_map'][r][c] = not old
                    trace.append(dict(row=r, col=c, old_tile=2 if old else 1,
                                      new_tile=1 if old else 2))
                    if not valid_record(candidate):
                        ok = False
                        break
                if not ok:
                    stats['invalid'] += 1
                    continue
                fingerprint = identity_record(candidate)
                if fingerprint in seen:
                    stats['duplicates'] += 1
                    continue
                persistent = used | {(t['row'], t['col']) for t in trace}
                depth = edits_per_stage if parent is None else 2*edits_per_stage
                hamming = sum(a != b for ra, rb in zip(source['wall_map'], candidate['wall_map'])
                              for a, b in zip(ra, rb))
                if len(persistent) != depth or hamming != depth:
                    raise RuntimeError('Persistent mask/Hamming violation')
                screen = evaluate(candidate, len(nodes), 10)
                if screen['n'] != 10 or not 0 <= screen['successes'] <= 10:
                    raise IncompleteScreen('screen must contain 10 complete Bernoulli episodes')
                seen.add(fingerprint)
                idx = len(nodes)
                nodes.append(dict(Level=candidate, depth=depth, parent=parent,
                                  used=sorted(persistent), trace=trace, attempt=attempt,
                                  sha256=fingerprint, screen=screen))
                result.append(idx)
                break
            else:
                stats['shortfall'] += 1
                return None
        return result

    try:
        first = children(None, 16, 1)
        if first is None:
            return fallback('stage1_proposal_shortfall')
        parents = sorted(first, key=lambda i: (abs(nodes[i]['screen']['successes']-5), i))[:4]
        for parent in parents:
            if children(parent, 4, 2) is None:
                return fallback('stage2_proposal_shortfall')
    except IncompleteScreen as error:
        return fallback(str(error))
    if len(nodes) != 32:
        raise RuntimeError('G12 quota violation')
    winner = min(range(32), key=lambda i: (abs(nodes[i]['screen']['successes']-5), i))
    return dict(source=source, replacement=nodes[winner]['Level'], reason=None,
                winner=winner, parents=parents, nodes=nodes, stats=stats)
