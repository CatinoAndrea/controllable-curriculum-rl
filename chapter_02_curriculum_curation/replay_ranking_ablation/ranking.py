"""Host-side ranking/telemetry; never consumes training or rollout RNG."""
import json
import math
import os
from pathlib import Path
import time

METHODS = ('F_MAX', 'DELTA_L', 'CURRENT_L')


def level_metrics(old, current):
    old, current = float(old), float(current)
    return dict(p_old=old, p_current=current, F=old-current,
                L_old=old*(1-old), L_current=current*(1-current),
                deltaL=current*(1-current)-old*(1-old))


def score(old, current, method):
    if method not in METHODS:
        raise ValueError(method)
    return level_metrics(old, current)[dict(F_MAX='F', DELTA_L='deltaL', CURRENT_L='L_current')[method]]


def rank_candidates(old, current, ids, method):
    """Rank ALREADY eligible candidates. Ties: ascending append-only buffer index.

    Eligibility is computed by the NumPy float32 mask in the trainer, not
    recomputed in Python double precision. F_MAX uses two np.argsort calls
    (including NumPy-version-dependent tie behavior).
    """
    if not (len(old) == len(current) == len(ids)) or len(set(ids)) != len(ids):
        raise ValueError('Mismatched arrays or duplicate buffer IDs')
    return sorted(range(len(ids)), key=lambda i: (-score(old[i], current[i], method), ids[i]))


def cycle_record(cycle, method, old, current, ids, selected, evaluated, target):
    if len(selected) > target or len(selected) != len(set(selected)):
        raise ValueError('Invalid selected indices')
    rows = [dict(buffer_id=int(ids[i]), **level_metrics(old[i], current[i]),
                 score=score(old[i], current[i], method)) for i in selected]
    record = dict(cycle=cycle, method=method, evaluated=evaluated, eligible=len(ids),
                  eligibility_rate=len(ids)/evaluated if evaluated else 0.,
                  selected_count=len(rows), fallback_count=target-len(rows),
                  extra_level_scoring_evaluations=evaluated, selected=rows)
    for label, values in [('eligible_score', [score(a,b,method) for a,b in zip(old,current)])] + [
            ('selected_'+key, [row[key] for row in rows])
            for key in ('p_old','p_current','F','L_old','L_current','deltaL','score')]:
        record[label+'_mean'] = sum(values)/len(values) if values else None
        record[label+'_min'] = min(values) if values else None
        record[label+'_max'] = max(values) if values else None
        record[label+'_std'] = (sum((v-record[label+'_mean'])**2 for v in values)/len(values))**.5 if values else None
    # Rank-only counterfactuals on this SAME policy/candidate pool, no rollouts.
    for other in ('DELTA_L','CURRENT_L'):
        indices = set(rank_candidates(old,current,ids,other)[:target])
        record['overlap_'+other] = len(indices.intersection(selected))/len(rows) if rows else None
    return record


def write_record(path, record):
    with open(path, 'a') as stream:
        stream.write(json.dumps(record, allow_nan=False)+'\n')
        stream.flush()


def write_identity(config, run, jax):
    if config['RANKING'] not in METHODS:
        raise ValueError('Unknown ranking')
    if config['REPLAY_FRACTION'] != .15:
        raise ValueError('Replay ranking uses the fixed 0-85-15 protocol')
    devices = jax.devices()
    if not devices or any(d.platform != 'gpu' for d in devices):
        raise RuntimeError('CUDA required; CPU fallback prohibited')
    identity = dict(config=config, devices=[str(d) for d in devices],
                    jax_version=jax.__version__, git_commit=os.environ.get('EXPERIMENT_COMMIT'),
                    image_id=os.environ.get('EXPERIMENT_IMAGE_ID'),
                    wandb_url=getattr(run, "url", None), training_seed=config['SEED'],
                    rollout_seed_protocol='Rollout keys derived from training seed; separate replay NumPy RNG initialized with the same seed',
                    created_unix=time.time())
    Path(config['IDENTITY_PATH']).write_text(json.dumps(identity, indent=2)+'\n')
