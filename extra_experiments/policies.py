import math
from chapter_05_teacher_generator_solver.teacher import UniformTeacher

class FlatAdaptiveTeacher(UniformTeacher):
    def pool_probabilities(self,obs):
        assert len(obs)==len(self.actions)==48 and all(0<=x<=1 for x in obs)
        groups=[a['metric_id'] for a in self.actions]
        counts=[groups.count(g) for g in groups]
        prior=[1/(5*n) for n in counts]
        scores=[p*(1-p) for p in [(30*x+1)/32 for x in obs]]
        z=max(scores)
        w=[math.exp((s-z)/.05)/n for s,n in zip(scores,counts)]
        total=sum(w)
        probs=[.85*x/total+.15*b for x,b in zip(w,prior)]
        assert abs(sum(probs)-1)<1e-12 and all(p>0 for p in probs)
        return probs
    def sample_pool(self,obs):
        probs=self.pool_probabilities(obs)
        ids=self.rng.choices(range(len(self.actions)),weights=probs,k=2000)
        for i in ids:self.action_counts[i]+=1
        self.last_choice=dict(selection_policy='flat_adaptive_group_size_corrected',target_probabilities=probs)
        return ids,probs

def sample_pool(teacher,obs):
    if isinstance(teacher,FlatAdaptiveTeacher):return teacher.sample_pool(obs)
    groups=[a['metric_id'] for a in teacher.actions]
    probs=[1/(5*groups.count(g)) for g in groups]
    ids=[teacher.choose(obs) for _ in range(2000)]
    return ids,probs
