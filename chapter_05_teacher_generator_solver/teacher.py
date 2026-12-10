"""5-group learnability teacher: structural metrics + wall density.

Equal group prior avoids overweighting groups with more discrete targets.
Each group chooses its most currently learnable target stochastically.
"""
import math,random
GROUPS=('shortest_path','cycles','dead_ends','junctions','wall_density')

class LearnabilityTeacher:
    def __init__(self,actions,seed=7601):
        self.actions=list(actions)
        assert len(self.actions)==48
        assert [a['id'] for a in actions]==list(range(len(actions)))
        assert sorted({a['metric_id'] for a in actions})==list(range(5))
        assert {a['metric_id']:a['metric'] for a in actions}==dict(enumerate(GROUPS))
        self.rng=random.Random(seed)
        self.action_counts=[0]*len(actions)
        self.last_choice=None

    def observation(self,success):
        assert len(success)==len(self.actions) and all(0<=x<=1 for x in success)
        return [float(x) for x in success]

    @staticmethod
    def distribution(scores,temperature=.05,epsilon=.15):
        assert scores
        z=max(scores);v=[math.exp((x-z)/temperature) for x in scores]
        return [(1-epsilon)*x/sum(v)+epsilon/len(v) for x in v]

    def probabilities(self,obs):
        groups=[[i for i,a in enumerate(self.actions) if a['metric_id']==m] for m in range(len(GROUPS))]
        assert all(groups)
        p=[(30*x+1)/32 for x in obs]
        l=[x*(1-x) for x in p]
        gp=self.distribution([max(l[i] for i in g) for g in groups])
        return groups,gp,[self.distribution([l[i] for i in group]) for group in groups]

    def choose(self,obs):
        groups,gp,tp=self.probabilities(obs)
        m=self.rng.choices(range(len(GROUPS)),weights=gp)[0]
        idx=self.rng.choices(groups[m],weights=tp[m])[0]
        self.action_counts[idx]+=1
        self.last_choice=dict(action=idx,metric_probabilities=gp,target_probabilities=tp[m],success=obs[idx],desired_success=.5)
        return idx

    def macro(self,obs):
        return sum(sum(obs[i] for i,a in enumerate(self.actions) if a['metric_id']==m)/sum(a['metric_id']==m for a in self.actions) for m in range(len(GROUPS)))/len(GROUPS)

def rank(successes,episodes,keep):
    assert 0<keep<=len(successes)
    assert all(int(x)==x and 0<=int(x)<=episodes for x in successes)
    return sorted(range(len(successes)),key=lambda i:(-int(successes[i])*(episodes-int(successes[i])),i))[:keep]


class UniformTeacher(LearnabilityTeacher):

    def choose(self, obs):
        assert len(obs) == len(self.actions)
        groups = [[i for i, a in enumerate(self.actions) if a['metric_id'] == m] for m in range(len(GROUPS))]
        assert all(groups)
        gp = [1.0 / len(GROUPS)] * len(GROUPS)
        m = self.rng.choices(range(len(GROUPS)), weights=gp)[0]
        tp = [1.0 / len(groups[m])] * len(groups[m])
        idx = self.rng.choices(groups[m], weights=tp)[0]
        self.action_counts[idx] += 1
        self.last_choice = dict(action=idx, metric_probabilities=gp, target_probabilities=tp, success=obs[idx], desired_success=0.5, selection_policy='uniform_group_uniform_target')
        return idx
