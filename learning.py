"""Paired one-reach policies. No gradients pass through the simulator."""
from copy import deepcopy
from time import perf_counter
import math
import torch
from torch import nn
from arm import Arm,FRAMES

TOLERANCE=.05
THRESHOLD=.8
PAIRS=32
BATCH=PAIRS*2
TEST=256
METHODS=[
    dict(id="original",name="Original goal",color="#2563b4",detail="The network compares the errors from two attempts with equal and opposite perturbations to estimate how to adjust its weights and reduce the distance to the target."),
    dict(id="relabel",name="Goal relabeling",color="#087c66",detail="The network uses the point the fingertip reached as its new goal and learns to reproduce the commands that got it there.")
]
SEEDS=(11,23,37,47,59)

def network(device):
    net=nn.Sequential(nn.Linear(3,64),nn.SiLU(),nn.Linear(64,64),nn.SiLU(),nn.Linear(64,5))
    return net.to(device)

def features(goal):
    return torch.stack(((goal[...,0]-.58)*2,goal[...,1]*1.6,(goal[...,2]-.5)*2),-1)

def reachable(arm,count,seed):
    # A sampled configuration is never exposed to either network.
    rng=torch.Generator(device='cpu').manual_seed(seed)
    out=[]
    need=count
    while need>0:
        n=min(128,need*2+16)
        u=(torch.rand((n,5),generator=rng)*2-1)*.84
        u=u.to(arm.device)
        # Same collision filter as the evaluation. The full selected path is checked.
        pts,stop=arm.reach(u)
        good=(stop==FRAMES)&(pts[:,2]>.12)&(pts[:,2]<1.13)&(pts[:,0]>.04)
        valid=pts[good][:need]
        out.append(valid)
        need-=len(valid)
    return torch.cat(out)

class Learner:
    def __init__(self,initial,method,arm):
        self.net=deepcopy(initial)
        self.method=method
        self.arm=arm
        self.optim=torch.optim.Adam(self.net.parameters(),lr=.004)
        self.seconds=0.
    def train(self,goals,noise,sigma):
        # Both algorithms execute identical numbers of paired physical probes.
        self.optim.zero_grad(set_to_none=True)
        mu=self.net(features(goals))
        with torch.no_grad():
            actions=torch.cat([mu+sigma*noise,mu-sigma*noise]).tanh()
            reached,stop=self.arm.reach(actions)
        if self.method=="original":
            # Antithetic Monte Carlo gradient of the expected squared endpoint error.
            # No knowledge of inverse kinematics or derivative of the environment.
            plus,minus=reached.chunk(2)
            dp=(plus-goals).square().sum(-1)
            dm=(minus-goals).square().sum(-1)
            gradient=(dp-dm)[:,None]*noise/(2*sigma)
            loss=(mu*gradient).sum(-1).mean()
        else:
            # New forward pass, same weights, actually reached goal, original executed action.
            # Merely substituting reached for goals in the distance would give zero.
            reproduced=self.net(features(reached)).tanh()
            loss=(reproduced-actions).square().sum(-1).mean()
        loss.backward()
        self.optim.step()

    @torch.no_grad()
    def evaluate(self,goals,examples=0):
        actions=self.net(features(goals)).tanh()
        reached,stops=zip(*(self.arm.reach(a) for a in actions.split(64)))
        d=torch.linalg.vector_norm(torch.cat(reached)-goals,dim=1)
        if not torch.isfinite(d).all():raise ArithmeticError("Non-finite endpoint")
        result=dict(success=float((d<=TOLERANCE).float().mean()),mae=100*float(d.mean()),
                    blocked=float((torch.cat(stops)<FRAMES).float().mean()))
        trials=[]
        if examples:
            batch=actions[:examples]
            _,q,stop=self.arm.record(self.arm.home.expand(examples,-1),self.arm.controls(batch))
            for angles,t in zip(q.cpu().numpy(),stop.tolist()):
                trials.append(dict(q=angles.round(5).tolist(),blocked=t<FRAMES))
        return result,trials

def sync(device):
    if device.type=='cuda': torch.cuda.synchronize(device)

def pairs(arm,seed):
    torch.manual_seed(seed)
    original=network(arm.device)
    return [Learner(original,m['id'],arm) for m in METHODS]

def round_inputs(arm,seed,steps,train_goals):
    rng=torch.Generator(device='cpu').manual_seed(7401+seed)
    i=torch.randint(len(train_goals),(steps,PAIRS),generator=rng)
    noise=torch.randn((steps,PAIRS,5),generator=rng)
    return train_goals[i.to(arm.device)],noise.to(arm.device)

def advance(arm,players,inputs,start,end,steps,flip):
    goals,noise=inputs
    for player in players[::(-1 if flip else 1)]:
        sync(arm.device)
        begin=perf_counter()
        for i in range(start,end):
            sigma=.07+.30*max(0.,1-i/steps)
            if i>=steps:
                # Same continuation for both methods, anneal after the primary budget.
                ratio=max(0.,1.-(i-steps)/2400)
                player.optim.param_groups[0]["lr"]=.0003+.0037*ratio
                sigma=.018+.052*ratio
            player.train(goals[i],noise[i],sigma)
        sync(arm.device)
        player.seconds+=perf_counter()-begin

