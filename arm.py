"""Spatial position servos and rigid capsule links, in metres and degrees."""
import math
import torch

# Base yaw, shoulder, elbow, distal link, palm roll, five curl values, finger convergence.
HOME = (0., 53., -72., 10., 0., 12., 12., 12., 12., 12., 0.)
MIN = (-165., -65., -154., -145., -140., 0., 0., 0., 0., 0., -35.)
MAX = (165., 125.,  120.,  145.,  140., 100.,100.,100.,100.,100.,50.)
FRAMES = 36
DT = 1.0 / FRAMES
TIP = 13  # last phalanx of index finger
GROUPS = [0,1,2]+[3]*5+sum(([k]*3 for k in range(4,9)),[])
RADII = [.029,.025,.021]+[.008]*5+[.008,.007,.0065]*5
# Each link is a segment between two joint ids. Exclude only the local hinge.
BONES = [(0,1),(1,2),(2,3)]+[(3,k) for k in range(4,9)]
for finger in range(5):
    j=9+finger*3
    BONES.extend([(4+finger,j),(j,j+1),(j+1,j+2)])
PAIRS = [(i,j) for i,a in enumerate(BONES) for j,b in enumerate(BONES)
         if i<j and not set(a).intersection(b)]

def squared_distance(a,b,c,d):
    # Convex quadratic on two finite segments. Check stationary point and
    # minimisers on all four edges, including parallel and collinear cases.
    def dot(u,v): return (u*v).sum(-1)
    u,v,r=b-a,d-c,a-c
    aa,bb,cc,dd,ee=dot(u,u),dot(u,v),dot(v,v),dot(u,r),dot(v,r)
    det=aa*cc-bb*bb
    s=((bb*ee-cc*dd)/det.clamp_min(1.e-20)).clamp(0,1)
    t=((bb*s+ee)/cc).clamp(0,1)
    s=((bb*t-dd)/aa).clamp(0,1)
    diff=r+s.unsqueeze(-1)*u-t.unsqueeze(-1)*v
    return dot(diff,diff)

class Arm:
    def __init__(self,device='cpu'):
        self.device=torch.device(device)
        def arr(x):return torch.tensor(x,device=self.device,dtype=torch.float32)
        self.home,self.qmin,self.qmax=map(arr,[HOME,MIN,MAX])
        self.lengths=arr([.34,.30,.21])
        self.roots=arr([[.052,-.079],[.103,-.042],[.111,-.013],[.104,.017],[.09,.046]])
        self.fingers=arr([[.036,.028,.023],[.046,.029,.024],[.050,.032,.026],
                          [.046,.031,.023],[.038,.023,.019]])
        self.bend=arr([[58,116,174],[73,151,207],[73,151,207],[73,151,207],[73,151,207]])
        self.splay=arr([-.40,1.,.34,-.34,-1.])
        self.offset=arr([-38.,0.,0.,0.,0.])
        self.rad=arr(RADII)
        self.g=arr(GROUPS)
        self.i,self.j=torch.tensor(PAIRS,device=self.device).T.contiguous()
        self.r2=(self.rad[self.i]+self.rad[self.j]+.00035).square()
        self.phase=self.phases(FRAMES)

    def phases(self,n):
        t=torch.linspace(0,1,n+1,device=self.device)
        return (t*t*(3-2*t))[None,:,None]

    def controls(self,act):
        # Five bounded commands. Training uses a common finger flexor.
        yaw,shoulder,elbow,wrist,grip=act.unbind(-1)
        close=45+grip*43
        return torch.stack([yaw*90,55+40*shoulder,-75+54*elbow,4+39*wrist,
                            yaw*0,close,close,close,close,close,yaw*0],-1)

    def fk(self,q):
        # q may have any number of leading dimensions. Palm frame is orthonormal.
        ang=q*math.pi/180.
        yaw=ang[...,0]
        cy,sy=yaw.cos(),yaw.sin()
        pitch=ang[...,1:4].cumsum(-1)
        h=pitch.cos()*self.lengths
        z=pitch.sin()*self.lengths
        delta=torch.stack([cy[...,None]*h,sy[...,None]*h,z],-1)
        p0=torch.stack([yaw*0,yaw*0,yaw*0+.25],-1).unsqueeze(-2)
        joints=torch.cat((p0,p0+delta.cumsum(-2)),-2)
        forward=delta[...,-1,:]/.21
        side=torch.stack([-sy,cy,yaw*0],-1)
        up=torch.linalg.cross(forward,side)
        roll=ang[...,4:5]
        side,up=side*roll.cos()+up*roll.sin(),up*roll.cos()-side*roll.sin()
        w=joints[...,-1:,:]
        knuckle=w+self.roots[:,0:1]*forward.unsqueeze(-2)+self.roots[:,1:2]*side.unsqueeze(-2)
        az=((q[...,10:11]*self.splay+self.offset)*math.pi/180.)[...,None]
        fingers=az.cos()*forward.unsqueeze(-2)+az.sin()*side.unsqueeze(-2)
        theta=q[...,5:10,None]*(math.pi/18000.)*self.bend
        offsets=(theta.cos()*self.fingers)[...,None]*fingers.unsqueeze(-2)-(theta.sin()*self.fingers)[...,None]*up[...,None,None,:]
        ends=knuckle.unsqueeze(-2)+offsets.cumsum(-2)
        starts=torch.cat([knuckle.unsqueeze(-2),ends[...,:2,:]],-2)
        a=torch.cat([joints[...,:-1,:],w.expand_as(knuckle),starts.flatten(-3,-2)],-2)
        b=torch.cat([joints[...,1:,:],knuckle,ends.flatten(-3,-2)],-2)
        return a,b

    def blocked(self,a,b):
        floor=(torch.minimum(a[...,2],b[...,2])<self.rad+.00035).any(-1)
        left,right=self.i,self.j
        gap=squared_distance(a.index_select(-2,left),b.index_select(-2,left),
                             a.index_select(-2,right),b.index_select(-2,right))
        return floor | (gap < self.r2).any(-1)

    def path(self,initial,goal,n=FRAMES):
        goal=goal.clamp(self.qmin,self.qmax)
        phase=self.phase if n==FRAMES else self.phases(n)
        q=initial[:,None,:]+phase*(goal-initial)[:,None,:]
        a,b=self.fk(q)
        bad=self.blocked(a,b)
        stop=(~bad).long().cumprod(1).sum(1).sub(1).clamp(min=0)
        return q,a,b,stop

    def reach(self,actions):
        q,a,b,stop=self.path(self.home.expand(actions.shape[0],-1),self.controls(actions))
        ix=stop[:,None,None].expand(-1,1,3)
        return b[:,:,TIP].gather(1,ix).squeeze(1),stop

    def record(self,initial,final,n=FRAMES):
        q,a,b,stop=self.path(initial,final,n)
        t=torch.arange(n+1,device=self.device)[None,:].minimum(stop[:,None])
        batch=torch.arange(len(final),device=self.device)[:,None]
        radii=self.rad.expand(a.shape[:-1])
        g=self.g.expand_as(radii)
        seg=torch.cat([a,b,radii[...,None],g[...,None]],-1)[batch,t]
        return seg,q[batch,t],stop

