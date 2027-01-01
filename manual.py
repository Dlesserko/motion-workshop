"""Manual use of the same capped position servos and capsule contacts."""
import math
import torch
from arm import Arm

def move(arm,initial,goal):
    q=torch.tensor([initial,goal],dtype=torch.float32)
    if q.shape!=(2,11) or not torch.isfinite(q).all():
        raise ValueError('Each pose must contain 11 finite numbers.')
    if (q<arm.qmin).any() or (q>arm.qmax).any():
        raise ValueError('The requested pose exceeds a joint limit.')
    delta=(q[0]-q[1]).abs()
    # Ignore base yaw in the contact bound. Rotating around Z preserves every gap.
    arc=(sum(float(delta[i])*lever for i,lever in enumerate([0,1.10,.75,.45,.24],0))
         +float(delta[5:10].max())*.34+float(delta[10])*.12)*math.pi/180.
    # Peak derivative of cubic position law is 1.5. Subdivide long slider jumps.
    n=max(1,math.ceil(1.5*arc/.003))
    pos,a,b,stop=arm.path(q[:1],q[1:],n)
    if bool(arm.blocked(a[:,0],b[:,0])[0]):
        raise ValueError('The starting pose already has a collision.')
    t=int(stop[0])
    return dict(end=(q[1] if t==n else pos[0,t]).tolist(),blocked=t<n)

