"""Independent geometry and reproducibility checks on the supplied data."""
import json
from pathlib import Path
import numpy as np
import torch
from arm import Arm, HOME, GROUPS, TIP, FRAMES, PAIRS
from learning import METHODS, SEEDS, network, reachable, features, TOLERANCE, TEST, pairs
from train import ROOT, OUT, PRIMARY, STEPS, BATCH, summarize
from manual import move
from verify_geometry import verify

def as_sticks(arm,q):
    a,b=arm.fk(q)
    return torch.cat([a,b,arm.rad.expand(a.shape[:-1])[...,None],
                      arm.g.expand(a.shape[:-1])[...,None]],-1).numpy()

def test_manual(arm):
    folded=[38,88,108,142,55,74,41,91,31,36,-7]
    goals=[[*HOME[:10],50.],folded,[0.,-65.,*HOME[2:]],[*HOME[:5],100.,100.,100.,100.,100.,0.]]
    paths=[]
    for i,g in enumerate(goals):
        end=move(arm,HOME,g)
        assert end['blocked']==(i<3),end
        reverse=move(arm,end['end'],HOME)
        assert not reverse['blocked']
        paths.append(end['end'])
        if i<3:
            raw=arm.home+(torch.tensor(g)-arm.home)*arm.phases(128)[0]
            segments=as_sticks(arm,raw)
            check=verify(segments[None])
            if i<2:
                assert check['capsules']['gap_m']<0
                links=check['capsules']['pair']
                if i==0:assert min(links)>=8 and GROUPS[links[0]]!=GROUPS[links[1]]
                if i==1:assert min(links)<3
            else:assert check['floor']['gap_m']<0
    q=arm.home+(torch.tensor(paths)-arm.home)[:,None,:]*arm.phases(256)
    checked=verify(as_sticks(arm,q))
    assert checked['ok'],checked
    return checked

def test_recording(arm,rec):
    records=[t for s in rec['stages'] for values in s['trials'].values() for t in values]
    q=torch.tensor([t['q'] for t in records])
    assert q.shape[1:]==(FRAMES+1,11)
    assert (q[:,0]-arm.home).abs().max()<1.e-5
    output=verify(as_sticks(arm,q))
    assert output['ok'],output
    assert output['pair_checks']==len(records)*(FRAMES+1)*len(PAIRS)
    return output

def test_weights(rec,report):
    arm=Arm('cuda')
    goals=reachable(arm,TEST,991334)
    assert torch.allclose(goals[:len(rec['examples'])],torch.tensor(rec['examples'],device=arm.device))
    params=torch.load(OUT/'weights.pt',map_location='cpu',weights_only=True)
    tested=0
    for seed in SEEDS:
        for actor in pairs(arm,seed):
            run=next(r for r in report['runs'] if r['seed']==seed and r['id']==actor.method)
            for n in sorted(set((0,report.get('primaryEpisodes',0),run['curve'][-1]['episodes']))):
                if n:
                    tag='_primary' if n<run['curve'][-1]['episodes'] else ''
                    actor.net.load_state_dict(params[f"{actor.method}_{seed}"+tag])
                result,trials=actor.evaluate(goals,len(rec['examples']))
                point=next(p for p in run['curve'] if p['episodes']==n)
                assert abs(result['mae']-point['mae'])<.001 and result['success']==point['success']
                stage=next(s for s in rec['stages'] if s['seed']==seed and s['episodes']==n)
                assert stage['success'][actor.method]==point['success']
                for x,y in zip(trials,stage['trials'][actor.method],strict=True):
                    assert x['blocked']==y['blocked'] and np.allclose(x['q'],y['q'],atol=.0002)
                tested+=1
    for m in METHODS:
        assert summarize(report['runs'],m['id']) in report['summary']
    return tested

def main():
    torch.set_num_threads(2)
    arm=Arm()
    result=test_manual(arm)
    print('Manual collision cases OK',result,flush=True)
    report=json.loads((OUT/'metrics.json').read_text(encoding='utf-8'))
    rec=json.loads((OUT/'recording.js').read_text(encoding='utf-8').removeprefix('window.RECORDING=').removesuffix(';'))
    print('Weights and evaluation OK',test_weights(rec,report),flush=True)
    print('Independent recording validation',test_recording(arm,rec),flush=True)

if __name__=='__main__':main()

