"""Reproducible paired experiment on CUDA. No dependency on a game."""
import json, os, time, sys, statistics as stats
from pathlib import Path
import torch
from arm import HOME,MIN,MAX,Arm
from learning import (TOLERANCE,THRESHOLD,BATCH,TEST,METHODS,SEEDS,
                      reachable,pairs,round_inputs,advance)

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results'
PRIMARY=1800
STEPS=PRIMARY+2400
CHECK=50
EXAMPLES=6
TRAIN_SET=4096

def compact(x):
    return json.dumps(x,ensure_ascii=False,allow_nan=False,separators=(',',':'))

def save(path,text):
    tmp=path.with_suffix(path.suffix+'.part')
    tmp.write_text(text,encoding='utf-8')
    for retry in range(10):
        try:
            os.replace(tmp,path)
            return
        except PermissionError:
            if retry==9:raise
            time.sleep(.05)

def summarize(rows,method):
    curves=[r['curve'] for r in rows if r['id']==method]
    ends=[c[-1] for c in curves]
    med=lambda key:stats.median(x[key] for x in ends)
    hits=[]
    for c in curves:
        for i in range(len(c)-2):
            if all(p['success']>=THRESHOLD for p in c[i:i+3]):
                hits.append(c[i])
                break
    def at(key):
        return stats.median(x[key] for x in hits) if len(hits)>len(curves)/2 else None
    rates=[p['success'] for p in ends]
    return dict(id=method,success=med('success'),lo=min(rates),hi=max(rates),
                mae=med('mae'),seconds=med('seconds'),hits=len(hits),
                reachEpisodes=at('episodes'),reachSeconds=at('seconds'))

def make_report(report):
    template=(ROOT/'report_template.html').read_text(encoding='utf-8-sig')
    if template.count('__DATA__')!=1: raise ValueError('Invalid report template.')
    save(ROOT/'report.html',template.replace('__DATA__',compact(report)))

def train(update=None):
    if not torch.cuda.is_available():
        raise RuntimeError('This experiment requires an NVIDIA GPU and a CUDA-enabled build of PyTorch.')
    OUT.mkdir(exist_ok=True)
    label=torch.cuda.get_device_name(0)
    print(label,flush=True)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    arm=Arm('cuda')
    gtrain=reachable(arm,TRAIN_SET,938253)
    test=reachable(arm,TEST,991334)
    if len(torch.unique(torch.cat((gtrain,test)),dim=0))!=TRAIN_SET+TEST:
        raise ValueError('Duplicate target detected.')
    recording=dict(methods=METHODS,seeds=list(SEEDS),examples=test[:EXAMPLES].tolist(),
                   tolerance=TOLERANCE,home=HOME,ranges=list(zip(MIN,MAX)),stages=[])
    rows=[]
    weights={}
    warm=pairs(arm,104)
    advance(arm,warm,round_inputs(arm,104,4,gtrain),0,4,4,False)
    primary=[]
    for k,seed in enumerate(SEEDS):
        players=pairs(arm,seed)
        first=round_inputs(arm,seed,PRIMARY,gtrain)
        tail=round_inputs(arm,seed+2000,STEPS-PRIMARY,gtrain)
        inputs=tuple(torch.cat((x,y)) for x,y in zip(first,tail))
        group={p.method:dict(id=p.method,seed=seed,curve=[]) for p in players}
        for tick in range(0,STEPS+1,CHECK):
            if tick:
                advance(arm,players,inputs,tick-CHECK,tick,PRIMARY,(tick//CHECK+k)%2)
            step=dict(seed=seed,episodes=tick*BATCH,success={},trials={})
            for p in players:
                result,trials=p.evaluate(test,EXAMPLES)
                result.update(episodes=tick*BATCH,seconds=round(p.seconds,6))
                group[p.method]['curve'].append(result)
                step['success'][p.method]=result['success']
                step['trials'][p.method]=trials
            if tick==PRIMARY:
                for p in players:
                    primary.append(dict(id=p.method,seed=seed,curve=group[p.method]['curve'].copy()))
                    weights[f"{p.method}_{seed}_primary"]={name:x.detach().cpu().clone() for name,x in p.net.state_dict().items()}
            if tick%300==0 or tick in (50,100,200,400,500,700,800,1000):
                recording['stages'].append(step)
            desc=f"Run {k+1} of {len(SEEDS)} · {tick*BATCH:,} attempts per method"
            if update:update((k+tick/STEPS)/len(SEEDS),desc,step)
            if tick%300==0:
                print(desc,'  '.join(f"{p.method} {step['success'][p.method]:.1%}" for p in players),flush=True)
        for p in players:
            weights[f"{p.method}_{seed}"]={name:x.detach().cpu() for name,x in p.net.state_dict().items()}
        rows.extend(group.values())
    summary=[summarize(rows,m['id']) for m in METHODS]
    report=dict(title='Motion Workshop',rule='An attempt counts as a hit if the index fingertip ends within 5 cm of the original target. Each evaluation uses 256 held-out targets with no exploration noise.',
                methods=METHODS,seeds=list(SEEDS),threshold=THRESHOLD,runs=rows,summary=summary,
                notes=[
                    'Every attempt starts from the same pose. The network issues five commands at once, and the servos execute them over one simulated second. Both networks in each pair start with identical weights.',
                    'Each update uses 32 targets and two attempts per target with equal and opposite perturbations. Both methods use the same targets, random numbers, network size and number of attempts.',
                    'We evaluate both models every 3,200 attempts. The hit rate must reach at least 80% in three consecutive evaluations. We record the first of those three as the point when the model reached the threshold.',
                    'Timing includes physics simulation and weight updates during training on the '+label+'. It excludes target generation, warm-up, evaluation, rendering and recording.',
                    'The test measures how accurately the arm reaches a point from a fixed starting pose. It does not assess transfer to a different physics model, holding an object, or following an arbitrary path.'])
    report['primary']=[summarize(primary,m['id']) for m in METHODS]
    report['primaryEpisodes']=PRIMARY*BATCH
    report['notes'].insert(0,'Hit rates after 115,200 attempts per method — '+ ' · '.join(m['name']+' '+format(s['success'],'.1%') for m,s in zip(METHODS,report['primary']))+'. Both networks then followed the same schedule for reducing the learning rate and the size of the random perturbations.')
    torch.save(weights,OUT/'weights.pt.part')
    os.replace(OUT/'weights.pt.part',OUT/'weights.pt')
    save(OUT/'metrics.json',json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False))
    save(OUT/'recording.js','window.RECORDING='+compact(recording)+';')
    make_report(report)
    print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)
    return report

if __name__=='__main__':train()

