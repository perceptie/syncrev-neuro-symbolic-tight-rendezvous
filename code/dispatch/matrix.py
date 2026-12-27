"""Final V3 design. Preserve the locked kernel provenance and hash this extension in cell inputs."""
from collections import defaultdict, Counter
import json
from importlib import metadata
import sys
import time
from pathlib import Path
from multiprocessing import get_context
import argparse

from common_v3 import SEEDS, ROOT, atomic, cell, canonical, env_flags, provenance
import run_v3_comm_eval as comm
import run_v3_pybullet as bullet
from syncrev import h2_run, c2_physics

RUNS=ROOT/'runs'
SOURCE=Path(__file__).resolve()
SOFT='tgsr_mixed'
STRICT='tgsr_mixed_strict'
CONTROLLERS=(SOFT,STRICT,'syncrev_m','h1_cosy_m','pcfa')
STATIC=(SOFT,STRICT,'tgsr_strict_h','h1_cosy_h','h1_cosy_m','syncrev_h','syncrev_m',
        'heteromrta_norev_h','heteromrta_norev_m','pcfa')


def communication():
    for name in CONTROLLERS:
        for seed in [None] if name=='pcfa' else SEEDS:
            base=dict(model=name,train_seed=seed)
            for cfg in comm.conditions():
                if (name in (SOFT,'pcfa') or cfg['suite'] in ('fusion','payload')
                    or (name==STRICT and cfg['suite'] in ('severity','loss'))):
                    yield dict(base,**cfg)
            if name not in (SOFT,'pcfa'):
                continue
            for protocol in ('severe','voi'):
                yield dict(base,suite='deletion',protocol=protocol)
            yield dict(base,suite='learned',protocol='severe')
            for protocol in ('learned_soft','learned_hard'):
                for ps in (11,22,33):
                    spec=dict(base,protocol=protocol,push_seed=ps)
                    yield dict(spec,suite='learned')
                    for b in (0,4,8,12,20):
                        yield dict(spec,suite='budget',budget=b)
                    for rate in (0.,.3,.6):
                        yield dict(spec,suite='silence',p_silent=rate)


def physics():
    yield from bullet.design(STATIC,SEEDS)
    for s in SEEDS:
        for mode in ('horizon','makespan'):
            for protocol in ('passive','critical','severe','generic'):
                yield dict(suite='shared',model=STRICT,train_seed=s,mode=mode,first=401,count=40,
                           protocol=protocol,push_seed=None,loss=0.,severity_noise=0.)


def fingerprint(sp):
    # Default points shared by multiple tables are one physical rollout.
    return (sp['model'],sp['train_seed'],sp['protocol'],sp.get('push_seed'),sp.get('budget',8),
            sp.get('p_silent',.3),sp.get('severity_noise',0.),sp.get('packet_loss',0.),
            sp.get('payload','full'),sp['suite']=='deletion')


def matrix(stage):
    groups=defaultdict(list)
    if stage=='comm':
        for sp in communication():
            for i in range(300001,300101,10):
                groups[fingerprint(sp)+(i,)].append(dict(sp,first=i,count=10))
    else:
        for sp in physics():
            for i in range(sp['first'],sp['first']+sp['count'],5):
                sub=dict(sp,first=i,count=5)
                groups[canonical(sub)].append(sub)
    jobs=list(groups.values())
    if stage=='comm':
        jobs.sort(key=lambda g:(g[0]['suite']!='deletion',g[0]['model']=='pcfa'))
    else:
        jobs.sort(key=lambda g:g[0]['mode']!='makespan')
    specs=[sp for g in jobs for sp in g]
    assert len({canonical(sp) for sp in specs})==len(specs)
    return jobs


def torch_free():
    assert 'torch' not in sys.modules and metadata.version('pybullet')=='3.2.7'


class Corridor(h2_run.CorridorEnv):
    def __init__(self,*args,**kwargs):
        global ACTIVE
        kwargs['team_gate']=GATE
        super().__init__(*args,**kwargs)
        assert self.team_gate==GATE
        ACTIVE=self

    def _public_eta(self,i,z):
        self.eta_count=getattr(self,'eta_count',0)+1
        return super()._public_eta(i,z)


def run_channel(*args,**kwargs):
    global ACTIVE
    try:
        result=h2_run.run(*args,**kwargs)
        assert result['protocol']==ACTIVE.protocol
        assert ACTIVE.gates.oracle_full_info==(ACTIVE.protocol=='oracle')
        result.update(metrics=ACTIVE.metrics(),team_gate=ACTIVE.team_gate,
                      eta_source='public_geometry_and_prior',eta_count=getattr(ACTIVE,'eta_count',0),
                      oracle_reference=bool(ACTIVE.gates.oracle_full_info))
        return result
    finally:
        ACTIVE=None


class Shared(c2_physics.SharedGate):
    def __init__(self,*args,**kwargs):
        torch_free()
        super().__init__(*args,**kwargs)
        # The base constructor uses soft for every reserve checkpoint.
        # Override before begin_epoch or any decision on the shared ledger.
        self.team_gate=GATE
        assert self.hz==60 and self.reserve_graph==(GATE is not None)

    def metrics(self):
        m=super().metrics()
        m['contact_point_steps']=int(self.contact_steps)
        return m


class Static(bullet.PhysicsEnv):
    def __init__(self,*args,**kwargs):
        torch_free()
        super().__init__(*args,**kwargs)
        assert self.hz==60 and self.team_gate==GATE
        assert self.limit==(120 if self.mode=='horizon' else 360)

    def metrics(self):
        m=super().metrics()
        m['contact_point_steps']=int(self.contact_steps)
        return m


def physical_row(fn,*args,**kwargs):
    torch_free()
    row=fn(*args,**kwargs)
    torch_free()
    assert row['torch_loaded'] is False
    row.update(pybullet=metadata.version('pybullet'),hz=60,team_gate=GATE)
    return row


def install():
    torch_free()
    h2_run.CorridorEnv=Corridor
    comm.run=run_channel
    c2_physics.SharedGate=Shared
    bullet.PhysicsEnv=Static
    static,shared=bullet.run_static,bullet.one
    bullet.run_static=lambda *a,**kw:physical_row(static,*a,**kw)
    bullet.one=lambda *a,**kw:physical_row(shared,*a,**kw)
    def stamped(root,stage,spec,fn,inputs):
        return cell(root,stage,spec,fn,[*inputs,SOURCE])
    comm.cell=bullet.cell=stamped


def job(group):
    global GATE
    sp=group[0]
    GATE=env_flags(sp['model']).get('team_gate')
    t=time.monotonic()
    if sp['suite'] in ('static','shared'):
        rows=bullet.execute(RUNS,sp,1)
        assert all(row['hz']==60 and row['pybullet']=='3.2.7' and not row['torch_loaded'] for row in rows)
    else:
        args={k:v for k,v in sp.items() if k not in ('first','count')}
        rows=comm.execute(RUNS,args,sp['first'],sp['count'],1)
        if len(group)>1:
            inputs=[SOURCE]
            if sp['train_seed'] is not None:
                inputs.append(comm.checkpoint(RUNS,sp['model'],sp['train_seed']))
            if sp.get('push_seed'):
                inputs.append(comm.gate_file(RUNS,sp['protocol'],sp['push_seed']))
            for other in group[1:]:
                assert fingerprint(other)==fingerprint(sp)
                same=cell(RUNS,'comm',other,lambda:rows,inputs)
                assert canonical(same)==canonical(rows)
    assert [r['seed'] for r in rows]==list(range(sp['first'],sp['first']+sp['count']))
    return len(group),time.monotonic()-t


def main():
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=('bench','comm','pybullet','plan'))
    p.add_argument('--workers',type=int,default=64)
    a=p.parse_args()
    assert 1<=a.workers<=72 and __debug__
    if a.stage=='plan':
        for stage in ('comm','pybullet'):
            groups=matrix(stage)
            print(stage,len(groups),'unique batches',sum(map(len,groups)),'cells',
                  Counter((s['model'],s['suite']) for g in groups for s in g))
        return
    assert provenance()==json.loads((RUNS/'selected_sparse.json').read_text())['runtime']
    if a.stage=='bench':
        install()
        for group in matrix('comm'):
            if group[0]['suite']=='fusion' and group[0]['protocol']=='severe' and group[0]['model']==SOFT:
                print(group[0],job(group))
                break
        return
    for protocol in ('learned_hard','learned_soft'):
        for seed in SEEDS[:3]:
            assert comm.gate_file(RUNS,protocol,seed).with_suffix('.json').exists()
            comm.ensure_gate(RUNS,protocol,seed,1)
    groups=matrix(a.stage)
    atomic(RUNS/'control'/'final'/(a.stage+'_plan.json'),groups)
    t=last=time.monotonic()
    total=sum(map(len,groups))
    print(time.strftime('%F %T'),a.stage,len(groups),'jobs',total,'cells',a.workers,'shards')
    count=0
    with get_context('fork').Pool(a.workers,initializer=install,maxtasksperchild=80) as pool:
        for i,(num,elapsed) in enumerate(pool.imap_unordered(job,groups),1):
            count+=num
            if time.monotonic()-last>=180 or i in (1,10,64,200,len(groups)) or i%500==0:
                last=time.monotonic()
                print(time.strftime('%F %T'),a.stage,i,len(groups),count,total,'seconds',round(last-t,2),flush=True)
    assert count==total


if __name__=='__main__':
    main()
