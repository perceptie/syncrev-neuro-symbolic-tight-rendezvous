"""Resumable per-mission extension of latency_v3. GPU processes each hold a single exclusive lease."""
import argparse
import json
import os
import time
from pathlib import Path
from multiprocessing import get_context
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor
from threading import Event

from common_v3 import ROOT, SEEDS, SCALES, atomic, cell, checkpoint, provenance, sha
from run_v3_core_eval import large_options

RUNS = ROOT / 'runs'
NAME = 'tgsr_mixed'
PAIRS = [(s,n,m,limit,seed) for n,m in reversed(SCALES) for s in SEEDS
         for limit in (None,16) for seed in range(200201,200202 if n==150 and limit is None else 200206)]
SOURCE = sha(Path(__file__))


@contextmanager
def measure_native():
    """One entry per decision including zeros if prospective is not invoked."""
    from syncrev import cosy
    from syncrev.env import SyncRevEnv
    original = cosy._native
    observe = SyncRevEnv.get_agent_obs
    times = []
    calls = []
    def extract(*args):
        start = time.perf_counter_ns()
        original(*args)
        times[-1] += (time.perf_counter_ns()-start)/1e6
        calls[-1] += 1
    def obs(env,i):
        times.append(0.)
        calls.append(0)
        return observe(env,i)
    try:
        cosy._native = extract
        SyncRevEnv.get_agent_obs = obs
        yield times,calls
    finally:
        cosy._native = original
        SyncRevEnv.get_agent_obs = observe


def data_for(pair, device, gpu=None):
    from latency_v3 import mission, assert_idle, cpu_name
    s,n,m,limit,seed = pair
    path = checkpoint(RUNS, NAME, s, 'pt')
    spec = dict(model=NAME, train_seed=s,n=n,m=m,k=limit,rank='eta',seed=seed,
                suite='timing',device=device,uuid=gpu,driver=SOURCE)
    def collect():
        import torch
        def guard():
            while not stop.wait(25):
                assert_idle(gpu)
        if gpu:
            assert_idle(gpu)
        stop=Event()
        with ThreadPoolExecutor(1) as pool:
            watcher = pool.submit(guard) if gpu else None
            try:
                with measure_native() as (times,calls):
                    row = mission(NAME,seed,large_options(n,m),path,device,limit,'eta',True)
            finally:
                stop.set()
            if watcher:
                watcher.result()
                assert_idle(gpu)
        row['obs_ms'] = row.pop('cosy_ms')
        row['cosy_ms'] = times
        row['native_calls'] = sum(calls)
        row['hardware'] = torch.cuda.get_device_name(device) if gpu else cpu_name()
        assert len(times)==len(row['latency_ms'])==len(row['obs_ms'])
        assert sum(calls)>0 and all(0<=t<=o<=a for t,o,a in zip(times,row['obs_ms'],row['latency_ms']))
        return row
    return cell(RUNS,'timing',spec,collect,[path])


def run_one(pair):
    start = time.monotonic()
    row = data_for(pair, DEVICE, GPU)
    print(time.strftime('%F %T'),DEVICE,pair,len(row['latency_ms']),row['trajectory'][:12],
          'seconds',round(time.monotonic()-start,2),flush=True)


def init_cpu(pool):
    os.sched_setaffinity(0,{pool.get()})
    import torch
    torch.set_num_threads(1)


def collect_all(args):
    global DEVICE, GPU
    DEVICE = args.device
    GPU = args.uuid
    selection = json.loads((RUNS/'selected_sparse.json').read_text())
    assert selection['runtime']==provenance() and selection['winner']['rank']=='eta' and selection['winner']['k']==16
    print(time.strftime('%F %T'),len(PAIRS),DEVICE,GPU,SOURCE)
    if DEVICE=='cpu':
        assert not GPU
        ctx = get_context('fork')
        q = ctx.Queue()
        for cpu in args.cpus:
            q.put(cpu)
        with ctx.Pool(len(args.cpus),init_cpu,(q,)) as pool:
            for _ in pool.imap_unordered(run_one, PAIRS):
                pass
    else:
        from latency_v3 import assert_idle, acquire
        assert os.environ['CUDA_VISIBLE_DEVICES']==GPU and DEVICE in ('cuda:0','cuda:1')
        assert_idle(GPU)
        import torch
        torch.set_num_threads(1)
        # A singleton visible UUID is always addressed as logical device 0.
        physical=DEVICE
        assert physical=='cuda:0', 'set up physical-to-logical mapping before using a second GPU'
        with acquire(DEVICE,exclusive=True,blocking=False):
            props=torch.cuda.get_device_properties(DEVICE)
            assert str(props.uuid).removeprefix('GPU-')==GPU.removeprefix('GPU-')
            print(props.name,props.uuid)
            torch.cuda.set_per_process_memory_fraction(1536*2**20/props.total_memory,DEVICE)
            for pair in PAIRS:
                run_one(pair)
    print('completed',DEVICE,len(PAIRS))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('device')
    p.add_argument('--uuid')
    p.add_argument('--cpus',nargs='+',type=int)
    collect_all(p.parse_args())
