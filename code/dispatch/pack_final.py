"""Package immutable result JSONs separately from logs, checkpoints and work files."""
import argparse
from pathlib import Path
import json
import os
import tarfile
import time
from common_v3 import ROOT, atomic, sha

runs=ROOT/'runs'
out=runs/'archives'
control=runs/'control'/'final'
plans={'comm':{'comm':12150},'pybullet':{'pybullet':1880},
       'probe_latency':{'probe':75,'latency':25,'timing':43,'timing_symmetric':460,'control/diagnostic_graphs':4}}


def pack(tag):
    files=[]
    if tag=='probe_latency':
        mismatch=json.loads((runs/'analysis'/'mismatch_summary.json').read_text())
        result=json.loads((runs/'analysis'/'trajectory_parity.json').read_text())
        assert len(mismatch)==result['pairs']-result['matches']
        plans[tag]['parity_replay']=4*len(mismatch)
    for stage,count in plans[tag].items():
        batch=sorted((runs/stage).glob('*.npz' if stage=='control/diagnostic_graphs' else '*.json'))
        assert len(batch)==count,(stage,len(batch))
        files.extend(batch)
    name=out/(tag+'.tar.gz')
    index=control/(tag+'_members.json')
    hashes={str(f.relative_to(runs)):sha(f) for f in files}
    if name.exists():
        assert json.loads(index.read_text())==hashes
    else:
        temp=name.with_suffix('.part')
        with tarfile.open(temp,'w:gz',compresslevel=5) as tar:
            for f in files:
                tar.add(f,str(f.relative_to(runs)),recursive=False)
        atomic(index,hashes)
        os.replace(temp,name)
    print(time.strftime('%F %T'),name,len(files),sha(name),flush=True)


def manifest():
    audit=json.loads((runs/'analysis'/'sha256.json').read_text())
    for path,expected in audit.items():
        if sha(runs/path)!=expected:
            raise ValueError(f'analysis input changed: {path}')
    files=[runs/'complexity.json']
    for folder,glob in [('analysis','*.json'),('probe','*.json'),('latency','*.json'),
                        ('push_training','*.json'),('push_training','*.npz')]:
        files.extend(sorted((runs/folder).glob(glob)))
    files.extend([out/(tag+'.tar.gz') for tag in plans])
    for pattern in ('*.json','*.csv','*.log','*.txt'):
        files.extend(sorted(f for f in control.glob(pattern) if f.name not in ('pack.log','manifest.json','watch.log')))
    for stage in ['comm','pybullet','probe_latency']:
        assert (control/(stage+'_members.json')).is_file()
    assert len(list((runs/'push_training').glob('*.npz')))==6
    for name in ('training_curves','training_block_summary','statistics','sha256','trajectory_parity','coverage_summary'):
        assert (runs/'analysis'/(name+'.json')).is_file()
    assert all(f.is_file() for f in files)
    atomic(control/'manifest.json',{str(f.relative_to(runs)):sha(f) for f in files})
    print('verified file count',len(files),'manifest sha256',sha(control/'manifest.json'))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--formal-only',action='store_true',
                        help='Archive formal timing without the historical interrupted pilot.')
    parser.add_argument('tags',nargs='+',choices=[*plans,'manifest'])
    args=parser.parse_args()
    if args.formal_only:
        for stage in ('timing','control/diagnostic_graphs'):
            del plans['probe_latency'][stage]
    out.mkdir(exist_ok=True)
    for tag in args.tags:
        if tag=='manifest':
            manifest()
        else:
            pack(tag)
