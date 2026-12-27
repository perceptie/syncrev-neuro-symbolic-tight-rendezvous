"""Common-mission check on the largest timing runs. The legacy decision column indexes evaluation calls including diagnostic re-evaluations."""
import argparse,csv,gzip,io,json,tarfile
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--source',type=Path,help='Optional probe_latency.tar.gz to project')
p.add_argument('--file',type=Path,default=Path(__file__).with_name('timing.csv.gz'))
args=p.parse_args()
if args.source:
    buf=io.StringIO()
    w=csv.writer(buf,lineterminator='\n')
    w.writerow(['device','input','mission','train','decision','ms'])
    with tarfile.open(args.source) as t:
        for item in t:
            if not item.name.startswith('timing_symmetric/') or not item.isfile():continue
            cell=json.load(t.extractfile(item))
            s=cell['stamp']['spec']
            if s['n']!=150 or s['seed']!=200201:continue
            for j,ms in enumerate(cell['result']['latency_ms']):
                w.writerow([s['device'],'Full' if s['k'] is None else 'Top-K',s['seed'],s['train_seed'],j,ms])
    args.file.write_bytes(gzip.compress(buf.getvalue().encode(),mtime=0))
groups={}
with gzip.open(args.file,'rt') as f:
    for r in csv.DictReader(f):
        assert r['mission']=='200201'
        keys=(r['device'],r['input'])
        seq=groups.setdefault(keys,{}).setdefault(int(r['train']),[])
        assert len(seq)==int(r['decision'])
        seq.append(float(r['ms']))
assert len(groups)==4
for key,parts in sorted(groups.items()):
    assert sorted(parts)==[11,22,33,44,55]
    v=np.concatenate(list(parts.values()))
    print(*key,len(v),'evaluation calls including reply checks, median and 95th percentile (ms)',np.percentile(v,[50,95]).round(2))
