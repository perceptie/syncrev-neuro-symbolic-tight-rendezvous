"""Extract instance digests to verify paired designs. No local paths leave the archive."""
import argparse, csv, gzip, io, json, tarfile
from pathlib import Path
from collections import defaultdict
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--archive',type=Path,required=True)
parser.add_argument('--out',type=Path,required=True)
args=parser.parse_args()
identities=defaultdict(set)
counts=defaultdict(int)
with tarfile.open(args.archive) as arc:
    for entry in arc:
        if not entry.isfile():
            continue
        doc=json.load(arc.extractfile(entry))
        spec=doc['stamp']['spec']
        st=spec['settings']
        for run in doc['result']:
            k=(spec['suite'],st['mode'],st.get('family','MA-AT'),st['n_agents'],st['n_tasks'],run['seed'],str(float(st['p_disrupt'])) if 'p_disrupt' in st else '')
            identities[k].add(run['instance'])
            counts[k]+=1
assert sum(counts.values())==46190
assert all(len(v)==1 for v in identities.values())
rows=[(*k,counts[k],next(iter(v))) for k,v in sorted(identities.items())]
out=io.StringIO()
w=csv.writer(out,lineterminator='\n')
w.writerow('suite mode family N M mission p runs digest'.split())
w.writerows(rows)
args.out.write_bytes(gzip.compress(out.getvalue().encode(),mtime=0))
print(len(rows),'identical within-design groups for',sum(counts.values()),'runs')
for mode in ['makespan','horizon']:
    t={k[5:]:v for k,v in identities.items() if k[:3]==('standard',mode,'MA-AT')}
    for seed in range(200001,200051):
        assert t[seed,'0.0']==t[seed,'0.45'],seed
    print('Matched p=0 vs 0.45,',mode,len(t)//2)
