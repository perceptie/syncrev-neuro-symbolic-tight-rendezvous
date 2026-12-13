"""Project archived cells to numeric columns only. No runtime paths or model files."""
import json,tarfile,csv,gzip,io,collections
from pathlib import Path
import argparse
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--source',type=Path,required=True,help='Parent of core, comm and pybullet cell directories or their .tar.gz files')
p.add_argument('--out',type=Path,required=True,help='Output directory for the two CSV files')
args=p.parse_args()
dest=args.out
dest.mkdir(exist_ok=True,parents=True)
def documents(stage):
    n=0
    if (args.source/stage).is_dir():
        for f in sorted((args.source/stage).glob('*.json')):
            n+=1
            yield json.loads(f.read_bytes())
    else:
        with tarfile.open(args.source/(stage+'.tar.gz')) as tf:
            for member in tf:
                if member.isfile():
                    n+=1
                    yield json.load(tf.extractfile(member))
    assert n==dict(core=1365,comm=12150,pybullet=1880)[stage],(stage,n)
columns='stage suite model train gate mission mode family p N M k rank protocol budget silence loss noise payload layout wt time success contacts sent ready stays idle awt partial partial_stays'.split()
out=io.StringIO()
csvout=csv.writer(out,lineterminator='\n')
csvout.writerow(columns)
tot=collections.Counter()
deletions=[]
for stage in ('core','comm','pybullet'):
    for doc in documents(stage):
        spec=doc['stamp']['spec']
        s={**spec,**spec.get('settings',{})}
        suite=s['suite']
        for r in doc['result']:
            tot[suite]+=1
            if stage=='comm' and suite!='deletion' and s['model'].startswith('tgsr'):
                assert r['team_gate']==('strict' if 'strict' in s['model'] else 'soft')
            if stage=='pybullet': assert not r['torch_loaded'] and r['hz']==60
            if suite=='deletion':
                assert r['noop_exact']
                for item in r['interventions']:
                    deletions.append([s['model'],s['train_seed'],r['seed'],s['protocol'],item['delta_contacts'],item['delta_time']])
                continue
            m=r.get('metrics',r)
            gate=m.get('reserve_choices',{})
            row=[stage,suite,s['model'],s.get('train_seed'),s.get('push_seed'),r['seed'],s.get('mode','makespan'),s.get('family','MA-AT'),s.get('p_disrupt'),s.get('n_agents'),s.get('n_tasks'),s.get('k'),s.get('rank'),s.get('protocol'),r.get('B'),r.get('p_silent'),r.get('packet_loss',r.get('drop')),r.get('severity_noise'),r.get('payload'),r.get('layout',s.get('layout')),m.get('weighted_throughput'),m.get('makespan',r.get('time')),int(m['success']),r.get('collisions'),r.get('sent',len(r['messages']) if 'messages' in r else m.get('queries_used')),gate.get('available_turns'),gate.get('available_stay'),m.get('idle_pct'),m.get('awt'),gate.get('unavailable_turns'),gate.get('unavailable_stay')]
            assert len(row)==len(columns)
            csvout.writerow(row)
print(tot,len(deletions))
assert sum(tot.values())==177090 and len(deletions)==7667
(dest/'missions.csv.gz').write_bytes(gzip.compress(out.getvalue().encode(),mtime=0))
out=io.StringIO()
writer=csv.writer(out,lineterminator='\n')
writer.writerow('model train mission protocol contacts time'.split())
writer.writerows(deletions)
(dest/'deletions.csv.gz').write_bytes(gzip.compress(out.getvalue().encode(),mtime=0))
