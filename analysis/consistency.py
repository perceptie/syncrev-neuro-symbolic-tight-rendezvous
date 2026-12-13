"""Can one fixed ordering reproduce Full, ETA and Rate on the same observation?

Only the chosen slots, their membership, and fixed tie-breaking enter the count.
A separate calculation with the stored scores checks both winners and margins.
"""
from itertools import combinations, permutations, product
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from replay_summary import load, labels


def conflicts(choices, menus):
    # Menus need only store the membership of the three chosen alternatives.
    return tuple(choices[i] != choices[j] and choices[i] in menus[j] and choices[j] in menus[i]
                 for i,j in ((0,1),(0,2),(1,2)))


def minimum(choices, menus):
    d = sum(conflicts(choices, menus))
    return int(d > 0) + int(d == 3)


def brute(choices, menus, candidates):
    # An optimal order can put all alternatives never selected last.
    return min(sum(next(a for a in order if a in menu) != choice
                   for menu,choice in zip(menus, choices))
               for order in permutations(candidates))


def finite_test():
    # No distributional assumptions, including for coincident menus.
    n = 0
    for size in range(1, 5):
        full = tuple(range(size))
        sub = [s for r in range(1,size+1) for s in combinations(full, r)]
        for eta, rate in product(sub, repeat=2):
            menus = (full, eta, rate)
            for choices in product(*menus):
                assert minimum(choices,menus) == brute(choices,menus,full)
                n += 1
    print(n,'synthetic triples checked against every complete ranking')


def audit(path):
    df = load(path)
    with np.load(path.with_suffix('').with_suffix('.npz'), allow_pickle=False) as data:
        slots, lp, lq = data['slot'], data['full_logp'], data['short_logq']
    assert slots.shape == lp.shape == lq.shape == (len(df),17)
    keys = ['N','M','mission','agent','policy','train']
    left = df[df['rank']=='eta'].reset_index()
    right = df[df['rank']=='cosy_rate'].reset_index()
    pairs = left.merge(right, on=keys+['cropped','full','eligible'], validate='one_to_one',
                       suffixes=('_E','_R'))
    assert len(pairs)*2 == len(df)
    out = []
    examples = []
    for row in pairs.itertuples(index=False):
        i,j = row.index_E, row.index_R
        x,y,z = row.full, row.new_E, row.new_R
        winners = (x,y,z)
        eta,rate = [tuple(map(int, s[s>=0])) for s in (slots[i],slots[j])]
        assert y in eta and z in rate
        assert (x in eta) == row.kept_E and (x in rate) == row.kept_R
        assert slots[i,lq[i].argmax()] == y and slots[j,lq[j].argmax()] == z
        assert all(lp[i,eta.index(a)] == lp[j,rate.index(a)] for a in set(eta) & set(rate))
        if eta == rate:
            assert y == z
        full = set(winners) | set(eta) | set(rate)
        menus = (full,eta,rate)
        fe,fr,er = conflicts(winners,menus)
        assert fe == (row.kept_E and x != y)
        assert fr == (row.kept_R and x != z)
        cost = minimum(winners,menus)
        assert cost == brute(winners,menus,set(winners))
        # Alternative question: the ordering must reproduce Full exactly.
        locked = int(fe) + int(fr) + int(er and not (fe or fr))
        assert locked == min(sum(next(a for a in order if a in menu) != w
                            for menu,w in zip(menus,winners))
                            for order in permutations(set(winners)) if order[0] == x)
        if not row.cropped:
            assert x == y == z and eta == rate and cost == 0
            continue
        assert len(eta) == len(rate) and len(eta) in (16,17)
        # Log odds use the original slot labels, never a position in a shortened graph.
        margin = np.nan
        if er:
            assert min(y,z) > 0
            margin = min(lq[i,eta.index(y)]-lq[i,eta.index(z)],
                         lq[j,rate.index(z)]-lq[j,rate.index(y)])
            assert margin > 0
            if row.N == 150 and labels[row.policy] == "S" and not (fe or fr):
                assert x not in eta and x not in rate
                examples.append((row.mission, row.agent, row.train, x, y, z))
        out.append((row.N,row.mission,labels[row.policy],fe,fr,er,er and not(fe or fr),
                    y != z,sum((fe,fr,er)),cost,margin))
    q = pd.DataFrame(out,columns='N mission policy FE FR ER ER_only differ conflicts error margin'.split())
    print(len(pairs),'triples,',len(q),'with both graphs reduced')
    print(q.groupby(['N','policy']).agg(n=('error','size'),FE=('FE','sum'),FR=('FR','sum'),
        ER=('ER','sum'),ER_only=('ER_only','sum'),disagree=('differ','sum'),
        minimum=('error','sum')).to_string())
    print('Conflicting pairs per triple',q.conflicts.value_counts().sort_index().to_dict())
    print('Counts',q[['FE','FR','ER','ER_only','differ','error']].sum().to_dict())
    print('Strict minimum log odds for ETA versus Rate reversals',format(q.margin.min(),'.8g'))
    for name,mask in [('inconsistent',q.error.gt(0)),('ETA versus Rate',q.ER)]:
        print(name,'ledgers',q[mask].groupby(['N','mission']).ngroups,'of',q.groupby(['N','mission']).ngroups)
    print('Minimum mismatches',q.error.sum(),'out of',3*len(q),'choices in reduced triples')
    print('Preserving Full',int(q.FE.sum()+q.FR.sum()+q.ER_only.sum()),'out of',2*len(q),
          'shortlist decisions, compared with',int(df.reranked.sum()),'using the original scores')
    if examples:
        # Select the first case by mission, focal robot and training seed.
        print('S at 150 robots, both lists reverse a shared pair after excluding Full:',
              len(examples), 'cases')
        print('First example (mission, agent, seed, Full, ETA, Rate):',
              tuple(map(int, min(examples))))
    return q


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--file',type=Path,default=Path(__file__).with_name('replay.csv.gz'))
    finite_test()
    audit(p.parse_args().file)
