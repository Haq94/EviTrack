import numpy as np, sys, os
task=sys.argv[1]
ds=np.load(f'results/{task}/dataset.npz'); tdd=ds['t_dd']-1; B=len(tdd)
print(task, 'T_dd range', tdd.min(), tdd.max())
for m in ['EviTrack-J','RandomBeam','SIS','BPF','BeamSearch(G=1)']:
    pres=[];nb=[];ba=[];nb0=[]
    for s in range(3):
        f=f'results/{task}/runs/{m}/seed_{s}.npz'
        if not os.path.exists(f): continue
        d=np.load(f); b=np.arange(B)
        pres.append(d['present'][b,tdd].mean()); nb.append(d['n_basins'][b,tdd-1].mean()); ba.append(d['ba'][b,tdd].mean())
        nb0.append(d['n_basins'][:,5].mean())
    print(f'{m:16s} present@DD={np.mean(pres):.3f} BA@DD={np.mean(ba):.3f} uniqueBasins@DD-1={np.mean(nb):.1f} uniqueBasins@t5={np.mean(nb0):.1f}')
