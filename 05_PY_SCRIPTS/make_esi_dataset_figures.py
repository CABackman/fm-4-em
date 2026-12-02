"""Figures S.1 (target distributions) and S.2 (IS by source) for the ESI.

Run from the repo root: python 05_PY_SCRIPTS/make_esi_dataset_figures.py
Reads the cleaned datasets in 01_DATASETS and writes figures/esi/.
"""
import importlib.util, sys, pandas as pd, numpy as np
from pathlib import Path
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
# load preprocessing directly so modules/__init__ (torch) is not needed
s=importlib.util.spec_from_file_location('pp',ROOT/'modules/preprocessing.py'); pp=importlib.util.module_from_spec(s); sys.modules['pp']=pp; s.loader.exec_module(pp)
D=ROOT/'01_DATASETS'; out=ROOT/'figures/esi'; out.mkdir(parents=True, exist_ok=True)
cd=pd.read_csv(D/'CD/CD.csv'); hof=pd.read_csv(D/'HOF/HOF.csv'); IS=pd.read_csv(D/'IS/IS.csv')
print(len(cd),len(hof),len(IS))
plt.rcParams.update({'font.size':9})
fig,ax=plt.subplots(1,3,figsize=(9,3.0))
for a,(d,t,yl) in zip(ax,[(cd.val,r'$\rho_{cryst}$ ($N$ = %d)'%len(cd),r'$\rho_{cryst}$ / g cm$^{-3}$'),
                          (hof.val,'HOF ($N$ = %d)'%len(hof),r'HOF / kJ mol$^{-1}$'),
                          (IS.val,'IS ($N$ = %d)'%len(IS),r'ln(IS / J)')]):
    v=a.violinplot(d,showmedians=True,showextrema=True)
    for b in v['bodies']: b.set_facecolor('#3274A1'); b.set_alpha(0.8); b.set_edgecolor('k')
    for k in ('cmedians','cmins','cmaxes','cbars'): v[k].set_color('k'); v[k].set_linewidth(0.8)
    a.set_title(t); a.set_ylabel(yl); a.set_xticks([]); a.grid(axis='y',alpha=0.3)
fig.tight_layout()
for e in ('pdf','png'): fig.savefig(out/f'figS1_target_distributions.{e}',dpi=300)
log=pp.CleaningLog()
cfg=pp.CleaningConfig(manual_exclusions_csv=D/'manual_exclusions.csv')
m=pp.load_is_measurements(D); m=m[m.value_J.notna()]
m=pp._standardise(m,'IS',log); m=pp._apply_manual_exclusions(m,'IS',log,cfg)
m=m[m.censor=='=']; m['ln']=np.log(m.value_J)
per=m.groupby(['source','mol_id']).ln.median().reset_index()
per=per[per.mol_id.isin(set(IS.mol_id))]
print(per.groupby('source').ln.describe())
print(per.groupby('mol_id').source.size().value_counts())
fig,a=plt.subplots(figsize=(5,3.4))
bins=np.linspace(per.ln.min(),per.ln.max(),26)
cols={'MATHIEU':'#E1812C','MARRS':'#3A923A','QUAYLE':'#3274A1'}
for src,lab in [('QUAYLE','Quayle'),('MARRS','Marrs'),('MATHIEU','Mathieu')]:
    x=per[per.source==src].ln
    a.hist(x,bins=bins,histtype='step',lw=1.6,color=cols[src],label=f'{lab} ($n$ = {len(x)})')
a.set_xlabel('ln(IS / J)'); a.set_ylabel('Molecules'); a.legend(frameon=False)
fig.tight_layout()
for e in ('pdf','png'): fig.savefig(out/f'figS2_IS_by_source.{e}',dpi=300)
for d,n in [(cd,'CD'),(hof,'HOF'),(IS,'IS')]: print(n, d.val.describe().round(2).to_dict())
