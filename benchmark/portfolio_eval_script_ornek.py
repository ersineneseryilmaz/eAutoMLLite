import sys, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from benchmark.analyze import load_runs, experiences
from benchmark.tables import _stage
from benchmark.portfolio import portfolio_for_target
from eautomllite import meta
M="f1_weighted"; seed=int(sys.argv[1])
runs=[r for r in load_runs("/tmp/full2/raw_f1_weighted") if r["seed"]==seed]
rng=np.random.default_rng(100+seed)
HAND=["LogisticRegression","RandomForest","ExtraTrees","GradientBoosting"]
pool_ex=experiences(runs,seed,M); hist=list(pool_ex.values())
rows,ports=[],[]
for run in runs:
    name=run["dataset"]; t=pool_ex[name]; models=list(t["scores"]); others=[h for h in hist if h["name"]!=name]
    ex=dict(exclude_keys={t["key"]},exclude_families={t["family"]})
    meta_f=meta.recommend(t["profile"],others,models,3,**ex)
    meta_nf=meta.recommend(t["profile"],others,models,3,match_classes=False,**ex)
    learned={k:portfolio_for_target(hist,name,t["family"],models,k)[0] for k in (2,3,4,5,6)}
    ports.append({"dataset":name,"seed":seed,"portfolio_k4":"|".join(learned[4]),"meta_filtered":"|".join(meta_f["chosen"]),"meta_unfiltered":"|".join(meta_nf["chosen"])})
    stages={100:pd.DataFrame(run["full"]["cv"])}
    for p,e in run["fractions"].items():
        if e["feasible"]: stages[int(p)]=pd.DataFrame(e["cv"])
    ref=_stage(stages[100],models,run["test"],M)
    for p,cv in stages.items():
        conds={"Meta olmadan (12)":(models,0),"Meta ile (sınıf filtreli)":(meta_f["chosen"],meta_f["seconds"]),
               "Meta ile (filtresiz)":(meta_nf["chosen"],meta_nf["seconds"]),
               "Sabit portföy (el ile)":([m for m in HAND if m in models],0),"Öğrenilmiş portföy":(learned[4],0)}
        for k in (2,3,5,6): conds[f"Öğrenilmiş portföy k={k}"]=(learned[k],0)
        for c,(cand,extra) in conds.items():
            s=_stage(cv,cand,run["test"],M,extra)
            if s: rows.append(dict(dataset=name,seed=seed,cond=c,pct=p,loss=ref["f1"]-s["f1"],cpu=s["cpu"],ref_cpu=ref["cpu"],k=len(cand),top2="|".join(s["top2"])))
        ls,cs=[],[]
        for _ in range(10):
            s=_stage(cv,list(rng.choice(models,size=4,replace=False)),run["test"],M)
            if s: ls.append(ref["f1"]-s["f1"]); cs.append(s["cpu"])
        rows.append(dict(dataset=name,seed=seed,cond="Rastgele (4)",pct=p,loss=np.mean(ls),cpu=np.mean(cs),ref_cpu=ref["cpu"],k=4,top2=""))
pd.DataFrame(rows).to_csv(f"/tmp/full2/port_rows_s{seed}.csv",index=False)
pd.DataFrame(ports).to_csv(f"/tmp/full2/port_lists_s{seed}.csv",index=False)
print("seed",seed,"ok",len(rows))
