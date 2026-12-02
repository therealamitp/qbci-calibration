"""Exploratory full-cohort test of the older, source-only PCA sign convention."""
import argparse
import gzip
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from sklearn.decomposition import PCA
import benchmark as bench
from qbci.statistics import calibration_auc,paired_summary
from report import decoded,write,OUT

ROOT=Path("study/development")
ALT=Path("outputs/legacy-sign-cache")
ALTJOBS=Path("outputs/legacy-sign-jobs")

def init():
    bench.init_worker()
    bench.CACHE=ALT
    bench.JOBS=ALTJOBS

def generate(workers):
    tasks=[]
    for ds,sessions in bench.G["datasets"].items():
        for i in bench.G["subjects"]:
            path=ALT/ds/str(i)
            path.mkdir(parents=True,exist_ok=True)
            src=bench.features(ds,i,1)
            us=PCA(n_components=4,svd_solver="full").fit_transform(src["full"])
            flip=np.sign(us[np.argmax(abs(us),axis=0),range(4)])
            for s in [1]+sessions:
                feat=bench.features(ds,i,s)
                np.savez(path/f"{s}.npz",x=feat["x"]*flip,labels=feat["labels"],ids=feat["ids"])
            for m,cfg in bench.candidates(ds):
                if m==bench.G["primary"]:
                    tasks.extend((ds,i,s,seed,m,cfg) for s in sessions for seed in bench.G["seeds"])
    with ProcessPoolExecutor(workers,initializer=init) as pool:
        for _ in pool.map(bench.run_task,tasks): pass
    for ds in bench.G["datasets"]:
        out=ROOT/"sensitivity";out.mkdir(exist_ok=True)
        for i in bench.G["subjects"]:
            records=[]
            for p in sorted((ALTJOBS/ds/str(i)).glob("*/*.json")):
                r=json.loads(p.read_text())
                audit=json.loads((ROOT/"audits"/f"{ds}-{i}.json").read_text())[r["s"]-1]
                ids=audit["trial_ids"][32:]
                for cfg,curve in r["curves"].items():
                    records.append(dict(s=r["s"],seed=r["seed"],cfg=cfg,pred=[v[0] for v in curve],
                        suffix_sha256=hashlib.sha256("\n".join(ids).encode()).hexdigest()))
            (out/f"{ds}-{i}.json.gz").write_bytes(gzip.compress(json.dumps(records,separators=(",",":")).encode(),mtime=0))

def analyze():
    import csv
    classical={(r["dataset"],int(r["subject"])):float(r["classical_auc"]) for r in csv.DictReader((OUT/"participant_effects.csv").open())}
    pairs=[]; inference={}
    for ds,sessions in bench.G["datasets"].items():
        scores={}
        for i in bench.G["subjects"]:
            audit=json.loads((ROOT/"audits"/f"{ds}-{i}.json").read_text())
            records=json.loads(gzip.decompress((ROOT/"sensitivity"/f"{ds}-{i}.json.gz").read_bytes()))
            for r in records:
                ss=audit[r["s"]-1]
                assert r["suffix_sha256"]==hashlib.sha256("\n".join(ss["trial_ids"][32:]).encode()).hexdigest()
                y=np.array(ss["binary_labels"][32:])
                p=np.stack([decoded(b,len(y)) for b in r["pred"]])
                ba=((p[:,y==1]==1).mean(1)+(p[:,y==0]==0).mean(1))/2
                key=i,r["s"],r["seed"],r["cfg"]
                assert key not in scores
                scores[key]=calibration_auc(ba)
        configs=[json.dumps(dict(cfg,C=c),sort_keys=True,separators=(",",":"))
                 for m,cfg in bench.candidates(ds) if m==bench.G["primary"] for c in bench.G["kernel"]["C"]]
        def value(i,cfg):
            return np.mean([scores[i,s,seed,cfg] for s in sessions for seed in bench.G["seeds"]])
        diffs=[]
        for i in bench.G["subjects"]:
            cfg=max(configs,key=lambda c: np.mean([value(j,c) for j in bench.G["subjects"] if j!=i]))
            qa=value(i,cfg); ca=classical[ds,i];diffs.append(qa-ca)
            pairs.append(dict(dataset=ds,subject=i,config=cfg,legacy_projected_auc=qa,
                              locked_primary_classical_auc=ca,difference=qa-ca))
        inference[ds]=dict(**paired_summary(diffs),classical_wins=int(sum(d<0 for d in diffs)))
    write("legacy_sign_participants.csv",pairs)
    (OUT/"legacy_sign_summary.json").write_text(json.dumps(inference,indent=2))
    return inference

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fit",action="store_true")
    p.add_argument("--workers",type=int,default=6)
    a=p.parse_args()
    if a.fit:generate(a.workers)
    print(analyze())
