"""Cache deterministic source-only features and chronological prefix transforms."""
import argparse
import hashlib
import inspect
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from pyriemann.transfer import TLCenter
from qbci.classical import FBCSP
from qbci.preprocessing import SourceFeatures, covariance_epochs, tangent
from qbci.protocol import BUDGETS
from audit import native_audit, digest

GRID=json.loads(Path("configs/chronological_study.json").read_text())
CACHE=Path("outputs/development-cache")
RESULT=Path("study/development")

def save(path, **arrays):
    tmp=path.with_suffix(".tmp.npz")
    np.savez(tmp,**arrays)
    tmp.replace(path)

def fit_center(cov):
    # Scaling volts squared to microvolts squared prevents absolute-tolerance errors.
    return TLCenter(target_domain="fit",metric="riemann").fit(cov*1e12,["fit/0"]*len(cov))

def centered(cov, centers):
    return np.column_stack([tangent(c.transform(cov[:,b]*1e12),np.eye(cov.shape[-1]))
                            for b,c in enumerate(centers)])

def prepare(args):
    raw,ds,sub=args
    path=CACHE/ds/str(sub)
    path.mkdir(parents=True,exist_ok=True)
    start=time.perf_counter()
    with threadpool_limits(1):
        ss, audit=native_audit(raw,ds,sub)
        out=RESULT/"audits"/f"{ds}-{sub}.json"
        out.parent.mkdir(parents=True,exist_ok=True)
        out.write_text(json.dumps(audit,separators=(",",":")))
        cs=covariance_epochs(ss[0].epochs,250)
        basis=SourceFeatures(4).fit(cs)
        centers=[fit_center(cs[:,b]) for b in range(2)]
        full_center=centered(cs,centers)
        center_scaler=StandardScaler().fit(full_center)
        pairs=sorted(set(min(p,len(ss[0].channels)//2) for p in GRID["fbcsp"]["pairs"]))
        banks={p:FBCSP(pairs=p).fit(ss[0].epochs,ss[0].labels,250) for p in pairs}
        def fixed(s,cov):
            bank_cov=covariance_epochs(s.epochs,250,bands=banks[1].bands)
            return dict(x=basis.transform(cov),full=basis.transform_full(cov),
                        labels=s.labels,ids=s.trial_ids,
                        **{f"csp{p}":v.scaler_.transform(v._features(bank_cov)) for p,v in banks.items()})
        save(path/"1.npz",**fixed(ss[0],cs),zanini=center_scaler.transform(full_center))
        for s in ss[1:]:
            ct=covariance_epochs(s.epochs,250)
            arr=fixed(s,ct)
            for k in BUDGETS:
                # Feature engineering sees only the permitted prefix to estimate a reference.
                # Per-trial transforms are evaluated only for permitted prefix and common suffix.
                take=np.r_[np.arange(k),np.arange(32,len(ct))]
                for prior in GRID["full_tangent"]["alignment_prior_trials"]:
                    refs=basis.prefix_reference(ct[:k],prior)
                    arr[f"ra{prior}_{k}"]=basis.transform_full(ct[take],refs)
                ctr=[fit_center(ct[:k,b]) for b in range(2)] if k else centers
                arr[f"zanini_{k}"]=center_scaler.transform(centered(ct[take],ctr))
            save(path/f"{s.session}.npz",**arr)
        meta={"seconds":time.perf_counter()-start,"source_explained_variance":float(basis.pca_.explained_variance_ratio_.sum()),
              "alignment_class":"pyriemann.transfer.TLCenter","alignment_module_sha256":digest(inspect.getfile(TLCenter)),
              "cache_files":{p.name:digest(p) for p in sorted(path.glob("*.npz"))}}
        (out.parent/f"{ds}-{sub}-features.json").write_text(json.dumps(meta,indent=2))
    return ds,sub

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw",type=Path,required=True)
    p.add_argument("--workers",type=int,default=3)
    a=p.parse_args()
    with ProcessPoolExecutor(a.workers) as pool:
        for item in pool.map(prepare,[(a.raw,d,i) for i in GRID["subjects"] for d in GRID["datasets"]]):
            print("Prepared",item,flush=True)
