"""Verify circuit equivalence and explore historical PCA sign sensitivity on real data."""
import argparse
import base64
import csv
import hashlib
import inspect
import io
import json
import zipfile
from collections import defaultdict
from importlib.metadata import distribution
from pathlib import Path
import numpy as np
from sklearn.decomposition import PCA
from pyriemann.transfer import TLCenter
from threadpoolctl import threadpool_limits
from benchmark import G,features,fit_source,encode
from qbci.adaptation import KernelAdapter
from qbci.quantum import CircuitSpec,local_expectations,product_expectations,states
from qbci.kernels import rbf
from qbci.statistics import balanced_accuracy,calibration_auc

def check(archives):
    dist=distribution("pyriemann")
    installed=Path(inspect.getfile(TLCenter))
    entry=next(f for f in dist.files if Path(f.locate())==installed)
    module_hash=hashlib.sha256(installed.read_bytes()).digest()
    assert base64.urlsafe_b64encode(module_hash).decode().rstrip("=")==entry.hash.value
    details=dict(version=dist.version,module_sha256=module_hash.hex(),wheel_record_verified=True,
                 class_name="pyriemann.transfer.TLCenter",metric="riemann",
                 paper="Zanini et al., Transfer Learning: A Riemannian Geometry Framework With Applications to Brain-Computer Interfaces",
                 doi="10.1109/TBME.2017.2742541")
    comparisons=[]; orientation=[]
    for ds,sessions in G["datasets"].items():
        for sub in G["subjects"]:
            source=features(ds,sub,1)
            model,_=fit_source(ds,sub,"unentangled",1,0)
            for session in [1]+sessions:
                target=features(ds,sub,session)
                x=target["x"]; par=model.source_parameters_
                a=local_expectations(states(x,par,model.spec),4)
                b=product_expectations(x,par,model.spec)
                err=np.max(np.abs(a-b))
                ke=np.max(np.abs(rbf(a,gamma=model.gamma_)-rbf(b,gamma=model.gamma_)))
                assert err<1e-12 and ke<1e-12
                comparisons.append(dict(ds=ds,subject=sub,session=session,epochs=len(x),
                                        max_observable_error=float(err),max_kernel_error=float(ke)))
            if not archives: continue
            # sklearn 1.3 uses the sign of the largest-magnitude left singular-vector
            # entry. Reconstruct that orientation solely from the source session.
            scores=PCA(n_components=4,svd_solver="full").fit_transform(source["full"])
            flips=np.sign(scores[np.argmax(np.abs(scores),axis=0),np.arange(4)])
            ordinary=KernelAdapter().fit_source(source["x"],source["labels"])
            aligned=KernelAdapter().fit_source(source["x"]*flips,source["labels"])
            with zipfile.ZipFile(archives/f"BNCI2014_{ds}_sub-{sub:02d}.zip") as z:
                for s in sessions:
                    target=features(ds,sub,s)
                    reader=csv.DictReader(io.StringIO(z.read(f"real-default/s1-to-s{s}/predictions.csv").decode()))
                    prior=defaultdict(list)
                    for r in reader:
                        if r["method"]=="projected_subset": prior[int(r["budget"])].append(int(r["prediction"]))
                    n0=n1=0; curves=[[],[],[]]
                    for k in G["budgets"]:
                        yy=target["labels"];x=target["x"]
                        p0=ordinary.adapt(x[:k],yy[:k]).predict(x[32:])
                        p1=aligned.adapt(x[:k]*flips,yy[:k]).predict(x[32:]*flips)
                        old=np.array(prior[k]);n0+=int(np.sum(p0!=old));n1+=int(np.sum(p1!=old))
                        for v,p in zip(curves,[p0,p1,old]): v.append(balanced_accuracy(yy[32:],p))
                    orientation.append(dict(ds=ds,subject=sub,target_session=s,source_signs=flips.tolist(),
                            total=5*(len(yy)-32),current_vs_archive=n0,legacy_sign_vs_archive=n1,
                            current_auc=calibration_auc(curves[0]),legacy_sign_auc=calibration_auc(curves[1]),
                            archived_auc=calibration_auc(curves[2])))
    return dict(published_alignment=details,real_twin=comparisons,exploratory_pca_sign=orientation)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prior-archives",type=Path)
    with threadpool_limits(1):
        out=check(p.parse_args().prior_archives)
    Path("study/development/numerics.json").write_text(json.dumps(out,indent=1))
