"""Bind packed decisions to native trial IDs and validate clean historical runs."""
import argparse
import csv
import gzip
import hashlib
import io
import json
import zipfile
from collections import defaultdict
from pathlib import Path
import numpy as np
from benchmark import G,JOBS,features,job_key,tasks,encode

ROOT=Path("study/development")
BASE="898af24d774b9aafd5642c3008bfc9f238256b78"

def hash_ids(ids):
    return hashlib.sha256("\n".join(ids).encode()).hexdigest()

def archived(archive, ds,sub,s,ids,y,audit,known):
    path=archive/f"BNCI2014_{ds}_sub-{sub:02d}.zip"
    check=hashlib.sha256(path.read_bytes()).hexdigest()
    assert check==known[path.name]
    with zipfile.ZipFile(path) as z:
        def read(n):return z.read(f"real-default/s1-to-s{s}/"+n)
        meta=json.loads(read("manifest.json"))
        assert meta["environment"]["git_commit"]==BASE and not meta["environment"]["git_dirty"]
        assert meta["config"]["seed"]==0 and meta["config"]["target_mass"]==0.5
        old_audit=json.loads(z.read("real-default/audit.json"))
        assert [r["sha256"] for r in old_audit]==[r["sha256"] for r in audit]
        assert [r["cue_offset_seconds"] for r in old_audit]==[r["cue_offset_seconds"] for r in audit]
        by=defaultdict(list)
        for r in csv.DictReader(io.StringIO(read("predictions.csv").decode())):
            assert (r["dataset"],int(r["subject"]),int(r["target_session"]),int(r["seed"]))==("BNCI2014_"+ds,sub,s,0)
            by[r["method"],int(r["budget"])].append(r)
        old={}
        for r in csv.DictReader(io.StringIO(read("scores.csv").decode())):
            key=r["method"],int(r["budget"])
            rec=by[key]
            assert [v["trial_id"] for v in rec]==ids
            np.testing.assert_array_equal([int(v["truth"]) for v in rec],y)
            pred=np.array([int(v["prediction"]) for v in rec])
            score=np.mean([np.mean(pred[y==c]==c) for c in (0,1)])
            assert abs(score-float(r["balanced_accuracy"]))<1e-14
            old[key]=encode(pred)
    return old,check,meta["environment"]

def pack(archive):
    history=[]
    manifest=[]
    output=ROOT/"predictions"
    output.mkdir(parents=True,exist_ok=True)
    known={r["file"]:r["sha256"] for r in json.loads((archive/"manifest.json").read_text())} if archive else {}
    expected=defaultdict(list)
    for args in tasks():
        expected[args[:3]].append(job_key(*args))
    for (ds,sub,s),paths in expected.items():
        src=features(ds,sub,s)
        audit=json.loads((ROOT/"audits"/f"{ds}-{sub}.json").read_text())
        ids=audit[s-1]["trial_ids"][32:]
        truth=np.array(audit[s-1]["binary_labels"][32:])
        np.testing.assert_array_equal(src["ids"][32:],ids)
        np.testing.assert_array_equal(src["labels"][32:],truth)
        ref=hash_ids(ids)
        old,checksum,env=archived(archive,ds,sub,s,ids,truth,audit,known) if archive else ({},None,None)
        verified=0
        changed=[]
        target=output/f"{ds}-{sub}-{s}.jsonl.gz"
        with io.BytesIO() as content:
            with gzip.GzipFile(fileobj=content,mode="wb",mtime=0) as out:
                for path in paths:
                    rec=json.loads(path.read_text())
                    assert (rec["ds"],rec["sub"],rec["s"])==(ds,sub,s)
                    assert rec["budgets"]==G["budgets"]
                    rec["trial_ids_sha256"]=ref
                    rec["failures"]=int(path.with_suffix(".failure").exists())
                    for cfg,curve in rec["curves"].items():
                        params=json.loads(cfg)
                        for k,entry in zip(rec["budgets"],curve,strict=True):
                            pred=entry[0]
                            assert len(bytes.fromhex(pred))==(len(ids)+7)//8
                            if not old or rec["seed"]!=0 or (rec["method"],k) not in old: continue
                            if not (params["mass"]==0.5 and params.get("gamma",1)==1 and params.get("C",1)==1
                                    and params.get("prior",8)==8 and params.get("shrinkage",0.1)==0.1
                                    and params.get("pairs",min(2,len(audit[0]["eeg_channels"])//2))==min(2,len(audit[0]["eeg_channels"])//2)):continue
                            prior=old[rec["method"],k]
                            if prior==pred:
                                entry[0]=prior
                                verified+=1
                            else:
                                changed.append([rec["method"],k])
                    out.write((json.dumps(rec,separators=(",",":"))+"\n").encode())
            target.write_bytes(content.getvalue())
        manifest.append(dict(file=target.name,sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
                            suffix_ids_sha256=ref,n=len(ids),jobs=len(paths)))
        history.append(dict(ds=ds,sub=sub,s=s,archive_sha256=checksum,verified_prior_budget_scores=len(old),
                            reused_identical_vectors=verified,different_vectors_fresh_used=changed,
                            original_environment=env))
    (ROOT/"prediction_manifest.json").write_text(json.dumps(manifest,indent=1))
    (ROOT/"archive_verification.json").write_text(json.dumps(history,indent=1))

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prior-archives",type=Path)
    pack(p.parse_args().prior_archives)
