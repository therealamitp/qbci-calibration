"""Exercise the installed loader on native MAT files; verify every binary trial and ID."""
import argparse
import csv
import hashlib
import inspect
import json
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch
from urllib.parse import urlparse
import mne
import numpy as np
from moabb.datasets.bnci import bnci_2014, base
from qbci.cli import save_run
from qbci.experiment import ExperimentConfig, run_pair
from real_bnci import load_subject

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def native_audit(raw, ds, sub):
    sessions, manifest = load_subject(raw, ds, sub)
    cls = getattr(bnci_2014, "BNCI2014_"+ds)
    fn = getattr(bnci_2014, "_load_data_"+ds+"_2014")
    def path_for(url, *args):
        p = Path(urlparse(url).path)
        return [str(raw / p.parent.name / p.name)]
    with patch.object(bnci_2014, "data_path", path_for), mne.utils.use_log_level("ERROR"):
        loaded = fn(sub)
    assert len(loaded) == len(sessions)
    for session, row, (key, runs) in zip(sessions, manifest, loaded.items()):
        i = 0
        examples = []
        for rawrun in runs.values():
            ev = rawrun.get_data(picks="stim")[0]
            events = np.flatnonzero(np.isin(ev,[1,2]))
            eeg = mne.pick_types(rawrun.info, eeg=True, eog=False, stim=False)
            assert [rawrun.ch_names[j] for j in eeg] == list(session.channels)
            assert len(mne.pick_types(rawrun.info,eog=True)) == 3
            for sample in events:
                cue = sample + round(cls().interval[0]*session.sfreq)
                assert sample == int(session.trial_ids[i].split(":")[-1])-1
                assert int(ev[sample])-1 == session.labels[i]
                np.testing.assert_allclose(rawrun.get_data(eeg,start=cue,stop=cue+1000),
                                           session.epochs[i],rtol=1e-12,atol=1e-18)
                if sample == events[0]:
                    examples.append(dict(trial_id=str(session.trial_ids[i]), marker=int(sample),
                                         cue=int(cue),first_analysis_sample=int(cue+125)))
                i += 1
        assert i == len(session.labels)
        row.update(loader_session=key, loader_interval=cls().interval, regime=(
            "feedback" if session.feedback else "screening" if ds=="004" else "four-class MI"),
            matched_epochs=i, timing_examples=examples, sfreq=250, unit="volt",
            loader_files={Path(f).name:digest(f) for f in (inspect.getfile(base),inspect.getfile(bnci_2014))},
            label_field="BNCI MATLAB data.y indexed by data.trial; classes[0:2] = left hand, right hand",
            excluded=["EOG1","EOG2","EOG3","STI"],
            trial_ids=session.trial_ids.tolist(),binary_labels=session.labels.tolist())
    return sessions, manifest

def score_saved(path, session):
    groups = defaultdict(list)
    for r in csv.DictReader((path/"predictions.csv").open()):
        groups[(r["method"],int(r["budget"]))].append(r)
    scores = list(csv.DictReader((path/"scores.csv").open()))
    assert len(groups) == len(scores) == 10
    for r in scores:
        rows=groups[r["method"],int(r["budget"])]
        assert [t["trial_id"] for t in rows] == session.trial_ids[32:].tolist()
        y = np.array([int(t["truth"]) for t in rows])
        np.testing.assert_array_equal(y,session.labels[32:])
        p = np.array([int(t["prediction"]) for t in rows])
        ba = sum(np.count_nonzero((p==c)&(y==c))/sum(y==c) for c in (0,1))/2
        np.testing.assert_allclose(ba,float(r["balanced_accuracy"]),rtol=0,atol=1e-14)
    return dict(curves=2, budget_scores=10, common_trials=len(session.labels)-32,
                saved_predictions=sum(map(len,groups.values())), passed=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw",type=Path,required=True)
    p.add_argument("--dataset",choices=["001","004"],default="001")
    p.add_argument("--subject",type=int,default=1)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--checkpoint",action="store_true")
    a=p.parse_args()
    ss, man=native_audit(a.raw,a.dataset,a.subject)
    a.out.mkdir(exist_ok=True,parents=True)
    (a.out/"audit.json").write_text(json.dumps(man,indent=1))
    if a.checkpoint:
        c=ExperimentConfig()
        rows,pred,res=run_pair(ss[0],ss[1],c,("projected_subset","rbf_subset"))
        dest=a.out/"run"
        save_run(dest,rows,pred,res,c,"Real IV-2a checkpoint")
        verified=score_saved(dest,ss[1])
        (a.out/"verification.json").write_text(json.dumps(verified,indent=2))
        print(verified)
