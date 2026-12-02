"""Download official BNCI files and cross-check all evaluation labels with the organizers."""
import argparse
import hashlib
import io
import json
import tempfile
import zipfile
from pathlib import Path
from urllib.request import urlopen
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from scipy.io import loadmat

BASE = "https://lampx.tugraz.at/~bci/database/"
LABELS = "https://www.bbci.de/competition/iv/results/ds2{}/true_labels.zip"

def digest(data):
    return hashlib.sha256(data).hexdigest()

def fetch(url):
    import subprocess
    return subprocess.check_output(["curl", "-fsSL", "--retry", "3", "--max-time", "300", url])

def check(raw=None, labels_dir=None):
    result = {}
    for dataset, letter, prefix in [("001","a","A"), ("004","b","B")]:
        url = LABELS.format(letter)
        reference = (labels_dir / f"2{letter}.zip").read_bytes() if labels_dir else fetch(url)
        with zipfile.ZipFile(io.BytesIO(reference)) as z:
            truths = {Path(name).stem: loadmat(io.BytesIO(z.read(name)))["classlabel"].ravel()
                      for name in z.namelist() if name.endswith(".mat") and not name.startswith("__MACOSX")}
        def one(subject):
            files = {}
            for phase in ("T","E"):
                name = f"{prefix}{subject:02d}{phase}"
                rel = f"{dataset}-2014/{name}.mat"
                data = (raw / rel).read_bytes() if raw else fetch(BASE + rel)
                entry = {"url": BASE+rel, "sha256": digest(data)}
                if phase == "E":
                    runs = np.atleast_1d(loadmat(io.BytesIO(data), squeeze_me=True, struct_as_record=False)["data"])
                    ys = [np.atleast_1d(r.y) for r in runs if np.size(r.y)]
                    groups = [(name,np.concatenate(ys))] if dataset == "001" else [
                        (f"B{subject:02d}{j:02d}E", y) for j,y in enumerate(ys,4)]
                    entry["matches"] = {}
                    for key,y in groups:
                        np.testing.assert_array_equal(y, truths[key])
                        entry["matches"][key] = len(y)
                files[name] = entry
            return files
        with ThreadPoolExecutor(3) as pool:
            files = {k:v for group in pool.map(one,range(1,10)) for k,v in group.items()}
        result[dataset] = {"true_label_url":url,"zip_sha256":digest(reference),"files":files}
    return result

if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw",type=Path)
    p.add_argument("--labels-dir",type=Path)
    args=p.parse_args()
    print("RELEASE_CHECK "+json.dumps(check(args.raw,args.labels_dir),sort_keys=True))
