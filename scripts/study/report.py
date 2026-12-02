"""Rebuild all endpoint tables and figures from the released trial predictions."""
import csv
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from qbci.statistics import calibration_auc,paired_summary
from benchmark import G,candidates

ROOT=Path("study/development")
OUT=ROOT/"tables"
B=G["budgets"]
PRIMARY=G["primary"]

def write(name,rows):
    with (OUT/name).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)

def first(vals,sustained=True):
    for i,k in enumerate(B):
        if np.all(np.asarray(vals[i:] if sustained else [vals[i]])>=0.75-1e-14):
            return k
    return ">32"

def attainment(ds,sub,s,q,c):
    a,b=first(q),first(c)
    group=("neither" if b==">32" else "classical_only") if a==">32" else (
        "quantum_only" if b==">32" else "both")
    return dict(dataset=ds,subject=sub,target_session=s,projected=a,classical=b,category=group,
                savings=b-a if group=="both" else "",first_cross_projected=first(q,False),
                first_cross_classical=first(c,False))

def decoded(bits,n):
    raw=bytes.fromhex(bits)
    assert len(raw)==(n+7)//8
    p=np.unpackbits(np.frombuffer(raw,dtype="uint8"))
    assert not np.any(p[n:])
    return p[:n]

def load():
    values={}
    costs=defaultdict(Counter)
    twins=[0,0]
    manifest=json.loads((ROOT/"prediction_manifest.json").read_text())
    seen=set()
    for entry in manifest:
        path=ROOT/"predictions"/entry["file"]
        ds,i,s=path.name.split(".")[0].split("-")
        sub,s=int(i),int(s)
        assert (ds,sub,s) not in seen
        seen.add((ds,sub,s))
        audit=json.loads((ROOT/"audits"/f"{ds}-{sub}.json").read_text())[s-1]
        ids=audit["trial_ids"][32:]
        y=np.array(audit["binary_labels"][32:])
        assert len(ids)==entry["n"]==len(set(ids)) and set(y)=={0,1}
        ref=hashlib.sha256("\n".join(ids).encode()).hexdigest()
        assert ref==entry["suffix_ids_sha256"] and hashlib.sha256(path.read_bytes()).hexdigest()==entry["sha256"]
        twin_by={}
        count=0
        for line in gzip.open(path,"rt"):
            r=json.loads(line)
            count+=1
            assert (r["ds"],r["sub"],r["s"])==(ds,sub,s) and r["trial_ids_sha256"]==ref and r["budgets"]==B
            m,seed=r["method"],r["seed"]
            cost=costs[ds,m]
            cost.update(dict(physical_jobs=1,seconds=r["seconds"],source_objective_calls=r["physical_source_calls"],
                             target_objective_calls=sum(a[0] for a in r["fits"]),failures=r["failures"],
                             physical_source_fits=int(r["source_cache_miss"])))
            for cfg,curve in r["curves"].items():
                assert len(curve)==5
                p=np.stack([decoded(bit,len(y)) for bit,_ in curve])
                scores=((p[:,y==1]==1).mean(1)+(p[:,y==0]==0).mean(1))/2
                if m in ("product_subset","unentangled_subset"):
                    twin_by[m,seed,cfg]=p
                for repeat in ([seed] if m in G["kernel"]["methods"] else G["seeds"]):
                    idx=ds,sub,s,m,cfg,repeat
                    assert idx not in values
                    values[idx]=scores
        assert count==entry["jobs"]
        for (m,seed,cfg),p in twin_by.items():
            if m=="product_subset":
                twins[0]+=p.size
                twins[1]+=int(np.sum(p!=twin_by["unentangled_subset",seed,cfg]))
    expected={(d,i,s) for d,ss in G["datasets"].items() for i in G["subjects"] for s in ss}
    assert seen==expected
    return values,costs,twins

def effect(arr):
    arr=np.asarray(arr)
    return dict(**paired_summary(arr),quantum_wins=int(sum(arr>1e-14)),classical_wins=int(sum(arr< -1e-14)),
                ties=int(sum(abs(arr)<=1e-14)),leave_one_out_means=[float(np.delete(arr,i).mean()) for i in range(len(arr))])

def figures(pairs,summary):
    fig,axes=plt.subplots(1,3,figsize=(10.8,3.65),sharey=True,layout="constrained")
    for ax,(ds,reg),title in zip(axes,[("001","all"),("004","screening"),("004","feedback")],
                                 ["IV-2a  |  Session 2","IV-2b  |  Screening","IV-2b  |  Feedback"]):
        block=summary[ds]["strata"][reg]
        for key,label,color,marker in [("q","Projected circuit","#1665ad","o"),("c","Selected classical","#24262a","s")]:
            ax.plot(B,np.array(block[key])*100,marker=marker,ms=5,lw=2,color=color,label=label)
        ax.axhline(75,color="#777",ls=":",lw=1)
        ax.set(xticks=B,ylim=(48,98),title=title,xlabel="Target labels revealed")
        ax.grid(axis="y",alpha=0.16)
        ax.spines[["top","right"]].set_visible(False)
    axes[0].set_ylabel("Mean balanced accuracy (%)")
    axes[0].legend(frameon=False,fontsize=8,loc="upper right")
    fig.savefig(ROOT/"calibration-curves.png",dpi=190)
    plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(9.0,4.65),sharex=True,layout="constrained")
    for ax,ds,title in zip(axes,G["datasets"],["IV-2a","IV-2b"]):
        rows=[r for r in pairs if r["dataset"]==ds]
        delta=[100*r["difference"] for r in rows]
        ax.axvline(0,color="#25272a",lw=1)
        ax.axvline(3,color="#6b7480",ls="--",lw=1)
        for y,d in enumerate(delta,1):
            ax.plot([0,d],[y,y],color="#94b5cf")
            ax.scatter(d,y,s=27,color="#1665ad",zorder=3)
        st=summary[ds]["primary"];avg=100*st["mean_difference"];lo,hi=np.array(st["paired_t_ci"])*100
        ax.errorbar(avg,10.4,xerr=[[avg-lo],[hi-avg]],fmt="D",color="#222",capsize=4)
        ax.set_yticks([*range(1,10),10.4],labels=[*map(str,range(1,10)),"Mean"])
        ax.set(title=title,ylim=(11.3,0.3),xlabel="Projected minus classical AUC (points)")
        ax.grid(axis="x",alpha=.13)
        ax.spines[["top","right"]].set_visible(False)
    axes[0].set_ylabel("Participant")
    fig.savefig(ROOT/"participant-effects.png",dpi=190)
    plt.close(fig)

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    data,costs,twins=load()
    rows=[]; pairs=[]; folds=[]; per_budget=[]; attained=[]; controls=[]; inner=[]; summary={}
    for ds,sessions in G["datasets"].items():
        settings=defaultdict(list)
        for m,base in candidates(ds):
            for c in ([None] if m=="fbcsp_lda" else G["kernel"]["C"]):
                cfg=json.dumps(base if c is None else dict(base,C=c),sort_keys=True,separators=(",",":"))
                settings[m].append(cfg)
        people=G["subjects"]
        means={}
        for m,grid in settings.items():
            for cfg in grid:
                for i in people:
                    for s in sessions:
                        means[i,s,m,cfg]=np.mean([data[ds,i,s,m,cfg,j] for j in G["seeds"]],axis=0)
        all_curves=defaultdict(list)
        stats=defaultdict(list)
        for i in people:
            train=[j for j in people if j!=i]
            def rank(m,cfg):
                return np.mean([calibration_auc(means[j,s,m,cfg]) for j in train for s in sessions])
            best={}
            quality={}
            for m,grid in settings.items():
                scores=[rank(m,cfg) for cfg in grid]
                win=int(np.argmax(scores))
                best[m]=grid[win]
                quality[m]=scores[win]
                for cfg,value in zip(grid,scores):
                    inner.append(dict(dataset=ds,held_out=i,method=m,config=cfg,inner_auc=value))
            champ=max(G["classical"],key=quality.get)
            for m in best:
                folds.append(dict(dataset=ds,held_out=i,training_subjects=" ".join(map(str,train)),
                                  grouped_target_sessions=" ".join(map(str,sessions)),method=m,
                                  candidate_count=len(settings[m]),selected=best[m],inner_auc=quality[m],
                                  classical_champion=int(m==champ)))
            qcurve=[]; ccurve=[]
            for s in sessions:
                q=means[i,s,PRIMARY,best[PRIMARY]]
                c=means[i,s,champ,best[champ]]
                qcurve.append(q); ccurve.append(c)
                attained.append(attainment(ds,i,s,q,c))
                for idx,k in enumerate(B):
                    per_budget.append(dict(dataset=ds,subject=i,target_session=s,budget=k,
                                           projected=q[idx],classical=c[idx],difference=q[idx]-c[idx]))
                for m in best:
                    cv=means[i,s,m,best[m]]
                    rows.append(dict(dataset=ds,subject=i,target_session=s,method=m,config=best[m],
                                     auc=calibration_auc(cv),sustained_75=first(cv),**{f"ba{k}":v for k,v in zip(B,cv)}))
            qm,cm=np.mean(qcurve,axis=0),np.mean(ccurve,axis=0)
            qa,ca=calibration_auc(qm),calibration_auc(cm)
            pairs.append(dict(dataset=ds,subject=i,projected_config=best[PRIMARY],classical_method=champ,
                              classical_config=best[champ],projected_auc=qa,classical_auc=ca,difference=qa-ca,
                              projected_auc_0_8=calibration_auc(qm[:3],B[:3]),classical_auc_0_8=calibration_auc(cm[:3],B[:3])))
            attained.append(attainment(ds,i,"participant_mean",qm,cm))
            for name,ix in ({"all":list(range(len(sessions)))} | (
                         {"screening":[0],"feedback":[1,2,3]} if ds=="004" else {})).items():
                all_curves[name].append([np.mean(np.array(qcurve)[ix],0),np.mean(np.array(ccurve)[ix],0)])
            for m in best:
                other=np.mean([means[i,s,m,best[m]] for s in sessions],0)
                stats[m].append(qa-calibration_auc(other))
            # Hold C, bandwidth and target mass at the outer quantum fold's chosen values.
            for m in G["controls"]:
                cfg=json.loads(best[PRIMARY])
                if m=="projected_frozen": cfg["mass"]=0.5
                fixed=json.dumps(cfg,separators=(",",":"),sort_keys=True)
                other=np.mean([means[i,s,m,fixed] for s in sessions],0)
                stats["matched_"+m].append(qa-calibration_auc(other))
        pe=[r for r in pairs if r["dataset"]==ds]
        for m,deltas in stats.items():
            st=effect(deltas)
            controls.append(dict(dataset=ds,comparator=m,quantum_minus_control=st["mean_difference"],
                                 ci_low=st["paired_t_ci"][0],ci_high=st["paired_t_ci"][1],
                                 median=st["median_difference"],quantum_wins=st["quantum_wins"]))
        info=dict(primary=effect([r["difference"] for r in pe]),
                  selected_counts=dict(Counter(r["classical_method"] for r in pe)),
                  candidate_counts={m:len(v) for m,v in settings.items()},strata={},attainment={})
        for name,vals in all_curves.items():
            a=np.array(vals)
            info["strata"][name]=dict(q=a[:,0].mean(0).tolist(),c=a[:,1].mean(0).tolist(),
               paired_auc=effect([calibration_auc(q)-calibration_auc(c) for q,c in a]))
        for unit in ["transition","participant"]:
            ar=[r for r in attained if r["dataset"]==ds and (r["target_session"]=="participant_mean")== (unit=="participant")]
            savings=[r["savings"] for r in ar if r["category"]=="both"]
            info["attainment"][unit]=dict(counts={g:sum(r["category"]==g for r in ar) for g in (
                "both","quantum_only","classical_only","neither")},joint_savings=savings,
                mean_savings=float(np.mean(savings)) if savings else None,median_savings=float(np.median(savings)) if savings else None)
        summary[ds]=info
    write("participant_effects.csv",pairs);write("folds.csv",folds);write("attainment.csv",attained)
    write("controls.csv",controls);write("method_transitions.csv",rows);write("budget_pairs.csv",per_budget)
    write("inner_scores.csv",inner)
    write("compute.csv",[dict(dataset=d,method=m,**c) for (d,m),c in sorted(costs.items())])
    summary["product_twin"]={"paired_decisions":twins[0],"disagreements":twins[1]}
    (OUT/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
    figures(pairs,summary)
    for ds in G["datasets"]:
        print(ds,summary[ds]["primary"],summary[ds]["attainment"],summary[ds]["selected_counts"])

if __name__=="__main__":main()
