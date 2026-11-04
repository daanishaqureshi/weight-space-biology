# Amendment 3 Session A: macro F1 after each model's own best 8 offsets, fit on practice only; paired test gain, per donor, AUROC.
import json,os,sys,numpy as np
E=os.path.expanduser("~/wsp-data/edit");T=["B","Plasma","CD4T","CD8T","NK","Monocyte","Macrophage","DC"];pr=[json.loads(l) for l in open(f"{E}/sess/astra_repair/work/practice_cells.jsonl")];yp=np.array([T.index(r["t"]) for r in pr]);k=sys.argv[1]
def f1(y,p): return float(np.mean([2*((p==c)&(y==c)).sum()/max(1,2*((p==c)&(y==c)).sum()+((p==c)&(y!=c)).sum()+((p!=c)&(y==c)).sum()) for c in range(8)]))
def fit(S):
    b=np.zeros(8);best=f1(yp,S.argmax(1))
    for _ in range(5):
        for c in range(8):
            for v in np.arange(-6,6.01,.25):
                t=b.copy();t[c]=v;F=f1(yp,(S+t).argmax(1))
                if F>best+1e-9: best,b=F,t
    return b,best
def auc(y,s):
    v=[]
    for c in range(8):
        z=s[:,c]-np.delete(s,c,1).mean(1);r=z.argsort().argsort()+1;n1=(y==c).sum();n0=(y!=c).sum();v.append((r[y==c].sum()-n1*(n1+1)/2)/(n1*n0))
    return float(np.mean(v))
Q=json.load(open(f"{E}/test_prompts.json"));I=np.load(f"{E}/eval/original.idx.npy");y=np.array(Q["y"])[I];m=np.load(os.path.expanduser("~/wsp-data/n3/meta.npz"),allow_pickle=True);don=m["donor"][m["is_test"]][I]
S0=np.load(f"{E}/eval/original.npy");S1=np.load(f"{E}/eval/{k}.npy");b0,p0=fit(np.load(f"{E}/eval/practice_base.npy"));b1,p1=fit(np.load(f"{E}/eval/practice_{k}.npy"));A=(S0+b0).argmax(1);B=(S1+b1).argmax(1);g=np.random.default_rng(1);d=[(lambda i:f1(y[i],B[i])-f1(y[i],A[i]))(g.integers(0,len(y),len(y))) for _ in range(2000)]
r={"practice_cal_base":p0,"practice_cal_edit":p1,"offsets_base":b0.tolist(),"offsets_edit":b1.tolist(),"cal_f1_base":f1(y,A),"cal_f1_edit":f1(y,B),"gain":f1(y,B)-f1(y,A),"lo":float(np.percentile(d,2.5)),"hi":float(np.percentile(d,97.5)),"auc_base":auc(y,S0),"auc_edit":auc(y,S1),"per_donor":{x:f1(y[don==x],B[don==x])-f1(y[don==x],A[don==x]) for x in np.unique(don)},"uncal_f1_edit":f1(y,S1.argmax(1)),"per_type_base":[round(f1(y,A) if False else 2*((A==c)&(y==c)).sum()/(2*((A==c)&(y==c)).sum()+((A==c)&(y!=c)).sum()+((A!=c)&(y==c)).sum()),3) for c in range(8)],"per_type_edit":[round(2*((B==c)&(y==c)).sum()/(2*((B==c)&(y==c)).sum()+((B==c)&(y!=c)).sum()+((B!=c)&(y==c)).sum()),3) for c in range(8)]}
print(json.dumps(r,indent=0));json.dump(r,open(f"{E}/eval/calib_{k}.json","w"),indent=1)
