# Scores practice cells with an edit, for Amendment 3's own-offset read. usage: practice_edit.py <name> <edit dir>
import json,os,subprocess,sys,time,numpy as np
E=os.path.expanduser("~/wsp-data/edit");n,ed=sys.argv[1],sys.argv[2];P=json.load(open(f"{E}/sess/astra_repair/work/prompts_all.json"));L=json.load(open(f"{E}/sess/astra_repair/work/labels.json"));S=[]
def sh(c,d=None): return subprocess.run(["ssh","-o","BatchMode=yes","gpu-host",c],input=d,capture_output=True,timeout=1200)
e=f"edit_dp_pr{n}"; tar=subprocess.run(["tar","--no-xattrs","-C",ed,"-czf","-","."],capture_output=True,env={**os.environ,"COPYFILE_DISABLE":"1"}).stdout; sh(f"mkdir -p ~/wsp/spool/{e} && tar -xzf - -C ~/wsp/spool/{e}",tar)
for k,b in enumerate(range(0,len(P),200)):
    q={"id":f"pe_{n}_{k}","op":"classify","prompts":P[b:b+200],"labels":L,"edit":e}; sh(f"rm -f ~/wsp/spool/res_{q['id']}.json; cat > ~/wsp/spool/.t_{q['id']} && mv ~/wsp/spool/.t_{q['id']} ~/wsp/spool/req_{q['id']}.json",json.dumps(q).encode())
    while True:
        r=sh(f"cat ~/wsp/spool/res_{q['id']}.json 2>/dev/null")
        if r.stdout: x=json.loads(r.stdout); break
        time.sleep(6)
    assert "error" not in x and x["edited_tensors"]>0,x; S.append(np.array(x["scores"])); sh(f"rm -f ~/wsp/spool/res_{q['id']}.json")
np.save(f"{E}/eval/practice_{n}.npy",np.concatenate(S)); sh(f"rm -rf ~/wsp/spool/{e}"); print("ok",n)
