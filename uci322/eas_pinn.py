
import argparse, json, copy
import numpy as np
import torch
from torch import nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from eas_data import RESULT,save_json,sg,r2,lag
from eas_physics import chamber_response,MOXArray
torch.set_num_threads(2)
def T(x):return torch.as_tensor(x,dtype=torch.float32)
DATASET="CO"
SCALE=np.array([600.,20.])
GAS="CO"
def load():
    d=np.load(RESULT/f"cache_ethylene_{DATASET}.npz")
    t=d["t"]; m=t>=1200;t=t[m]; y=np.log(d["G"][m]);raw=d["c"]
    # scaling fixed from problem statement, no test labels for training or tuning
    scale=SCALE.copy()
    c=chamber_response(raw/scale)[m]
    cut=np.searchsorted(t,24000);val=int(cut*.8)
    return t,y,c,raw[m]/scale,d["channels"],scale,cut,val
def run_free(model,c,y,starts,ends):
    preds=[]
    with torch.no_grad():
        for a,b in zip(starts,ends):
            for j in range(a,b,1000):
                e=min(j+1000,b)
                preds.append(model.simulate(T(c[j:e])[None],T(y[j])[None])[0].numpy())
    return np.concatenate(preds)
def fit_p1(c,y,cut,val,W=80,symmetric=False,epochs=120):
    torch.manual_seed(2026);rng=np.random.default_rng(2026)
    center=y[:val].mean(0); yy=y-center
    model=MOXArray(np.quantile(yy[:val],.05,axis=0),symmetric)
    opt=torch.optim.Adam(model.parameters(),lr=.025)
    best=None;bestloss=float("inf")
    vstarts=np.linspace(val,cut-W-1,16,dtype=int); vidx=vstarts[:,None]+np.arange(W)
    for ep in range(epochs):
        idx=rng.integers(0,val-W,32)[:,None]+np.arange(W)
        pred=model.simulate(T(c[idx]),T(yy[idx[:,0]]))
        loss=(pred-T(yy[idx])).square().mean()
        opt.zero_grad();loss.backward();opt.step()
        if ep%10==0 or ep==epochs-1:
            with torch.no_grad():
                vl=(model.simulate(T(c[vidx]),T(yy[vidx[:,0]]))-T(yy[vidx])).square().mean().item()
            if vl<bestloss:bestloss=vl;best=copy.deepcopy(model.state_dict())
    model.load_state_dict(best)
    a=run_free(model,c,yy,[0],[cut]);b=run_free(model,c,yy,[cut],[len(y)])
    k,be,tu,td=[x.detach().numpy() for x in model.parameters_physics()]
    metrics={"r2_train":r2(yy[:cut],a),"r2_test":r2(yy[cut:],b),"tau_up":tu,"tau_down":td,"beta":be,"kX_per_ppm":k[0]/SCALE[0],"kE_per_ppm":k[1]/20,"g0":model.g0.detach().numpy()+center,"validation_mse":bestloss}
    return model,center,metrics,b+center
def part2(epochs):
    t,y,c,raw,ch,scale,cut,val=load()
    model,center,m,p=fit_p1(c,y,cut,val,epochs=epochs)
    m["channels"]=ch;m["W_default"]=80;m["epochs"]=epochs;m["transport_delay_s"]=0
    m["ablation"]={}
    for name,cc,w,sym in [("symmetric",c,80,True),("no_chamber",raw,80,False),("W",c,160,False)]:
        _,_,mm,_=fit_p1(cc,y,cut,val,w,sym,epochs)
        m["ablation"][name]=mm
        print("P1",name,np.mean(mm["r2_test"]),flush=True)
    torch.save({"state":model.state_dict(),"center":center.tolist()},RESULT/"p1_model.pt")
    save_json("part2_metrics.json",m)
    fig,ax=plt.subplots(3,1,figsize=(9,6),sharex=True)
    for i,k in enumerate([0,2,3]):
        ax[i].plot(t[cut:cut+1000],y[cut:cut+1000,k],label="Measured")
        ax[i].plot(t[cut:cut+1000],p[:1000,k],label="Simulated")
        ax[i].set_ylabel(f"ch{ch[k]} ln G");ax[i].legend()
    ax[-1].set_xlabel("Time (s)");fig.tight_layout();fig.savefig(RESULT/"part2_simulation.png",dpi=160);plt.close(fig)
    print("P1 complete",flush=True)
def metrics(c,p,scale):
    return {"rmse_ppm":np.sqrt(np.mean(((p-c)*scale)**2,0)),"r2":r2(c,p),"lag_s":[lag(c[:,i],p[:,i]) for i in range(2)]}
def part3(steps):
    t,y,c,raw,ch,scale,cut,val=load()
    d=torch.load(RESULT/"p1_model.pt",weights_only=True)
    model=MOXArray(np.zeros(len(ch)));model.load_state_dict(d["state"]);model.requires_grad_(False)
    yy=y-np.array(d["center"]); std=yy[:val].std(0).clip(.001); H=15
    # SG and windows restricted separately to train/validation/test, no cross-boundary leakage
    dy=np.concatenate([sg(v,21) for v in [yy[:val],yy[val:cut],yy[cut:]]])
    features=[]
    for v in [yy[:val],yy[val:cut],yy[cut:]]:
        a=np.pad(v/std,((H,H),(0,0)),mode="edge")
        features.append(np.lib.stride_tricks.sliding_window_view(a,2*H+1,axis=0).reshape(len(v),-1))
    X=T(np.concatenate(features));Y=T(yy);D=T(dy);C=T(c)
    rs=T(np.maximum(dy[:val].std(0),.0001))
    # physics-only independent nonnegative optimization over each test row
    with torch.enable_grad():
        predvar=nn.Parameter(torch.zeros((len(y)-cut,2))+.15)
        opt=torch.optim.Adam([predvar],lr=.035)
        for _ in range(250):
            loss=model.residual(predvar.clamp_min(0),Y[cut:],D[cut:]).square().mean()
            opt.zero_grad();loss.backward();opt.step()
            with torch.no_grad():predvar.clamp_(0)
    pp=predvar.detach().numpy(); results={"physics_only":metrics(c[cut:],pp,scale)}
    fracs=[1.,.1,.03];lams=[0.,.001,.01,.1,1.]
    val_losses={};predictions={}
    for frac in fracs:
        for lam in lams:
            ms=[];vs=[];ps=[]
            for seed in [2026,2027,2028]:
                rng=np.random.default_rng(seed);torch.manual_seed(seed)
                blocks=np.arange(0,val-199,200)
                if frac==1:labels=np.arange(val)
                else:
                    b=rng.choice(blocks,max(1,round(frac*val/200)),replace=False)
                    labels=(b[:,None]+np.arange(200)).ravel()
                net=nn.Sequential(nn.Linear(X.shape[1],64),nn.SiLU(),nn.Linear(64,32),nn.SiLU(),nn.Linear(32,2),nn.Softplus())
                opt=torch.optim.Adam(net.parameters(),lr=.002)
                best=float("inf");state=None
                for ep in range(steps):
                    il=rng.choice(labels,256,replace=True);ir=rng.integers(0,val,256)
                    loss=(net(X[il])-C[il]).square().mean()
                    if lam:loss=loss+lam*(model.residual(net(X[ir]),Y[ir],D[ir])/rs).square().mean()
                    opt.zero_grad();loss.backward();opt.step()
                    if ep%20==0 or ep==steps-1:
                        with torch.no_grad():vl=(net(X[val:cut])-C[val:cut]).square().mean().item()
                        if vl<best:best=vl;state=copy.deepcopy(net.state_dict())
                net.load_state_dict(state)
                with torch.no_grad():pred=net(X[cut:]).numpy()
                ms.append(metrics(c[cut:],pred,scale));vs.append(best);ps.append(pred)
            key=f"{frac:g}_{lam:g}"
            results[key]={k:np.mean([m[k] for m in ms],0) for k in ms[0]}
            results[key].update({k+"_std":np.std([m[k] for m in ms],0,ddof=1) for k in ms[0]})
            results[key].update(seeds=[2026,2027,2028],validation_mse=float(np.mean(vs)),per_seed=ms,actual_label_fraction=(1 if frac==1 else len(labels)/val))
            val_losses[key]=np.mean(vs);predictions[key]=ps[0]
            save_json("part3_results.json",results)
            print("P2",key,results[key]["rmse_ppm"],flush=True)
    best=min(val_losses,key=val_losses.get);save_json("part3_selection.json",{"selected_by_validation":best,"steps":steps,"H":H,"residual_scale":rs.numpy(),"test_residual_used":False})
    fig,axs=plt.subplots(1,2,figsize=(9,3.8))
    for g,ax in enumerate(axs):
        a=np.array([[results[f"{f:g}_{l:g}"]["rmse_ppm"][g] for l in lams] for f in fracs]);im=ax.imshow(a,aspect="auto")
        for i in range(3):
            for j in range(5):ax.text(j,i,f"{a[i,j]:.1f}",ha="center",va="center",color="white" if a[i,j]<(a.min()+a.max())/2 else "black")
        ax.set(xticks=range(5),xticklabels=lams,yticks=range(3),yticklabels=fracs,xlabel="lambda",ylabel="Label fraction",title=[f"{GAS} (ppm)","C2H4 (ppm)"][g]);fig.colorbar(im,ax=ax)
    fig.tight_layout();fig.savefig(RESULT/"part3_heatmap.png",dpi=160);plt.close(fig)
    fig,axs=plt.subplots(2,1,figsize=(9,5),sharex=True)
    for i,ax in enumerate(axs):
        ax.plot(t[cut:cut+1200],c[cut:cut+1200,i]*scale[i],label="Target")
        ax.plot(t[cut:cut+1200],predictions[best][:1200,i]*scale[i],label="Estimate")
        ax.set_ylabel([f"{GAS} ppm","C2H4 ppm"][i]);ax.legend()
    axs[-1].set_xlabel("Time (s)");fig.tight_layout();fig.savefig(RESULT/"part3_estimation.png",dpi=160);plt.close(fig)
if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--part",type=int,required=True,choices=[2,3]);ap.add_argument("--epochs",type=int,default=120);ap.add_argument("--steps",type=int,default=160)
    ap.add_argument("--dataset",choices=["CO","methane"],default="CO")
    a=ap.parse_args()
    if a.dataset=="methane":
        import shutil
        DATASET="methane"; GAS="CH4"; SCALE=np.array([300.,20.])
        old=RESULT; RESULT=old/"methane"; RESULT.mkdir(exist_ok=True)
        import eas_data
        eas_data.RESULT=RESULT
        shutil.copy2(old/"cache_ethylene_methane.npz",RESULT/"cache_ethylene_methane.npz")
    part2(a.epochs) if a.part==2 else part3(a.steps)
