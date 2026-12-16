
import os, sys, json, zipfile, argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import signal # verification only
ROOT=Path(__file__).resolve().parent
RESULT=ROOT/"results"
RESULT.mkdir(exist_ok=True)
def save_json(name,obj):
    (RESULT/name).write_text(json.dumps(obj,indent=2,allow_nan=False,default=lambda x: x.tolist() if hasattr(x,"tolist") else float(x)))
def fir(fs,fc,n=201):
    m=np.arange(n)-(n-1)/2
    h=2*fc/fs*np.sinc(2*fc/fs*m)*np.hamming(n)
    return h/h.sum()
def dec(x,h,q):
    p=len(h)//2
    x=np.pad(x,(p,p),mode="reflect")
    return np.einsum("ij,j->i",np.lib.stride_tricks.sliding_window_view(x,len(h))[::q],h,optimize=False)
def welch(x,fs,n=16384):
    w=np.hanning(n); stride=n//2
    seg=np.lib.stride_tricks.sliding_window_view(x,n)[::stride]
    seg=(seg-seg.mean(1,keepdims=True))*w
    p=(abs(np.fft.rfft(seg,axis=1))**2).mean(0)/(fs*np.sum(w*w))
    p[1:-1]*=2
    return np.fft.rfftfreq(n,1/fs),p
def sg(x,w,der=1):
    m=np.arange(w)-w//2
    A=np.vander(m,4,increasing=True)
    h=np.linalg.pinv(A)[der] # der 0 or 1
    return np.apply_along_axis(lambda v: np.convolve(np.pad(v,(w//2,w//2),mode="reflect"),h[::-1],mode="valid"),0,x)
def lag(x,y,maxlag=150):
    x=x-x.mean();y=y-y.mean()
    n=len(x); N=1<<(2*n-1).bit_length()
    corr=np.fft.irfft(np.conj(np.fft.rfft(x,N))*np.fft.rfft(y,N),N)
    l=np.arange(-maxlag,maxlag+1); return int(l[np.argmax(corr[l%N])])
def r2(y,p):
    return 1-np.sum((y-p)**2,axis=0)/np.maximum(np.sum((y-y.mean(0))**2,axis=0),1e-12)
def cache_322(zip_path,name="ethylene_CO.txt"):
    stem=Path(name).stem
    h1=fir(100,4,201); h2=fir(10,.4,201)
    with zipfile.ZipFile(zip_path) as z, z.open(name) as f:
        a=pd.read_csv(f,sep=r"\s+",skiprows=1,header=None,dtype=np.float32).to_numpy()
    print(stem,a.shape,flush=True)
    ticks=np.rint(a[:,0].astype(float)*100).astype(np.int64)
    dt=np.diff(ticks)
    unique,idx,count=np.unique(ticks,return_index=True,return_counts=True)
    grid=np.arange(unique[0],unique[-1]+1)
    t=grid[::100]/100
    # labels use zero-order hold; choose last label for duplicate timestamps
    last=idx+count-1
    c=a[last[np.searchsorted(unique,grid[::100],side="right")-1],1:3]
    qc={"rows":len(a),"columns":a.shape[1],"duration_s":float(ticks[-1]/100),"duplicates":int((dt==0).sum()),"missing_ticks":int(np.maximum(dt-1,0).sum()),"nonpositive_pct":(100*(a[:,3:]<=0).mean(0)).tolist(),"max":a[:,3:].max(0).tolist()}
    ys=[]; ps={}; comp={}; curves={}
    for k in range(16):
        # duplicate sensor readings averaged before linear interpolation
        v=np.add.reduceat(a[:,k+3].astype(float),idx)/count
        v=np.interp(grid,unique,v)
        y=dec(dec(v,h1,10),h2,10);ys.append(y)
        if k in [0,3,4,8]:
            f,p=welch(v[1400000:1520000],100)
            cdf=np.cumsum(p); f99=f[np.searchsorted(cdf,cdf[-1]*.99)]
            q=(f>=35)&(f<=45); peak=f[q][np.argmax(p[q])]
            fs,ref=signal.welch(v[1400000:1520000],100,window=np.hanning(16384),nperseg=16384)
            ps[str(k+1)]={"f99_hz":float(f99),"peak_35_45_hz":float(peak),"power_below_005_pct":float(100*p[f<.05].sum()/p.sum()),"welch_max_abs_error":float(np.max(abs(p-ref)))}
            curves[k+1]=(f,p)
            raw=v[1400000:1520000]
            ours=dec(dec(raw,h1,10),h2,10)
            # same taps for verification via scipy FIR decimate
            ref=signal.decimate(signal.decimate(raw,10,ftype=signal.dlti(h1,[1.]),zero_phase=True),10,ftype=signal.dlti(h2,[1.]),zero_phase=True)
            comp[str(k+1)]={"max_abs_all":float(np.max(abs(ours-ref))),"max_abs_interior":float(np.max(abs(ours[30:-30]-ref[30:-30])))}
    y=np.array(ys).T
    channels=np.arange(1,17)
    keep=(y[t>=1200]>0).all(0)
    if stem=="ethylene_CO": keep[1]=False
    np.savez_compressed(RESULT/f"cache_{stem}.npz",t=t,c=c,G=y[:,keep],channels=channels[keep])
    qc.update({"channels_kept":channels[keep],"psd":ps,"decimate_verification":comp})
    fig,ax=plt.subplots(figsize=(8,4))
    for ch,(f,p) in curves.items(): ax.loglog(f[1:],p[1:],label=f"ch{ch}")
    ax.axvline(.5,ls="--",color="gray");ax.set(xlabel="Frequency (Hz)",ylabel="PSD",title=stem+" | Welch 100 Hz");ax.legend();fig.tight_layout();fig.savefig(RESULT/f"{stem}_psd.png",dpi=160);plt.close(fig)
    fig,axs=plt.subplots(2,1,figsize=(8,5),sharex=True)
    axs[0].plot(t/3600,c);axs[0].set_ylabel("ppm")
    axs[1].plot(t/3600,y[:,keep]);axs[1].set(xlabel="Time (h)",ylabel="Conductance")
    fig.tight_layout();fig.savefig(RESULT/f"{stem}_overview.png",dpi=160);plt.close(fig)
    return qc
def part1(zip_path, names):
    results={}
    for name in names:
        results[Path(name).stem]=cache_322(zip_path,name)
    h1=fir(100,4);h2=fir(10,.4)
    fig,ax=plt.subplots(figsize=(8,4)); filterstats={}
    for fs,h in [(100,h1),(10,h2)]:
        f=np.fft.rfftfreq(65536,1/fs);db=20*np.log10(np.maximum(abs(np.fft.rfft(h,65536)),1e-12))
        ax.plot(f,db,label=f"{fs} Hz");ax.axvline(fs/20,ls="--",color="gray")
        filterstats[str(fs)]={"max_stopband_db":float(db[f>=fs/20].max()),"taps":len(h),"cutoff_hz":fs*.04}
    ax.set(xscale="log",ylim=(-120,5),xlabel="Frequency (Hz)",ylabel="Magnitude (dB)");ax.legend();fig.tight_layout();fig.savefig(RESULT/"fir_response.png",dpi=160);plt.close(fig)
    results["filters"]=filterstats
    for name in names:
        stem=Path(name).stem
        d=np.load(RESULT/f"cache_{stem}.npz"); t=d["t"]; m=t>=1200; t=t[m]; c=d["c"][m]; y=np.log(d["G"][m]); ch=d["channels"]
        dy=np.gradient(y,axis=0); changes=np.flatnonzero(np.any(np.diff(c,axis=0)!=0,axis=1))+1
        # noise proxy: derivative variation within plateaus after 50s from transitions
        safe=np.ones(len(t),bool)
        for j in changes: safe[max(0,j-10):j+60]=False
        derivatives={"finite_difference_std":dy[safe].std(0)}
        for w in [11,21]:
            v=sg(y,w)
            derivatives[f"sg_{w}_std"]=v[safe].std(0)
            derivatives[f"sg_{w}_max_error_vs_scipy"]=float(np.max(abs(v[30:-30]-signal.savgol_filter(y,w,3,deriv=1,axis=0)[30:-30])))
        # nonlinear fit to isolated steps; grid delay/tau, linear least-squares offset/amplitude
        taus=np.geomspace(2,120,48); delays=np.arange(0,31,2); tt=np.arange(75)
        models=1-np.exp(-np.maximum(tt[None,None,:]-delays[:,None,None],0)/taus[None,:,None])
        X=models.reshape(-1,75); X=X-X.mean(1,keepdims=True); norm=np.sum(X*X,1)
        valid=[j for a,j,b in zip(np.r_[0,changes[:-1]],changes,np.r_[changes[1:],len(t)]) if j-a>=75 and b-j>=75]
        up=[[] for _ in ch];down=[[] for _ in ch];dd=[[] for _ in ch]; best=None
        for j in valid:
            seg=y[j:j+75]; yc=seg-seg.mean(0); amp=(X@yc)/norm[:,None]
            score=amp**2*norm[:,None]; ix=score.argmax(0)
            for k,i in enumerate(ix):
                a=amp[i,k]; fit=seg[:,k].mean()+a*X[i]
                quality=1-np.sum((seg[:,k]-fit)**2)/max(np.sum(yc[:,k]**2),1e-12)
                if quality<.6 or abs(a)<.015: continue
                tau=taus[i%len(taus)]; delay=delays[i//len(taus)]
                (up if a>0 else down)[k].append(tau);dd[k].append(delay)
                if best is None and k==0: best=(seg[:,k],fit,j)
        med=lambda l: float(np.median(l)) if l else None
        table=[{"channel":int(k),"tau_up":med(up[i]),"tau_down":med(down[i]),"delay":med(dd[i]),"n_up":len(up[i]),"n_down":len(down[i]),"lag_X":lag(c[:,0],y[:,i]),"lag_E":lag(c[:,1],y[:,i])} for i,k in enumerate(ch)]
        pd.DataFrame(table).to_csv(RESULT/f"{stem}_step.csv",index=False)
        if best:
            fig,ax=plt.subplots(figsize=(7,3));ax.plot(tt,best[0],label="Measured");ax.plot(tt,best[1],label="Fit");ax.set(xlabel="Seconds after step",ylabel="ln G");ax.legend();fig.tight_layout();fig.savefig(RESULT/f"{stem}_step.png",dpi=160);plt.close(fig)
        results[stem].update({"derivatives":derivatives,"all_changes":len(changes),"isolated_changes":len(valid),"step_table":table})
    save_json("part1_metrics.json",results)
if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--zip",required=True);ap.add_argument("--co-only",action="store_true")
    args=ap.parse_args();part1(args.zip,["ethylene_CO.txt"] if args.co_only else ["ethylene_CO.txt","ethylene_methane.txt"])
