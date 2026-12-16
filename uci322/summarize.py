from pathlib import Path
import json
import numpy as np
import pandas as pd
root=Path(__file__).resolve().parent/"results"
for folder, gas, stem in [(root,"CO","ethylene_CO"),(root/"methane","CH4","ethylene_methane")]:
    m=json.loads((folder/"part2_metrics.json").read_text())
    keys=["channels","r2_train","r2_test","tau_up","tau_down","beta","g0","kX_per_ppm","kE_per_ppm"]
    df=pd.DataFrame({k:m[k] for k in keys}).rename(columns={"channels":"channel"})
    step=pd.read_csv(root/f"{stem}_step.csv")
    df=df.merge(step[["channel","tau_up","tau_down","delay"]].rename(columns={"tau_up":"step_tau_up","tau_down":"step_tau_down","delay":"step_delay"}),on="channel",how="left")
    df.to_csv(folder/"part2_channels.csv",index=False)
    r=json.loads((folder/"part3_results.json").read_text())
    rows=[]
    for key,v in r.items():
        row={"configuration":key}
        for metric in ["rmse_ppm","r2","lag_s","rmse_ppm_std","r2_std","lag_s_std"]:
            if metric in v:
                row.update({f"{metric}_{g}":x for g,x in zip([gas,"C2H4"],v[metric])})
        row["validation_mse"]=v.get("validation_mse")
        rows.append(row)
    pd.DataFrame(rows).to_csv(folder/"part3_summary.csv",index=False)
