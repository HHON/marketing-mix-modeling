"""Transparent regularized MMM on synthetic weekly channel data."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_percentage_error

SEED=20260823; CHANNELS=["search","social","display","lifecycle"]
DECAY={"search":.30,"social":.55,"display":.72,"lifecycle":.20}
HALF_SAT={"search":38000,"social":30000,"display":24000,"lifecycle":9000}
COEF={"search":100000,"social":76000,"display":48000,"lifecycle":36000}

def adstock(x, decay):
    out=np.zeros(len(x)); out[0]=x[0]
    for i in range(1,len(x)): out[i]=x[i]+decay*out[i-1]
    return out
def saturate(x, half): return x/(x+half)

def generate(weeks=156):
    rng=np.random.default_rng(SEED); t=np.arange(weeks); rows={"week":pd.date_range("2023-01-02",periods=weeks,freq="W-MON")}
    for i,ch in enumerate(CHANNELS): rows[f"{ch}_spend"]=(rng.gamma(8,2200 if ch!="lifecycle" else 700,weeks)*(1+.12*np.sin(t/(7+i)))).round(2)
    df=pd.DataFrame(rows); baseline=145000+420*t+16000*np.sin(2*np.pi*t/52); promo=(t%26==0).astype(int)
    revenue=baseline+promo*25000
    for ch in CHANNELS:
        transformed=saturate(adstock(df[f"{ch}_spend"].values,DECAY[ch]),HALF_SAT[ch]); df[f"{ch}_signal"]=transformed; revenue += COEF[ch]*transformed
    df["promotion"]=promo; df["revenue"]=(revenue+rng.normal(0,8500,weeks)).round(2)
    return df

def fit(df, train_weeks=130):
    work=df.copy(); work["trend"]=np.arange(len(work)); work["sin52"]=np.sin(2*np.pi*work.trend/52); work["cos52"]=np.cos(2*np.pi*work.trend/52)
    features=[f"{c}_signal" for c in CHANNELS]+["trend","sin52","cos52","promotion"]
    train,test=work.iloc[:train_weeks],work.iloc[train_weeks:]
    model=Ridge(alpha=2.0).fit(train[features],train.revenue); pred=model.predict(test[features])
    return model,features,{"holdout_mape":mean_absolute_percentage_error(test.revenue,pred),"actual":test.revenue.values,"predicted":pred,"weeks":test.week.values}

def response(model,features,channel,weekly_spend):
    signal=saturate(np.array(weekly_spend)/(1-DECAY[channel]),HALF_SAT[channel]); return model.coef_[features.index(f"{channel}_signal")]*signal

def optimize(model,features,total_weekly_spend,step=500):
    allocation={c:step for c in CHANNELS}; remaining=total_weekly_spend-step*len(CHANNELS)
    while remaining>=step:
        gains={c:response(model,features,c,[allocation[c]+step])[0]-response(model,features,c,[allocation[c]])[0] for c in CHANNELS}
        best=max(gains,key=gains.get); allocation[best]+=step; remaining-=step
    return allocation

def run(root=Path(".")):
    df=generate(); (root/"data").mkdir(exist_ok=True); df.to_csv(root/"data/synthetic_weekly_media.csv",index=False)
    model,features,metrics=fit(df); avg=float(df[[f"{c}_spend" for c in CHANNELS]].sum(axis=1).mean())
    scenarios={name:optimize(model,features,avg*mult) for name,mult in {"reduced_20pct":.8,"fixed":1,"increased_20pct":1.2}.items()}
    return df,model,features,metrics,scenarios
if __name__=="__main__":
    df,m,f,metrics,s=run(); print("Holdout MAPE",metrics["holdout_mape"]); print(json.dumps(s,indent=2))
