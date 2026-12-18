"""Score rows from the original Elliptic table. Use only trusted model files."""
from pathlib import Path
import argparse, json, joblib
import numpy as np, pandas as pd
p=argparse.ArgumentParser()
p.add_argument('csv',help='Original headerless Elliptic features CSV, or a subset of its rows')
p.add_argument('--out',default='predictions.csv')
args=p.parse_args()
root=Path(__file__).parent/'results'
forest=joblib.load(root/'forest.joblib')
cut=json.loads((root/'metrics.json').read_text())['threshold']
df=pd.read_csv(args.csv,header=None,usecols=range(23))
X=df.iloc[:,2:23].to_numpy(dtype=np.float32)
if not np.isfinite(X).all(): raise ValueError('Missing or infinite features')
pred=forest.predict_proba(X)[:,1]
pd.DataFrame({'txId':df[0],'score':pred,'flag':(pred>=cut).astype(int)}).to_csv(args.out,index=False)
