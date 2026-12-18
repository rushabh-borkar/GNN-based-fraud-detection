"""Build the offline report from frozen result tables."""
from pathlib import Path
import json, pandas as pd
p=Path('results')
t=pd.read_csv(p/'test_scores.csv',float_precision='round_trip')
sh=pd.read_csv(p/'shap_values.csv',index_col=0).sort_values('score',ascending=False)
m=pd.read_csv(p/'runs.csv').groupby('model')[['AP','AUC']].mean().sort_values('AP',ascending=False)
data=[t[['time','actual','score']].values.tolist(),sh.reset_index().values.tolist(),m.reset_index().values.tolist(),json.loads((p/'metrics.json').read_text())['threshold']]
Path('START.html').write_text(Path('template.html').read_text(encoding='utf8').replace('DATA_HERE',json.dumps(data,allow_nan=False)),encoding='utf8')
