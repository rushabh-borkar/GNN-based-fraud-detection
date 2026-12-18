"""Check saved results without training or downloading data."""
from pathlib import Path
import json, pandas as pd, numpy as np
from sklearn.metrics import confusion_matrix, average_precision_score, roc_auc_score
p=Path(__file__).parent/'results'
m=json.loads((p/'metrics.json').read_text())
r=pd.read_csv(p/'runs.csv')
assert r.groupby('model').seed.nunique().to_dict()==dict(RF=3,GCN4=3,GCN2=3,MLP=3,SAGE=3)
assert r.groupby('model').AP.mean().idxmax()==m['model']
t=pd.read_csv(p/'test_scores.csv',float_precision='round_trip')
assert t.txId.is_unique and len(t)==11184 and t.time.between(40,49).all()
np.testing.assert_array_equal(t.score>=m['threshold'],t.flag)
np.testing.assert_array_equal(confusion_matrix(t.actual,t.flag),m['matrix'])
np.testing.assert_allclose([average_precision_score(t.actual,t.score),roc_auc_score(t.actual,t.score)],[m['test_AP'],m['test_AUC']])
sh=pd.read_csv(p/'shap_values.csv',index_col=0)
assert len(sh)==128
np.testing.assert_allclose(sh.base+sh.filter(regex='^X').sum(axis=1),sh.score,atol=1e-6)
print('Passed model selection, retrospective metrics, alerts and SHAP checks.')
