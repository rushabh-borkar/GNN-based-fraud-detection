# %% 01 | Load the original tables and align every row by transaction ID
from pathlib import Path
import os, copy, json, joblib
import numpy as np, pandas as pd, torch
from torch import nn
from torch_geometric.nn import GCNConv, SAGEConv
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (average_precision_score as ap, roc_auc_score as auc,
    precision_recall_curve, confusion_matrix, classification_report)
torch.set_num_threads(4)
out = Path('results')
out.mkdir(exist_ok=True)
root = Path(os.environ.get('ELLIPTIC_DIR','data'))
if not list(root.rglob('elliptic_txs_features.csv')):
    import kagglehub
    root = Path(kagglehub.dataset_download('ellipticco/elliptic-data-set'))
folder = next(root.rglob('elliptic_txs_features.csv')).parent
f = pd.read_csv(folder/'elliptic_txs_features.csv', header=None, index_col=0)
labels = pd.read_csv(folder/'elliptic_txs_classes.csv',dtype={'class':str}).set_index('txId')
e = pd.read_csv(folder/'elliptic_txs_edgelist.csv')
assert f.index.is_unique and labels.index.is_unique and set(f.index)==set(labels.index)
y = labels.loc[f.index,'class'].map({'unknown':-1,'1':1,'2':0}).to_numpy(dtype=int)
t = f.pop(1).to_numpy()
X = f.iloc[:,:21].to_numpy(dtype=np.float32)
edges = np.stack([f.index.get_indexer(e[k]) for k in ('txId1','txId2')])
s,d = edges
assert X.shape==(203769,21) and edges.min()>=0 and np.isfinite(X).all()
assert np.all(t[s]==t[d]) and set(y)=={-1,0,1}
tr,va,te = [(y>=0)&(t>=a)&(t<=b) for a,b in [(1,30),(31,39),(40,49)]]
assert [m.sum() for m in (tr,va,te)]==[26905,8475,11184]
print('Nodes, edges, labelled splits',len(y),len(s),tr.sum(),va.sum(),te.sum())
mask=t[s]<=30
print(pd.crosstab(y[s[mask]],y[d[mask]],rownames=['source'],colnames=['destination']))
# %% 02 | Directed graph models and the matched two-layer MLP
class Network(nn.Module):
    def __init__(self,name):
        super().__init__()
        self.name=name
        sizes=[21,64,32,16,2] if name=='GCN4' else [21,64,2]
        layer={'MLP':nn.Linear,'SAGE':SAGEConv}.get(name,GCNConv)
        self.layers=nn.ModuleList(layer(i,j) for i,j in zip(sizes,sizes[1:]))
    def forward(self,x,edge,trace=False):
        hidden=[x]
        for i,layer in enumerate(self.layers):
            x=layer(x) if self.name=='MLP' else layer(x,edge)
            if i<len(self.layers)-1:
                x=x.relu()
                hidden.append(x)
        return (x,hidden) if trace else x

# Include unknown neighbours. Isolated time periods prevent cross-split propagation.
def graph(keep):
    idx=np.full(len(y),-1)
    idx[keep]=np.arange(keep.sum())
    edge=torch.tensor(idx[edges[:,keep[s]]],dtype=torch.long)
    return torch.tensor(X[keep]),edge
xg,eg=graph(t<=39)
train=torch.tensor(tr[t<=39])
valid=torch.tensor(va[t<=39])
target=torch.tensor(y[tr],dtype=torch.long)
weights=len(target)/(2*torch.bincount(target).float())
print('Class weights',weights)
# %% 03 | Three seeds, validation AP selection and training history
def fit(name,seed):
    if name=='RF':
        model=RandomForestClassifier(n_estimators=200,random_state=seed,n_jobs=4)
        model.fit(X[tr],y[tr])
        return model,model.predict_proba(X[va])[:,1],0
    torch.manual_seed(seed)
    model=Network(name)
    optimizer=torch.optim.Adam(model.parameters(),lr=.001)
    best=-1
    for epoch in range(1,101):
        model.train()
        optimizer.zero_grad()
        logits=model(xg,eg)
        loss=nn.functional.cross_entropy(logits[train],target,weight=weights)
        loss.backward()
        optimizer.step()
        model.eval()
        with torch.no_grad():
            p=model(xg,eg)[valid].softmax(1)[:,1].numpy()
        score=ap(y[va],p)
        history.append([name,seed,epoch,loss.item(),score])
        if score>best:
            best,when,state,pred=score,epoch,copy.deepcopy(model.state_dict()),p.copy()
        if epoch-when>=15:
            break
    model.load_state_dict(state)
    return model,pred,when

seeds=[42,43,44]
runs,history,models,preds=[],[],{},{}
for name in ['RF','GCN4','GCN2','MLP','SAGE']:
    models[name],preds[name]=[],[]
    for seed in seeds:
        m,p,k=fit(name,seed)
        models[name].append(m)
        preds[name].append(p)
        runs.append([name,seed,k,ap(y[va],p),auc(y[va],p)])
        print(name,seed,k,round(runs[-1][3],5),flush=True)
        pd.DataFrame(runs,columns=['model','seed','epoch','AP','AUC']).to_csv(out/'runs.csv',index=False)
pd.DataFrame(history,columns=['model','seed','epoch','train_loss','val_AP']).to_csv(out/'history.csv',index=False)
# %% 04 | Inspect the four-layer model on training nodes
# Mean over distinct pairs without creating a quadratic similarity matrix.
def pair(z):
    n=len(z)
    return ((z.sum(0).square().sum()-z.square().sum())/(n*(n-1))).item()
rows=[]
with torch.no_grad():
    _,hidden=models['GCN4'][0](xg,eg,trace=True)
    for depth,h in enumerate(hidden):
        a=h[train].double()
        keep=a.norm(dim=1)>1e-10
        z=nn.functional.normalize(a[keep])
        lic,ill=[z[target[keep]==j] for j in (0,1)]
        cross=(lic.mean(0)@ill.mean(0)).item()
        gap=(pair(lic)+pair(ill))/2-cross
        rows.append([depth,pair(z),a.var(0).mean().item(),cross,gap,int((~keep).sum())])
diag=pd.DataFrame(rows,columns=['depth','cosine','variance','cross_class','class_gap','zero_rows'])
diag.to_csv(out/'layers.csv',index=False)
print(diag.round(5))
# %% 05 | Validation selection and a fixed operating point
scores=pd.read_csv(out/'runs.csv')
summary=scores.groupby('model').agg(AP=('AP','mean'),sd=('AP','std'),AUC=('AUC','mean')).sort_values('AP',ascending=False)
print(summary.round(5))
# Export seed 42 (first fixed seed) if the forest wins by mean validation AP.
assert summary.index[0]=='RF', 'Selection changed. Review before exporting the forest.'
forest=models['RF'][0]
vp=forest.predict_proba(X[va])[:,1]
prec,rec,thresholds=precision_recall_curve(y[va],vp)
f1=2*prec[:-1]*rec[:-1]/np.maximum(prec[:-1]+rec[:-1],1e-12)
i=int(f1.argmax())
cut=float(thresholds[i])
print('Validation AP, threshold, F1:',ap(y[va],vp),cut,f1[i])
joblib.dump(forest,out/'forest.joblib',compress=3)
# %% 06 | Retrospective test on periods 40 to 49
# Earlier notebook inspected this split. This is not a new blind evaluation.
tp=forest.predict_proba(X[te])[:,1]
hat=(tp>=cut).astype(int)
metrics=dict(model='RF',seed=42,threshold=cut,val_AP=float(ap(y[va],vp)),test_AP=float(ap(y[te],tp)),
             test_AUC=float(auc(y[te],tp)),test_prevalence=float(y[te].mean()),
             matrix=confusion_matrix(y[te],hat).tolist())
print(metrics)
print(classification_report(y[te],hat,digits=4,zero_division=0))
(out/'metrics.json').write_text(json.dumps(metrics,indent=2))
pd.DataFrame({'txId':f.index[te],'time':t[te],'actual':y[te],'score':tp,'flag':hat}).to_csv(out/'test_scores.csv',index=False)
# %% 07 | TreeSHAP for the selected Random Forest
import shap
idx=np.random.default_rng(42).choice(np.where(va)[0],128,replace=False)
sample=X[idx]
explainer=shap.TreeExplainer(forest,feature_perturbation='tree_path_dependent')
values=explainer.shap_values(sample)[:,:,1]
base=float(explainer.expected_value[1])
probs=forest.predict_proba(sample)[:,1]
np.testing.assert_allclose(base+values.sum(axis=1),probs,atol=1e-6)
names=[f'X{j:02}' for j in range(21)]
sh=pd.DataFrame(values,columns=names,index=f.index[idx])
sh.assign(base=base,score=probs).to_csv(out/'shap_values.csv')
rank=sh.abs().mean().sort_values(ascending=False)
print('Mean absolute attribution',rank.head(6))
j=int(probs.argmax())
local=pd.DataFrame({'input':sample[j],'contribution':values[j]},index=names).sort_values('contribution',key=abs,ascending=False)
print('Example ID, base, score:',f.index[idx[j]],base,probs[j])
print(local.head(6))
local.to_csv(out/'example.csv')
# %% 08 | Model comparison, representation similarity and feature attributions
import matplotlib.pyplot as plt
fig,ax=plt.subplots(1,3,figsize=(14,4.5),layout='constrained')
dark,green='#173154','#007e73'
r=summary.sort_values('AP')
ax[0].barh(r.index,r.AP,xerr=r.sd,color=[green if i=='RF' else dark for i in r.index])
ax[0].set(xlabel='Mean validation AP ± one seed SD',xlim=(0,1),title='Which model ranked best?')
ax[1].plot(diag.depth,diag.cosine,'o-',color=dark,label='All pairs')
ax[1].plot(diag.depth,diag.cross_class,'s--',color=green,label='Across classes')
ax[1].set(xticks=range(4),xlabel='Layer depth (0 = input)',ylabel='Mean cosine',title='Four-layer GCN · seed 42')
ax[1].legend(frameon=False)
rank.head(8).sort_values().plot.barh(ax=ax[2],color=green)
ax[2].set(title='Random Forest · 128 validation rows',xlabel='Mean absolute SHAP contribution')
for a in ax:
    a.spines[['top','right']].set_visible(False)
fig.savefig(out/'findings.png',dpi=160)
plt.show()
