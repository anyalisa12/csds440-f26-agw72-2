"""Centralized CWRU CNN: final-layer TracInCP and removal validation."""
import argparse, copy, random, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from scipy.io import loadmat
from scipy.stats import spearmanr
from sklearn.metrics import classification_report, ConfusionMatrixDisplay, accuracy_score, balanced_accuracy_score, f1_score, log_loss, roc_curve, auc, confusion_matrix
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, TensorDataset

NAMES=['normal','ball','inner_race','outer_race']
# CWRU drive-end files, 0–3 hp, 0.007 inch faults, outer race at 6 o'clock.
IDS=[[97,98,99,100],[118,119,120,121],[105,106,107,108],[130,131,132,133]]

def load_data(root, demo=False, window=1024):
    rng=np.random.default_rng(42); X=[]; y=[]; groups=[]
    for c, ids in enumerate(IDS):
        for j, fid in enumerate(ids):
            if demo:
                t=np.arange(window*12)/12000
                s=np.sin(2*np.pi*(70+80*c)*t)+rng.normal(0,.3,len(t))
            else:
                p=Path(root)/f'{fid}.mat'
                if not p.exists(): raise FileNotFoundError(f'Missing {p}; download from CWRU Bearing Data Center')
                m=loadmat(p); keys=[k for k in m if k.endswith('DE_time')]
                if f'X{fid:03d}_DE_time' in keys: keys=[f'X{fid:03d}_DE_time']
                if len(keys)!=1: raise ValueError(f'{p}: expected one DE_time channel, got {keys}')
                s=np.asarray(m[keys[0]]).ravel()
            # Normal baseline files may be 48 kHz; decimate only after checking metadata.
            if not demo and c==0:
                from scipy.signal import resample_poly
                s=resample_poly(s,1,4)
            w=s[:len(s)//window*window].reshape(-1,window)
            X.extend(w); y.extend([c]*len(w)); groups.extend([fid]*len(w))
    X=np.asarray(X,dtype=np.float32); y=np.asarray(y); groups=np.asarray(groups)
    # Hold out entire recordings, not random windows.
    test=np.isin(groups,[ids[-1] for ids in IDS]); train=~test
    fit=np.isin(groups,[fid for ids in IDS for fid in ids[:2]]); mu=X[fit].mean(); sd=X[fit].std()+1e-8
    X=torch.tensor((X-mu)/sd).unsqueeze(1); y=torch.tensor(y,dtype=torch.long)
    return X[train],y[train],X[test],y[test],groups[train],groups[test]

class CNN(nn.Module):
    def __init__(self):
        super().__init__(); self.features=nn.Sequential(nn.Conv1d(1,64,16,padding="same"),nn.ReLU(),nn.MaxPool1d(2),nn.Conv1d(64,128,8,padding="same"),nn.ReLU(),nn.MaxPool1d(2),nn.Conv1d(128,256,4,padding="same"),nn.ReLU(),nn.MaxPool1d(2),nn.Flatten(),nn.Linear(256*128,128),nn.ReLU()); self.fc=nn.Linear(128,4)
    def forward(self,x): return self.fc(self.features(x))

def train(initial,X,y,epochs,lr,removed=None,history=None,validation=None):
    model=CNN(); model.load_state_dict(initial)
    opt=torch.optim.SGD(model.parameters(),lr=lr); checkpoints=[]
    for epoch in range(epochs):
        model.train()
        if removed is None: checkpoints.append(copy.deepcopy(model.state_dict()))
        order=torch.randperm(len(y),generator=torch.Generator().manual_seed(1000+epoch))
        for ids in order.split(16):
            if removed is not None: ids=ids[ids!=removed]
            if not len(ids): continue
            opt.zero_grad(); loss=nn.functional.cross_entropy(model(X[ids]),y[ids]); loss.backward(); opt.step()
        if history is not None:
            model.eval()
            with torch.no_grad():
                row={'epoch':epoch+1}
                for name,A,B in [('train',X,y),('validation',*validation)]:
                    logits=model(A); row[name+'_accuracy']=(logits.argmax(1)==B).float().mean().item(); row[name+'_loss']=nn.functional.cross_entropy(logits,B).item()
                history.append(row)
    if removed is None: checkpoints.append(copy.deepcopy(model.state_dict()))
    return model,checkpoints

@torch.no_grad()
def last_grad(model,X,y):
    model.eval(); result=[]
    for a,b in DataLoader(TensorDataset(X,y),batch_size=128):
        h=model.features(a); p=model.fc(h).softmax(1); d=p-nn.functional.one_hot(b,4)
        result.append(torch.cat([(d[:,:,None]*h[:,None,:]).flatten(1),d],1))
    return torch.cat(result)

@torch.no_grad()
def test_loss(model,x,y): return nn.functional.cross_entropy(model.eval()(x),y).item()


# All scores below use positive = predicted increase in loss after removal.
from scipy.stats import pearsonr
from sklearn.metrics import average_precision_score

def checkpoint_scores(cp,X,y,T,u,queries,lr):
    parts=[]; times=[]; m=CNN()
    for state in cp:
        start=time.perf_counter(); m.load_state_dict(state)
        parts.append(lr*(last_grad(m,X,y)@last_grad(m,T[queries],u[queries]).T).numpy())
        times.append(time.perf_counter()-start)
    return np.stack(parts),np.array(times)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--data',default='cwru'); p.add_argument('--out',default='cs_results'); p.add_argument('--epochs',type=int,default=20); p.add_argument('--validate',type=int,default=12); p.add_argument('--demo',action='store_true'); p.add_argument('--noise',type=float,default=.05); a=p.parse_args()
    torch.manual_seed(42); torch.set_num_threads(2); rng=np.random.default_rng(42); out=Path(a.out); out.mkdir(exist_ok=True,parents=True)
    X,y,T,u,g,gt=load_data(a.data,a.demo)
    # Reserve the 2 HP recording for validation; 3 HP remains untouched until final evaluation.
    val=np.isin(g,[ids[2] for ids in IDS]); V,vlabel=X[val],y[val]; X,y,g=X[~val],y[~val],g[~val]
    # Refit normalization on training only (undo previous affine transform implicitly).
    mu=X.mean(); sd=X.std()+1e-8; X=(X-mu)/sd; V=(V-mu)/sd; T=(T-mu)/sd
    initial=copy.deepcopy(CNN().state_dict()); lr=.01; history=[]
    model,cp=train(initial,X,y,a.epochs,lr,history=history,validation=(V,vlabel)); queries=np.array([int(i) for c in range(4) for i in torch.where(u==c)[0][:3]])
    def save(name): plt.tight_layout(); plt.savefig(out/(name+'.png'),dpi=200); plt.close()
    def table(df,name): df.to_csv(out/(name+'.csv'),index=False); print(name,df.head(20).to_string(index=False))
    with torch.no_grad(): probs=model(T).softmax(1).numpy()
    pred=probs.argmax(1); table(pd.DataFrame({'sample':range(len(u)),'actual':np.array(NAMES)[u.numpy()],'predicted':np.array(NAMES)[pred],'confidence':probs.max(1),'correct':pred==u.numpy(), 'recording':gt, **{f'P_{name}':probs[:,i] for i,name in enumerate(NAMES)}}),'predictions')
    table(pd.DataFrame(classification_report(u.numpy(),pred,labels=range(4),target_names=NAMES,output_dict=True,zero_division=0)).T.reset_index(),'classification')
    ConfusionMatrixDisplay.from_predictions(u.numpy(),pred,labels=range(4),display_labels=NAMES,xticks_rotation=25); save('confusion')
    h=pd.DataFrame(history); table(h,'training_history')
    for metric in ['accuracy','loss']:
        plt.figure(); plt.plot(h.epoch,h['train_'+metric],label='Training'); plt.plot(h.epoch,h['validation_'+metric],label='Validation'); plt.xlabel('Epoch'); plt.ylabel(metric); plt.legend(); save(metric)
    table(pd.DataFrame([{**h.iloc[-1].to_dict(),'test_accuracy':accuracy_score(u,pred),'macro_f1':f1_score(u,pred,average='macro'),'test_loss':log_loss(u,probs,labels=range(4))}]),'prediction_summary')
    ConfusionMatrixDisplay.from_predictions(u.numpy(),pred,labels=range(4),display_labels=NAMES,normalize='true',xticks_rotation=25); save('normalized_confusion')
    parts,times=checkpoint_scores(cp,X,y,T,u,queries,lr); S=parts.sum(0); scores={"TracInCP":S}; table(pd.DataFrame({"checkpoint":np.arange(1,len(cp)+1),"seconds":times}),"runtime")
    plt.figure(); plt.hist(S.ravel(),bins=60); plt.xlabel('TracInCP score'); plt.ylabel('Count'); save('influence_distribution')
    matrix=np.array([[S[y.numpy()==c][:,u[queries].numpy()==d].mean() for c in range(4)] for d in range(4)])
    table(pd.DataFrame(matrix,columns=NAMES).assign(test_class=NAMES),'class_influence')
    plt.figure(); lim=max(abs(matrix).max(),1e-12); plt.imshow(matrix,cmap='coolwarm',vmin=-lim,vmax=lim); plt.colorbar(); plt.xticks(range(4),NAMES,rotation=25); plt.yticks(range(4),NAMES); plt.xlabel('Training class'); plt.ylabel('Test class'); save('class_influence')
    # Removal candidates: extremes of mean TracIn plus random controls.
    k=max(1,a.validate//4); candidates=[]
    for name in ['TracInCP']:
        order=np.argsort(scores[name].mean(1)); candidates.extend(order[:k]); candidates.extend(order[-k:])
    candidates.extend(rng.choice(len(y),min(2*k,len(y)),replace=False)); candidates=np.unique(candidates)
    base=nn.functional.cross_entropy(model(T[queries]),u[queries],reduction='none').detach().numpy(); rows=[]
    for i in candidates:
        start=time.perf_counter(); m,_=train(initial,X,y,a.epochs,lr,removed=int(i)); delta=nn.functional.cross_entropy(m(T[queries]),u[queries],reduction='none').detach().numpy()-base
        for j,q in enumerate(queries): rows.append(dict(train_sample=i,test_sample=q,actual_delta=delta[j],retrain_seconds=time.perf_counter()-start,**{name:v[i,j] for name,v in scores.items()}))
    v=pd.DataFrame(rows); table(v,'removal_validation'); metrics=[]
    for name in scores:
        for q,b in v.groupby('test_sample'):
            metrics.append({'method':name,'test_sample':q,'spearman':spearmanr(b[name],b.actual_delta).statistic,'pearson':pearsonr(b[name],b.actual_delta).statistic,'sign_agreement':(np.sign(b[name])==np.sign(b.actual_delta)).mean() if name!='Input cosine' else np.nan})
        plt.figure(); plt.scatter(v[name],v.actual_delta,c=v.test_sample,cmap='viridis',alpha=.7); plt.axhline(0,ls='--'); plt.xlabel(name+' score'); plt.ylabel('Actual loss increase after removal'); save('validation_'+name.replace(' ','_'))
    metrics=pd.DataFrame(metrics); table(metrics,'per_query_metrics'); table(metrics.groupby('method')[['spearman','pearson','sign_agreement']].agg(['mean','std']).reset_index(),'method_comparison')
    # Checkpoint ablation: compare each subset against the same retraining outcomes.
    ab=[]
    for n in sorted(set([1,min(5,len(cp)),min(10,len(cp)),len(cp)])):
        ix=np.linspace(0,len(cp)-1,n,dtype=int) if n>1 else np.array([len(cp)-1]); sub=parts[ix].sum(0)*len(cp)/n
        for j,q in enumerate(queries):
            b=v[v.test_sample==q]; ab.append({'checkpoints':n,'test_sample':q,'rank_agreement_full':spearmanr(sub[:,j],S[:,j]).statistic,'removal_correlation':spearmanr(sub[b.train_sample.to_numpy(),j],b.actual_delta).statistic,'pearson':pearsonr(sub[b.train_sample.to_numpy(),j],b.actual_delta).statistic,'runtime_seconds':times[ix].sum()})
    ab=pd.DataFrame(ab); table(ab,'checkpoint_ablation'); table(ab.groupby('checkpoints').agg(pearson=('pearson','mean'),spearman=('removal_correlation','mean'),runtime_seconds=('runtime_seconds','first')).reset_index(),'checkpoint_summary'); plt.figure(); ab.groupby('checkpoints')[['rank_agreement_full','removal_correlation']].mean().plot(ax=plt.gca(),marker='o'); plt.ylabel('Mean Spearman correlation'); save('checkpoint_ablation')
    # Training data debugging: deliberately flip a known subset of labels and rank self-influence.
    if a.noise>0:
        noisy=y.clone(); bad=rng.choice(len(y),max(1,int(a.noise*len(y))),replace=False); noisy[bad]=(noisy[bad]+torch.tensor(rng.integers(1,4,len(bad))))%4
        nm,ncp=train(initial,X,noisy,a.epochs,lr); selfscore=np.zeros(len(y)); m=CNN()
        for state in ncp:
            m.load_state_dict(state); selfscore+=lr*last_grad(m,X,noisy).square().sum(1).numpy()
        flag=np.isin(np.arange(len(y)),bad); order=np.argsort(-selfscore); recall=np.cumsum(flag[order])/flag.sum(); fraction=np.arange(1,len(y)+1)/len(y)
        table(pd.DataFrame({'sample':order,'self_influence':selfscore[order],'corrupted':flag[order]}),'label_debugging'); table(pd.DataFrame([{'average_precision':average_precision_score(flag,selfscore),'random_baseline':flag.mean(),'recall_at_corruption_budget':recall[len(bad)-1]}]),'debugging_metrics'); plt.figure(); plt.plot(fraction,recall,label='Self-influence'); plt.plot([0,1],[0,1],'--',label='Random expectation'); plt.xlabel('Fraction of training data inspected'); plt.ylabel('Fraction of corrupted labels found'); plt.legend(); save('label_debugging')
    # Query-level proponents and opponents, including class and actual prediction.
    rows=[]
    for j,q in enumerate(queries):
        order=np.argsort(S[:,j]); ids=np.r_[order[:5],order[-5:][::-1]]
        for i in ids: rows.append({'test_sample':q,'test_label':NAMES[u[q]],'prediction':NAMES[pred[q]],'train_sample':i,'train_label':NAMES[y[i]],'score':S[i,j],'rank':int(np.where(order[::-1]==i)[0][0])+1,'type':'proponent' if S[i,j]>0 else 'opponent' if S[i,j]<0 else 'neutral'})
    table(pd.DataFrame(rows),'proponents_opponents'); print('DATA SOURCE:', 'SYNTHETIC DEMO' if a.demo else 'CWRU')
    (out/'source.txt').write_text('SYNTHETIC DEMO' if a.demo else 'CWRU; train 0–1 HP, validation 2 HP, test 3 HP; normal assumed 48 kHz')

if __name__=='__main__': main()
