import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.linalg import svd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.cluster import KMeans
from scipy.stats import spearmanr

def main():
 d=pd.read_csv('data/train.csv').dropna(subset=['pokemon_id1','pokemon_id2']).copy()
 ids=np.unique(np.r_[d.pokemon_id1,d.pokemon_id2]); n=len(ids)
 a=np.searchsorted(ids,d.pokemon_id1); b=np.searchsorted(ids,d.pokemon_id2); y=d.result.to_numpy(float)
 groups=np.minimum(a,b)*n+np.maximum(a,b)
 tr,va=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=42).split(d,groups=groups))
 print('IDs, train, validation:',n,len(tr),len(va)); print('Exact endpoints:',np.mean((y==0)|(y==10)))
 def rmse(p):return np.sqrt(np.mean((p-y[va])**2))
 # All matrix fitting uses training edges only; zero filling is for initialization.
 mask=np.zeros((n,n),bool); mask[a[tr],b[tr]]=True; mask[b[tr],a[tr]]=True
 for eps in [.01,.1,.5]:
  z=np.log(np.clip(y[tr],eps,10-eps)/(10-np.clip(y[tr],eps,10-eps)))
  A=np.zeros((n,n)); A[a[tr],b[tr]]=z; A[b[tr],a[tr]]=-z
  U,s,V=svd(A,full_matrices=False,check_finite=False)
  print('\nClipping',eps,'top singular values',np.round(s[:20],2)); print('Observed zero-filled spectral energy:',[(k,round(float(np.sum(s[:k]**2)/np.sum(s**2)),4)) for k in [2,4,8,16,32,64]])
  if eps!=.1:continue
  for k in [4,8,16,32,64]:
   # Iterative low-rank completion, with observed entries restored each iteration.
   X=A.copy(); rng=np.random.default_rng(42); omega=rng.normal(size=(n,k+12))
   for it in range(30):
    Q,_=np.linalg.qr(X@omega); Q,_=np.linalg.qr(X@(X.T@Q)); u,t,v=svd(Q.T@X,full_matrices=False,check_finite=False)
    P=((Q@u[:,:k])*t[:k])@v[:k]; P=(P-P.T)/2
    X=np.where(mask,A,P)
   print('Completed rank',k,'validation RMSE',round(rmse(10*expit(P[a[va],b[va]])),5),flush=True)
 # Train-only empirical win rates and ID correlation.
 count=np.bincount(np.r_[a[tr],b[tr]],minlength=n); strength=np.bincount(np.r_[a[tr],b[tr]],weights=np.r_[y[tr]-5,5-y[tr]],minlength=n)/np.maximum(count,1)
 print('ID vs mean advantage Spearman:',spearmanr(ids,strength).statistic)
 # Cluster latent matchup profiles from training-only zero-filled matrix.
 E=U[:,:16]*np.sqrt(s[:16]);
 for k in [8,16,32,64]:
  c=KMeans(n_clusters=k,n_init=5,random_state=42).fit_predict(E)
  ix=np.r_[c[a[tr]]*k+c[b[tr]],c[b[tr]]*k+c[a[tr]]]; vals=np.r_[y[tr],10-y[tr]]
  sums=np.bincount(ix,weights=vals,minlength=k*k); counts=np.bincount(ix,minlength=k*k); M=((sums+25)/(counts+5)).reshape(k,k)
  print('Cluster count',k,'validation RMSE',round(rmse(M[c[a[va]],c[b[va]]]),5))
 print('Finished. No checkpoints modified.')
if __name__=='__main__':main()
