"""Reproducible discrete-event cloud scheduling experiment; no external traces used."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import numpy as np,pandas as pd,time,json,pickle,platform
from pathlib import Path
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score,mean_absolute_error,mean_squared_error
P=Path(__file__).resolve().parent/'direct_mlp_training'; (P/'results').mkdir(parents=True,exist_ok=True)
def pairs(n,seed):
 r=np.random.default_rng(seed); L=r.lognormal(2.2,.7,n); c=r.uniform(.1,1,n); m=r.uniform(.1,1,n); speed=r.uniform(1,4,n); bw=r.uniform(.6,2,n)
 X=np.c_[np.log(L),c,m,speed,bw]
 # Runtime is simulator-defined service demand, not a measured physical runtime.
 t=L*(.2+.8*c)/speed + L*.35*m/bw + .2*np.sin(c*3)**2
 return X,t
X,y=pairs(18000,11); V,v=pairs(4000,12); T,t=pairs(6000,13)
sc=StandardScaler().fit(X); ys=np.log(y); model=MLPRegressor(hidden_layer_sizes=(32,16),activation='relu',solver='adam',max_iter=1,warm_start=True,batch_size=256,learning_rate_init=.002,random_state=17,alpha=.0001)
hist=[]; best=1e9; patience=0; start=time.perf_counter()
for epoch in range(180):
 model.partial_fit(sc.transform(X),ys)
 pred=np.exp(model.predict(sc.transform(V))); loss=np.mean((np.log(pred)-np.log(v))**2)
 hist.append([epoch+1,model.loss_,loss])
 if loss<best-1e-6: best=loss; bestmodel=pickle.dumps(model); patience=0
 else: patience+=1
 if patience>=20: break
trainsec=time.perf_counter()-start; model=pickle.loads(bestmodel); pred=np.exp(model.predict(sc.transform(T)))
perf={'r2':r2_score(t,pred),'mae_s':mean_absolute_error(t,pred),'rmse_s':float(np.sqrt(mean_squared_error(t,pred))),'mape_percent':float(np.mean(abs(pred-t)/t)*100),'within_10_percent':float(np.mean(abs(pred-t)/t<=.1)*100),'parameters':sum(a.size for a in model.coefs_+model.intercepts_),'training_seconds':trainsec,'epochs':len(hist),'platform':platform.platform(),'cpu':platform.processor(),'numpy':np.__version__}
pd.DataFrame(hist,columns=['epoch','training_loss','validation_log_mse']).to_csv(P/'results/history.csv',index=False)
pd.DataFrame({'actual_s':t,'predicted_s':pred,**{f'x{i}':T[:,i] for i in range(5)}}).to_csv(P/'results/predictions.csv',index=False)
with open(P/'results/model.pkl','wb') as f: pickle.dump((sc,model),f)
json.dump(perf,open(P/'results/model_metrics.json','w'),indent=2)

pickle.dump((sc,model),open(Path(__file__).resolve().parent/'previous_model.pkl','wb'))
print('Saved direct MLP estimator weights')
