"""QENet residual runtime model and validation-selected online scheduling.
Synthetic workloads, fixed seeds, disjoint fitting / selection / evaluation.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import numpy as np,pandas as pd,pickle,json,time,platform,hashlib
from pathlib import Path
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import r2_score,mean_absolute_error,mean_squared_error
P=Path(__file__).resolve().parent;R=P/'results';R.mkdir(exist_ok=True)
def pairs(n,seed,shift=False):
 r=np.random.default_rng(seed); L=r.lognormal(2.5 if shift else 2.2,.95 if shift else .7,n); c=r.uniform(.1,1,n);m=r.uniform(.1,1,n);s=r.uniform(.7 if shift else 1,5 if shift else 4,n);b=r.uniform(.4 if shift else .6,2.5 if shift else 2,n)
 X=np.c_[np.log(L),c,m,s,b];y=L*(.2+.8*c)/s+.35*L*m/b+.2*np.sin(3*c)**2
 return X,y
def nominal(X):return np.exp(X[:,0])*(1/X[:,3]+.35*X[:,2]/X[:,4])
def metrics(y,p):return {'r2':r2_score(y,p),'mae_s':mean_absolute_error(y,p),'rmse_s':float(np.sqrt(mean_squared_error(y,p))),'mape_percent':float(np.mean(abs(p-y)/y)*100),'within_5_percent':float(np.mean(abs(p-y)/y<=.05)*100),'within_10_percent':float(np.mean(abs(p-y)/y<=.1)*100)}
def train():
 X,y=pairs(18000,11);V,v=pairs(4000,12);T,t=pairs(6000,13);O,o=pairs(6000,14,True);sc=StandardScaler().fit(X);zs=sc.transform(X);vs=sc.transform(V);target=np.log(y/nominal(X));models=[];rows=[];allhist=[]
 for sd in [17,18,19,20,21]:
  model=MLPRegressor(hidden_layer_sizes=(12,6),activation='tanh',solver='adam',alpha=.0001,batch_size=256,learning_rate_init=.002,max_iter=1,random_state=sd)
  best=np.inf;bad=0;start=time.perf_counter()
  for epoch in range(250):
   model.partial_fit(zs,target);vp=nominal(V)*np.exp(model.predict(vs));loss=np.mean((np.log(vp)-np.log(v))**2);allhist.append([sd,epoch+1,model.loss_,loss])
   if loss<best-1e-8:best=loss;blob=pickle.dumps(model);bad=0
   else:bad+=1
   if bad>=30:break
  model=pickle.loads(blob);sec=time.perf_counter()-start;models.append(model)
  for split,xx,yy in [('test',T,t),('shifted',O,o)]:
   pp=nominal(xx)*np.exp(model.predict(sc.transform(xx)));rows.append({'model':'QENet','train_seed':sd,'split':split,'parameters':sum(x.size for x in model.coefs_+model.intercepts_),'training_seconds':sec,'validation_log_mse':best,**metrics(yy,pp)})
  if sd==17:pd.DataFrame({'actual_s':t,'predicted_s':nominal(T)*np.exp(model.predict(sc.transform(T))),**{f'x{i}':T[:,i] for i in range(5)}}).to_csv(R/'predictions.csv',index=False)
 oldsc,old=pickle.load(open(P/'previous_model.pkl','rb'));tree=HistGradientBoostingRegressor(max_iter=150,max_leaf_nodes=15,learning_rate=.1,l2_regularization=.1,random_state=17).fit(X,np.log(y));
 for name,fn in [('PreviousQENet',lambda xx:np.exp(old.predict(oldsc.transform(xx)))),('Analytical',nominal),('Tree',lambda xx:np.exp(tree.predict(xx)))]:
  for split,xx,yy in [('test',T,t),('shifted',O,o)]:rows.append({'model':name,'train_seed':17,'split':split,'parameters':737 if name=='PreviousQENet' else np.nan,'training_seconds':np.nan,'validation_log_mse':np.nan,**metrics(yy,fn(xx))})
 pd.DataFrame(rows).to_csv(R/'regression.csv',index=False);pd.DataFrame(allhist,columns=['train_seed','epoch','training_loss','validation_log_mse']).to_csv(R/'history.csv',index=False)
 bundle=(sc,models,oldsc,old,tree);pickle.dump(bundle,open(R/'models.pkl','wb'));return bundle
class Scenario:
 def __init__(self,seed,nv,load,kind,n=300,noise=.05,bundle=None):
  r=np.random.default_rng(seed);self.seed=seed;self.nv=nv;self.load=load;self.kind=kind;self.n=n;self.noise=noise;self.speed=np.linspace(1,4,nv);self.bw=np.linspace(2,.6,nv);self.idle=np.linspace(35,50,nv);self.dyn=np.linspace(55,110,nv)
  self.L=r.lognormal(2.2,.7,n);self.cpu=r.uniform(.1,1,n);self.mem=r.uniform(.1,1,n)
  if kind=='memory':self.mem=r.uniform(.7,1,n);self.cpu=r.uniform(.1,.5,n)
  if kind=='bursty':inter=r.exponential(6/(nv*load),n)*np.tile([.2]*30+[1.8]*30,int(np.ceil(n/60)))[:n]
  else:inter=r.exponential(6/(nv*load),n)
  self.arrival=np.cumsum(inter);self.deadline=self.arrival+self.L*2.5+10
  self.actual=self.L[:,None]*(.2+.8*self.cpu[:,None])/self.speed+.35*self.L[:,None]*self.mem[:,None]/self.bw+.2*np.sin(self.cpu[:,None]*3)**2
  self.actual*=r.lognormal(-.5*noise**2,noise,(n,nv));self.nominal=self.L[:,None]/self.speed+.35*self.L[:,None]*self.mem[:,None]/self.bw
  self.features=np.stack(np.broadcast_arrays(np.log(self.L[:,None]),self.cpu[:,None],self.mem[:,None],self.speed[None,:],self.bw[None,:]),axis=-1).reshape(-1,5)
  sc,models,oldsc,old,tree=bundle;self.est={};self.latency={}
  for name,fn in [('QENet',lambda:nominal(self.features)*np.exp(models[0].predict(sc.transform(self.features)))),('PreviousQENet',lambda:np.exp(old.predict(oldsc.transform(self.features)))),('TreeJoint',lambda:np.exp(tree.predict(self.features)))]:
   st=time.perf_counter();self.est[name]=fn().reshape(n,nv);self.latency[name]=(time.perf_counter()-st)*1000/n
  self.est['AnalyticalJoint']=self.nominal
  self.hash=hashlib.sha256(self.actual.tobytes()+self.arrival.tobytes()).hexdigest()
def simulate(s,method,weights=(.1,.1,1),trace=False,model_override=None):
 from collections import deque
 nv=s.nv;n=s.n;ready=np.zeros(nv);actual_free=np.zeros(nv);busy=np.zeros(nv);busy_est=np.zeros(nv);pending=[deque() for _ in range(nv)];rows=[];ew,hw,fw=weights
 if method in ['PreviousQENet','DirectMLPJoint']:est=s.est['PreviousQENet']
 elif method in ['AnalyticalJoint']:est=s.nominal
 elif method=='TreeJoint':est=s.est['TreeJoint']
 elif method in ['RoundRobin','LeastQueue','NominalEFT','PowerOfTwo','MinEnergy']:est=s.nominal
 else:est=s.est['QENet'] if model_override is None else model_override
 if method=='NoEnergy':ew=0;hw=0
 if method=='NoHorizon':hw=0
 if method=='NoBalance':fw=0
 rand=np.random.default_rng(s.seed+10000)
 st=time.perf_counter()
 for i in range(n):
  for vm in range(nv):
   while pending[vm] and pending[vm][0][1]<=s.arrival[i]:pending[vm].popleft()
   if pending[vm]:
    head=pending[vm][0];ready[vm]=max(s.arrival[i],head[0]+head[2])+sum(row[2] for row in list(pending[vm])[1:])
   else:ready[vm]=s.arrival[i]
  wait=np.maximum(ready-s.arrival[i],0);dur=est[i];finish=s.arrival[i]+wait+dur;resp=wait+dur;dyn=s.dyn*s.cpu[i]*dur
  if method=='RoundRobin':j=i%nv
  elif method=='LeastQueue':j=np.argmin(wait)
  elif method in ['NominalEFT','NeuralEFT']:j=np.argmin(finish)
  elif method=='MinEnergy':j=np.argmin(dyn)
  elif method=='PowerOfTwo':
   opts=rand.choice(nv,2,replace=False);j=opts[np.argmin(finish[opts])]
  elif method=='PreviousQENet':
   score=resp/30+.30*dyn/3000+.25*resp/(1+np.mean(wait))+2*np.maximum(finish-s.deadline[i],0)/30;j=np.argmin(score)
  else:
   # Horizon term: marginal all-VM idle energy for extending current completion frontier.
   extension=np.maximum(finish-max(ready.max(),s.arrival[i]),0);projected_square=2*busy_est*dur+dur**2
   fairness=projected_square/((busy_est.mean()+30)**2)
   score=resp/30+ew*dyn/3000+hw*extension*s.idle.sum()/3000+fw*fairness+2*np.maximum(finish-s.deadline[i],0)/30
   j=np.argmin(score)
  start=max(actual_free[j],s.arrival[i]);end=start+s.actual[i,j];actual_free[j]=end;pending[j].append((start,end,dur[j]));busy[j]+=s.actual[i,j];busy_est[j]+=dur[j];rows.append([i,s.arrival[i],j,start,end,s.actual[i,j],end-s.arrival[i],s.deadline[i],s.dyn[j]*s.cpu[i]*s.actual[i,j]])
 score_ms=(time.perf_counter()-st)*1000/n;z=np.asarray(rows);H=z[:,4].max()-s.arrival.min();energy=s.idle.sum()*H+sum(z[:,8]);u=busy/H
 out={'seed':s.seed,'vms':nv,'load':s.load,'kind':s.kind,'noise':s.noise,'tasks':n,'method':method,'makespan_s':H,'mean_response_s':z[:,6].mean(),'p95_response_s':np.quantile(z[:,6],.95),'energy_kj':energy/1000,'deadline_success_percent':100*np.mean(z[:,4]<=z[:,7]),'throughput_tasks_s':n/H,'jain_fairness':sum(u)**2/(nv*sum(u**2)),'utilization_percent':u.mean()*100,'energy_per_task_j':energy/n,'waiting_s':np.mean(z[:,3]-z[:,1]),'score_ms_task':score_ms,'inference_ms_task':s.latency.get(method,s.latency.get('QENet',0)) if method not in ['RoundRobin','LeastQueue','NominalEFT','PowerOfTwo','MinEnergy','AnalyticalJoint'] else 0,'workload_sha256':s.hash}
 if trace:return out,pd.DataFrame(z,columns=['task','arrival','vm','start','finish','service','response','deadline','dynamic_energy'])
 return out
if __name__=='__main__':
 bundle=pickle.load(open(R/'models.pkl','rb')) if (R/'models.pkl').exists() else train();print('REGRESSION',pd.read_csv(R/'regression.csv').groupby(['model','split'])[['mape_percent','r2']].mean().to_string(),flush=True)
 # Select weights exclusively on validation seeds, with the old formulation as the anchor.
 val=[Scenario(sd,nv,ld,kind,n=200,bundle=bundle) for sd in [101,102,103] for nv in [4,8] for ld in [.5,1,1.5] for kind in ['mixed','memory']]
 baseline=pd.DataFrame([simulate(s,'PreviousQENet') for s in val]);candidates=[]
 for ew in [.1,.5,1.5]:
  for hw in [0,.1,.5]:
   for fw in [0,.02,.1,.5]:
    w=(ew,hw,fw);rr=pd.DataFrame([simulate(s,'QENet',w) for s in val]);cols=['mean_response_s','energy_kj','makespan_s','p95_response_s'];ratios=(rr[cols].mean()/baseline[cols].mean()).values;fairratio=baseline.jain_fairness.mean()/rr.jain_fairness.mean();deadratio=baseline.deadline_success_percent.mean()/rr.deadline_success_percent.mean();objective=np.mean(np.log(np.r_[ratios,fairratio,deadratio]));candidates.append({'energy_weight':ew,'horizon_weight':hw,'fairness_weight':fw,'objective':objective,**rr[['mean_response_s','energy_kj','makespan_s','jain_fairness','deadline_success_percent']].mean().to_dict()})
 cv=pd.DataFrame(candidates).sort_values('objective');cv.to_csv(R/'weight_validation.csv',index=False);best=cv.iloc[0];weights=tuple(float(best[k]) for k in ['energy_weight','horizon_weight','fairness_weight']);json.dump({'weights':weights,'validation_seeds':[101,102,103],'test_seeds':list(range(31,41)),'architecture':[5,12,6,1],'parameter_count':157,'selection_objective':'mean log ratios of response, p95, energy, makespan, inverse fairness and inverse deadline success relative to PreviousQENet','platform':platform.platform(),'queue_observability':'Only completed events and predicted reservations; no future realized runtimes', 'policy_version':'nonclairvoyant-v2'},open(R/'configuration.json','w'),indent=2);print('WEIGHTS',weights,flush=True)
 methods=['RoundRobin','LeastQueue','NominalEFT','PowerOfTwo','MinEnergy','AnalyticalJoint','NeuralEFT','TreeJoint','PreviousQENet','QENet','NoEnergy','NoHorizon','NoBalance'];res=[]
 for sd in range(31,41):
  for nv in [4,8,16]:
   for ld in [.5,1,1.5]:
    for kind in ['mixed','memory']:
     s=Scenario(sd,nv,ld,kind,bundle=bundle)
     for method in methods:
      out,z=simulate(s,method,weights,True);res.append(out)
      if sd==31 and nv==8 and ld==1 and kind=='mixed':z.to_csv(R/f'trace_{method}.csv',index=False)
  print('test seed done',sd,flush=True)
 pd.DataFrame(res).to_csv(R/'runs.csv',index=False)
 # Distribution shift: 15% runtime uncertainty and alternating burst/quiet phases.
 stress=[]
 for sd in range(51,61):
  for nv in [8,16]:
   for kind in ['mixed','bursty']:
    s=Scenario(sd,nv,1,kind,n=500,noise=.15,bundle=bundle)
    for method in ['NominalEFT','AnalyticalJoint','NeuralEFT','TreeJoint','PreviousQENet','QENet']:stress.append(simulate(s,method,weights))
 pd.DataFrame(stress).to_csv(R/'stress.csv',index=False)
 # Scheduling variability from independent retraining; same workloads each time.
 retrain=[];sc,models,*_=bundle
 for mi,model in enumerate(models):
  for sd in range(31,41):
   s=Scenario(sd,8,1,'mixed',bundle=bundle);override=nominal(s.features)*np.exp(model.predict(sc.transform(s.features)));out=simulate(s,'QENet',weights,model_override=override.reshape(s.n,s.nv));out['train_seed']=17+mi;retrain.append(out)
 pd.DataFrame(retrain).to_csv(R/'retraining.csv',index=False)
 # Repeated warmed batch inference measurement for the old and new model.
 timing=[];sc,models,oldsc,old,tree=bundle;X,_=pairs(4800,901)
 for name,fn in [('PreviousQENet',lambda:np.exp(old.predict(oldsc.transform(X)))),('QENet',lambda:nominal(X)*np.exp(models[0].predict(sc.transform(X)))),('TreeJoint',lambda:np.exp(tree.predict(X)))]:
  for _ in range(5):fn()
  for rep in range(50):st=time.perf_counter();fn();timing.append([name,rep,(time.perf_counter()-st)*1000])
 pd.DataFrame(timing,columns=['model','repeat','batch_ms']).to_csv(R/'timing.csv',index=False)
 print(pd.DataFrame(res).groupby('method')[['mean_response_s','energy_kj','makespan_s','deadline_success_percent','jain_fairness']].mean().to_string(),flush=True)
