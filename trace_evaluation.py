import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from experiment import *
import hashlib
bundle=pickle.load(open(R/'models.pkl','rb'));weights=json.load(open(R/'configuration.json'))['weights'];sc,models,oldsc,old,tree=bundle;res=[];desc=[]
for stream in ['code','conv']:
 df=pd.read_csv(P/f'data/azure2023_{stream}_first4000.csv').sort_values('TIMESTAMP',kind='stable').reset_index(drop=True);times=pd.to_datetime(df.TIMESTAMP,format='mixed');tt=(times-times.min()).dt.total_seconds().to_numpy();full_mean_gap=np.diff(tt).mean();desc.append({'stream':stream,'rows':len(df),'start':str(times.min()),'end':str(times.max()),'span_s':float(tt[-1]),'mean_context_tokens':df.ContextTokens.mean(),'mean_generated_tokens':df.GeneratedTokens.mean(),'mean_gap_s':full_mean_gap})
 for block in range(8):
  sl=slice(block*500,(block+1)*500);cc=df.ContextTokens.to_numpy()[sl];gg=df.GeneratedTokens.to_numpy()[sl];demand=cc.astype(float)
  for nv in [8,16]:
   for ld in [.5,1.5]:
    s=Scenario(200+block,nv,ld,stream,n=500,bundle=bundle);s.L=demand/150.;s.cpu=.1+.9*cc/(cc+1000.);s.mem=.1+.9*cc/(cc+2000.);s.arrival=(tt[sl]-tt[sl][0])*(6/(nv*ld))/full_mean_gap;s.deadline=s.arrival+2.5*s.L+10
    s.actual=s.L[:,None]*(.2+.8*s.cpu[:,None])/s.speed+.35*s.L[:,None]*s.mem[:,None]/s.bw+.2*np.sin(s.cpu[:,None]*3)**2;s.actual*=np.random.default_rng(200+block).lognormal(-.5*.05**2,.05,(500,nv));s.nominal=s.L[:,None]/s.speed+.35*s.L[:,None]*s.mem[:,None]/s.bw
    s.features=np.stack(np.broadcast_arrays(np.log(s.L[:,None]),s.cpu[:,None],s.mem[:,None],s.speed[None,:],s.bw[None,:]),axis=-1).reshape(-1,5)
    s.est['QENet']=(nominal(s.features)*np.exp(models[0].predict(sc.transform(s.features)))).reshape(s.n,nv);s.est['PreviousQENet']=np.exp(old.predict(oldsc.transform(s.features))).reshape(s.n,nv);s.est['TreeJoint']=np.exp(tree.predict(s.features)).reshape(s.n,nv);s.hash=hashlib.sha256(s.actual.tobytes()+s.arrival.tobytes()).hexdigest()
    for method in ['NominalEFT','AnalyticalJoint','NeuralEFT','TreeJoint','PreviousQENet','QENet']:
     out=simulate(s,method,weights);out.update({'stream':stream,'block':block});res.append(out)
pd.DataFrame(res).to_csv(R/'trace_runs.csv',index=False);pd.DataFrame(desc).to_csv(R/'trace_description.csv',index=False);print('Trace runs',len(res));print(pd.DataFrame(res).groupby('method')[['mean_response_s','energy_kj','makespan_s','deadline_success_percent','jain_fairness']].mean().to_string())
scale=[]
for sd in [71,72,73,74,75]:
 for nv in [32,64]:
  s=Scenario(sd,nv,1,'mixed',n=1000,bundle=bundle)
  for method in ['NominalEFT','NeuralEFT','PreviousQENet','QENet']:scale.append(simulate(s,method,weights))
pd.DataFrame(scale).to_csv(R/'scale.csv',index=False);print('scale',len(scale))
