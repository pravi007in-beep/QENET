from experiment import *
bundle=pickle.load(open(R/'models.pkl','rb'));weights=json.load(open(R/'configuration.json'))['weights'];res=[]
for sd in range(31,41):
 for nv in [4,8,16]:
  for ld in [.5,1,1.5]:
   for kind in ['mixed','memory']:
    s=Scenario(sd,nv,ld,kind,bundle=bundle);out,z=simulate(s,'DirectMLPJoint',weights,True);res.append(out)
    if sd==31 and nv==8 and ld==1 and kind=='mixed':z.to_csv(R/'trace_DirectMLPJoint.csv',index=False)
x=pd.read_csv(R/'runs.csv');x=x[x.method!='DirectMLPJoint'];pd.concat([x,pd.DataFrame(res)],ignore_index=True).to_csv(R/'runs.csv',index=False)
print('Matched direct MLP architecture ablation',len(res))
