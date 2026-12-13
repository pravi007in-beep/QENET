from experiment import *
bundle=pickle.load(open(R/'models.pkl','rb'));w=json.load(open(R/'configuration.json'))['weights']
# With no completed tasks, hidden future runtimes cannot alter placement.
s=Scenario(909,4,1,'mixed',n=20,bundle=bundle);s.arrival=np.arange(20)*.0001;s.deadline=s.arrival+2.5*s.L+10;s.actual[:]=100
_,a=simulate(s,'QENet',w,True);s.actual[:]=200;_,b=simulate(s,'QENet',w,True);assert np.array_equal(a.vm,b.vm),'Future service leaked into decisions'
# Check exact accounting and non-overlap on real executed records.
s=Scenario(910,8,1,'mixed',n=100,bundle=bundle);out,z=simulate(s,'QENet',w,True)
for _,v in z.groupby('vm'):
 assert np.all(v.start.to_numpy()[1:]>=v.finish.to_numpy()[:-1]-1e-10)
assert np.all(z.start>=z.arrival)
assert abs(out['energy_kj']*1000-(out['makespan_s']*s.idle.sum()+z.dynamic_energy.sum()))<1e-7
assert abs(out['throughput_tasks_s']-100/out['makespan_s'])<1e-10
runs=pd.read_csv(R/'runs.csv');assert len(runs)==2520
assert runs.groupby(['seed','vms','load','kind']).workload_sha256.nunique().eq(1).all()
assert not runs.drop(columns=['workload_sha256']).isna().any().any()
print('PASS future-runtime isolation, FCFS non-overlap, arrival order, energy accounting, throughput identity, shared workload hashes and run inventory')
