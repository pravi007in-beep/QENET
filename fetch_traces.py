import urllib.request,hashlib,json
from pathlib import Path
P=Path(__file__).resolve().parent;D=P/'data';D.mkdir(exist_ok=True);metadata=[]
for name in ['code','conv']:
 u=f'https://raw.githubusercontent.com/Azure/AzurePublicDataset/master/data/AzureLLMInferenceTrace_{name}.csv'
 with urllib.request.urlopen(u,timeout=30) as response:
  lines=[]
  for i,line in enumerate(response):
   lines.append(line)
   if i==4000:break
 b=b''.join(lines);f=D/f'azure2023_{name}_first4000.csv';f.write_bytes(b);metadata.append({'dataset':'Azure LLM inference trace 2023','stream':name,'url':u,'rows':len(lines)-1,'selection':'first 4000 data rows in publisher file order','sha256':hashlib.sha256(b).hexdigest()});print(name,len(b),b[:180],flush=True)
for fn in ['LICENSE','AzureLLMInferenceDataset2023.md']:
 (D/fn).write_bytes(urllib.request.urlopen('https://raw.githubusercontent.com/Azure/AzurePublicDataset/master/'+fn,timeout=30).read())
json.dump(metadata,open(D/'provenance.json','w'),indent=2)
