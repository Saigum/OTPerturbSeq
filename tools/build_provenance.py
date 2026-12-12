"""Complete the artifact alias, source disposition and large-file indexes."""
import json,pathlib,collections,csv
root=pathlib.Path(__file__).resolve().parents[1];prov=root/'provenance';source='/home/saigum/Desktop/DistributedscNOT/'
files=json.loads((prov/'source_inventory_before.json').read_text()); selected={};byhash={}
for name in ['code_manifest.json','inputs_manifest.json','results_manifest.json','supplement_manifest.json']:
 x=json.loads((prov/name).read_text());rows=x if isinstance(x,list) else x['entries']
 for r in rows:
  path=(r.get('source_relative_path') or r.get('source_path') or r.get('source','')).removeprefix(source)
  dest=r.get('stored_as') or r.get('destination_path') or r.get('destination')
  selected[path]=(name,dest)
  if dest and (root/dest.split('!/',1)[0]).is_file():byhash.setdefault(r['sha256'],(name,dest,r))
aliases=[]
for r in files:
 if r['path'] in selected or r['size']==0 or not r.get('sha256') or r['sha256'] not in byhash:continue
 name,dest,origin=byhash[r['sha256']]
 aliases.append({'source_relative_path':r['path'],'destination':dest,'sha256':r['sha256'],'size':r['size'],'classification':origin.get('classification','identical-content context'),'experiment_identity':origin.get('experiment_identity',origin.get('experiment','content mirror')),'reason':'Byte-identical source mirror of an independently stored selected artifact; no additional copy needed.','identical_to_manifest':name})
 selected[r['path']]=('duplicate_locations_manifest.json',dest)
(prov/'duplicate_locations_manifest.json').write_text(json.dumps({'entries':aliases},indent=2))
ledger=[]
for r in files:
 path=r['path'];lo=path.lower()
 if path in selected:
  name,dest=selected[path];state='included' if name!='duplicate_locations_manifest.json' else 'identical-content reference';reason='See selection reason in '+name
 elif r.get('symlink'):
  state='external link accounted';dest='';name='source_inventory_before.json';reason='Historical link retained as metadata; relevant target copied independently where listed in inputs_manifest.json.'
 elif not r['size']:
  state='excluded';dest='';name='';reason='Empty historical placeholder; no implementation or experiment output bytes.'
 elif any(x in lo for x in ['__pycache__','/cache/runtime/','.numba_cache','numba_cache','.idea/','.ropeproject/','.codex/','.vscode/']):
  state='excluded';dest='';name='';reason='Generated cache, editor state, runtime bytecode or tooling metadata; not experiment evidence.'
 elif any(x in lo for x in ['image_experiment','cifar','ninco','image_rag']):
  state='excluded';dest='';name='';reason='Unrelated image research, model/data assets or generated outputs.'
 elif any(x in lo for x in ['retrieval','entmax','c0ta','c0_target','/tar_','tar_results','tar_code','ablation_study']):
  state='excluded';dest='';name='';reason='Standalone retrieval/TAR/C0-TA research or associated artifacts excluded by scope; selected mixed OT comparison context and identical-content references are listed separately.'
 elif pathlib.Path(path).suffix.lower()=='.zip':
  state='excluded';dest='';name='archive_inventory.csv';reason='Archive inventoried; relevant selected archives/members are accounted in manifests. Remaining archive is outside selected OT evidence or duplicate context.'
 else:
  state='excluded';dest='';name='';reason='Outside identifiable neural-OT implementation/results or necessary comparison/input closure after source and archive review.'
 ledger.append({'source_relative_path':path,'sha256':r.get('sha256',''),'size':r['size'],'disposition':state,'manifest':name,'stored_as':dest,'reason':reason})
with (prov/'source_disposition.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=list(ledger[0]));w.writeheader();w.writerows(ledger)
large=[]
for p in root.rglob('*'):
 if p.is_file() and p.stat().st_size>100*1024*1024:large.append({'path':str(p.relative_to(root)),'size_bytes':p.stat().st_size})
(prov/'large_files.json').write_text(json.dumps({'threshold_bytes':100*1024*1024,'files':large,'policy':'Retained locally; exact paths excluded from ordinary Git staging by root .gitignore. No publishing or git initialization performed.'},indent=2))
ignore=root/'.gitignore';base=ignore.read_text().split('# BEGIN large preserved assets')[0].rstrip();ignore.write_text(base+'\n\n# BEGIN large preserved assets\n'+''.join('/'+r['path']+'\n' for r in large)+'# END large preserved assets\n')
print(json.dumps({'source_dispositions':len(ledger),'duplicate_source_locations':len(aliases),'large_assets':len(large),'dispositions':dict(collections.Counter(r['disposition'] for r in ledger))},indent=2))
