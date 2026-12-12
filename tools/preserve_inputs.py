"""Copy locally available experiment inputs without linking to the source tree."""
import hashlib,json,pathlib,shutil
root=pathlib.Path(__file__).resolve().parents[1]
src=pathlib.Path('/home/saigum/Desktop/DistributedscNOT')
inv={r['path']:r for r in json.loads((root/'provenance/source_inventory_before.json').read_text())}
selected=[p for folder in ['gembeddings','godata','vars','ensemblids'] for p in (src/folder).rglob('*') if p.is_file() and not p.is_symlink()]
selected.append(src/'datasets/adamson.h5ad')
rows=[]
for p in selected:
 rel=str(p.relative_to(src)); r=inv[rel]
 rows.append({'source':rel,'destination':'inputs/'+rel,'sha256':r['sha256'],'size':r['size'],'classification':'upstream dependency','experiment':'OT input resources','reason':'Available dataset, pretrained embedding, graph annotation, or gene identifier mapping used by historical OT configurations; original origin/terms are not inferred.'})
p=src/'PCNet2.2_graph.pkl'; actual=p.resolve();st=actual.stat()
h=hashlib.sha256(actual.read_bytes()).hexdigest()
rows.append({'source':'PCNet2.2_graph.pkl','resolved_source':str(actual),'source_symlink':str(actual),'destination':'inputs/PCNet2.2_graph.pkl','sha256':h,'size':st.st_size,'mtime_ns':st.st_mtime_ns,'classification':'upstream dependency','experiment':'PCNet transport extension','reason':'Available graph input; copied as independent regular file from the historical symlink target.'})
(root/'provenance/inputs_manifest.json').write_text(json.dumps(rows,indent=2))
for r in rows:
 dest=root/r['destination'];dest.parent.mkdir(parents=True,exist_ok=True)
 shutil.copy2(src/r['source'],dest,follow_symlinks=True)
print('Copied',len(rows),'inputs;',sum(r['size'] for r in rows),'bytes')
