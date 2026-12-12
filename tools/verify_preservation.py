"""Verify source preservation and the independent exact copies in the manifests."""
import argparse,hashlib,json,os,pathlib,subprocess,sys,zipfile
ROOT=pathlib.Path(__file__).resolve().parents[1]
SOURCE=pathlib.Path('/home/saigum/Desktop/DistributedscNOT')
def digest(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 return h.hexdigest()
def main():
 errors=[]; checked=0; cache={}; entries=[]
 before=json.loads((ROOT/'provenance/source_inventory_before.json').read_text()); bypath={r['path']:r for r in before}
 now=[]
 for root,dirs,files in os.walk(SOURCE):
  dirs[:]=[x for x in dirs if x!='.git']
  now.extend(str((pathlib.Path(root)/f).relative_to(SOURCE)) for f in files)
 if set(now)!=set(bypath):errors.append({'source_file_set_changed':sorted(set(now)^set(bypath))})
 for r in before:
  p=SOURCE/r['path']
  if not p.exists() and not p.is_symlink():continue
  st=p.lstat()
  for k,v in [('size',st.st_size),('mtime_ns',st.st_mtime_ns),('mode',st.st_mode),('inode',st.st_ino)]:
   if r[k]!=v:errors.append({'source_metadata_changed':r['path'],'field':k,'before':r[k],'after':v})
  if r.get('symlink') is not None:
   if os.readlink(p)!=r['symlink']:errors.append({'source_symlink_changed':r['path']})
  elif r.get('sha256') and digest(p)!=r['sha256']:errors.append({'source_hash_changed':r['path']})
 status=subprocess.check_output(['git','--no-optional-locks','-C',str(SOURCE),'status','--porcelain=v1','--untracked-files=all'],text=True)
 (ROOT/'provenance/source_git_status_after.txt').write_text(status)
 if status!=(ROOT/'provenance/source_git_status_before.txt').read_text():errors.append('Source Git status changed')
 for name in ['code_manifest.json','inputs_manifest.json','results_manifest.json','supplement_manifest.json','duplicate_locations_manifest.json']:
  obj=json.loads((ROOT/'provenance'/name).read_text());rows=obj if isinstance(obj,list) else obj['entries']
  for r in rows:
   entry=dict(r);entry['manifest']=name;entries.append(entry)
   dest=r.get('stored_as') or r.get('destination_path') or r.get('destination')
   if not dest:errors.append({'missing_destination':r});continue
   archive_path,sep,member=dest.partition('!/')
   p=ROOT/archive_path
   if not p.is_file():errors.append({'missing_copy':dest});continue
   if p.is_symlink():errors.append({'symlink_copy':dest});continue
   if dest not in cache:
    if sep:
     with zipfile.ZipFile(p) as z:cache[dest]=hashlib.sha256(z.read(member)).hexdigest()
    else:cache[dest]=digest(p)
   if cache[dest]!=r['sha256']:errors.append({'copy_hash_mismatch':dest})
   if r.get('resolved_source'):
    original=pathlib.Path(r['resolved_source'])
    if digest(original)!=r['sha256'] or original.stat().st_mtime_ns!=r['mtime_ns']:
     errors.append({'external_input_target_changed':str(original)})
   source=r.get('source_relative_path') or r.get('source_path') or r.get('source')
   if source:
    s=pathlib.Path(source)
    if not s.is_absolute():s=SOURCE/s
    if not sep and s.is_file() and s.stat().st_ino==p.stat().st_ino and s.stat().st_dev==p.stat().st_dev:errors.append({'hard_link_to_source':dest})
   checked+=1
 for r in json.loads((ROOT/'provenance/source_directories_before.json').read_text()):
  p=SOURCE/r['path']
  if not p.is_dir() or p.stat().st_mtime_ns!=r['mtime_ns'] or p.stat().st_mode!=r['mode']:
   errors.append({'source_directory_metadata_changed':r['path']})
 head=subprocess.check_output(['git','-C',str(SOURCE),'rev-parse','HEAD'],text=True)
 if head!=(ROOT/'provenance/source_git_head.txt').read_text():errors.append('Source HEAD changed')
 # No preserved or runnable artifact may be a link back into the old project.
 for p in ROOT.rglob('*'):
  if p.is_symlink():errors.append({'unexpected_destination_symlink':str(p.relative_to(ROOT))})
 report={'source_files_verified':len(before),'manifest_entries_verified':checked,'unique_stored_artifacts_verified':len(cache),'errors':errors,'passed':not errors,'atime_policy':'Access times excluded; read-only audit can update them.'}
 (ROOT/'provenance/verification_preservation.json').write_text(json.dumps(report,indent=2))
 (ROOT/'provenance/extraction_manifest.json').write_text(json.dumps({'source_root':str(SOURCE),'entries':entries},indent=2))
 print(json.dumps(report,indent=2));return int(bool(errors))
if __name__=='__main__':sys.exit(main())
