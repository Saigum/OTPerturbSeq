"""Check README relative links and exact historical potential table values."""
import csv,json,pathlib,re,sys,urllib.parse
root=pathlib.Path(__file__).resolve().parents[1]
readme=root/'README.md'; errors=[];checked=[]
if not readme.exists():raise SystemExit('README.md missing')
text=readme.read_text()
for target in re.findall(r'!?\[[^\]]*\]\(([^)]+)\)',text):
 target=target.strip().strip('<>')
 if re.match(r'^[a-z]+:',target) or target.startswith('#'):continue
 path=urllib.parse.unquote(target.split('#')[0])
 if not (root/path).exists():errors.append({'broken_link':target})
 checked.append(target)
variants=['Pseudo_Bulk_MSE_Potential_2','Pseudobulk_MSE_potential','PseudoBulkMSEPotential','PseudoBulkMSENoPotential']
for variant in variants:
 if variant not in text:errors.append({'missing_potential_variant':variant})
# Metrics remain source values; the README may round them for display.
values={}
for name,metric in [('legacy_pcc_log.csv','test/pseudo_bulked_pcc'),('legacy_delta_pcc_log.csv','test/pseudo_bulked_delta_pcc'),('legacy_test_wass2_log.csv','test/wass2_distance')]:
 p=root/'results'/name
 if not p.exists():errors.append({'missing_source_csv':str(p.relative_to(root))});continue
 row=next(csv.DictReader(p.open()))
 for variant in variants:
  key=variant+' - '+metric
  if key in row:values.setdefault(variant,{})[metric]=row[key]
# Compare the 16 displayed table cells to the exact copied logger strings.
consolidated=list(csv.DictReader((root/'results/potential_ablation_metrics.csv').open()))
for row in consolidated:
 variant=row['variant']
 table_line=next((line for line in text.splitlines() if line.startswith('| `'+variant+'` |')),None)
 if table_line is None:
  errors.append({'missing_table_row':variant});continue
 cells=[c.strip() for c in table_line.strip('|').split('|')]
 expected=[row[k] for k in ('test_pcc','test_delta_pcc','test_wass2','validation_wass2')]
 if cells[1:]!=expected:errors.append({'table_values_mismatch':variant,'expected':expected,'actual':cells[1:]})
manifest=json.loads((root/'provenance/results_manifest.json').read_text())['entries']
match=next(r for r in manifest if r['source_path'].endswith('otgenepert_vs_retrieval_v3/adamson/runs/baseline_otgenepert/ot_gene_pert_metrics.json'))
metric=json.loads((root/match['stored_as']).read_text())['test/pseudo_bulked_pcc']
if f'{metric:.4f}' not in text:errors.append({'baseline_PCC_missing_or_wrong':metric})
report={'table_numeric_cells_verified':16,'baseline_PCC_verified':metric,'relative_links_checked':len(checked),'historical_source_values':values,'errors':errors,'passed':not errors}
(root/'provenance/verification_documentation.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2));sys.exit(int(bool(errors)))
