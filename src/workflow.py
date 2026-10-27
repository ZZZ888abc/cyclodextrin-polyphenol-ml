"""Portable optimized native-CD surrogate; grouping and preprocessing stay fold-local."""
from pathlib import Path
import argparse,csv,hashlib,importlib.metadata,json,os,platform,subprocess,sys,time
from datetime import datetime,timezone
import joblib,numpy as np,pandas as pd
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import data_contract as contract
import nested_selection as selection
from enhanced_model import FINGERPRINT,SHAPE,build_enhanced_model
VERSION='native_cd_structural_nested_optimization_20261003_v2'

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write_json(p,d):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(d,ensure_ascii=False,indent=2),encoding='utf-8')
def bits(path,ids):
    d=json.loads(path.read_text(encoding='utf-8'))
    if len(set(d['guest_ids']))!=len(d['guest_ids']) or set(d['guest_ids'])!=set(ids) or d['shape']!=[len(ids),2048]:raise ValueError('Fingerprint identity mismatch')
    if len(d['bitstrings'])!=len(ids) or any(len(b)!=2048 or set(b)-{'0','1'} for b in d['bitstrings']):raise ValueError('Invalid 2048-bit fingerprints')
    t=pd.DataFrame([[int(c) for c in b] for b in d['bitstrings']],columns=FINGERPRINT);t.insert(0,'guest_id',d['guest_ids']);return t

def data():
    d=contract.audit().reset_index(drop=True)
    f=ROOT/'data/features'
    d=d.merge(bits(f/'fingerprints.json',d.guest_id.unique()),on='guest_id',validate='many_to_one')
    s=pd.read_csv(f/'new_features.csv')
    if s.guest_id.duplicated().any():raise ValueError('Duplicate structure features')
    d=d.merge(s,on=['guest_id','formal_charge'],validate='many_to_one')
    if len(d)!=96:raise ValueError('Training identity mismatch')
    d['identical_feature_group']=d[selection.NUMERIC].astype(str).agg('|'.join,axis=1)
    return d

def manifest(model):
    return {'model_version':VERSION,'family':'fingerprint_kernel','alpha':1.0,'model_sha256':sha(model),'features':[*contract.FEATURES,*FINGERPRINT],
            'data_sha256':{str(p.relative_to(ROOT)):sha(p) for p in [ROOT/'data/training/pair_scores.csv',ROOT/'data/training/guest_descriptors.csv',ROOT/'data/features/fingerprints.json',ROOT/'data/features/new_features.csv']},
            'source_code_sha256':{p.name:sha(p) for p in sorted((ROOT/'src').glob('*.py'))},'validation_scope':'Retrospective nested selection process; not a prospective external test'}

def check_model():
    p=ROOT/'models/model.joblib';m=json.loads((ROOT/'models/model_manifest.json').read_text(encoding='utf-8'))
    if sha(p)!=m['model_sha256']:raise ValueError('Model hash mismatch')
    for rel,h in m['data_sha256'].items():
        if sha(ROOT/rel)!=h:raise ValueError('Training data hash mismatch')
    for name,h in m['source_code_sha256'].items():
        if sha(ROOT/'src'/name)!=h:raise ValueError('Model code hash mismatch')
    return joblib.load(p)

def identity():return pd.read_csv(ROOT/'data/molecule_identity.csv').set_index('guest_id')
def structure_map():
    s=pd.read_csv(ROOT/'data/structures/structure_manifest.csv').fillna('')
    return dict(zip(s.structure_id,s.file))

def export_validation(out):
    source=pd.read_csv(ROOT/'results/validation/guest_nested_predictions.csv');names=identity();structures=structure_map();rows=[]
    for _,r in source.iterrows():
        n=names.loc[r.guest_id]
        rows.append({'candidate_id':r.pair_id,'track_id':4,'guest_id':r.guest_id,'guest_name':n.common_name,'parent_smiles':n.isomeric_smiles,'composition':f'{r.cd_type}-CD + {n.common_name}',
          'key_prediction_metric':'Vina score (kcal/mol)','predicted_value':r.nested_selected,'computed_reference_value':r.actual,'model_version':VERSION,'run_version':'submission_optimized_20261004_v1',
          'structure_file':structures.get(r.pair_id,''),'evidence_scope':'nested model-selection OOF; not full-fit model validation','notes':'Historical structure represents original docking, not a new ML-generated pose.'})
    out.parent.mkdir(parents=True,exist_ok=True);pd.DataFrame(rows).to_csv(out,index=False);print('Exported',len(rows),'nested validation rows')

def train(validate=False):
    cfg=json.loads((ROOT/'data/train_config.json').read_text(encoding='utf-8'))
    assert cfg['final_family']=='fingerprint_kernel' and cfg['final_alpha']==1.0
    d=data();out=ROOT/'results/validation'
    with threadpool_limits(limits=2):
        if validate:
            selections={}
            for label,field in [('guest','guest_id'),('scaffold','scaffold'),('identical_feature','identical_feature_group')]:
                pred,fold=selection.nested_evaluate(d,field)
                ref=pd.read_csv(ROOT/f'data/reference_validation/{label}_nested_predictions.csv').set_index('pair_id')
                if not np.allclose(pred.nested_selected,pred.pair_id.map(ref.nested_selected),atol=1e-9,rtol=0):raise AssertionError('Nested predictions differ from frozen optimization')
                pred.to_csv(out/f'{label}_nested_predictions.csv',index=False);selections[label]=fold
                print(label,'MAE',float(abs(pred.actual-pred.nested_selected).mean()),flush=True)
            write_json(out/'fold_selection.json',selections)
        losses=selection.inner_predictions(d,'guest_id');choice=selection.lowest(losses);family,alpha=selection.CANDIDATES[choice]
        if (family,alpha)!=('fingerprint_kernel',1.0):raise AssertionError('Final model selection differs from frozen version')
        fitted=build_enhanced_model(family,alpha).fit(d,d[contract.TARGET].to_numpy())
        existing=check_model()
        if not np.allclose(existing.predict(d),fitted.predict(d),atol=1e-9,rtol=0):raise AssertionError('Refit does not reproduce submitted model')
        joblib.dump(fitted,ROOT/'models/model.joblib',compress=3)
        write_json(ROOT/'models/model_manifest.json',manifest(ROOT/'models/model.joblib'))
    write_json(out/'full_data_selection.json',{'candidates':[{'family':f,'alpha':a,'inner_mae':float(losses[i])} for i,(f,a) in enumerate(selection.CANDIDATES)],'selected_family':family,'selected_alpha':alpha,'nested_validation_rerun':validate})
    print('Optimized model selection and refit PASS:',family,alpha);export_validation(ROOT/'results/results.csv')

def predict(inp,fp,out):
    train_data=data();source=pd.read_csv(inp);contract.validate_features(source)
    source=source.merge(bits(fp,source.guest_id.unique()),on='guest_id',validate='many_to_one')
    known=train_data.drop_duplicates('guest_id').set_index('guest_id');columns=[*selection.NUMERIC,*FINGERPRINT]
    for _,r in source.iterrows():
        if r.guest_id in known.index and not np.allclose(r[columns].to_numpy(float),known.loc[r.guest_id,columns].to_numpy(float),atol=1e-6,rtol=0):raise ValueError('Known ID supplied with different features')
    estimate=check_model().predict(source)
    rows=[]
    smiles='';prov=inp.with_suffix('.provenance.json')
    if prov.exists():
        pr=json.loads(prov.read_text(encoding='utf-8'));smiles=pr.get('parent_smiles',pr.get('parent_isomeric_smiles_canonical',''))
    for index,r in source.iterrows():
        warnings=[c for c in selection.NUMERIC if not train_data[c].min()<=r[c]<=train_data[c].max()]
        flag='KNOWN_GUEST_FULL_FIT_NOT_VALIDATION' if r.guest_id in known.index else 'OUTSIDE_TRAINING_RANGES_UNVALIDATED' if warnings else 'NOVEL_GUEST_UNVALIDATED'
        rows.append({'candidate_id':r.host_model_id+'__'+r.guest_id,'track_id':4,'guest_id':r.guest_id,'composition':f'{r.cd_type}-CD + {r.guest_id}','parent_smiles':r.get('parent_smiles',smiles),
          'predicted_value':float(estimate[index]),'key_prediction_metric':'Vina score (kcal/mol)','model_version':VERSION,'run_version':'submission_optimized_20261004_v1','domain_flag':flag,'range_warnings':';'.join(warnings),
          'notes':'Prediction only; no external labels used. Nested-process MAE is not an individual interval. Model supports original alpha, beta and gamma CDs.'})
    rows.sort(key=lambda r:(r['predicted_value'],r['candidate_id']))
    for i,r in enumerate(rows,1):r['rank_by_predicted_score']=i
    out.parent.mkdir(parents=True,exist_ok=True);pd.DataFrame(rows).to_csv(out,index=False);print('Screened',len(rows),'candidates')

def verify():
    d=data();check_model()
    result=pd.read_csv(ROOT/'results/results.csv');ref=pd.read_csv(ROOT/'data/reference_validation/guest_nested_predictions.csv').set_index('pair_id')
    assert len(result)==96 and np.allclose(result.predicted_value,result.candidate_id.map(ref.nested_selected),atol=1e-9,rtol=0)
    for _,r in pd.read_csv(ROOT/'data/structures/structure_manifest.csv').iterrows():assert sha(ROOT/r.file)==r.sha256
    for name in ['guest','scaffold']:
        r=pd.read_csv(ROOT/f'results/validation/{name}_nested_predictions.csv')
        target=.15436387310579333 if name=='guest' else .24933909155818332
        assert abs(float(abs(r.actual-r.nested_selected).mean())-target)<1e-9
    bad=d.iloc[:1].copy();bad.loc[:,'host_model_id']='UNSUPPORTED_HOST'
    try:contract.validate_features(bad)
    except ValueError:pass
    else:raise AssertionError('Unsupported hosts must be rejected by original-CD predictor')
    assert len(list((ROOT/'models').glob('*.joblib')))==1
    print('PASS: sole optimized weight, frozen predictions, data/code hashes, all structure files and host validation')

def main(command):
    p=argparse.ArgumentParser()
    if command=='train':p.add_argument('--validate',action='store_true',help='Rerun all 70 nested outer folds; more expensive than final selection/refit')
    if command in ['screen','predict']:
        p.add_argument('--input',type=Path);p.add_argument('--fingerprints',type=Path);p.add_argument('--output',type=Path)
    args=p.parse_args();t=time.perf_counter();status='FAILED'
    def resolve(x):return x if x.is_absolute() else ROOT/x
    try:
        if command=='train':train(args.validate)
        elif command=='verify':verify()
        elif command=='predict' and args.input is None:export_validation(resolve(args.output or Path('results/results.csv')))
        else:predict(resolve(args.input or Path('data/examples/new_guest.csv')),resolve(args.fingerprints or Path('data/examples/fingerprints.json')),resolve(args.output or Path('results/screened_candidates.csv')))
        status='PASS'
    finally:
        write_json(ROOT/'logs'/f'{command}.json',{'status':status,'model_version':VERSION,'time_utc':datetime.now(timezone.utc).isoformat(),'elapsed_seconds':round(time.perf_counter()-t,3),'python':platform.python_version(),'os':platform.system(),'cpu':platform.processor(),'logical_cpu_count':os.cpu_count(),'random_seed':None,'grouping':'Deterministic GroupKFold4 / LOGO; no shuffle','dependencies':{k:importlib.metadata.version(k) for k in ['numpy','pandas','scikit-learn','scipy','joblib','threadpoolctl']}})

if __name__=='__main__':main('verify')
