"""Audit a completed run; select position weights using validation only."""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('folder',type=Path); args=ap.parse_args()
    folder=args.folder
    manifest=json.loads((folder/'run_manifest.json').read_text())
    expected={(t,v,s) for t in manifest['targets'] for v in manifest['variants'] for s in manifest['seeds']}
    records={}
    reference=None
    for path in folder.glob('*/result.json'):
        r=json.loads(path.read_text()); key=(r['target'],r['variant'],r['seed'])
        if key not in expected: raise ValueError(f'Unexpected result: {key}')
        if r['smoke_only']: raise ValueError('Smoke tests cannot be ranked as experiment results')
        if r['epochs_budget']!=manifest['epochs']: raise ValueError('Mixed training budgets')
        pred=pd.read_csv(path.parent/'test_predictions.csv')
        keys=pred[['origin','date','horizon']]
        if reference is None: reference=keys
        pd.testing.assert_frame_equal(reference,keys)
        if not np.isfinite(pred[['y_true','y_pred']]).all().all(): raise ValueError('Non-finite predictions')
        records[key]=r
    missing=sorted(expected-records.keys())
    audit={'expected_jobs':len(expected),'complete_jobs':len(records),'missing_jobs':missing,
           'same_test_calendar':True,'all_predictions_finite':True,
           'evidence_level':'pilot only' if manifest['epochs']<30 or len(manifest['seeds'])<3 else 'full registered budget',
           'selection':'macro average validation MAE relative to paired no-weight control; test never used to select'}
    (folder/'audit.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
    if missing:
        print(json.dumps(audit,indent=2)); return
    rows=[]
    for (target,variant,seed),r in records.items():
        base=records[(target,'none',seed)]['validation_mae']
        rows.append({'target':target,'variant':variant,'seed':seed,'val_mae':r['validation_mae'],
                     'val_relative_mae':r['validation_mae']/base,**r['test_first_step']})
    frame=pd.DataFrame(rows)
    ranking=frame.groupby('variant').val_relative_mae.agg(['mean','std','count']).sort_values('mean')
    ranking.to_csv(folder/'validation_ranking.csv')
    frame.to_csv(folder/'audited_results.csv',index=False)
    print(json.dumps(audit,indent=2)); print(ranking.to_string())

if __name__=='__main__': main()
