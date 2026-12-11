#!/usr/bin/env python3
"""Read-only checks on the final CS2 repository. No model fitting/test scoring."""
import argparse
import importlib
import importlib.metadata as md
import json
from pathlib import Path
import subprocess
import sys

EXPECTED = {'01_ingestion_eda.ipynb':35, '02_features_baseline.ipynb':15,
            '03_advanced_models.ipynb':21, '04_final_analysis_contract_ready.ipynb':14}
REQUIRED = ['requirements.txt', 'src/data.py', 'report/Report_Group_DIA3.pdf',
            'ai_governance/CONTRIBUTIONS.md', 'ai_governance/PROMPT_LOG.md',
            'ai_governance/AI_AUDIT.md']
IMPORTS = {'numpy':'numpy','pandas':'pandas','pyarrow':'pyarrow','scipy':'scipy',
           'matplotlib':'matplotlib','awpy':'awpy','scikit-learn':'sklearn',
           'lightgbm':'lightgbm','xgboost':'xgboost','shap':'shap','jupyter':'jupyter','torch':'torch'}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path.cwd())
    p.add_argument('--environment',action='store_true',help='Check actual installed versions and imports')
    p.add_argument('--requirements',default='requirements.txt',help='Pinned profile to check, relative to project root (e.g. requirements-cpu.txt)')
    p.add_argument('--data',action='store_true',help='Check dataset schema and split metadata; do not score test')
    a=p.parse_args(); root=a.root.resolve(); failures=[]
    def check(ok,msg):
        print(('PASS ' if ok else 'FAIL ')+msg)
        if not ok: failures.append(msg)
    print('Python:',sys.version.split()[0]); print('Project:',root)
    for rel in REQUIRED: check((root/rel).is_file(),rel)
    for name,n in EXPECTED.items():
        path=root/'notebooks'/name
        if not path.is_file(): check(False,str(path)); continue
        nb=json.loads(path.read_text(encoding='utf-8')); cells=[c for c in nb['cells'] if c['cell_type']=='code']
        executed=sum(c.get('execution_count') is not None for c in cells)
        errors=sum(o.get('output_type')=='error' for c in cells for o in c.get('outputs',[]))
        check(len(cells)==n and executed==n and errors==0,f'{name}: {executed}/{len(cells)} counted executions, {errors} saved errors')
    if a.environment:
        req=root/a.requirements
        check(req.is_file(), f'Dependency profile: {req.name}')
        if req.is_file():
            pins=dict(line.strip().split('==',1) for line in req.read_text(encoding='utf-8').splitlines() if '==' in line and not line.lstrip().startswith('#'))
            for package, module in IMPORTS.items():
                try:
                    installed=md.version(package); importlib.import_module(module)
                    check(installed==pins.get(package),f'{package}: installed {installed}; expected {pins.get(package)}; import OK')
                except Exception as e: check(False,f'{package}: {e}')
        check(subprocess.run([sys.executable,'-m','pip','check']).returncode==0,'pip check')
        try:
            import torch
            print('CUDA available:',torch.cuda.is_available()); print('PyTorch smoke:',torch.tensor([1.,2.]).sum().item())
        except Exception as e: check(False,f'PyTorch smoke: {e}')
    if a.data:
        try:
            sys.path.insert(0,str(root)); from src import data as cs2data
            import pyarrow.parquet as pq
            states=root/'data'/'states'; maps=list(states.glob('de_*.parquet'))
            check(len(maps)==7,f'{len(maps)} map Parquet files (expected 7)')
            for name in ['splits.parquet','rounds.parquet','matches.parquet']: check((root/'data'/name).is_file(),name)
            schema=pq.ParquetFile(states/'de_mirage.parquet').schema_arrow.names
            print(cs2data.check_column_contract(schema)); print(cs2data.verify_splits(root)); print(cs2data.verify_state_coverage(root))
            folds=cs2data.group_kfold_folds(cs2data.train_match_ids('de_mirage',root),n_splits=5)
            check(len(folds)==5,'five match-grouped training folds')
        except Exception as e: check(False,f'data/schema checks: {e}')
    print('Saved-output inspection is not a fresh execution. No model was trained and no held-out test predictions were generated.')
    print(f'{len(failures)} failed checks')
    return int(bool(failures))
if __name__=='__main__': raise SystemExit(main())
