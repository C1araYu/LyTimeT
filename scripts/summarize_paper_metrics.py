"""Aggregate held-out paper metrics across exactly three distinct seeds."""
import argparse
import json
from pathlib import Path

import numpy as np


def summarize(paths):
    rows=[json.loads(Path(p).read_text()) for p in paths]
    if len(rows)!=3 or len({r['seed'] for r in rows})!=3:
        raise ValueError('Exactly three distinct seeds are required')
    if len({r['dataset'] for r in rows})!=1:
        raise ValueError('Cannot aggregate different datasets')
    for field in ('model_config', 'method', 'context_frames'):
        if any(row[field] != rows[0][field] for row in rows[1:]):
            raise ValueError(f'Cannot aggregate different {field}')
    metrics={'MI':[], 'AMSE':[], 'TwoNN':[]}
    for row in rows:
        test=row['splits']['test']
        metrics['MI'].append(test.get('state_target_mi',{}).get('estimate'))
        readout=test.get('current_readout',test.get('probe_selected',{}))
        metrics['AMSE'].append(readout.get('amse'))
        metrics['TwoNN'].append(test.get('state_two_nn',{}).get('estimate'))
    result={}
    for name,values in metrics.items():
        if any(v is None or not np.isfinite(v) for v in values):
            result[name]=dict(values=values,mean=None,std=None,status='incomplete_or_undefined')
        else:
            result[name]=dict(values=values,mean=float(np.mean(values)),std=float(np.std(values,ddof=1)),status='complete')
    return dict(dataset=rows[0]['dataset'],seeds=[r['seed'] for r in rows],
                split='test',std_ddof=1,metrics=result,sources=[str(Path(p).resolve()) for p in paths])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('metadata',nargs=3)
    parser.add_argument('--output',required=True)
    args=parser.parse_args()
    Path(args.output).write_text(json.dumps(summarize(args.metadata),indent=2,allow_nan=False)+'\n')
