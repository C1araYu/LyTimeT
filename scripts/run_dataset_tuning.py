"""Finite dataset-specific screening and short three-seed confirmation.

All selections use validation data. Published numbers are reporting references
only. Held-out testing is deferred until complete training and final acceptance.
The 102.21M architecture is a declared inference, not recovered source.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

DATASETS = {'single_pendulum': 2, 'double_pendulum': 4, 'elastic_pendulum': 6}
ARCHITECTURE = dict(image_size=[128,128], patch_size=16, embed_dim=1024, depth=6,
    heads=16, mlp_ratio=4, latent_dim=64, decoder_channels=64, transition_hidden_dim=128,
    transition_depth=2, max_frames=16, dropout=0., forecast_skip_policy='fixed_last_observed',
    lyapunov_matrix='learned', activation_checkpointing=True)
REFERENCE = {
    'single_pendulum': {'MI':[1.39,.01],'AMSE':[.017,.002],'TwoNN':[2.07,.01]},
    'double_pendulum': {'MI':[2.09,.18],'AMSE':[.012,.007],'TwoNN':[4.02,.03]},
    'elastic_pendulum': {'MI':[2.11,.18],'AMSE':[.012,.007],'TwoNN':[6.02,.04]},
}


def write(path, value):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n'); tmp.replace(path)


def prepare(root, data):
    import torch
    from reconstruct_architecture import verify_count
    from prepare_paper_reproduction import safe_tuning_splits
    if root.exists():
        raise FileExistsError(root)
    root.mkdir(parents=True)
    source=Path(__file__).resolve().parents[1]
    for directory in ('lytime_paper','scripts'):
        shutil.copytree(source/directory,root/'source'/directory,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    hashes={str(p.relative_to(root/'source')):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (root/'source').rglob('*.py')}
    write(root/'source_sha256.json',hashes)
    for dataset in DATASETS:
        splits={seed:json.loads((data/dataset/'datainfo'/f'data_split_dict_{seed}.json').read_text()) for seed in (1,2,3)}
        safe=safe_tuning_splits(splits)
        for seed in splits:
            write(root/'splits'/f'{dataset}_pilot_{seed}.json',safe[seed])
            write(root/'splits'/f'{dataset}_confirm_{seed}.json',splits[seed])
    with torch.device('meta'):
        from lytime_paper.model import LyTimeT
        model=LyTimeT(**ARCHITECTURE)
    count=sum(p.numel() for p in model.parameters())
    assert count==verify_count(1024,6,4096)==102209667
    write(root/'plan.json',dict(data_root=str(data),datasets=DATASETS,architecture=ARCHITECTURE,
        parameters=count,architecture_status='inferred structural candidate; not recovered original',
        paper='https://arxiv.org/html/2510.19716v1#S2',paper_table1=REFERENCE,
        phase1_screen=dict(lr=[1e-4,3e-4,1e-3],lambda_pred=[.1,1.,10.],steps=1200),
        phase2_screen=dict(lr=[3e-5,1e-4,3e-4],lambda_lyap=[0.,.1,1.,10.,30.],steps=600,encoder='finetune'),
        confirmation=dict(seeds=[1,2,3],phase1_steps=6000,phase2_steps=2400),
        full_training_epochs=1000,full_training_started=False,
        selection='Phase 1 validation forecast MSE; Phase 2 validation AMSE, forecast MSE tie-break',
        held_out='Short confirmation never opens test; complete full training and final acceptance first',
        gaps=['Six original datasets missing: reaction_diffusion, circular_motion, swing_stick, air_dancer, lava_lamp, fire_flame',
              'No foreground masks: background replacement disabled; full nuisance protocol not reproduced',
              'K=8 and context=16 are fixed reproduction choices, not recovered training values',
              'MI Scott bandwidth/sample cap and original data equivalence need verification']))


def base_config(root,dataset):
    plan=json.loads((root/'plan.json').read_text()); dim=DATASETS[dataset]
    return dict(dataset=dataset,seed=1,phase=1,steps=1200,eval_every=300,batch_size=2,gradient_accumulation=4,
        num_workers=2,context=16,horizon=8,lr=1e-4,lambda_pred=1.,lambda_lyap=0.,
        ranking_method='greedy_forward',selected_dim=dim,target_fields=list(range(dim)),
        device='cuda',model_config=plan['architecture'],data_root=plan['data_root'],
        split_file=str(root/'splits'/f'{dataset}_pilot_1.json'),common_horizon=16,
        long_horizon=44,anchors=[0,20,40],augmentation=dict(brightness=.2,texture=.05,
            occlusion_probability=.25,occlusion_fraction=.15,background_probability=0.))


def best(records, phase):
    records=[item for item in records if item[1]['best_step']>0]
    if not records:
        raise ValueError('No completed candidates')
    if phase==1:
        return min(records,key=lambda item:item[1]['best_validation']['primary'])
    # Zero-weight run is an ablation, not the paper's Phase-2 method.
    eligible=[item for item in records if item[0]['lambda_lyap']>0]
    if not eligible:
        raise ValueError('No positive-Lyapunov candidates')
    return min(eligible,key=lambda item:(item[1]['paper_validation_metrics']['amse'],item[1]['best_validation']['primary']))


def evaluate_test(config):
    """Verify provenance before applying the frozen readout to held-out rows.

    This is an explicit final-evaluation entry point; screening and short
    confirmation workers never call it.
    """
    import numpy as np
    from select_implementation import collect_probe_rows,active_probe_rows,physical_scores
    from lytime_paper.checkpoints import load_checkpoint
    from lytime_paper.data import FrameClipDataset
    from lytime_paper.metrics import gaussian_kde_mutual_information
    from lytime_paper.intrinsic_dimension import two_nn
    folder=Path(config['run_dir'])
    readout=json.loads((folder/'current_readout.json').read_text())
    def digest(path):
        result=hashlib.sha256()
        with Path(path).open('rb') as handle:
            for block in iter(lambda:handle.read(1024*1024),b''):
                result.update(block)
        return result.hexdigest()
    target_file=config.get('target_file','states.npy')
    label_path=Path('states.npy' if target_file=='auto' else target_file)
    if not label_path.is_absolute():
        label_path=Path(config['data_root'])/config['dataset']/label_path
    expected=dict(checkpoint_sha256=digest(folder/'best.pt'),
        split_sha256=digest(config['split_file']),target_file_sha256=digest(label_path),
        dataset=config['dataset'],seed=config['seed'],context=config['context'],
        target_fields=config['target_fields'])
    source=readout.get('source',{})
    mismatched=[field for field,value in expected.items() if source.get(field)!=value]
    if mismatched:
        raise ValueError(f'Readout provenance mismatch before test access: {mismatched}')
    model,metadata=load_checkpoint(folder/'best.pt',expected_phase=2,return_metadata=True)
    protocol=metadata.get('extra_metadata',{}).get('selection_protocol',{})
    mismatched=[field for field,value in expected.items()
                if field!='checkpoint_sha256' and protocol.get(field)!=value]
    if mismatched:
        raise ValueError(f'Checkpoint provenance mismatch before test access: {mismatched}')
    model=model.cuda().eval()
    dataset=FrameClipDataset(config['data_root'],config['dataset'],config['seed'],'test',
        clip_length=None,image_size=model.image_size,split_file=config['split_file'],
        target_file=target_file,target_fields=config['target_fields'])
    rows=collect_probe_rows(model,dataset,context=config['context'],device='cuda',workers=2,batch_size=8)
    states=active_probe_rows(model,rows)
    prediction=states@np.asarray(readout['coefficients'])+readout['intercept']
    try: dimension=two_nn(states,return_metadata=True)
    except ValueError as error: dimension=dict(estimate=None,reason=str(error))
    metadata=dict(dataset=config['dataset'],seed=config['seed'],model_config=model.config,
        method=model.get_method(),context_frames=config['context'],splits=dict(test=dict(
            current_readout=physical_scores(rows['targets'],prediction,readout['target_scale']),
            state_target_mi=gaussian_kde_mutual_information(states,rows['targets'],seed=config['seed']),
            state_two_nn=dimension)),checkpoint_sha256=expected['checkpoint_sha256'],
        readout_provenance_verified=True,readout_source=expected)
    output=folder/'paper_test_metadata.json'; write(output,metadata)
    return output


def run(root,dataset,name,config):
    config=dict(config,run_dir=str(root/'runs'/dataset/name))
    configfile=root/'configs'/dataset/f'{name}.json'; write(configfile,config)
    write(root/f'{dataset}_status.json',dict(state='running',job=name,start=time.time()))
    log=root/'logs'/dataset/f'{name}.log'; log.parent.mkdir(parents=True,exist_ok=True)
    with log.open('x') as handle:
        process=subprocess.Popen([sys.executable,__file__,'task',str(root),'--config',str(configfile)],
            stdout=handle,stderr=subprocess.STDOUT,cwd=root/'source')
        write(root/f'{dataset}_status.json',dict(state='running',job=name,pid=process.pid,start=time.time()))
        code=process.wait()
    if code:
        write(root/f'{dataset}_status.json',dict(state='failed',job=name,exit_code=code,log=str(log)))
        raise RuntimeError(f'{name} failed; inspect {log}')
    return config,json.loads((Path(config['run_dir'])/'summary.json').read_text())


def worker(root,dataset,gpu):
    os.environ.update(CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2')
    base=base_config(root,dataset)
    phase1=[run(root,dataset,f'p1_lr{lr}',dict(base,lr=lr)) for lr in (1e-4,3e-4,1e-3)]
    lr=best(phase1,1)[0]['lr']
    phase1 += [run(root,dataset,f'p1_pred{weight}',dict(base,lr=lr,lambda_pred=weight)) for weight in (.1,10.)]
    p1,_=best(phase1,1)
    phase2=[]
    probe=None
    for lr in (3e-5,1e-4,3e-4):
        for weight in (0.,.1,1.,10.,30.):
            cfg=dict(base,phase=2,steps=600,eval_every=200,lr=lr,lambda_pred=p1['lambda_pred'],
                lambda_lyap=weight,phase2_encoder='finetune',phase1_checkpoint=str(Path(p1['run_dir'])/'best.pt'))
            if probe: cfg['probe_artifact']=probe
            result=run(root,dataset,f'p2_lr{lr}_lyap{weight}',cfg)
            phase2.append(result)
            if probe is None: probe=str(Path(result[0]['run_dir'])/'probe.json')
    p2,p2report=best(phase2,2)
    write(root/f'{dataset}_locked_settings.json',dict(phase1=p1,phase2=p2,locked_at=time.time(),
        status='validation_selected_pending_three_seed_confirmation',paper_targets_used_for_selection=False,
        validation=p2report['paper_validation_metrics']))
    confirmed=[]
    for seed in (1,2,3):
        common=dict(base,seed=seed,split_file=str(root/'splits'/f'{dataset}_confirm_{seed}.json'))
        first,_=run(root,dataset,f'confirm_seed{seed}_p1',dict(common,steps=6000,eval_every=1200,
            lr=p1['lr'],lambda_pred=p1['lambda_pred']))
        second,report=run(root,dataset,f'confirm_seed{seed}_p2',dict(common,phase=2,steps=2400,eval_every=600,
            lr=p2['lr'],lambda_pred=p1['lambda_pred'],lambda_lyap=p2['lambda_lyap'],phase2_encoder='finetune',
            phase1_checkpoint=str(Path(first['run_dir'])/'best.pt')))
        confirmed.append(dict(config=second,validation=report['paper_validation_metrics']))
    write(root/f'{dataset}_confirmation.json',dict(seeds=confirmed,status='short_confirmation_complete',
        final_epochs=1000,full_training_completed=False,test_evaluation_pending=True,
        held_out_test_opened=False))
    write(root/f'{dataset}_status.json',dict(state='short_confirmation_complete_waiting_full_training',
        full_training_completed=False,held_out_test_opened=False,test_evaluation_pending=True))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['prepare','start','worker','task'])
    parser.add_argument('root',type=Path)
    parser.add_argument('--data-root',type=Path,default=Path('/home/ky151/data/data'))
    parser.add_argument('--dataset',choices=DATASETS)
    parser.add_argument('--gpu',type=int,choices=range(4))
    parser.add_argument('--config',type=Path)
    args=parser.parse_args(); root=args.root.resolve()
    if args.action=='prepare': prepare(root,args.data_root.resolve())
    elif args.action=='task':
        from select_implementation import run_candidate
        run_candidate(json.loads(args.config.read_text()))
    elif args.action=='worker':
        try: worker(root,args.dataset,args.gpu)
        except Exception as error:
            write(root/f'{args.dataset}_status.json',dict(state='failed',reason=str(error)))
            raise
    elif args.action=='start':
        if (root/'workers.json').exists(): raise FileExistsError('Already started')
        processes={}
        script=root/'source'/'scripts'/'run_dataset_tuning.py'
        for gpu,dataset in enumerate(DATASETS):
            with (root/f'{dataset}_worker.log').open('x') as log:
                p=subprocess.Popen([sys.executable,str(script),'worker',str(root),'--dataset',dataset,'--gpu',str(gpu)],
                    stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,cwd=root/'source')
                processes[dataset]=p.pid
        write(root/'workers.json',processes); print(json.dumps(processes))
