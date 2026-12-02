#!/usr/bin/env python3
"""Prepare auditable full-scale reference configurations; never starts training."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# The active structural candidate matches the rounded full-model scale; this
# is not a recovered layer specification or evidence of reproduced results.
REFERENCE = dict(image_size=[128, 128], patch_size=16, embed_dim=1024,
                 depth=6, heads=16, mlp_ratio=4, latent_dim=64,
                 decoder_channels=64, transition_hidden_dim=128,
                 transition_depth=2, max_frames=16, dropout=0.0,
                 forecast_skip_policy='fixed_last_observed', lyapunov_matrix='learned',
                 activation_checkpointing=True)
DATASETS = dict(single_pendulum=2, double_pendulum=4, elastic_pendulum=6,
                spring_mass=2, duffing=2, lorenz63=3, roessler=3,
                vanDerPol=2, double_pendulum_sim=4, cylindrical_flow=None)


def safe_tuning_splits(splits):
    """Exclude every confirmation seed's test IDs from all pilot splits."""
    excluded = set()
    for split in splits.values():
        seen = set()
        for name in ('train', 'val', 'test'):
            ids = split[name]
            if len(ids) != len(set(ids)) or seen.intersection(ids):
                raise ValueError('Original split has duplicate/overlapping trajectories')
            seen.update(ids)
        excluded.update(split['test'])
    result = {}
    for seed, split in splits.items():
        train = [i for i in split['train'] if i not in excluded]
        val = [i for i in split['val'] if i not in excluded]
        if not train or not val:
            raise ValueError('Excluding held-out test trajectories leaves an empty pilot split')
        result[seed] = dict(train=train, val=val, test=sorted(excluded))
    return result


def prepare(data_root, destination):
    data_root, destination = Path(data_root).resolve(), Path(destination).resolve()
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError('Choose a new preparation directory; existing plans are preserved')
    destination.mkdir(parents=True, exist_ok=True)
    (destination / 'architecture.yaml').write_text(yaml.safe_dump(REFERENCE, sort_keys=False))
    plan = dict(
        paper='https://arxiv.org/html/2510.19716v1',
        thesis_evidence=dict(
            method_pages=[7, 9, 10, 11, 12],
            lyapunov_matrix='learnable W, thesis page 12 supplements paper quadratic form; identity initialization',
            intrinsic_dimension='retain paper TwoNN; thesis pages 10-11 instead specify Levina-Bickel',
            selection_count='paper does not mandate ID-derived selection count; do not import thesis rule',
            numeric_architecture='thesis does not provide layer count, embedding width, or attention head count',
            runtime_table='Table 4.3: 102M full / 94M Lite; not a complete architecture specification',
            appendix='data-generation code for Lorenz-4D and Rossler-Lorenz, not training hyperparameters'),
        architecture_source='scripts/reconstruct_architecture.py: structural count reconstruction',
        architecture_status='full-scale reference; original LyTimeT numeric architecture not recovered',
        architecture=REFERENCE,
        original_parameter_count_millions=102,
        architecture_choices_to_reconcile=['depth/width/heads', 'latent and decoder widths',
            'causal temporal masking', 'forecast skip policy', 'phase-two encoder updates and W'],
        runtime_protocol=dict(image_size=[128,128], frames=16, batch_size=8, precision='FP16', hardware='A100'),
        training_context=16,
        context_basis='reference experiment choice; Table 3 specifies runtime clip length, not full training protocol',
        implementation_precision='current standalone trainer is FP32; FP16 runtime reproduction is a separate requirement',
        final_epochs=1000,
        selection='training/validation only; select per dataset, then confirm three seeds; never tune to published test numbers',
        search_order=[
            dict(phase=1, vary=dict(lr=[0.0001,0.0003,0.001],lambda_pred=[0.1,1.0,10.0]), horizon=8),
            dict(phase=2, vary=dict(lr=[0.00003,0.0001,0.0003],lambda_lyap=[0.0,0.1,1.0,10.0,30.0]),
                 encoder_modes=['frozen','finetune']),
            dict(phase='augmentation_ablation', strengths=['off','current'],
                 background='requires explicit foreground masks'),
        ],
        budgets=dict(screening_phase1_updates=1200,screening_phase2_updates=600,
                     confirmation_phase1_updates=6000,confirmation_phase2_updates=2400),
        selection_metric='common 16-step validation pixel MSE; report physical errors and motion collapse separately',
        reported_metrics=['Gaussian-KDE MI','training-fitted linear-probe AMSE','TwoNN ID','native long-horizon forecasts'],
        missing_implementation=['Lite patch-sparsification ablation',
                                'validate learned W scale and rank against zero-matrix degeneracy',
                                'complete Table 3 hardware benchmark','full-paper table/figure aggregation'],
        datasets={},
    )
    for name, dim in DATASETS.items():
        folder = destination / name
        folder.mkdir()
        data = data_root / name
        status = dict(selected_dim=dim, supervised=dim is not None, final_parameters=None,
                      tuning_status='not_run', blockers=[], configs=[], protocol_gaps=[])
        if not data.is_dir(): status['blockers'].append('missing dataset')
        if dim is not None and not (data/'states.npy').is_file():
            status['blockers'].append('missing aligned physical labels states.npy')
        if dim is None:
            status['protocol_gaps'].append('no ground-truth variables: Phase 1/ID only; supervised Phase 2 cannot be fabricated')
        status['protocol_gaps'].append('original dataset/preprocessing equivalence not verified')
        status['protocol_gaps'].append('background replacement requires foreground masks')
        splits={}
        for seed in (1,2,3):
            path=data/'datainfo'/f'data_split_dict_{seed}.json'
            if path.is_file(): splits[seed]=json.loads(path.read_text())
            else: status['blockers'].append(f'missing split seed {seed}')
        if len(splits)==3:
            pilot=safe_tuning_splits(splits)
            for seed,split in pilot.items():
                (folder/f'tuning_split_{seed}.json').write_text(json.dumps(split,indent=2)+'\n')
            status['test_union_excluded_from_tuning']=True
            status['original_split_hashes']={str(seed):hashlib.sha256((data/'datainfo'/f'data_split_dict_{seed}.json').read_bytes()).hexdigest() for seed in splits}
        for seed in (1,2,3):
            common=dict(REFERENCE, dataset=name,seed=seed,data_filepath=str(data_root),
                        log_dir=str(destination/'runs'),if_cuda=True,num_workers=2,
                        context_frames=16,prediction_horizon=8,clip_stride=1,train_batch=2,
                        accumulate_grad_batches=4,window_batch_size=2,
                        val_batch=1,test_batch=1,epochs=1000,weight_decay=0.0,gradient_clip=1.0,
                        lambda_pred=1.0,lr=0.0003,gamma=0.5,lr_schedule=[20,50,100,300,600],
                        ranking_method='greedy_forward',export_after_train=False,
                        augmentation=dict(brightness=0.2,texture=0.05,occlusion_probability=0.25,
                                          occlusion_fraction=0.15,background_probability=0.0))
            if dim is not None: common.update(selected_dim=dim,target_file='states.npy',target_fields=list(range(dim)))
            for phase in ((1,2) if dim is not None else (1,)):
                cfg=dict(common, model_name='vit-tide' if phase==1 else 'vit-tide-2',lambda_lyap=0.0)
                if phase==2:
                    p1=destination/'runs'/f'{name}_vit-tide_{seed}'
                    cfg.update(lr=0.0001,lr_schedule=[20,50,100,300],lambda_lyap=1.0,
                               phase2_encoder='finetune',phase1_checkpoint=str(p1/'checkpoints/best.pt'),
                               probe_artifact=str(p1/'probe.json'))
                file=folder/f'phase{phase}_seed{seed}.yaml'
                file.write_text(yaml.safe_dump(cfg,sort_keys=False));status['configs'].append(str(file))
        status['configuration_status']='initial reference settings; not tuned winners'
        plan['datasets'][name]=status
    (destination/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    return plan


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root',required=True)
    parser.add_argument('--output-dir',required=True)
    args=parser.parse_args()
    result=prepare(args.data_root,args.output_dir)
    print(json.dumps({k:v['blockers'] for k,v in result['datasets'].items()},indent=2))
