import importlib.util
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

# Import runtime dependencies outside sys.modules mocks: restoring that mapping
# must not unload Torch's extension modules and trigger an unsupported reimport.
from lytime_paper import checkpoints, data, metrics, intrinsic_dimension

spec=importlib.util.spec_from_file_location('dataset_tuning',Path(__file__).resolve().parents[1]/'scripts/run_dataset_tuning.py')
tuning=importlib.util.module_from_spec(spec); spec.loader.exec_module(tuning)


class TuningTests(unittest.TestCase):
    def test_selection_rejects_untrained_and_zero_weight_ablation(self):
        def item(weight,amse,step=1):
            return ({'lambda_lyap':weight},{'best_step':step,'best_validation':{'primary':1.},
                                          'paper_validation_metrics':{'amse':amse}})
        selected=tuning.best([item(0,.001),item(1,.5),item(10,.2),item(30,.01,0)],2)
        self.assertEqual(selected[0]['lambda_lyap'],10)
        with self.assertRaises(ValueError): tuning.best([item(0,.1)],2)

    def test_short_confirmation_never_opens_held_out_test(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            (root/'plan.json').write_text(json.dumps({'data_root':'unused','architecture':tuning.ARCHITECTURE}))
            events=[]
            def run(root,dataset,name,config):
                events.append(name)
                config=dict(config,run_dir=str(root/name))
                return config,dict(best_step=1,best_validation={'primary':1.},paper_validation_metrics={'amse':1.})
            with mock.patch.object(tuning,'run',side_effect=run),\
                 mock.patch.object(tuning,'evaluate_test',side_effect=AssertionError('Short confirmation must not test')) as evaluate,\
                 mock.patch.dict('os.environ',{}):
                tuning.worker(root,'single_pendulum',0)
            self.assertEqual(len(events),26)  # 5 + 15 + 6 training jobs; no held-out evaluation.
            self.assertEqual(events[-1],'confirm_seed3_p2')
            evaluate.assert_not_called()
            self.assertFalse((root/'single_pendulum_paper_comparison.json').exists())
            status=json.loads((root/'single_pendulum_status.json').read_text())
            self.assertEqual(status['state'],'short_confirmation_complete_waiting_full_training')
            self.assertFalse(status['held_out_test_opened'])
            self.assertFalse(status['full_training_completed'])
            self.assertTrue(status['test_evaluation_pending'])
            locked=json.loads((root/'single_pendulum_locked_settings.json').read_text())
            self.assertFalse(locked['paper_targets_used_for_selection'])

    def test_readout_and_checkpoint_provenance_are_verified_before_test_access(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            labels=root/'data'/'single_pendulum'/'states.npy'
            labels.parent.mkdir(parents=True)
            labels.write_bytes(b'physical labels used for the original readout')
            checkpoint=root/'best.pt'
            checkpoint.write_bytes(b'checkpoint used for the original readout')
            split=root/'split.json'
            split.write_text(json.dumps({'train':[0],'val':[1],'test':[2]}))
            config=dict(run_dir=str(root),data_root=str(root/'data'),dataset='single_pendulum',
                        seed=1,context=16,target_fields=[0,1],split_file=str(split))
            source=dict(checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                        split_sha256=hashlib.sha256(split.read_bytes()).hexdigest(),
                        target_file_sha256=hashlib.sha256(labels.read_bytes()).hexdigest(),
                        dataset='single_pendulum',seed=1,context=16,target_fields=[0,1])
            readout=root/'current_readout.json'
            with mock.patch.dict('sys.modules',{'select_implementation':mock.Mock()}),\
                 mock.patch('lytime_paper.checkpoints.load_checkpoint') as load,\
                 mock.patch('lytime_paper.data.FrameClipDataset',side_effect=RuntimeError('reached test dataset')) as dataset:
                for field in source:
                    with self.subTest(field=field):
                        changed=dict(source,**{field:None})
                        readout.write_text(json.dumps({'source':changed}))
                        with self.assertRaisesRegex(ValueError,'Readout provenance mismatch'):
                            tuning.evaluate_test(config)
                        load.assert_not_called()
                        dataset.assert_not_called()
                readout.write_text(json.dumps({'source':source}))
                model=mock.Mock(image_size=(8,8))
                model.cuda.return_value=model
                model.eval.return_value=model
                protocol={k:v for k,v in source.items() if k!='checkpoint_sha256'}
                load.return_value=(model,{'extra_metadata':{'selection_protocol':dict(protocol,seed=3)}})
                with self.assertRaisesRegex(ValueError,'Checkpoint provenance mismatch'):
                    tuning.evaluate_test(config)
                dataset.assert_not_called()
                model.cuda.assert_not_called()
                # A correctly bound readout/checkpoint may reach the test constructor.
                load.return_value=(model,{'extra_metadata':{'selection_protocol':protocol}})
                with self.assertRaisesRegex(RuntimeError,'reached test dataset'):
                    tuning.evaluate_test(config)
                dataset.assert_called_once()
                self.assertEqual(dataset.call_args.args[3],'test')

    def test_changed_label_and_split_contents_are_rejected_before_test_access(self):
        # Verify content hashes, not just the shape or names of provenance fields.
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            labels=root/'data'/'single_pendulum'/'states.npy'
            labels.parent.mkdir(parents=True)
            labels.write_bytes(b'original labels')
            checkpoint=root/'best.pt'; checkpoint.write_bytes(b'original checkpoint')
            split=root/'split.json'; split.write_bytes(b'original split')
            paths={'checkpoint_sha256':checkpoint,'target_file_sha256':labels,'split_sha256':split}
            source={key:hashlib.sha256(path.read_bytes()).hexdigest() for key,path in paths.items()}
            source.update(dataset='single_pendulum',seed=1,context=16,target_fields=[0,1])
            (root/'current_readout.json').write_text(json.dumps({'source':source}))
            config=dict(run_dir=str(root),data_root=str(root/'data'),dataset='single_pendulum',
                        seed=1,context=16,target_fields=[0,1],split_file=str(split))
            with mock.patch.dict('sys.modules',{'select_implementation':mock.Mock()}),\
                 mock.patch('lytime_paper.checkpoints.load_checkpoint') as load,\
                 mock.patch('lytime_paper.data.FrameClipDataset') as dataset:
                for field,path in paths.items():
                    with self.subTest(field=field):
                        original=path.read_bytes()
                        path.write_bytes(original+b' modified')
                        with self.assertRaisesRegex(ValueError,field):
                            tuning.evaluate_test(config)
                        path.write_bytes(original)
                        load.assert_not_called()
                        dataset.assert_not_called()
