import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

spec=importlib.util.spec_from_file_location('paper_summary',Path(__file__).resolve().parents[1]/'scripts/summarize_paper_metrics.py')
summary=importlib.util.module_from_spec(spec)
spec.loader.exec_module(summary)


class SummaryTests(unittest.TestCase):
    def test_missing_metrics_and_duplicate_seeds_cannot_be_hidden(self):
        with tempfile.TemporaryDirectory() as directory:
            paths=[]
            for seed in (1,2,3):
                p=Path(directory)/f'{seed}.json'
                p.write_text(json.dumps(dict(dataset='single_pendulum',seed=seed,model_config={},method={},context_frames=16,
                    splits=dict(test=dict(state_target_mi={'estimate':seed},state_two_nn={'estimate':2.},
                                          current_readout={'amse':None if seed==3 else .1})))))
                paths.append(p)
            result=summary.summarize(paths)
            self.assertEqual(result['metrics']['MI']['mean'],2.)
            self.assertEqual(result['metrics']['MI']['std'],1.)
            self.assertIsNone(result['metrics']['AMSE']['mean'])
            with self.assertRaisesRegex(ValueError,'distinct seeds'):
                summary.summarize([paths[0],paths[1],paths[1]])
            row=json.loads(paths[2].read_text()); row['model_config']={'depth':12}
            paths[2].write_text(json.dumps(row))
            with self.assertRaisesRegex(ValueError,'model_config'):
                summary.summarize(paths)
