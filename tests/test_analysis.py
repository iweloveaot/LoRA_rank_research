"""Synthetic checks. These numbers are not project results."""
import copy
import json
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from analysis_core import *

def synthetic_fixture(root):
    root = Path(root)
    (root / 'evaluation_outputs').mkdir()
    (root / 'logs').mkdir()
    rows = []
    for seed in (42, 43, 44):
        for rank in RANKS:
            rid = f'seed{seed}_r{rank}'
            rows.append(dict(run_id=rid, rank=rank, seed=seed, status='completed',
                protocol_id='SYNTHETIC', code_version='test', base_revision='test',
                dataset_version='test', library_versions='test', alpha=16, learning_rate=.001,
                optimizer_steps=20, gpu='TEST_GPU', trainable_params=57600*rank,
                trainable_fraction=.001*rank, training_seconds=rank+10, peak_vram_mib=100+rank,
                training_log_path=f'logs/{rid}.json'))
            metrics = dict(n=2, accuracy=.5, macro_f1=1/3, invalid_rate=0)
            ev = dict(validation=dict(validation_loss=1 + 1/rank + (seed-42)*.01, answer_tokens=2),
                      test=dict(metrics=metrics, predictions=[
                          dict(id='a', gold='a', response='a', prediction='a', correct=True),
                          dict(id='b', gold='b', response='a', prediction='a', correct=False)]))
            report = dict(run_id=rid, protocol_id='SYNTHETIC', base_revision='test',
                          base_model='TEST', labels=['a','b'], primary_metric='accuracy',
                          generation=dict(max_new_tokens=2), baseline=ev, adapted=ev)
            (root/'evaluation_outputs'/f'{rid}.json').write_text(json.dumps(report))
            (root/'logs'/f'{rid}.json').write_text(json.dumps({'log_history':[
                {'step':1,'loss':2}, {'step':20,'loss':1,'eval_loss':1.1}]}))
    write_csv(root/'LoRA_run_journal.csv', rows)
    return rows

class AnalysisTests(unittest.TestCase):
    def test_mean_sd_and_paired(self):
        rows = [dict(rank=r, seed=s, test_accuracy=.1*s + .01*r) for s in range(3) for r in RANKS]
        summary = summarize(rows)
        self.assertAlmostEqual(summary[0]['test_accuracy_mean'], .12)
        self.assertAlmostEqual(summary[0]['test_accuracy_std'], .1)
        self.assertAlmostEqual(paired_differences(rows,'test_accuracy')[0]['mean_delta'], .02)
        self.assertIsNone(summarize(rows[:1])[0]['test_accuracy_std'])

    def test_missing_data(self):
        with tempfile.TemporaryDirectory() as t:
            result = run_analysis(t, Path(t)/'out', (42,43,44), 'accuracy', 'v1')
            self.assertFalse(result['ready'])

    def test_end_to_end_and_svg(self):
        with tempfile.TemporaryDirectory() as t:
            synthetic_fixture(t)
            result = run_analysis(t, Path(t)/'out', (42,43,44), 'accuracy', 'SYNTHETIC', 57600, demo=True)
            self.assertFalse(result['ready'])
            self.assertEqual(result['issues'], [])
            figures = list((Path(t)/'out'/'figures').glob('*.svg'))
            self.assertEqual(len(figures), 9)
            for path in figures:
                ET.parse(path)
                self.assertIn('ДЕМОНСТРАЦИЯ', path.read_text())
            with (Path(t)/'out'/'errors_for_review.csv').open(encoding='utf-8-sig') as f:
                self.assertEqual(len(list(csv.DictReader(f))), 15)
            with self.assertRaises(ValueError):
                run_analysis(t, Path(t)/'out', (42,43,44), 'accuracy', 'SYNTHETIC')

    def test_conflict_json_csv(self):
        with tempfile.TemporaryDirectory() as t:
            rows = synthetic_fixture(t)
            rows[0]['test_accuracy'] = .9
            write_csv(Path(t)/'LoRA_run_journal.csv', rows)
            with self.assertRaisesRegex(ValueError, 'различается'):
                load_results(Path(t)/'LoRA_run_journal.csv', Path(t)/'evaluation_outputs')

    def test_missing_seed_and_mismatched_protocol(self):
        with tempfile.TemporaryDirectory() as t:
            synthetic_fixture(t)
            rows, _, _, _ = load_results(Path(t)/'LoRA_run_journal.csv', Path(t)/'evaluation_outputs')
            rows[0]['alpha'] = 32
            _, issues = audit(rows[:-1], (42,43,44), 'accuracy', 'SYNTHETIC')
            self.assertTrue(any('различается alpha' in x for x in issues))
            self.assertTrue(any('завершённых запусков 0' in x for x in issues))

    def test_duplicate_pair_is_rejected(self):
        with tempfile.TemporaryDirectory() as t:
            rows = synthetic_fixture(t)
            extra = dict(rows[0], run_id='retry')
            rows.append(extra)
            write_csv(Path(t)/'LoRA_run_journal.csv', rows)
            with self.assertRaisesRegex(ValueError, 'Несколько завершённых'):
                run_analysis(t,Path(t)/'out',(42,43,44),'accuracy','SYNTHETIC')

    def test_pilot_excluded_and_parameter_check(self):
        with tempfile.TemporaryDirectory() as t:
            rows = synthetic_fixture(t)
            rows[0]['phase'] = 'pilot'
            for row in rows[1:]:
                row['phase'] = 'main'
            write_csv(Path(t)/'LoRA_run_journal.csv', rows)
            loaded,_,_,_ = load_results(Path(t)/'LoRA_run_journal.csv', Path(t)/'evaluation_outputs')
            eligible, issues = audit(loaded,(42,43,44),'accuracy','SYNTHETIC')
            self.assertEqual(len(eligible), 14)
            self.assertTrue(issues)
            eligible[0]['trainable_params'] += 1
            self.assertEqual(parameter_check(eligible,57600)[0]['status'],'НЕ СОВПАДАЕТ')

if __name__ == '__main__':
    unittest.main(verbosity=2)
