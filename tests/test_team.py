import dataclasses
import tempfile
from pathlib import Path
import unittest

import training_core as t
from team_tools import participant_seed, audit_main_series, verify_data_contract
from test_training import fixture


class TeamTests(unittest.TestCase):
    def test_assignment_42_to_46(self):
        self.assertEqual([participant_seed(i) for i in range(1,6)], [42,43,44,45,46])
        for bad in (None, 0, 6, True, '3'):
            with self.assertRaises(ValueError):
                participant_seed(bad)

    def test_journal_uses_config_assignment(self):
        with tempfile.TemporaryDirectory() as temp:
            c, _ = fixture(temp, planned_seeds=(42,43,44,45,46))
            root = Path(temp)/'results'
            for seed in c.planned_seeds:
                run_id=f'seed{seed}_r2'
                t.atomic_json(root/'runs'/run_id/'run.json', dict(run_id=run_id,
                    phase='main', seed=seed,rank=2,status='trained',config=c.as_dict()))
            import csv
            with t.sync_journal(root).open(encoding='utf-8-sig',newline='') as stream:
                rows=list(csv.DictReader(stream))
            self.assertEqual({int(r['seed']):int(r['participant']) for r in rows},
                             {42:1,43:2,44:3,45:4,46:5})

    def test_seed_environment_blocks_change_between_fresh_ranks(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            t.register_seed_environment(root,42,{'gpu':'T4','library_versions':'same'})
            t.register_seed_environment(root,42,{'gpu':'T4','library_versions':'same'})
            with self.assertRaisesRegex(ValueError,'изменилось'):
                t.register_seed_environment(root,42,{'gpu':'A100','library_versions':'same'})
            t.register_seed_environment(root,43,{'gpu':'A100','library_versions':'same'})

    def test_audit_has_all_25_pairs_and_uses_completed(self):
        with tempfile.TemporaryDirectory() as temp:
            c,_=fixture(temp,planned_seeds=(42,43,44,45,46))
            root=Path(temp)/'root'
            initial=audit_main_series(root,c)
            self.assertEqual(initial['expected'],25)
            self.assertEqual(initial['completed'],0)
            self.assertFalse(initial['ready'])
            for seed in c.planned_seeds:
                for rank in t.RANKS:
                    run_id=f'seed{seed}_r{rank}'
                    folder=root/'runs'/run_id
                    adapter=folder/'adapter';adapter.mkdir(parents=True)
                    tokenizer=folder/'tokenizer';tokenizer.mkdir()
                    t.atomic_json(folder/'trainer_state.json',{})
                    output=root/'evaluation_outputs'/f'{run_id}.json'
                    t.atomic_json(output,{'training_identity':run_id})
                    t.atomic_json(folder/'run.json',dict(run_id=run_id,seed=seed,rank=rank,
                        status='completed',config=c.as_dict(),engine_hash=t.engine_hash(),identity=run_id,
                        optimizer_steps=c.max_steps,checkpoint_path=str(adapter),tokenizer_path=str(tokenizer),
                        training_log_path=str(folder/'trainer_state.json'),evaluation_path=str(output)))
            result=audit_main_series(root,c)
            self.assertTrue(result['ready'],result['issues'])
            self.assertEqual(result['completed'],25)
            (root/'evaluation_outputs'/'seed42_r2.json').unlink()
            self.assertFalse(audit_main_series(root,c)['ready'])

    def test_main_config_has_five_new_seeds(self):
        c=t.TrainingConfig.from_json(Path(__file__).with_name('config.main.json'))
        self.assertEqual(list(c.planned_seeds),[42,43,44,45,46])
        self.assertEqual(c.phase,'main')
        self.assertTrue(c.protocol_frozen)
        self.assertEqual(c.max_steps,500)

    def test_artifacts_rebase_across_drive_accounts(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp).resolve()
            original=dict(run_id='seed42_r2',
                checkpoint_path='/content/drive/MyDrive/other_name/results/runs/seed42_r2/checkpoint-00000500-abcdef12/adapter',
                tokenizer_path='/content/drive/MyDrive/other_name/results/runs/seed42_r2/checkpoint-00000500-abcdef12/tokenizer',
                training_log_path='/content/drive/MyDrive/other_name/results/runs/seed42_r2/trainer_state.json',
                evaluation_path='/content/drive/MyDrive/other_name/results/evaluation_outputs/seed42_r2.json')
            moved=t.relocate_run_metadata(original,root)
            self.assertEqual(Path(moved['checkpoint_path']),root/'runs/seed42_r2/checkpoint-00000500-abcdef12/adapter')
            self.assertEqual(Path(moved['evaluation_path']),root/'evaluation_outputs/seed42_r2.json')
            self.assertIn('other_name',original['checkpoint_path'])

    def test_complete_25_run_series_and_analysis(self):
        import torch
        from test_training import tiny_model, tiny_tokenizer
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as temp:
            c, paths = fixture(temp, planned_seeds=(42,43,44,45,46),max_steps=2,warmup_steps=0)
            root=Path(temp)/'results'
            for seed in c.planned_seeds:
                for rank in t.RANKS:
                    meta=t.run(rank,seed,config=c,train_path=paths['train'],
                        validation_path=paths['validation'],root=root,
                        model_factory=tiny_model,tokenizer_factory=tiny_tokenizer)
                    t.evaluate_run(meta['run_id'],config=c,train_path=paths['train'],
                        validation_path=paths['validation'],test_path=paths['test'],root=root,
                        model_factory=tiny_model)
            audit=audit_main_series(root,c)
            self.assertTrue(audit['ready'],audit['issues'])
            self.assertEqual(audit['completed'],25)
            journal=t.sync_journal(root)
            import csv
            with journal.open(encoding='utf-8-sig',newline='') as stream:
                rows=list(csv.DictReader(stream))
            self.assertEqual(len(rows),25)
            self.assertEqual({int(r['seed']):int(r['participant']) for r in rows},
                             {42:1,43:2,44:3,45:4,46:5})
            self.assertTrue(all(not Path(r['training_log_path']).is_absolute() for r in rows))
            try:
                import analysis_core
            except ImportError:
                analysis_core=None
            if analysis_core is not None:
                loaded,baselines,predictions,issues=analysis_core.load_results(journal,root/'evaluation_outputs')
                eligible,audit_issues=analysis_core.audit(loaded,c.planned_seeds,c.primary_metric,c.protocol_id)
                self.assertEqual(issues+audit_issues,[])
                self.assertEqual(len(eligible),25)
                self.assertEqual(len(predictions),50)
