"""Offline integration tests: random tiny Llama, real PEFT, no Hub or project data."""
import copy
import dataclasses
import json
from pathlib import Path
import tempfile
import unittest

import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

import training_core as t


def tiny_tokenizer(config):
    backend = Tokenizer(WordLevel({'<pad>': 0, '<eos>': 1, '<unk>': 2,
        'a': 3, 'b': 4, 'text': 5, 'other': 6, 'third': 7, 'fourth': 8,
        'fifth': 9, 'sixth': 10, 'seventh': 11, 'eighth': 12}, unk_token='<unk>'))
    backend.pre_tokenizer = Whitespace()
    return PreTrainedTokenizerFast(tokenizer_object=backend, pad_token='<pad>',
                                  eos_token='<eos>', unk_token='<unk>')


def tiny_model(config, device):
    # Construction starts from the same pretrained-like weights for every rank/seed.
    with torch.random.fork_rng():
        torch.manual_seed(2026)
        c = LlamaConfig(vocab_size=13, hidden_size=16, intermediate_size=24,
            num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
            max_position_embeddings=32, attention_dropout=0.1,
            bos_token_id=None, eos_token_id=1, pad_token_id=0,
            tie_word_embeddings=False)
        c._attn_implementation = 'eager'
        return LlamaForCausalLM(c).to(device)


def fixture(folder, **overrides):
    folder = Path(folder)
    splits = {}
    for split, tokens in [('train', [5, 6, 7, 8]), ('validation', [9, 10]), ('test', [11, 12])]:
        rows = [{'id': f'{split}-{i}', 'label': 'a' if i % 2 == 0 else 'b',
                 'prompt_input_ids': [token, 5],
                 'answer_input_ids': [3 if i % 2 == 0 else 4, 1]}
                for i, token in enumerate(tokens)]
        path = folder / (split + '.jsonl')
        path.write_text(''.join(json.dumps(r) + '\n' for r in rows), encoding='utf-8')
        splits[split] = path
    values = dict(protocol_id='OFFLINE_TEST', protocol_frozen=True, phase='main',
        model_id='OFFLINE_RANDOM_LLAMA', model_revision='a'*40, tokenizer_id='OFFLINE_WORDLEVEL',
        tokenizer_revision='b'*40, dataset_version='SYNTHETIC', preprocessing_id='PRETOKENIZED_TEST',
        train_sha256=t.sha256_file(splits['train']), validation_sha256=t.sha256_file(splits['validation']),
        test_sha256=t.sha256_file(splits['test']), labels=('a','b'), primary_metric='accuracy',
        target_modules=('q_proj','v_proj'), lora_alpha=8, lora_dropout=0.2,
        learning_rate=.01, weight_decay=.01, adam_beta1=.9, adam_beta2=.999,
        adam_epsilon=1e-8, scheduler='linear', warmup_steps=1, batch_size=1,
        gradient_accumulation_steps=2, max_steps=4, max_grad_norm=1., max_length=16,
        precision='fp32', eval_every_steps=2, save_every_steps=2, eval_batch_size=2,
        max_new_tokens=2, eos_token_id=1, pad_token_id=0, include_eos_in_loss=True,
        planned_seeds=(42,43,44), deterministic=True, code_version='TEST')
    values.update(overrides)
    return t.TrainingConfig(**values), splits


class TrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def train(self, root, config, splits, **kwargs):
        return t.run(2, 44, config=config, train_path=splits['train'],
            validation_path=splits['validation'], root=root,
            model_factory=tiny_model, tokenizer_factory=tiny_tokenizer, **kwargs)

    def test_exact_resume_with_dropout_and_validation(self):
        with tempfile.TemporaryDirectory() as temp:
            c, paths = fixture(temp)
            full = self.train(Path(temp)/'full', c, paths)
            paused = self.train(Path(temp)/'resumed', c, paths, stop_after_steps=2)
            self.assertEqual(paused['status'], 'interrupted')
            resumed = self.train(Path(temp)/'resumed', c, paths)
            self.assertEqual(full['status'], 'trained')
            self.assertEqual(resumed['optimizer_steps'], 4)
            def payload(meta):
                return torch.load(Path(meta['checkpoint_path']).parent/'training_state.pt', weights_only=True)
            a, b = payload(full), payload(resumed)
            self.assertEqual(a['history'], b['history'])
            for name in a['trainable_state']:
                self.assertTrue(torch.equal(a['trainable_state'][name], b['trainable_state'][name]), name)
            again = self.train(Path(temp)/'resumed', c, paths)
            self.assertEqual(again, resumed)
            changed = dataclasses.replace(c, learning_rate=.02)
            with self.assertRaisesRegex(ValueError, 'занята'):
                self.train(Path(temp)/'resumed', changed, paths)

    def test_evaluation_json_and_analysis_compatibility(self):
        with tempfile.TemporaryDirectory() as temp:
            c, paths = fixture(temp)
            # Run the entire training/evaluation path on participant 2's schema.
            for path in paths.values():
                rows = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]
                for row in rows:
                    answer = row.pop('answer_input_ids')
                    row.update(input_ids=row['prompt_input_ids']+answer,
                        labels=[-100]*len(row['prompt_input_ids'])+answer,
                        attention_mask=[1]*(len(row['prompt_input_ids'])+len(answer)))
                path.write_text(''.join(json.dumps(r)+'\n' for r in rows), encoding='utf-8')
            c = dataclasses.replace(c, train_sha256=t.sha256_file(paths['train']),
                validation_sha256=t.sha256_file(paths['validation']), test_sha256=t.sha256_file(paths['test']))
            root = Path(temp)/'results'
            meta = self.train(root, c, paths)
            self.assertFalse((root/'evaluation_outputs').exists())
            report = t.evaluate_run(meta['run_id'], config=c, train_path=paths['train'],
                validation_path=paths['validation'], test_path=paths['test'], root=root,
                model_factory=tiny_model)
            self.assertIn('baseline', report)
            self.assertEqual(report['adapted']['test']['metrics']['n'], 2)
            self.assertEqual(report['adapted']['validation']['answer_tokens'], 4)
            state = t.read_json(root/'runs'/meta['run_id']/'trainer_state.json')
            self.assertAlmostEqual(report['adapted']['validation']['validation_loss'],
                                   state['log_history'][-1]['eval_loss'], places=6)
            journal = t.sync_journal(root)
            import csv
            with journal.open(encoding='utf-8-sig', newline='') as stream:
                row = next(csv.DictReader(stream))
            self.assertEqual(row['status'], 'completed')
            self.assertEqual(row['phase'], 'main')
            self.assertEqual(row['trainable_params'], str(2 * (16+16+16+8)))
            self.assertEqual(float(row['test_accuracy']), report['adapted']['test']['metrics']['accuracy'])
            # The teammate's analysis module is optional; invoke it when supplied by the test runner.
            try:
                import analysis_core
            except ImportError:
                analysis_core = None
            if analysis_core is not None:
                rows, bases, predictions, issues = analysis_core.load_results(journal, root/'evaluation_outputs')
                self.assertEqual(issues, [])
                self.assertEqual(len(bases), 1)
                self.assertEqual(len(predictions), 2)
                self.assertEqual(rows[0]['test_accuracy'], report['adapted']['test']['metrics']['accuracy'])
            second = t.evaluate_run(meta['run_id'], config=c, train_path=paths['train'],
                validation_path=paths['validation'], test_path=paths['test'], root=root,
                model_factory=tiny_model)
            self.assertEqual(report, second)

    def test_order_is_independent_and_resumable(self):
        a = t.DataOrder(7, 2, 44)
        first = [a.indices(i) for i in range(10)]
        torch.manual_seed(12345)
        torch.rand(1000)
        b = t.DataOrder(7, 2, 44)
        self.assertEqual(first, [b.indices(i) for i in range(10)])
        self.assertEqual(first[6], t.DataOrder(7, 2, 44).indices(6))
        self.assertNotEqual(first, [t.DataOrder(7, 2, 45).indices(i) for i in range(10)])

    def test_accumulation_weights_unequal_answer_lengths(self):
        with tempfile.TemporaryDirectory() as temp:
            c, paths = fixture(temp, lora_dropout=0., warmup_steps=0,
                               scheduler='constant', max_steps=2, max_new_tokens=3,
                               labels=('a', 'b b'))
            for path in paths.values():
                rows = [json.loads(line) for line in path.read_text().splitlines()]
                for row in rows:
                    if row['label'] == 'b':
                        row.update(label='b b', answer_input_ids=[4,4,1])
                path.write_text(''.join(json.dumps(r)+'\n' for r in rows), encoding='utf-8')
            c = dataclasses.replace(c, train_sha256=t.sha256_file(paths['train']),
                validation_sha256=t.sha256_file(paths['validation']), test_sha256=t.sha256_file(paths['test']))
            def no_dropout(config, device):
                model = tiny_model(config, device)
                for layer in model.model.layers:
                    layer.self_attn.attention_dropout = 0.
                return model
            def train_variant(root, config):
                return t.run(2, 44, config=config, train_path=paths['train'],
                    validation_path=paths['validation'], root=root, model_factory=no_dropout,
                    tokenizer_factory=tiny_tokenizer)
            a = train_variant(Path(temp)/'micro', c)
            b = train_variant(Path(temp)/'batch', dataclasses.replace(c, batch_size=2, gradient_accumulation_steps=1))
            def state(m):
                return torch.load(Path(m['checkpoint_path']).parent/'training_state.pt', weights_only=True)
            sa, sb = state(a), state(b)
            for name in sa['trainable_state']:
                torch.testing.assert_close(sa['trainable_state'][name], sb['trainable_state'][name], rtol=1e-5, atol=1e-7)

    def test_mask_and_padding_even_when_pad_equals_eos(self):
        rows = [{'prompt_input_ids':[5,6], 'answer_input_ids':[3,1]},
                {'prompt_input_ids':[7], 'answer_input_ids':[4,1]}]
        batch = t.collate(rows, 1)
        from participant4_evaluation import validate_loss_batch
        active = validate_loss_batch(**batch)
        self.assertEqual(int(active.sum()), 4)
        self.assertEqual(batch['labels'].tolist(), [[-100,-100,3,1],[-100,4,1,-100]])

    def test_validation_restores_mode_and_rng(self):
        with tempfile.TemporaryDirectory() as temp:
            c, _ = fixture(temp)
            model = tiny_model(c, torch.device('cpu'))
            model.train()
            before = torch.get_rng_state().clone()
            with t.preserve_training_state(model):
                model.eval()
                torch.rand(99)
            self.assertTrue(model.training)
            self.assertTrue(torch.equal(before, torch.get_rng_state()))

    def test_all_ranks_freeze_base_and_match_actual_shapes(self):
        with tempfile.TemporaryDirectory() as temp:
            c, _ = fixture(temp)
            for rank in t.RANKS:
                model, counts = t.attach_lora(tiny_model(c, torch.device('cpu')), c, rank)
                self.assertEqual(counts['parameter_coefficient'], 56)
                self.assertEqual(counts['trainable_params'], rank * 56)
                for name, parameter in model.named_parameters():
                    self.assertEqual(parameter.requires_grad, '.lora_A.' in name or '.lora_B.' in name)

    def test_fail_closed_data_and_pilot(self):
        with tempfile.TemporaryDirectory() as temp:
            c, paths = fixture(temp)
            with self.assertRaisesRegex(ValueError, 'SHA256'):
                t.load_records(paths['train'], '0'*64, c)
            rows = t.load_records(paths['train'], c.train_sha256, c)
            with self.assertRaisesRegex(ValueError, 'Пересечение'):
                t.check_disjoint(rows, rows)
            with self.assertRaisesRegex(ValueError, 'protocol_frozen'):
                dataclasses.replace(c, protocol_frozen=False).validate()
            pilot = dataclasses.replace(c, phase='pilot', protocol_frozen=False)
            with self.assertRaisesRegex(ValueError, 'Test'):
                t.evaluate_run('does-not-exist', config=pilot, train_path=paths['train'],
                    validation_path=paths['validation'], test_path='DO_NOT_OPEN', root=Path(temp)/'root')

    def test_participant2_format_preserves_files_and_batches(self):
        with tempfile.TemporaryDirectory() as temp:
            c, paths = fixture(temp)
            native = t.load_records(paths['train'], c.train_sha256, c)
            converted = []
            for row in native:
                row = copy.deepcopy(row)
                answer = row.pop('answer_input_ids')
                row['input_ids'] = row['prompt_input_ids'] + answer
                row['labels'] = [-100] * len(row['prompt_input_ids']) + answer
                row['attention_mask'] = [1] * len(row['input_ids'])
                converted.append(row)
            path = Path(temp)/'train_tokenized.jsonl'
            path.write_text(''.join(json.dumps(r)+'\n' for r in converted), encoding='utf-8')
            before = path.read_bytes()
            loaded = t.load_records(path, t.sha256_file(path), c)
            self.assertEqual(before, path.read_bytes())
            self.assertNotIn('answer_input_ids', converted[0])
            for a, b in zip(native, loaded):
                self.assertEqual(a['answer_input_ids'], b['answer_input_ids'])
            for key, tensor in t.collate(native, c.pad_token_id).items():
                self.assertTrue(torch.equal(tensor, t.collate(loaded, c.pad_token_id)[key]))
            # Test generation can still consume prompt-only records with no answer.
            prompts = [{k: r[k] for k in ('id', 'label', 'prompt_input_ids')} for r in native]
            path.write_text(''.join(json.dumps(r)+'\n' for r in prompts), encoding='utf-8')
            test = t.load_records(path, t.sha256_file(path), c, supervised=False)
            self.assertNotIn('answer_input_ids', test[0])

    def test_participant2_rejects_conflicting_tokens_masks_and_answers(self):
        with tempfile.TemporaryDirectory() as temp:
            c, paths = fixture(temp)
            base = t.load_records(paths['train'], c.train_sha256, c)[0]
            answer = base.pop('answer_input_ids')
            base.update(input_ids=base['prompt_input_ids']+answer,
                        labels=[-100]*len(base['prompt_input_ids'])+answer,
                        attention_mask=[1]*(len(base['prompt_input_ids'])+len(answer)))
            variants = []
            row = copy.deepcopy(base); row['input_ids'][0] = 8; variants.append(row)
            row = copy.deepcopy(base); row['labels'][0] = row['input_ids'][0]; variants.append(row)
            row = copy.deepcopy(base); row['labels'][-1] = -100; variants.append(row)
            row = copy.deepcopy(base); row['attention_mask'][-1] = 0; variants.append(row)
            row = copy.deepcopy(base); row['attention_mask'].pop(); variants.append(row)
            row = copy.deepcopy(base); row['answer_input_ids'] = [4,1]; variants.append(row)
            row = copy.deepcopy(base); del row['labels']; variants.append(row)
            row = copy.deepcopy(base); row['input_ids'] = row['prompt_input_ids']; variants.append(row)
            for row in variants:
                with self.subTest(row=row):
                    path = Path(temp)/'bad.jsonl'
                    path.write_text(json.dumps(row)+'\n', encoding='utf-8')
                    with self.assertRaises(ValueError):
                        t.load_records(path, t.sha256_file(path), c)

    def test_checkpoints_reject_corruption(self):
        with tempfile.TemporaryDirectory() as temp:
            c, paths = fixture(temp)
            root = Path(temp)/'results'
            meta = self.train(root, c, paths, stop_after_steps=2)
            file = Path(meta['checkpoint_path']).parent/'training_state.pt'
            with file.open('ab') as stream:
                stream.write(b'corrupted')
            with self.assertRaisesRegex(ValueError, 'Повреждён'):
                self.train(root, c, paths)


if __name__ == '__main__':
    unittest.main(verbosity=2)
