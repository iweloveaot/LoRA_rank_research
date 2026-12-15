"""Offline checks with real PEFT adapters on a tiny initialized Llama."""

import csv
import dataclasses
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

import training_core as training
from team_tools import audit_control_series, participant_seed


def tiny_tokenizer(config):
    vocabulary = {'<pad>': 0, '<eos>': 1, '<unk>': 2, 'a': 3, 'b': 4}
    vocabulary.update({f'token{i}': i for i in range(5, 13)})
    tokenizer = Tokenizer(WordLevel(vocabulary, unk_token='<unk>'))
    tokenizer.pre_tokenizer = Whitespace()
    return PreTrainedTokenizerFast(tokenizer_object=tokenizer, pad_token='<pad>',
                                  eos_token='<eos>', unk_token='<unk>')


def tiny_model(config, device):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(2026)
        settings = LlamaConfig(vocab_size=13, hidden_size=16, intermediate_size=24,
            num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
            max_position_embeddings=32, attention_dropout=0.1, bos_token_id=None,
            eos_token_id=1, pad_token_id=0, tie_word_embeddings=False)
        settings._attn_implementation = 'eager'
        return LlamaForCausalLM(settings).to(device)


def fixture(directory):
    paths = {}
    for split, tokens in (('train', range(5, 9)), ('validation', (9, 10)), ('test', (11, 12))):
        rows = []
        for i, token in enumerate(tokens):
            prompt = [token, 5]
            answer = ([3] if i % 2 == 0 else [4, 4]) + [1]
            rows.append(dict(id=f'{split}-{i}', label='a' if i % 2 == 0 else 'b b',
                prompt_input_ids=prompt, input_ids=prompt + answer,
                labels=[-100] * len(prompt) + answer, attention_mask=[1] * (len(prompt) + len(answer))))
        path = directory / (split + '.jsonl')
        path.write_text(''.join(json.dumps(row) + '\n' for row in rows), encoding='utf-8')
        paths[split] = path
    config = training.TrainingConfig.from_json(Path(__file__).with_name('config.control.json'))
    config = dataclasses.replace(config, protocol_id='OFFLINE_CONTROL_TEST', dataset_version='SYNTHETIC',
        train_sha256=training.sha256_file(paths['train']),
        validation_sha256=training.sha256_file(paths['validation']),
        test_sha256=training.sha256_file(paths['test']), labels=('a', 'b b'),
        eos_token_id=1, pad_token_id=0, batch_size=1, gradient_accumulation_steps=2,
        max_steps=2, max_length=16, warmup_steps=0, eval_every_steps=1, save_every_steps=1,
        eval_batch_size=2, max_new_tokens=3)
    return config, paths


class ControlTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def train(self, root, config, paths, seed, rank, **kwargs):
        return training.run(rank, seed, config=config, train_path=paths['train'],
            validation_path=paths['validation'], root=root, model_factory=tiny_model,
            tokenizer_factory=tiny_tokenizer, **kwargs)

    def test_adapter_uses_actual_multiplier_two_for_every_rank(self):
        config = training.TrainingConfig.from_json(Path(__file__).with_name('config.control.json'))
        self.assertEqual(config.planned_seeds, (42, 43, 44, 45, 46))
        self.assertEqual([participant_seed(i) for i in range(1, 6)], list(config.planned_seeds))
        self.assertEqual(config.max_steps, 500)
        self.assertEqual(config.phase, 'main')
        self.assertTrue(config.protocol_frozen)
        for rank, alpha in zip(training.RANKS, (4, 8, 16, 32, 64)):
            with self.subTest(rank=rank):
                model, metadata = training.attach_lora(tiny_model(config, torch.device('cpu')), config, rank)
                self.assertEqual(model.peft_config['default'].lora_alpha, alpha)
                self.assertFalse(model.peft_config['default'].use_rslora)
                layers = [module for module in model.modules() if hasattr(module, 'lora_A')]
                self.assertTrue(layers)
                self.assertTrue(all(layer.scaling['default'] == 2 for layer in layers))
                self.assertEqual(metadata['alpha'], alpha)
                self.assertEqual(metadata['trainable_params'], rank * 56)

    def test_full_control_grid_evaluation_and_journal(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(
                training, 'choose_device', return_value=torch.device('cpu')):
            directory = Path(temp)
            config, paths = fixture(directory)
            root = directory / 'results_control'
            empty = audit_control_series(root, config)
            self.assertEqual((empty['verified'], empty['expected']), (0, 25))
            for seed in config.planned_seeds:
                for rank in training.RANKS:
                    if (seed, rank) == (43, 4):
                        paused = self.train(root, config, paths, seed, rank, stop_after_steps=1)
                        self.assertEqual((paused['status'], paused['optimizer_steps']), ('interrupted', 1))
                    meta = self.train(root, config, paths, seed, rank)
                    report = training.evaluate_run(meta['run_id'], config=config, train_path=paths['train'],
                        validation_path=paths['validation'], test_path=paths['test'], root=root,
                        model_factory=tiny_model)
                    for record in (meta, report):
                        self.assertEqual((record['alpha'], record['lora_scale']), (2 * rank, 2))
                    self.assertEqual(report['adapted']['test']['metrics']['n'], 2)
                    self.assertEqual(report['adapted']['validation']['answer_tokens'], 5)
                    history = training.read_json(meta['training_log_path'])['log_history']
                    self.assertEqual([event['step'] for event in history], [1, 2])
                    self.assertAlmostEqual(report['adapted']['validation']['validation_loss'],
                                           history[-1]['eval_loss'], places=6)
            audit = audit_control_series(root, config)
            self.assertTrue(audit['ready'], audit['issues'])
            self.assertEqual((audit['completed'], audit['verified']), (25, 25))
            self.assertEqual(audit_control_series(root, config, only_seed=44)['verified'], 5)
            journal_path = training.sync_journal(root, config)
            with journal_path.open(encoding='utf-8-sig', newline='') as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual({(int(row['seed']), int(row['rank'])) for row in rows},
                             {(seed, rank) for seed in config.planned_seeds for rank in training.RANKS})
            self.assertEqual(len(rows), 25)
            for row in rows:
                self.assertEqual(int(row['alpha']), 2 * int(row['rank']))
                self.assertEqual(float(row['lora_scale']), 2)
                self.assertEqual(int(row['participant']), int(row['seed']) - 41)
                self.assertEqual(row['protocol_id'], config.protocol_id)
                self.assertTrue((root / row['evaluation_path']).is_file())
            output = root / 'evaluation_outputs' / 'seed43_r4.json'
            report = training.read_json(output)
            report['alpha'] = 16
            training.atomic_json(output, report)
            self.assertFalse(audit_control_series(root, config)['ready'])
            previous_csv = journal_path.read_bytes()
            with self.assertRaisesRegex(ValueError, 'JSON оценки'):
                training.sync_journal(root, config)
            self.assertEqual(previous_csv, journal_path.read_bytes())

    def test_existing_protocol_and_wrong_scales_are_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            config, _ = fixture(root)
            for bad in (dataclasses.replace(config, lora_scale=1),
                        dataclasses.replace(config, planned_seeds=(41, 42, 43, 44, 45))):
                with self.assertRaises(ValueError):
                    bad.validate()
            original = config.as_dict()
            original.pop('lora_scale')
            original.pop('scaling_mode')
            original['lora_alpha'] = 16
            old_protocol = root / 'main_protocol.json'
            training.atomic_json(old_protocol, {'config': original, 'engine_hash': 'old'})
            before = old_protocol.read_bytes()
            with self.assertRaisesRegex(ValueError, 'другим общим протоколом'):
                training.register_main_protocol(root, config)
            self.assertEqual(before, old_protocol.read_bytes())
            adapter = root / 'adapter'
            training.atomic_json(adapter / 'adapter_config.json', {'r': 32, 'lora_alpha': 16})
            with self.assertRaisesRegex(ValueError, 'alpha/r=2'):
                training.verify_adapter_scaling(adapter, config, 32)

    def test_drive_failure_keeps_first_error(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(
                training, 'choose_device', return_value=torch.device('cpu')):
            directory = Path(temp)
            config, paths = fixture(directory)
            save_checkpoint = training.checkpoint_save
            write_json = training.atomic_json

            def failing_checkpoint(folder, model, tokenizer, optimizer, scheduler, scaler, state):
                if state['step'] > 0:
                    raise FileNotFoundError('checkpoint storage failure')
                return save_checkpoint(folder, model, tokenizer, optimizer, scheduler, scaler, state)

            def failing_status(path, data):
                if path.name == 'run.json' and data.get('status') == 'error':
                    raise FileNotFoundError('status storage failure')
                return write_json(path, data)

            with patch.object(training, 'checkpoint_save', side_effect=failing_checkpoint), \
                    patch.object(training, 'atomic_json', side_effect=failing_status):
                with self.assertRaisesRegex(FileNotFoundError, 'checkpoint storage failure') as error:
                    self.train(directory / 'results_control', config, paths, 43, 4)
            self.assertTrue(any('status storage failure' in note for note in error.exception.__notes__))


if __name__ == '__main__':
    unittest.main(verbosity=2)
