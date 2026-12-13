import math
import torch
from participant4_evaluation import *
import unittest
from types import SimpleNamespace

class ToyModel(torch.nn.Module):

    def __init__(self):
        super().__init__()
        self.embedding = torch.nn.Embedding(10, 1)

    def get_input_embeddings(self):
        return self.embedding

    def forward(self, input_ids, attention_mask, use_cache=False):
        logits = torch.zeros((*input_ids.shape, 10), device=input_ids.device)
        logits[input_ids[:, 1].eq(2), 1, 4] = math.log(9)
        return SimpleNamespace(logits=logits)

    def generate(self, input_ids, attention_mask, generation_config):
        assert not self.training and (not torch.is_grad_enabled())
        assert generation_config.do_sample is False and generation_config.num_beams == 1
        assert generation_config.max_new_tokens == 2
        assert input_ids.tolist() == [[0, 7], [7, 8]]
        assert attention_mask.tolist() == [[0, 1], [1, 1]]
        return torch.cat((input_ids, torch.tensor([[4, 0], [5, 0]])), dim=1)

class ToyTokenizer:
    pad_token_id = None

    def batch_decode(self, sequences, skip_special_tokens):
        assert skip_special_tokens
        assert sequences.tolist() == [[4, 0], [5, 0]]
        return [' A ', 'A or B']

def toy_batches():
    return [{'input_ids': torch.tensor([[1, 2, 4]]), 'attention_mask': torch.tensor([[1, 1, 1]]), 'labels': torch.tensor([[-100, -100, 4]])}, {'input_ids': torch.tensor([[1, 5, 6, 0]]), 'attention_mask': torch.tensor([[1, 1, 1, 0]]), 'labels': torch.tensor([[-100, 5, 6, -100]])}]

class EvaluationTests(unittest.TestCase):

    def test_label_parsing(self):
        self.assertEqual(extract_label('  A\n', ('a', 'b')), 'a')
        for response in ('a or b', 'a.', '', 'answer: a', None):
            self.assertIsNone(extract_label(response, ('a', 'b')), response)
        with self.assertRaises(ValueError):
            extract_label('a', ('a', ' A '))

    def test_metrics_include_invalid_and_absent_class(self):
        metrics, _ = classification_metrics(['a', 'a', 'b', 'b'], ['A', 'oops', 'a', 'b'], ('a', 'b', 'c'))
        self.assertAlmostEqual(metrics['accuracy'], 0.5)
        self.assertAlmostEqual(metrics['macro_f1'], (0.5 + 2 / 3) / 3)
        self.assertAlmostEqual(metrics['invalid_rate'], 0.25)
        with self.assertRaises(ValueError):
            classification_metrics(['unknown'], ['a'], ('a', 'b'))

    def test_shift_mask_and_token_weighting(self):
        result = validation_loss(ToyModel(), toy_batches())
        self.assertEqual(result['answer_tokens'], 3)
        self.assertAlmostEqual(result['validation_loss'], (math.log(2) + 2 * math.log(10)) / 3, places=6)

    def test_loss_rejects_padding_and_empty_answers(self):
        for bad in ([-100, 5, 6, 0], [-100, -100, -100, -100]):
            batch = toy_batches()[1]
            batch['labels'] = torch.tensor([bad])
            with self.assertRaises(ValueError):
                validation_loss(ToyModel(), [batch])
        with self.assertRaises(ValueError):
            validation_loss(ToyModel(), [])

    def test_baseline_generates_only_from_prompt(self):
        rows = [{'id': 'x', 'label': 'a', 'prompt_input_ids': [7]}, {'id': 'y', 'label': 'b', 'prompt_input_ids': [7, 8]}]
        result = evaluate_baseline(ToyModel, ToyTokenizer(), toy_batches, rows, ('a', 'b'), max_new_tokens=2, batch_size=2, eos_token_id=0)
        self.assertEqual(result['test']['metrics']['accuracy'], 0.5)
        self.assertEqual(result['test']['metrics']['invalid_count'], 1)
        self.assertIsNone(result['test']['predictions'][1]['prediction'])
        self.assertEqual(result['validation']['answer_tokens'], 3)
