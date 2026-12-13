import json
import random
import unittest
from pathlib import Path
from tokenizers import Tokenizer
from prepare_data import *
from project_data import ProjectData, padded_batch, verify_dataset

class DataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = Path(__file__).parent
        cls.project = ProjectData(cls.root)
        cls.tokenizer = Tokenizer.from_file(str(cls.root/'source/tokenizer.json'))
        cls.tokenizer.no_truncation(); cls.tokenizer.no_padding()

    def test_frozen_files_and_sizes(self):
        c = verify_dataset(self.root)
        self.assertEqual(c['sizes'], SIZES)
        for name in SIZES:
            rows = getattr(self.project,name)
            self.assertEqual(len(rows),SIZES[name])
            self.assertEqual(set(Counter(r['label'] for r in rows).values()),{SIZES[name]//4})

    def test_all_masks_eos_and_limits(self):
        for name in SIZES:
            for r in getattr(self.project,name):
                n = len(r['prompt_input_ids'])
                self.assertEqual(r['input_ids'][:n],r['prompt_input_ids'])
                self.assertTrue(all(x==-100 for x in r['labels'][:n]))
                self.assertEqual(r['labels'][n:],r['input_ids'][n:])
                self.assertEqual(r['input_ids'][-1],self.project.contract['eos_token_id'])
                self.assertEqual(self.tokenizer.decode(r['labels'][n:],skip_special_tokens=True),r['label'])
                self.assertLessEqual(len(r['input_ids']),MAX_LENGTH)
                self.assertLessEqual(n+MAX_NEW_TOKENS,MAX_LENGTH)

    def test_no_overlap_even_after_truncation(self):
        splits = {k:[json.loads(x) for x in (self.root/f'dataset/{k}.jsonl').read_text().splitlines()] for k in SIZES}
        assert_disjoint(splits)
        hashes = [sha(json.dumps(r['prompt_input_ids']).encode()) for k in SIZES for r in getattr(self.project,k)]
        self.assertEqual(len(hashes),len(set(hashes)))
        self.assertTrue(all(r['source_split']=='train' for r in splits['train']+splits['validation']))
        self.assertTrue(all(r['source_split']=='test' for r in splits['test']))

    def test_padding_does_not_mask_real_eos(self):
        rows = self.project.train[:3]
        batch = padded_batch(rows)
        for i,r in enumerate(rows):
            end = len(r['input_ids'])
            self.assertEqual(batch['labels'][i][end-1],0)
            self.assertEqual(batch['attention_mask'][i][end-1],1)
            self.assertTrue(all(x==-100 for x in batch['labels'][i][end:]))
            self.assertTrue(all(x==0 for x in batch['attention_mask'][i][end:]))

    def test_normalization_and_conflicts(self):
        self.assertEqual(clean_text(' A\t&amp;\n B\u200b '),'A & B')
        raw = [dict(text='Same, NEWS!',label_id=0,source_split='train',source_index=0),
               dict(text='same NEWS',label_id=0,source_split='test',source_index=0),
               dict(text='Conflict',label_id=0,source_split='train',source_index=1),
               dict(text='conflict',label_id=1,source_split='train',source_index=2),
               dict(text=' ',label_id=0,source_split='train',source_index=3)]
        kept,counts,audit = clean_and_deduplicate(raw)
        self.assertEqual(len(kept),1)
        self.assertEqual(kept[0]['source_split'],'test')
        self.assertEqual(counts['conflicting_rows_removed'],2)
        self.assertEqual(counts['empty'],1)

    def test_split_does_not_depend_on_input_order(self):
        # Real selected rows suffice to reconstruct their split membership.
        raw = []
        import pyarrow.parquet as pq
        for name in ('train','test'):
            for i,r in enumerate(pq.read_table(next((self.root/'source').glob(f'data_{name}-*.parquet'))).to_pylist()):
                raw.append(dict(text=r['text'],label_id=r['label'],source_split=name,source_index=i))
        clean,_,_ = clean_and_deduplicate(raw)
        random.Random(123).shuffle(clean)
        split = split_stratified(clean)
        for name in SIZES:
            expected = [json.loads(x)['id'] for x in (self.root/f'dataset/{name}.jsonl').read_text().splitlines()]
            self.assertEqual([r['id'] for r in split[name]],expected)

    def test_very_long_text_never_truncates_answer(self):
        c = self.project.contract
        row = dict(id='synthetic-long',text='word '*5000,label='technology')
        prefix = self.tokenizer.encode(PREFIX,add_special_tokens=False).ids
        suffix = self.tokenizer.encode(SUFFIX,add_special_tokens=False).ids
        encoded = encode_example(row,self.tokenizer,c['eos_token_id'],prefix,suffix,c['text_token_budget'])
        self.assertTrue(encoded['truncated'])
        answer = [x for x in encoded['labels'] if x!=-100]
        self.assertEqual(self.tokenizer.decode(answer,skip_special_tokens=True),'technology')

    def test_test_examples_are_prompt_only(self):
        examples = self.project.test_examples()
        self.assertEqual(set(examples[0]),{'id','label','prompt_input_ids'})
        self.assertEqual(examples[0]['prompt_input_ids'],self.project.test[0]['prompt_input_ids'])
        self.assertNotEqual(examples[0]['prompt_input_ids'],self.project.test[0]['input_ids'])

class TorchIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        cls.project = ProjectData(Path(__file__).parent)
        reference = json.loads((Path(__file__).parent/'evaluation_reference.json').read_text())
        namespace = {}
        for index in (1,3,5,7,9):
            exec(''.join(reference['cells'][index]['source']),namespace)
        cls.namespace = namespace

    def test_real_validation_batches_fit_team_evaluator(self):
        import torch
        total_answer_tokens = 0
        for batch in self.project.make_validation_batches(17):
            mask = self.namespace['validate_loss_batch'](**batch)
            total_answer_tokens += int(mask.sum())
        self.assertEqual(total_answer_tokens,2250)
        again = next(self.project.make_validation_batches(17))
        self.assertEqual(again['input_ids'].shape[0],17)

    def test_data_order_independent_of_adapter_rng(self):
        import torch
        first = next(iter(self.project.make_train_loader(43,batch_size=8)))['input_ids']
        torch.manual_seed(999)
        torch.rand(1000)
        second = next(iter(self.project.make_train_loader(43,batch_size=8)))['input_ids']
        self.assertTrue(torch.equal(first,second))
        other = next(iter(self.project.make_train_loader(44,batch_size=8)))['input_ids']
        self.assertFalse(torch.equal(first,other))

    def test_transformers_tokenizer_agrees(self):
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(str(Path(__file__).parent/'source'),local_files_only=True,use_fast=True)
        backend = Tokenizer.from_file(str(Path(__file__).parent/'source/tokenizer.json'))
        for text in (PREFIX,SUFFIX,*LABELS,'A news article about sports.'):
            self.assertEqual(tokenizer.encode(text,add_special_tokens=False),backend.encode(text,add_special_tokens=False).ids)

    def test_team_reference_unit_tests(self):
        ns = self.namespace
        # The reference's journal definitions precede its automatic test runner.
        reference = json.loads((Path(__file__).parent/'evaluation_reference.json').read_text())
        exec(''.join(reference['cells'][11]['source']).split('suite =')[0],ns)
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(ns['EvaluationTests'])
        result = unittest.TestResult(); suite.run(result)
        self.assertEqual(result.testsRun,6)
        self.assertEqual(result.errors,[])
        self.assertEqual(result.failures,[])

if __name__ == '__main__':
    unittest.main(verbosity=2)
