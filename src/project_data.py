"""Load frozen prepared data and connect it to the team's evaluation notebook."""
import hashlib
import json
from pathlib import Path

def load_jsonl(path):
    with Path(path).open(encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]

def verify_dataset(root):
    root = Path(root)
    contract = json.loads((root/'dataset/data_contract.json').read_text(encoding='utf-8'))
    for name, info in contract['files'].items():
        data = (root/'dataset'/name).read_bytes()
        if len(data) != info['bytes'] or hashlib.sha256(data).hexdigest() != info['sha256']:
            raise ValueError('Dataset file differs from frozen contract: ' + name)
    return contract

def padded_batch(rows, pad_token_id=0):
    """Return Python lists; pad right and keep EOS supervised despite PAD == EOS."""
    if not rows:
        raise ValueError('Empty batch')
    width = max(len(r['input_ids']) for r in rows)
    batch = {'input_ids': [], 'attention_mask': [], 'labels': []}
    for row in rows:
        n = width-len(row['input_ids'])
        batch['input_ids'].append(row['input_ids']+[pad_token_id]*n)
        batch['attention_mask'].append([1]*len(row['input_ids'])+[0]*n)
        batch['labels'].append(row['labels']+[-100]*n)
    return batch

def torch_collate(rows, pad_token_id=0):
    import torch
    return {key:torch.tensor(value,dtype=torch.long) for key,value in padded_batch(rows,pad_token_id).items()}

class ProjectData:
    def __init__(self, root):
        self.root = Path(root)
        self.contract = verify_dataset(root)
        self.labels = tuple(self.contract['labels'])
        self.train = load_jsonl(self.root/'dataset/train_tokenized.jsonl')
        self.validation = load_jsonl(self.root/'dataset/validation_tokenized.jsonl')
        self.test = load_jsonl(self.root/'dataset/test_tokenized.jsonl')

    def make_validation_batches(self, batch_size=16):
        if batch_size < 1:
            raise ValueError('batch_size must be positive')
        # A fresh generator on every call; never cache an exhausted iterator.
        for i in range(0,len(self.validation),batch_size):
            yield torch_collate(self.validation[i:i+batch_size],self.contract['pad_token_id'])

    def test_examples(self):
        # Generation receives prompt-only IDs. Gold labels are for scoring only.
        return [dict(id=r['id'],label=r['label'],prompt_input_ids=r['prompt_input_ids']) for r in self.test]

    def make_train_loader(self, seed, batch_size=8):
        import torch
        from functools import partial
        generator = torch.Generator().manual_seed(int(seed))
        return torch.utils.data.DataLoader(self.train,batch_size=batch_size,shuffle=True,
            generator=generator,num_workers=0,
            collate_fn=partial(torch_collate,pad_token_id=self.contract['pad_token_id']))

    def trainer_dataset(self):
        # Ready for a Trainer with a custom torch_collate; no metadata strings in features.
        return [{key:r[key] for key in ('input_ids','attention_mask','labels')} for r in self.train]
