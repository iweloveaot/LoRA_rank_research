"""Reproducible AG News preparation. No training/test-driven tuning."""
import argparse
import hashlib
import html
import json
import platform
import re
import statistics
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).parent
SPLIT_SEED = 20261123
LABELS = ('world', 'sports', 'business', 'technology')
CLASS_NAMES = ('World', 'Sports', 'Business', 'Sci/Tech')
SIZES = {'train': 8000, 'validation': 1000, 'test': 1000}
MAX_LENGTH = 256
MAX_NEW_TOKENS = 8
PREFIX = ('Classify the news article into exactly one category: world, sports, business, technology.\n'
          'Return only the category name, without explanation.\nNews: ')
SUFFIX = '\nCategory:\n'

def sha(data):
    return hashlib.sha256(data).hexdigest()

def json_write(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')

def jsonl_write(path, rows):
    with Path(path).open('w', encoding='utf-8') as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, separators=(',', ':'), allow_nan=False) + '\n')

def clean_text(text):
    if not isinstance(text, str):
        return ''
    # AG News includes escaped line separators and incomplete numeric HTML entities.
    text = re.sub(r'(?<!&)#([0-9]{1,6});', r'&#\1;', text)
    text = unicodedata.normalize('NFKC', html.unescape(text))
    text = text.replace('\\', ' ')
    text = ''.join(' ' if unicodedata.category(c) in ('Cc', 'Cf') else c for c in text)
    return re.sub(r'\s+', ' ', text).strip()

def duplicate_key(text):
    # Case, whitespace and punctuation insensitive; never use gold labels in the key.
    return ' '.join(re.findall(r'\w+', text.casefold(), flags=re.UNICODE))

def stable_order(row, domain):
    return sha(f'{SPLIT_SEED}|{domain}|{row["id"]}'.encode())

def clean_and_deduplicate(raw):
    counters, groups, rejected = Counter(), defaultdict(list), []
    for row in raw:
        source, index = row['source_split'], row['source_index']
        counters['input_' + source] += 1
        text = clean_text(row['text'])
        if not text:
            counters['empty'] += 1
            rejected.append(dict(source_split=source, source_index=index, reason='empty'))
            continue
        if not isinstance(row['label_id'], int) or row['label_id'] not in range(4):
            raise ValueError('Unexpected label ID')
        if text != row['text']:
            counters['changed_text'] += 1
        key = duplicate_key(text)
        if not key:
            counters['empty_key'] += 1
            continue
        digest = sha(key.encode())
        prepared = dict(id=f'agnews-{source}-{index:06d}-{digest[:12]}',
                        source_split=source, source_index=index, text=text,
                        label_id=row['label_id'], label=LABELS[row['label_id']],
                        text_sha256=sha(text.encode()), duplicate_sha256=digest)
        groups[key].append(prepared)
    kept = []
    for group in groups.values():
        if len({r['label_id'] for r in group}) > 1:
            counters['conflicting_groups'] += 1
            counters['conflicting_rows_removed'] += len(group)
            rejected += [dict(id=r['id'], reason='conflicting_labels', duplicate_sha256=r['duplicate_sha256']) for r in group]
            continue
        # Preserve the original held-out test if a duplicate occurs across official splits.
        ordered = sorted(group, key=lambda r: (0 if r['source_split'] == 'test' else 1, r['source_index']))
        kept.append(ordered[0])
        counters['duplicate_rows_removed'] += len(ordered)-1
        counters['cross_official_split_groups'] += int(len({r['source_split'] for r in group}) > 1)
        rejected += [dict(id=r['id'], reason='duplicate', kept_id=ordered[0]['id']) for r in ordered[1:]]
    counters['retained'] = len(kept)
    return kept, dict(counters), rejected

def split_stratified(rows):
    splits = {name: [] for name in SIZES}
    for cls in range(4):
        train_pool = sorted((r for r in rows if r['source_split']=='train' and r['label_id']==cls),
                            key=lambda r: stable_order(r, 'train_validation'))
        test_pool = sorted((r for r in rows if r['source_split']=='test' and r['label_id']==cls),
                           key=lambda r: stable_order(r, 'heldout_test'))
        nt, nv, ne = (SIZES[k]//4 for k in ('train','validation','test'))
        if len(train_pool) < nt+nv or len(test_pool) < ne:
            raise ValueError('Insufficient cleaned examples for a balanced subset')
        splits['validation'] += train_pool[:nv]
        splits['train'] += train_pool[nv:nv+nt]
        splits['test'] += test_pool[:ne]
    for name in splits:
        splits[name].sort(key=lambda r: stable_order(r, 'output_' + name))
    assert_disjoint(splits)
    return splits

def assert_disjoint(splits):
    for field in ('id', 'text_sha256', 'duplicate_sha256'):
        seen = set()
        for name, rows in splits.items():
            values = [r[field] for r in rows]
            assert len(values) == len(set(values)), (name, field, 'within split duplicate')
            assert not seen.intersection(values), (name, field, 'cross split overlap')
            seen.update(values)

def encode_example(row, tokenizer, eos_id, prefix_ids, suffix_ids, budget):
    text_ids = tokenizer.encode(row['text'], add_special_tokens=False).ids
    kept_text = text_ids[:budget]
    prompt_ids = prefix_ids + kept_text + suffix_ids
    answer_ids = tokenizer.encode(row['label'], add_special_tokens=False).ids + [eos_id]
    ids = prompt_ids + answer_ids
    labels = [-100] * len(prompt_ids) + answer_ids
    assert len(ids) <= MAX_LENGTH
    assert len(prompt_ids) + MAX_NEW_TOKENS <= MAX_LENGTH
    assert len(prompt_ids) > 0 and all(x == -100 for x in labels[:len(prompt_ids)])
    assert labels[len(prompt_ids):] == answer_ids
    assert tokenizer.decode(answer_ids, skip_special_tokens=True) == row['label']
    assert answer_ids[-1] == eos_id
    return dict(id=row['id'], label=row['label'], input_ids=ids, attention_mask=[1]*len(ids),
                labels=labels, prompt_input_ids=prompt_ids,
                original_text_tokens=len(text_ids), kept_text_tokens=len(kept_text),
                truncated=len(text_ids)>budget, answer_tokens=len(answer_ids))

def distribution(values):
    data = sorted(values)
    def quantile(p):
        at = (len(data)-1)*p
        low = int(at)
        return data[low] + (data[min(low+1,len(data)-1)]-data[low])*(at-low)
    return dict(min=min(data), mean=statistics.mean(data), median=statistics.median(data),
                p90=quantile(.90), p95=quantile(.95), p99=quantile(.99), max=max(data))

def main():
    import pyarrow.parquet as pq
    import pyarrow
    import tokenizers
    from tokenizers import Tokenizer
    source, output, reports = ROOT/'source', ROOT/'dataset', ROOT/'reports'
    output.mkdir(exist_ok=True); reports.mkdir(exist_ok=True)
    provenance = json.loads((source/'provenance.json').read_text())
    for f in provenance['files']:
        assert sha((source/f['name']).read_bytes()) == f['sha256'], f['name']
    raw = []
    for split in ('train','test'):
        paths = sorted(source.glob(f'data_{split}-*.parquet'))
        if not paths:
            raise FileNotFoundError('Download the original parquet sources first')
        index = 0
        for path in paths:
            for r in pq.read_table(path).to_pylist():
                raw.append(dict(text=r['text'], label_id=r['label'], source_split=split, source_index=index))
                index += 1
    clean, cleaning, rejected = clean_and_deduplicate(raw)
    splits = split_stratified(clean)
    tokenizer = Tokenizer.from_file(str(source/'tokenizer.json'))
    tokenizer.no_truncation(); tokenizer.no_padding()
    config = json.loads((source/'tokenizer_config.json').read_text())
    eos = tokenizer.token_to_id(config['eos_token'])
    assert eos is not None
    prefix_ids = tokenizer.encode(PREFIX, add_special_tokens=False).ids
    suffix_ids = tokenizer.encode(SUFFIX, add_special_tokens=False).ids
    answers = {label:tokenizer.encode(label,add_special_tokens=False).ids+[eos] for label in LABELS}
    reserve = max(MAX_NEW_TOKENS, max(map(len, answers.values())))
    budget = MAX_LENGTH - len(prefix_ids) - len(suffix_ids) - reserve
    assert budget > 0
    stats, processed = {}, {}
    prompt_hashes = set()
    for name, rows in splits.items():
        encoded = [encode_example(r,tokenizer,eos,prefix_ids,suffix_ids,budget) for r in rows]
        hashes = [sha(json.dumps(r['prompt_input_ids']).encode()) for r in encoded]
        assert len(set(hashes)) == len(hashes), 'Identical prompts after truncation within ' + name
        assert not prompt_hashes.intersection(hashes), 'Identical prompts across splits after truncation'
        prompt_hashes.update(hashes)
        processed[name] = encoded
        jsonl_write(output/f'{name}.jsonl', rows)
        jsonl_write(output/f'{name}_tokenized.jsonl', encoded)
        stats[name] = dict(n=len(rows), class_counts=dict(Counter(r['label'] for r in rows)),
                           char_lengths=distribution([len(r['text']) for r in rows]),
                           word_lengths=distribution([len(r['text'].split()) for r in rows]),
                           original_text_tokens=distribution([r['original_text_tokens'] for r in encoded]),
                           sequence_tokens=distribution([len(r['input_ids']) for r in encoded]),
                           truncated_n=sum(r['truncated'] for r in encoded),
                           truncated_fraction=sum(r['truncated'] for r in encoded)/len(encoded),
                           supervised_answer_tokens=sum(r['answer_tokens'] for r in encoded))
    preview = []
    for name in ('train','validation'):
        for row in processed[name][:4]:
            mask = row['labels']
            answer = [x for x in mask if x != -100]
            preview.append(dict(split=name,id=row['id'],gold=row['label'],
                                decoded_prompt=tokenizer.decode(row['prompt_input_ids'],skip_special_tokens=False),
                                decoded_supervised=tokenizer.decode(answer,skip_special_tokens=False),
                                prompt_masked_tokens=sum(x==-100 for x in mask),
                                answer_tokens=len(answer),truncated=row['truncated']))
    json_write(reports/'masking_examples.json', preview)
    json_write(reports/'statistics.json', stats)
    json_write(reports/'cleaning_summary.json', cleaning)
    jsonl_write(reports/'removed_rows_audit.jsonl', rejected)
    # A machine-readable data contract; these are proposed settings, not a claim of team approval.
    contract = dict(status='prepared_candidate_v1_requires_team_protocol_alignment',
                    dataset_id=provenance['dataset_id'], dataset_revision=provenance['dataset_revision'],
                    model_id=provenance['model_id'], tokenizer_revision=provenance['model_revision'],
                    split_seed=SPLIT_SEED, sizes=SIZES, labels=LABELS,
                    source_class_names=CLASS_NAMES, primary_metric='accuracy', secondary_metric='macro_f1',
                    max_length=MAX_LENGTH,max_new_tokens=MAX_NEW_TOKENS,eos_token_id=eos,pad_token_id=eos,
                    add_bos=False,add_special_tokens=False,include_eos_in_loss=True,
                    prompt_prefix=PREFIX,prompt_suffix=SUFFIX,prefix_tokens=len(prefix_ids),suffix_tokens=len(suffix_ids),
                    text_token_budget=budget,reserved_tokens=reserve,label_token_ids=answers,
                    composition='encode(prefix) + encode(text)[:budget] + encode(suffix) + encode(label) + EOS',
                    training_padding='right; labels=-100 on padding',generation_padding='left',
                    generation=dict(do_sample=False,num_beams=1,max_new_tokens=MAX_NEW_TOKENS,eos_token_id=eos,pad_token_id=eos),
                    label_extraction='strip + casefold + exact whole-string match; otherwise invalid',
                    split_policy='validation and train from official train; held-out subset from official test; balanced per class',
                    deduplication='global normalized word key; discard conflicting groups; preserve test over train',
                    unselected_clean_rows=len(clean)-sum(SIZES.values()),
                    packages=dict(python=platform.python_version(),pyarrow=pyarrow.__version__,tokenizers=tokenizers.__version__))
    dataset_files = {p.name:dict(bytes=p.stat().st_size,sha256=sha(p.read_bytes())) for p in sorted(output.glob('*.jsonl'))}
    contract['dataset_version'] = 'agnews-clean-v1-' + sha(json.dumps(dataset_files,sort_keys=True).encode())[:16]
    contract['files'] = dataset_files
    json_write(output/'data_contract.json',contract)
    json_write(reports/'checks.json',dict(input_rows=len(raw),selected_rows=sum(SIZES.values()),
        globally_unique_ids=True,disjoint_texts=True,disjoint_normalized_keys=True,
        disjoint_truncated_prompts=True,all_answers_preserved=True,all_prompt_tokens_masked=True,
        all_sequences_within_max_length=True,training_seed_not_used=True,test_model_metrics_used=False))
    print(json.dumps(dict(cleaning=cleaning,statistics=stats,contract=contract),ensure_ascii=False,indent=2))

if __name__ == '__main__':
    main()
