"""Download pinned public AG News and SmolLM2 tokenizer snapshots, not model weights."""
import hashlib
import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).parent
SOURCE = ROOT / 'source'

def get(url):
    with urllib.request.urlopen(url, timeout=120) as response:
        return response.read()

def main():
    SOURCE.mkdir(exist_ok=True)
    dataset = json.loads(get('https://huggingface.co/api/datasets/fancyzhx/ag_news/revision/eb185aade064a813bc0b7f42de02595523103ca4'))
    model = json.loads(get('https://huggingface.co/api/models/HuggingFaceTB/SmolLM2-135M/revision/93efa2f097d58c2a74874c7e644dbc9b0cee75a2'))
    jobs = []
    for entry in dataset['siblings']:
        name = entry['rfilename']
        if name.endswith('.parquet'):
            jobs.append((name.replace('/', '_'), f"https://huggingface.co/datasets/fancyzhx/ag_news/resolve/{dataset['sha']}/{name}?download=true"))
    jobs.append(('DATASET_CARD.md', f"https://huggingface.co/datasets/fancyzhx/ag_news/raw/{dataset['sha']}/README.md"))
    for name in ('tokenizer.json', 'tokenizer_config.json', 'special_tokens_map.json', 'config.json'):
        jobs.append((name, f"https://huggingface.co/HuggingFaceTB/SmolLM2-135M/resolve/{model['sha']}/{name}?download=true"))
    def transfer(job):
        name, url = job
        data = get(url)
        (SOURCE / name).write_bytes(data)
        return dict(name=name, url=url, bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
    with ThreadPoolExecutor(max_workers=4) as executor:
        files = list(executor.map(transfer, jobs))
    provenance = dict(dataset_id=dataset['id'], dataset_revision=dataset['sha'],
                      model_id=model['id'], model_revision=model['sha'], files=files)
    (SOURCE / 'provenance.json').write_text(json.dumps(provenance, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(provenance, ensure_ascii=False, indent=2))

if __name__ == '__main__':
    main()
