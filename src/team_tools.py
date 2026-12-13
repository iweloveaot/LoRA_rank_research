"""Read-only team audit; the coordinator alone writes the common CSV."""
from pathlib import Path
import training_core as training

SEED_BY_PARTICIPANT = {1: 42, 2: 43, 3: 44, 4: 45, 5: 46}


def participant_seed(number):
    if type(number) is not int or number not in SEED_BY_PARTICIPANT:
        raise ValueError('Укажите номер участника: целое число от 1 до 5')
    return SEED_BY_PARTICIPANT[number]


def verify_data_contract(config, data_dir):
    """No metric is measured here. Test is read only as bytes to verify its hash."""
    data_dir = Path(data_dir)
    contract = training.read_json(data_dir / 'data_contract.json')
    for field in ('model_id', 'tokenizer_revision', 'dataset_version', 'labels', 'primary_metric',
                  'max_length', 'max_new_tokens', 'eos_token_id', 'pad_token_id', 'include_eos_in_loss'):
        value = getattr(config, field)
        if field == 'labels':
            value = list(value)
        if value != contract[field]:
            raise ValueError(f'Конфиг расходится с data_contract: {field}')
    for split in ('train', 'validation', 'test'):
        name = f'{split}_tokenized.jsonl'
        expected = getattr(config, split + '_sha256')
        if contract['files'][name]['sha256'] != expected:
            raise ValueError(f'Контрольная сумма в контракте отличается: {name}')
        if training.sha256_file(data_dir / name) != expected:
            raise ValueError(f'Файл изменён или выбран неверный файл: {name}')
    return contract


def audit_main_series(root, config):
    root = Path(root)
    rows, issues = [], []
    for seed in config.planned_seeds:
        for rank in training.RANKS:
            run_id = f'seed{seed}_r{rank}'
            path = root / 'runs' / run_id / 'run.json'
            status = 'не начат'
            if path.exists():
                meta = training.relocate_run_metadata(training.read_json(path), root)
                status = meta['status']
                if training.digest(meta['config']) != training.digest(config.as_dict()):
                    issues.append(f'{run_id}: другой конфиг')
                if meta['engine_hash'] != training.engine_hash():
                    issues.append(f'{run_id}: другая версия кода')
                if (path.parent / '.run.lock').exists():
                    issues.append(f'{run_id}: запись ещё идёт или остался lock')
                if status == 'completed':
                    for field in ('checkpoint_path', 'tokenizer_path', 'training_log_path', 'evaluation_path'):
                        if not meta.get(field) or not Path(meta[field]).exists():
                            issues.append(f'{run_id}: отсутствует {field}')
                    report_path = Path(meta.get('evaluation_path') or root/'missing')
                    if report_path.is_file():
                        report = training.read_json(report_path)
                        if report.get('training_identity') != meta['identity']:
                            issues.append(f'{run_id}: JSON оценки от другого запуска')
                    if meta.get('optimizer_steps') != config.max_steps:
                        issues.append(f'{run_id}: неверное число шагов')
            if status != 'completed':
                issues.append(f'{run_id}: {status}')
            rows.append({'participant': config.planned_seeds.index(seed)+1,
                         'seed': seed, 'rank': rank, 'status': status})
    return {'ready': not issues, 'completed': sum(r['status']=='completed' for r in rows),
            'expected': len(config.planned_seeds)*len(training.RANKS), 'rows': rows, 'issues': issues}
