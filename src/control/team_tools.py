"""Data and artifact checks for the fixed-scale control series."""
from itertools import product
from pathlib import Path

import training_core as training

CONTROL_RESULTS_DIR = 'results_control_scale2_42_46_v1'


def participant_seed(number):
    if type(number) is not int or not 1 <= number <= len(training.CONTROL_SEEDS):
        raise ValueError('Укажите номер участника: целое число от 1 до 5')
    return training.CONTROL_SEEDS[number - 1]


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


def audit_control_series(root, config, *, only_seed=None):
    """Audit the expected run IDs and compare their actual adapter/evaluation settings."""
    root = Path(root)
    if only_seed is not None and only_seed not in config.planned_seeds:
        raise ValueError('Seed отсутствует в плане контрольной серии')
    seeds = config.planned_seeds if only_seed is None else (only_seed,)
    config_hash = training.digest(config.as_dict())
    engine_hash = training.engine_hash()
    rows, issues = [], []
    for seed, rank in product(seeds, training.RANKS):
        run_id = f'seed{seed}_r{rank}'
        folder = root / 'runs' / run_id
        path = folder / 'run.json'
        scaling = config.scaling_for(rank)
        status = 'не начат'
        problems = []
        if (folder / '.run.lock').exists():
            problems.append('запись ещё идёт или остался lock')
        elif path.is_file():
            try:
                meta = training.relocate_run_metadata(training.read_json(path), root)
                status = meta['status']
                if (meta.get('run_id'), meta.get('seed'), meta.get('rank')) != (run_id, seed, rank):
                    problems.append('метаданные от другой пары seed/rank')
                if training.digest(meta['config']) != config_hash or meta['engine_hash'] != engine_hash:
                    problems.append('другой конфиг или версия кода')
                if any(meta.get(key) != value for key, value in scaling.items()):
                    problems.append('неверные alpha или alpha/r в run.json')
                if status == 'completed':
                    if meta.get('optimizer_steps') != config.max_steps:
                        problems.append('неверное число шагов')
                    if not Path(meta['tokenizer_path']).is_dir() or not Path(meta['training_log_path']).is_file():
                        problems.append('отсутствуют токенизатор или лог обучения')
                    training.verify_adapter_scaling(meta['checkpoint_path'], config, rank)
                    report = training.read_json(root / 'evaluation_outputs' / f'{run_id}.json')
                    if (report.get('training_identity') != meta['identity']
                            or report.get('protocol_id') != config.protocol_id
                            or (report.get('run_id'), report.get('seed'), report.get('rank')) != (run_id, seed, rank)
                            or any(report.get(key) != value for key, value in scaling.items())):
                        problems.append('JSON оценки расходится с метаданными запуска')
            except (OSError, ValueError, TypeError, KeyError) as error:
                problems.append(f'ошибка чтения результатов: {error}')
        if status != 'completed':
            problems.append(status)
        issues.extend(f'{run_id}: {problem}' for problem in problems)
        rows.append({'participant': config.planned_seeds.index(seed) + 1,
                     'seed': seed, 'rank': rank, 'status': status,
                     'verified': not problems, **scaling})
    return {'ready': not issues, 'completed': sum(r['status'] == 'completed' for r in rows),
            'verified': sum(r['verified'] for r in rows), 'expected': len(rows),
            'rows': rows, 'issues': issues}
