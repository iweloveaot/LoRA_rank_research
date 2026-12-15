"""Rebuild the self-contained Colab notebook from this control bundle."""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
NOTEBOOK_NAME = 'LoRA_rank_CONTROL_SCALE2.ipynb'
MODULE_NAMES = ('training_core.py', 'team_tools.py', 'participant4_evaluation.py',
                'config.control.json', 'requirements.txt')


def build():
    cells = []

    def markdown(source):
        cells.append(dict(cell_type='markdown', metadata={}, source=source.splitlines(keepends=True)))

    def code(source):
        cells.append(dict(cell_type='code', metadata={}, execution_count=None, outputs=[],
                          source=source.splitlines(keepends=True)))

    markdown('''# Контрольная серия LoRA при α/r = 2

Пять участниц выполняют по пять обучений SmolLM2-135M на тех же разбиениях AG News.
Перед началом сравните таблицу со своим номером. Seed выбирается автоматически.

| Номер участницы | 1 | 2 | 3 | 4 | 5 |
|---|---:|---:|---:|---:|---:|
| Seed | 42 | 43 | 44 | 45 | 46 |

| Rank | 2 | 4 | 8 | 16 | 32 |
|---|---:|---:|---:|---:|---:|
| α | 4 | 8 | 16 | 32 | 64 |
| α/r | 2 | 2 | 2 | 2 | 2 |

Откройте личную копию этого ноутбука в Colab с GPU. У всех пяти запусков вашего seed
должно быть одно окружение. В исходной серии использовалась Tesla T4.
Конфиг встроен. Выполняйте разделы по порядку и включайте флаги там, где это указано.

```text
Настройка Colab → сверка версии и данных → пять обучений по 500 шагов
                   → итоговая оценка каждого rank → проверка 5/5 → общий журнал 25/25
```
''')

    markdown('''## 1. Распакуйте встроенный код

Выполните следующую ячейку. Она создаёт локальную папку с модулями, конфигом и зависимостями.
''')
    sources = {name: (HERE / name).read_text(encoding='utf-8') for name in MODULE_NAMES}
    code('''from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import subprocess
import sys

MODULE_SOURCES = ''' + repr(sources) + '''
CODE_DIR = Path.cwd() / 'lora_team_control_scale2_code'
CODE_DIR.mkdir(exist_ok=True)
for name in ('training_core', 'team_tools', 'participant4_evaluation'):
    loaded = sys.modules.get(name)
    if loaded is not None and Path(loaded.__file__).resolve().parent != CODE_DIR.resolve():
        raise RuntimeError('Перезапустите среду. В ней загружены модули другой серии.')
for name, source in MODULE_SOURCES.items():
    (CODE_DIR / name).write_text(source, encoding='utf-8')
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))
print('Распакованы код и config.control.json:', CODE_DIR)
''')

    markdown('''## 2. Проверьте библиотеки

Ячейка сверяет установленные версии с окружением проекта. Если есть различия, поставьте
`INSTALL_DEPENDENCIES=True`, выполните ячейку и перезапустите среду. После перезапуска
снова выполните раздел 1, верните флаг в False и проверьте версии этой ячейкой.
''')
    code('''INSTALL_DEPENDENCIES = False

REQUIREMENTS = CODE_DIR / 'requirements.txt'
expected_versions = dict(
    line.split('==', 1)
    for line in REQUIREMENTS.read_text(encoding='utf-8').splitlines()
    if line and not line.startswith('#')
)
version_issues = []
for package, expected_version in expected_versions.items():
    try:
        actual_version = version(package)
    except PackageNotFoundError:
        actual_version = 'отсутствует'
    if actual_version != expected_version:
        version_issues.append(f'{package}: установлено {actual_version}, ожидается {expected_version}')

if INSTALL_DEPENDENCIES:
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-r', str(REQUIREMENTS)])
    print('Библиотеки установлены. Перезапустите среду и снова выполните разделы 1–2.')
elif version_issues:
    print('Поставьте INSTALL_DEPENDENCIES=True для установки:')
    print(*version_issues, sep='\\n')
else:
    print('Версии библиотек совпадают.')
''')

    markdown('''## 3. Укажите номер участницы и путь на Drive

Поставьте `USE_DRIVE=True`, укажите свой `PARTICIPANT_NUMBER` от 1 до 5 и фактический
путь `PROJECT` к общей папке LoRA_project. Подключите тот же каталог `data`, что и в исходной серии.
Ожидаемая папка для записи результатов — `results_control_scale2_42_46_v1`.
''')
    code('''PARTICIPANT_NUMBER = None
USE_DRIVE = False
PROJECT = Path('/content/drive/MyDrive/LoRA_project')

if USE_DRIVE:
    from google.colab import drive
    drive.mount('/content/drive')

import training_core as training
from team_tools import CONTROL_RESULTS_DIR, audit_control_series, participant_seed, verify_data_contract

CONFIG = training.TrainingConfig.from_json(CODE_DIR / 'config.control.json')
ROOT = PROJECT / CONTROL_RESULTS_DIR
DATA_DIR = PROJECT / 'data'
TRAIN_PATH = DATA_DIR / 'train_tokenized.jsonl'
VALIDATION_PATH = DATA_DIR / 'validation_tokenized.jsonl'
TEST_PATH = DATA_DIR / 'test_tokenized.jsonl'
SEED = participant_seed(PARTICIPANT_NUMBER) if PARTICIPANT_NUMBER is not None else None
PREFLIGHT_OK = False
print(f'Протокол {CONFIG.protocol_id} | участница {PARTICIPANT_NUMBER} | seed {SEED}')
print('Папка результатов:', ROOT)
''')

    markdown('''## 4. Выполните проверку перед запуском

Поставьте `RUN_PREFLIGHT=True`. После проверки вы увидите номер GPU, свой seed и все
пять пар rank и α. Проверка сверяет SHA256 файлов. Метрики test появятся в разделе 5.
Сначала одна участница создаёт на Drive файл протокола. После её успешной проверки
остальные могут проходить проверку и обучаться параллельно.
''')
    code('''RUN_PREFLIGHT = False

if RUN_PREFLIGHT:
    PREFLIGHT_OK = False
    if not USE_DRIVE:
        raise RuntimeError('Подключите Drive в разделе 3.')
    if SEED != participant_seed(PARTICIPANT_NUMBER):
        raise RuntimeError('Повторите раздел 3 после выбора номера участницы.')
    if INSTALL_DEPENDENCIES or version_issues:
        raise RuntimeError('Версии библиотек различаются. Сначала выполните раздел 2.')
    if (CONFIG.phase != 'main' or not CONFIG.protocol_frozen
            or CONFIG.planned_seeds != training.CONTROL_SEEDS or CONFIG.max_steps != 500):
        raise ValueError('Ожидается замороженный контрольный конфиг на 25 запусков по 500 шагов.')
    device = training.choose_device(CONFIG)
    if device.type != 'cuda':
        raise RuntimeError('Выберите GPU в настройках среды Colab.')
    environment = training.runtime_info(device)
    if environment['gpu'] != 'Tesla T4':
        print(f"GPU: {environment['gpu']}. В исходной серии была Tesla T4. Согласуйте отличие перед стартом.")
    env_file = ROOT / 'seed_environments' / f'seed{SEED}.json'
    if env_file.exists() and training.read_json(env_file) != environment:
        raise RuntimeError('Для этого seed уже записано другое окружение. Сверьте GPU и библиотеки.')
    contract = verify_data_contract(CONFIG, DATA_DIR)
    ROOT.mkdir(parents=True, exist_ok=True)
    training.register_main_protocol(ROOT, CONFIG)
    print('ПРОВЕРКА ПРОЙДЕНА | seed:', SEED, '| GPU:', environment['gpu'])
    print('Данные:', contract['sizes'], '| шагов на rank:', CONFIG.max_steps)
    print('Rank и alpha:', [(rank, CONFIG.scaling_for(rank)['alpha']) for rank in training.RANKS])
    PREFLIGHT_OK = True
''')

    markdown('''## 5. Выполните пять обучений и итоговую оценку

Установите `RUN_SERIES=True`. Начнётся последовательность rank 2, 4, 8, 16, 32.
После каждого rank ноутбук оценивает сохранённый адаптер и базовую модель теми же
функциями, что и в исходной серии. Validation loss и test accuracy сохраняются в JSON.
`trained` означает, что обучение закончено. `completed` означает, что готова и оценка.

При повторном запуске ноутбук использует последнюю полную контрольную точку.
Готовый rank возвращает сохранённые результаты. По умолчанию `RECOVER_RANK=None`.
Используйте номер rank в этом поле только при оставшемся lock после остановки прежней сессии.
''')
    code('''RUN_SERIES = False
RECOVER_RANK = None

if RUN_SERIES:
    if not PREFLIGHT_OK or SEED != participant_seed(PARTICIPANT_NUMBER):
        raise RuntimeError('Сначала пройдите проверку в разделе 4.')
    if RECOVER_RANK is not None and RECOVER_RANK not in training.RANKS:
        raise ValueError('RECOVER_RANK должен быть None или номером rank из таблицы.')
    for rank in training.RANKS:
        scaling = CONFIG.scaling_for(rank)
        print(f"Seed={SEED} | rank={rank} | alpha={scaling['alpha']} | alpha/r={scaling['lora_scale']}", flush=True)
        metadata = training.run(rank, SEED, config=CONFIG, train_path=TRAIN_PATH,
            validation_path=VALIDATION_PATH, root=ROOT, resume=True, recover_lock=(rank == RECOVER_RANK))
        report = training.evaluate_run(metadata['run_id'], config=CONFIG, train_path=TRAIN_PATH,
            validation_path=VALIDATION_PATH, test_path=TEST_PATH, root=ROOT)
        accuracy = report['adapted']['test']['metrics']['accuracy']
        print(f"ЗАВЕРШЁН {metadata['run_id']} | test accuracy={accuracy:.2%}", flush=True)
''')

    markdown('''## 6. Проверьте свои результаты

Включите `RUN_CHECK_MY_RESULTS=True`. Должно быть 5/5 проверенных запусков. Передайте
участнице 4 ссылку на вашу серию в общей папке, номер seed и информацию о технических повторах.
''')
    code('''RUN_CHECK_MY_RESULTS = False
if RUN_CHECK_MY_RESULTS:
    my_seed = participant_seed(PARTICIPANT_NUMBER)
    audit = audit_control_series(ROOT, CONFIG, only_seed=my_seed)
    for row in audit['rows']:
        print(f"seed{my_seed}_r{row['rank']} | alpha={row['alpha']} | {row['status']}")
    print('Проверено своих запусков:', audit['verified'], '/', audit['expected'])
    for issue in audit['issues']:
        print('-', issue)
    print('Логи и адаптеры:', ROOT / 'runs')
    print('JSON оценки:', ROOT / 'evaluation_outputs')
''')

    markdown('''## 7. Участница 4 собирает общий журнал

Когда все пять участниц закончат запись, одна из них, отвечающая за оценку,
включает `RUN_COORDINATOR=True`. После проверки 25/25 ячейка пишет
`LoRA_run_journal.csv` с фактическими `alpha` и `lora_scale`.
Для этой ячейки достаточно выполнить разделы 1 и 3. GPU здесь не нужен.
Передайте папку контроля и исходные результаты участнице 5 для сравнения двух режимов.
''')
    code('''RUN_COORDINATOR = False
if RUN_COORDINATOR:
    audit = audit_control_series(ROOT, CONFIG)
    print('Проверено:', audit['verified'], '/', audit['expected'])
    for issue in audit['issues']:
        print('-', issue)
    if not audit['ready']:
        raise RuntimeError('Сначала устраните перечисленные проблемы с запусками.')
    print('Журнал:', training.sync_journal(ROOT, CONFIG))
''')

    markdown('''## Как продолжить после обрыва

1. Остановите прежнюю сессию. Откройте эту же версию ноутбука с прежним типом GPU и версиями библиотек.
2. Укажите прежний номер участницы и путь к общей папке. Повторите разделы 1–4.
3. Выполните раздел 5. Если осталась блокировка `.run.lock`, укажите в `RECOVER_RANK` ровно тот rank,
   который выполнялся при обрыве, и повторите раздел 5. После восстановления верните `None`.
4. При `FileNotFoundError` во время записи сохраните traceback и проверьте, видит ли
   Colab папку этого запуска. Сверьте её с папкой на сайте Drive до нового запуска.
''')

    for i, cell in enumerate(cells, start=1):
        cell['id'] = f'control-scale2-{i:02d}'
    notebook = {'nbformat': 4, 'nbformat_minor': 5, 'metadata': {
        'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
        'language_info': {'name': 'python'},
        'colab': {'name': NOTEBOOK_NAME, 'provenance': []}}, 'cells': cells}
    (HERE.parents[1] / "notebooks" / NOTEBOOK_NAME).write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + '\n',
                                      encoding='utf-8')


if __name__ == '__main__':
    build()
