"""Control series: single-GPU LoRA training with a fixed multiplier alpha/r.

No project hyperparameters are inferred. Input JSONL is already tokenized by the
shared preprocessing pipeline; see README.md. Importing this module needs no GPU.
"""
from __future__ import annotations

import contextlib
import csv
import dataclasses
import gc
import hashlib
import importlib.metadata
from itertools import product
import json
import math
import os
from pathlib import Path
import random
import re
import socket
import time
import uuid

RANKS = (2, 4, 8, 16, 32)
CONTROL_SEEDS = (42, 43, 44, 45, 46)
SCHEMA_VERSION = 1


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    allow_nan=False).encode("utf-8")).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp-" + uuid.uuid4().hex)
    try:
        with temp.open("w", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


@dataclasses.dataclass(frozen=True)
class TrainingConfig:
    protocol_id: str
    protocol_frozen: bool
    phase: str                         # pilot or main
    model_id: str
    model_revision: str                # exact Hub commit, not "main"
    tokenizer_id: str
    tokenizer_revision: str
    dataset_version: str
    preprocessing_id: str
    train_sha256: str
    validation_sha256: str
    test_sha256: str
    labels: tuple[str, ...]
    primary_metric: str
    target_modules: tuple[str, ...]
    scaling_mode: str
    lora_scale: int
    lora_dropout: float
    learning_rate: float
    weight_decay: float
    adam_beta1: float
    adam_beta2: float
    adam_epsilon: float
    scheduler: str                     # constant or linear, both with warmup
    warmup_steps: int
    batch_size: int
    gradient_accumulation_steps: int
    max_steps: int                     # successful optimizer updates
    max_grad_norm: float
    max_length: int
    precision: str                     # fp32, fp16 or bf16; AMP on CUDA
    eval_every_steps: int
    save_every_steps: int
    eval_batch_size: int
    max_new_tokens: int
    eos_token_id: int
    pad_token_id: int
    include_eos_in_loss: bool
    planned_seeds: tuple[int, ...]
    deterministic: bool
    code_version: str

    @classmethod
    def from_json(cls, path):
        values = read_json(path)
        for key in ("labels", "target_modules", "planned_seeds"):
            if values.get(key) is not None:
                values[key] = tuple(values[key])
        config = cls(**values)
        config.validate()
        return config

    def validate(self):
        for field in dataclasses.fields(self):
            if getattr(self, field.name) is None:
                raise ValueError(f"Не согласован параметр {field.name}")
        for key in ("protocol_id", "model_id", "tokenizer_id", "dataset_version",
                    "preprocessing_id", "code_version"):
            if not isinstance(getattr(self, key), str) or not getattr(self, key).strip():
                raise ValueError(f"Нужна непустая строка {key}")
        for key in ("model_revision", "tokenizer_revision"):
            if not re.fullmatch(r"[0-9a-f]{40}", getattr(self, key)):
                raise ValueError(f"{key}: нужен точный 40-символьный commit SHA")
        for key in ("train_sha256", "validation_sha256", "test_sha256"):
            if not re.fullmatch(r"[0-9a-f]{64}", getattr(self, key)):
                raise ValueError(f"{key}: нужен SHA256 файла разбиения")
        if self.phase not in ("pilot", "main") or (self.phase == "main" and not self.protocol_frozen):
            raise ValueError("Основная серия требует protocol_frozen=true; phase=pilot/main")
        if self.primary_metric not in ("accuracy", "macro_f1"):
            raise ValueError("primary_metric: accuracy или macro_f1")
        if not self.labels or any(not isinstance(x, str) or not x.strip() for x in self.labels):
            raise ValueError("Нужен список канонических меток")
        if len({x.strip().casefold() for x in self.labels}) != len(self.labels):
            raise ValueError("Метки совпадают после нормализации")
        if tuple(sorted(self.target_modules)) != ("q_proj", "v_proj"):
            raise ValueError("Этот протокол поддерживает только q_proj и v_proj")
        if self.scaling_mode != 'fixed_scale' or type(self.lora_scale) is not int or self.lora_scale != 2:
            raise ValueError("Контрольный протокол требует scaling_mode=fixed_scale и lora_scale=2")
        if not self.planned_seeds or len(set(self.planned_seeds)) != len(self.planned_seeds):
            raise ValueError("Нужны уникальные planned_seeds")
        if self.phase == 'main' and tuple(self.planned_seeds) != CONTROL_SEEDS:
            raise ValueError("Контрольная серия требует seed 42, 43, 44, 45, 46 в указанном порядке")
        for seed in self.planned_seeds:
            if type(seed) is not int or not 0 <= seed < 2**32:
                raise ValueError("Seed должен быть целым в [0, 2**32)")
        for key in ("batch_size", "gradient_accumulation_steps", "max_steps", "max_length",
                    "eval_every_steps", "save_every_steps", "eval_batch_size", "max_new_tokens"):
            if type(getattr(self, key)) is not int or getattr(self, key) < 1:
                raise ValueError(f"{key} должен быть положительным целым")
        if type(self.warmup_steps) is not int or not 0 <= self.warmup_steps < self.max_steps:
            raise ValueError("0 <= warmup_steps < max_steps")
        for key in ("learning_rate", "adam_epsilon", "max_grad_norm"):
            v = getattr(self, key)
            if not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0:
                raise ValueError(f"{key} должен быть конечным и положительным")
        if not math.isfinite(self.weight_decay) or self.weight_decay < 0:
            raise ValueError("weight_decay >= 0")
        for key in ("lora_dropout", "adam_beta1", "adam_beta2"):
            if not 0 <= getattr(self, key) < 1:
                raise ValueError(f"0 <= {key} < 1")
        if self.precision not in ("fp32", "fp16", "bf16") or self.scheduler not in ("constant", "linear"):
            raise ValueError("Неверные precision/scheduler")
        if any(type(x) is not int or x < 0 for x in (self.pad_token_id, self.eos_token_id)):
            raise ValueError("Нужны целые неотрицательные PAD/EOS ID")
        for key in ("protocol_frozen", "include_eos_in_loss", "deterministic"):
            if type(getattr(self, key)) is not bool:
                raise ValueError(f"{key} должен быть bool")
        return self

    def as_dict(self):
        values = dataclasses.asdict(self)
        for key in ('labels', 'target_modules', 'planned_seeds'):
            values[key] = list(values[key])
        return values

    def scaling_for(self, rank):
        if type(rank) is not int or rank not in RANKS:
            raise ValueError(f"Неизвестный ранг: {rank!r}")
        return {'scaling_mode': self.scaling_mode, 'alpha': rank * self.lora_scale,
                'lora_scale': self.lora_scale}


def _normalize_supervised_record(row):
    """Accept participant 2's complete sequence without rewriting source JSONL.

    Explicit answer_input_ids remains supported. If both representations are
    supplied, all tokens/masks must agree; padded or noncontiguous targets fail.
    """
    prompt = row['prompt_input_ids']
    if any(key in row for key in ('input_ids', 'labels', 'attention_mask')):
        ids, labels = row.get('input_ids'), row.get('labels')
        if (not isinstance(ids, list) or not ids or
                any(type(x) is not int or x < 0 for x in ids)):
            raise ValueError(f"{row['id']}: некорректный полный input_ids")
        if ids[:len(prompt)] != prompt or len(ids) <= len(prompt):
            raise ValueError(f"{row['id']}: input_ids должен содержать prompt и полный ответ")
        answer = ids[len(prompt):]
        expected_labels = [-100] * len(prompt) + answer
        if (not isinstance(labels, list) or any(type(x) is not int for x in labels)
                or labels != expected_labels):
            raise ValueError(f"{row['id']}: labels не совпадает с маской prompt/ответа")
        if 'attention_mask' in row:
            mask = row['attention_mask']
            if (not isinstance(mask, list) or len(mask) != len(ids)
                    or any(type(x) is not int or x != 1 for x in mask)):
                raise ValueError(f"{row['id']}: ожидается attention_mask без предварительного padding")
        if 'answer_input_ids' in row and row['answer_input_ids'] != answer:
            raise ValueError(f"{row['id']}: answer_input_ids противоречит input_ids")
        return dict(row, answer_input_ids=answer)
    return row


def load_records(path, expected_sha, config, *, supervised=True):
    """Check source SHA256, then normalize either supported format in memory only."""
    if sha256_file(path) != expected_sha:
        raise ValueError(f"SHA256 данных не совпадает: {path}")
    rows = []
    for line_no, line in enumerate(Path(path).read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row.get("id"), str) or not row["id"]:
            raise ValueError(f"Строка {line_no}: нужен непустой строковый id")
        if row.get("label") not in config.labels:
            raise ValueError(f"{row['id']}: неизвестная метка")
        prompt = row.get("prompt_input_ids")
        if not isinstance(prompt, list) or not prompt or any(type(x) is not int or x < 0 for x in prompt):
            raise ValueError(f"{row['id']}: некорректный prompt_input_ids")
        # Owner of preprocessing supplies the same prompt representation to training and generation.
        if len(prompt) + config.max_new_tokens > config.max_length:
            raise ValueError(f"{row['id']}: не оставлено место для генерации")
        if supervised:
            row = _normalize_supervised_record(row)
            answer = row.get("answer_input_ids")
            if not isinstance(answer, list) or not answer or any(type(x) is not int or x < 0 for x in answer):
                raise ValueError(f"{row['id']}: нужен полный answer_input_ids")
            if config.include_eos_in_loss != (answer[-1] == config.eos_token_id):
                raise ValueError(f"{row['id']}: EOS ответа не соответствует конфигу")
            if config.eos_token_id in answer[:-1] or (not config.include_eos_in_loss and config.eos_token_id in answer):
                raise ValueError(f"{row['id']}: EOS внутри метки")
            content = answer[:-1] if config.include_eos_in_loss else answer
            if not content or len(prompt) + len(answer) > config.max_length:
                raise ValueError(f"{row['id']}: пустая или слишком длинная метка")
            if len(content) > config.max_new_tokens:
                raise ValueError(f"{row['id']}: max_new_tokens не позволяет сгенерировать полную метку")
        rows.append(row)
    if not rows or len({r['id'] for r in rows}) != len(rows):
        raise ValueError("Пустое разбиение или повторные ID")
    return rows


def check_disjoint(*splits):
    """Checks IDs and exact tokenized prompts; raw-text deduplication belongs to participant 2."""
    for i, left in enumerate(splits):
        for right in splits[i + 1:]:
            if {r['id'] for r in left} & {r['id'] for r in right}:
                raise ValueError("Пересечение ID между разбиениями")
            if {tuple(r['prompt_input_ids']) for r in left} & {tuple(r['prompt_input_ids']) for r in right}:
                raise ValueError("Повторные токенизированные prompt между разбиениями")


def validate_tokens(rows, tokenizer, config):
    if config.pad_token_id >= len(tokenizer) or config.eos_token_id >= len(tokenizer):
        raise ValueError("PAD/EOS вне словаря tokenizer")
    if tokenizer.eos_token_id != config.eos_token_id:
        raise ValueError("EOS tokenizer не совпадает с конфигом")
    tokenizer.pad_token_id = config.pad_token_id
    for row in rows:
        tokens = row['prompt_input_ids'] + row.get('answer_input_ids', [])
        if max(tokens) >= len(tokenizer):
            raise ValueError(f"{row['id']}: токен вне словаря")
        if 'answer_input_ids' in row:
            content = row['answer_input_ids'][:-1] if config.include_eos_in_loss else row['answer_input_ids']
            if any(token in tokenizer.all_special_ids for token in content):
                raise ValueError(f"{row['id']}: специальный токен внутри метки")
            answer = tokenizer.decode(row['answer_input_ids'], skip_special_tokens=True)
            if answer.strip().casefold() != row['label'].strip().casefold():
                raise ValueError(f"{row['id']}: токены ответа не декодируются в метку")


def collate(rows, pad_token_id):
    import torch
    width = max(len(r['prompt_input_ids']) + len(r['answer_input_ids']) for r in rows)
    ids, masks, labels = [], [], []
    for row in rows:
        p, a = row['prompt_input_ids'], row['answer_input_ids']
        padding = width - len(p) - len(a)
        ids.append(p + a + [pad_token_id] * padding)
        masks.append([1] * (len(p) + len(a)) + [0] * padding)
        labels.append([-100] * len(p) + a + [-100] * padding)
    return {k: torch.tensor(v, dtype=torch.long) for k, v in
            (("input_ids", ids), ("attention_mask", masks), ("labels", labels))}


def make_batches(rows, batch_size, pad_token_id):
    for start in range(0, len(rows), batch_size):
        yield collate(rows[start:start + batch_size], pad_token_id)


def inspect_examples(rows, tokenizer, limit=3):
    """For human inspection of prompt/answer boundaries before a pilot."""
    return [{'id': r['id'], 'label': r['label'],
             'prompt': tokenizer.decode(r['prompt_input_ids'], skip_special_tokens=False),
             'answer': tokenizer.decode(r['answer_input_ids'], skip_special_tokens=False),
             'input_ids': r['prompt_input_ids'] + r['answer_input_ids'],
             'labels': [-100] * len(r['prompt_input_ids']) + r['answer_input_ids']}
            for r in rows[:limit]]


class DataOrder:
    """A separate RNG per epoch: LoRA rank/initialization cannot change data order."""
    def __init__(self, size, batch_size, seed):
        self.size, self.batch_size, self.seed = size, batch_size, seed
        self.batches_per_epoch = math.ceil(size / batch_size)
        self.epoch, self.order = None, None

    def indices(self, micro_step):
        import torch
        epoch, offset = divmod(micro_step, self.batches_per_epoch)
        if self.epoch != epoch:
            generator = torch.Generator(device="cpu")
            generator.manual_seed((self.seed + epoch * 1_000_003) % (2**63 - 1))
            self.order = torch.randperm(self.size, generator=generator).tolist()
            self.epoch = epoch
        start = offset * self.batch_size
        return self.order[start:start + self.batch_size]


def rng_state():
    import numpy as np
    import torch
    n = np.random.get_state()
    return {"python": random.getstate(), "numpy": [n[0], n[1].tolist(), n[2], n[3], n[4]],
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore_rng(state):
    import numpy as np
    import torch
    random.setstate(state['python'])
    n = state['numpy']
    np.random.set_state((n[0], np.array(n[1], dtype=np.uint32), n[2], n[3], n[4]))
    torch.set_rng_state(state['torch'].cpu())
    if state['cuda']:
        torch.cuda.set_rng_state_all([s.cpu() for s in state['cuda']])


@contextlib.contextmanager
def preserve_training_state(model):
    state, mode = rng_state(), model.training
    try:
        yield
    finally:
        model.train(mode)
        restore_rng(state)


def seed_everything(seed, deterministic):
    import numpy as np
    import torch
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(deterministic)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = deterministic
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False


def runtime_info(device):
    import torch
    versions = {name: importlib.metadata.version(name) for name in
                ('torch', 'transformers', 'peft', 'accelerate', 'numpy', 'tokenizers', 'safetensors')}
    return {"library_versions": json.dumps(versions, sort_keys=True),
            "gpu": torch.cuda.get_device_name(device) if device.type == 'cuda' else 'CPU',
            "cuda_version": torch.version.cuda, "device_type": device.type}


def choose_device(config):
    import torch
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    if config.precision != 'fp32' and device.type != 'cuda':
        raise ValueError("CPU-проверка требует precision=fp32")
    if config.precision == 'bf16' and not torch.cuda.is_bf16_supported():
        raise ValueError("GPU не поддерживает bf16; протокол автоматически не меняется")
    return device


def autocast(config, device):
    import torch
    if config.precision == 'fp32':
        return contextlib.nullcontext()
    return torch.autocast(device_type=device.type,
                          dtype=torch.float16 if config.precision == 'fp16' else torch.bfloat16)


def load_tokenizer(config):
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(config.tokenizer_id, revision=config.tokenizer_revision,
                                              trust_remote_code=False)
    tokenizer.pad_token_id = config.pad_token_id
    return tokenizer


def load_base_model(config, device):
    import torch
    from transformers import AutoModelForCausalLM
    # FP32 master parameters; precision controls autocast for both training and evaluation.
    model = AutoModelForCausalLM.from_pretrained(config.model_id, revision=config.model_revision,
        dtype=torch.float32, attn_implementation='eager', trust_remote_code=False)
    model.config.use_cache = False
    if config.max_length > model.config.max_position_embeddings:
        raise ValueError("max_length превышает контекст модели")
    return model.to(device)


def attach_lora(base, config, rank):
    from peft import LoraConfig, TaskType, get_peft_model
    targets = [(name, layer) for name, layer in base.named_modules()
               if name.split('.')[-1] in config.target_modules]
    if {name.split('.')[-1] for name, _ in targets} != set(config.target_modules):
        raise ValueError("Не найдены все target_modules")
    coefficient = sum(layer.in_features + layer.out_features for _, layer in targets)
    scaling = config.scaling_for(rank)
    model = get_peft_model(base, LoraConfig(r=rank, lora_alpha=scaling['alpha'],
        lora_dropout=config.lora_dropout, target_modules=list(config.target_modules),
        bias='none', task_type=TaskType.CAUSAL_LM, use_rslora=False, use_dora=False))
    names = [name for name, p in model.named_parameters() if p.requires_grad]
    if not names or any('.lora_A.' not in n and '.lora_B.' not in n for n in names):
        raise ValueError("Обучаемые параметры должны принадлежать только матрицам LoRA A/B")
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    if trainable != rank * coefficient:
        raise ValueError("Фактические параметры не совпадают с формулой LoRA")
    return model, {"trainable_params": trainable, "trainable_fraction": trainable / total,
                   "parameter_coefficient": coefficient, "trainable_names": names,
                   "target_names": [name for name, _ in targets], **scaling}


def verify_adapter_scaling(adapter_path, config, rank):
    adapter = read_json(Path(adapter_path) / 'adapter_config.json')
    if (adapter.get('r') != rank or adapter.get('lora_alpha') != config.scaling_for(rank)['alpha']
            or adapter.get('use_rslora') or adapter.get('use_dora')
            or adapter.get('rank_pattern') or adapter.get('alpha_pattern')):
        raise ValueError(f"{adapter_path}: сохранённый адаптер расходится с правилом alpha/r=2")


@contextlib.contextmanager
def run_lock(folder, recover=False):
    """Local/Drive best-effort lock, not a distributed lock service."""
    path = Path(folder) / '.run.lock'
    if recover:
        path.unlink(missing_ok=True)   # Explicit caller assertion that the old session is dead.
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise RuntimeError(f"Запуск занят: {path}. recover_lock=True только после гибели прежней сессии") from None
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as stream:
            json.dump({'host': socket.gethostname(), 'pid': os.getpid()}, stream)
        yield
    finally:
        path.unlink(missing_ok=True)


def engine_hash():
    # Normalize platform line endings so the notebook and .py distribution have one identity.
    return digest({p.name: p.read_text(encoding='utf-8') for p in
                   (Path(__file__), Path(__file__).with_name('participant4_evaluation.py'))})


def verify_checkpoint(checkpoint):
    for filename, expected in read_json(checkpoint / 'manifest.json').items():
        p = checkpoint / filename
        if not p.resolve().is_relative_to(checkpoint.resolve()) or sha256_file(p) != expected:
            raise ValueError("Повреждён checkpoint: " + filename)


def register_main_protocol(root, config):
    if config.phase != 'main':
        return
    path = root / 'main_protocol.json'
    expected = {'config': config.as_dict(), 'engine_hash': engine_hash()}
    # Once published, the frozen protocol is immutable. Parallel participants
    # only read it, so they do not contend on the brief registration lock.
    if path.exists():
        if digest(read_json(path)) != digest(expected):
            raise ValueError("Папка основной серии занята другим общим протоколом/кодом")
        return
    # One common config across ALL ranks/seeds, including fields the old analysis
    # audit does not compare. A brief exclusive lock fails closed on concurrent writers.
    with run_lock(root):
        if path.exists():
            if digest(read_json(path)) != digest(expected):
                raise ValueError("Папка основной серии занята другим общим протоколом/кодом")
        else:
            atomic_json(path, expected)


def register_seed_environment(root, seed, environment):
    """One owner per seed: all five fresh runs must use the same environment too."""
    path = root / 'seed_environments' / f'seed{seed}.json'
    if path.exists():
        if read_json(path) != environment:
            raise ValueError(f"Окружение серии seed={seed} изменилось. Нельзя смешивать GPU/версии между rank")
    else:
        atomic_json(path, environment)


def checkpoint_save(folder, model, tokenizer, optimizer, scheduler, scaler, state):
    import torch
    step = state['step']
    # Unique generation: a crash after directory rename but before latest.json leaves
    # an orphan, never an obstacle to writing the same optimizer step again.
    name = f'checkpoint-{step:08d}-{uuid.uuid4().hex[:8]}'
    destination = folder / name
    if destination.exists():
        raise FileExistsError(f"Контрольная точка уже существует: {destination}")
    temporary = folder / (name + '.tmp-' + uuid.uuid4().hex)
    temporary.mkdir()
    saved_rng = rng_state()
    model.save_pretrained(temporary / 'adapter', safe_serialization=True)
    tokenizer.save_pretrained(temporary / 'tokenizer')
    payload = dict(state, rng=saved_rng, optimizer=optimizer.state_dict(),
                   scheduler=scheduler.state_dict(), scaler=scaler.state_dict(),
                   trainable_state={n: p.detach().cpu().clone() for n, p in model.named_parameters()
                                    if p.requires_grad})
    torch.save(payload, temporary / 'training_state.pt')
    files = {str(p.relative_to(temporary)).replace('\\', '/'): sha256_file(p)
             for p in temporary.rglob('*') if p.is_file()}
    atomic_json(temporary / 'manifest.json', files)
    os.replace(temporary, destination)
    atomic_json(folder / 'latest.json', {'checkpoint': name, 'step': step})
    atomic_json(folder / 'trainer_state.json', {'global_step': step, 'log_history': state['history']})
    restore_rng(saved_rng)
    return destination


def checkpoint_load(folder, model, optimizer, scheduler, scaler, identity, environment):
    import torch
    latest = read_json(folder / 'latest.json')
    name = latest['checkpoint']
    if not re.fullmatch(r'checkpoint-\d{8}-[0-9a-f]{8}', name):
        raise ValueError("Некорректный путь checkpoint")
    checkpoint = folder / name
    verify_checkpoint(checkpoint)
    state = torch.load(checkpoint / 'training_state.pt', map_location='cpu', weights_only=True)
    if state['identity'] != identity or state['environment'] != environment:
        raise ValueError("Нельзя продолжить: изменились конфиг, код, данные или окружение/GPU")
    params = {n: p for n, p in model.named_parameters() if p.requires_grad}
    if params.keys() != state['trainable_state'].keys():
        raise ValueError("Список обучаемых параметров изменился")
    with torch.no_grad():
        for name, parameter in params.items():
            parameter.copy_(state['trainable_state'][name])
    optimizer.load_state_dict(state['optimizer'])
    scheduler.load_state_dict(state['scheduler'])
    scaler.load_state_dict(state['scaler'])
    restore_rng(state['rng'])
    return {k: v for k, v in state.items() if k not in
            ('rng', 'optimizer', 'scheduler', 'scaler', 'trainable_state')}


def _lr_factor(step, config):
    if config.warmup_steps and step < config.warmup_steps:
        return step / config.warmup_steps
    if config.scheduler == 'constant':
        return 1.0
    return max(0.0, (config.max_steps - step) / (config.max_steps - config.warmup_steps))


def relocate_run_metadata(metadata, root):
    """The same shared Drive folder may have different mount prefixes per account."""
    result = dict(metadata)
    root = Path(root).resolve()
    run_id = result['run_id']
    marker = f'/runs/{run_id}/'
    for field in ('checkpoint_path', 'tokenizer_path', 'training_log_path', 'last_checkpoint'):
        value = result.get(field)
        if value:
            text = str(value).replace('\\', '/')
            _, found, suffix = text.partition(marker)
            if found:
                result[field] = str(root / 'runs' / run_id / suffix)
    if result.get('evaluation_path'):
        result['evaluation_path'] = str(root / 'evaluation_outputs' / f'{run_id}.json')
    return result


def run(rank, seed, *, config, train_path, validation_path, root, resume=True,
        recover_lock=False, stop_after_steps=None, model_factory=None, tokenizer_factory=None):
    """Train without opening test. stop_after_steps is for interruption checks only.

    Factories are injectable for offline tiny-model tests. Production uses fresh Hub models.
    Finished runs return their metadata; they are never trained again in place.
    """
    import torch
    from participant4_evaluation import validation_loss
    config.validate()
    if type(rank) is not int or rank not in RANKS or type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("Некорректный rank/seed")
    if config.phase == 'main' and seed not in config.planned_seeds:
        raise ValueError("Seed отсутствует в основной серии")
    if stop_after_steps is not None and not 1 <= stop_after_steps <= config.max_steps:
        raise ValueError("Некорректный stop_after_steps")
    train = load_records(train_path, config.train_sha256, config)
    validation = load_records(validation_path, config.validation_sha256, config)
    check_disjoint(train, validation)
    identity = digest({'config': config.as_dict(), 'rank': rank, 'seed': seed,
                       'engine_hash': engine_hash(), 'schema': SCHEMA_VERSION})
    # Different pilot configs do not share directories with each other or the main series.
    run_id = f'seed{seed}_r{rank}' if config.phase == 'main' else f'pilot_{identity[:12]}_seed{seed}_r{rank}'
    root = Path(root).resolve()
    folder = root / 'runs' / run_id
    folder.mkdir(parents=True, exist_ok=True)
    with run_lock(folder, recover_lock):
        old = relocate_run_metadata(read_json(folder / 'run.json'), root) if (folder / 'run.json').exists() else None
        if old and old['identity'] != identity:
            raise ValueError("Такая пара rank/seed уже занята другим конфигом или кодом; используйте другой root")
        if old and old['status'] in ('trained', 'completed'):
            if not (folder / 'latest.json').exists():
                raise ValueError("У готового запуска отсутствует checkpoint")
            verify_checkpoint(Path(old['checkpoint_path']).parent)
            return old
        if (folder / 'latest.json').exists() and not resume:
            raise FileExistsError("Результаты уже есть; resume=False не перезаписывает их")
        register_main_protocol(root, config)
        seed_everything(seed, config.deterministic)
        device = choose_device(config)
        environment = runtime_info(device)
        if config.phase == 'main':
            register_seed_environment(root, seed, environment)
        tokenizer = (tokenizer_factory or load_tokenizer)(config)
        validate_tokens(train + validation, tokenizer, config)
        base = (model_factory or load_base_model)(config, device)
        if config.max_length > base.config.max_position_embeddings:
            raise ValueError("max_length превышает контекст модели")
        model, counts = attach_lora(base, config, rank)
        params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(params, lr=config.learning_rate,
            betas=(config.adam_beta1, config.adam_beta2), eps=config.adam_epsilon,
            weight_decay=config.weight_decay, foreach=False)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: _lr_factor(s, config))
        scaler = torch.amp.GradScaler('cuda', enabled=config.precision == 'fp16')
        state = {'identity': identity, 'environment': environment, 'step': 0, 'micro_step': 0,
                 'history': [], 'training_seconds': 0.0, 'peak_vram_mib': None}
        metadata = {'run_id': run_id, 'identity': identity, 'phase': config.phase,
            'rank': rank, 'seed': seed, 'status': 'running', 'config': config.as_dict(),
            'engine_hash': engine_hash(), **environment, **counts}
        atomic_json(folder / 'config.json', config.as_dict())
        if (folder / 'latest.json').exists():
            state = checkpoint_load(folder, model, optimizer, scheduler, scaler, identity, environment)
        else:
            checkpoint_save(folder, model, tokenizer, optimizer, scheduler, scaler, state)
        atomic_json(folder / 'run.json', metadata)
        order = DataOrder(len(train), config.batch_size, seed)
        checkpoint = folder / read_json(folder / 'latest.json')['checkpoint']
        try:
            model.train()
            while state['step'] < config.max_steps:
                # Normalize by ALL answer tokens in the accumulation window, not by microbatch count.
                batches = [collate([train[i] for i in order.indices(state['micro_step'] + j)],
                                   config.pad_token_id)
                           for j in range(config.gradient_accumulation_steps)]
                total_tokens = sum(int(b['labels'][:, 1:].ne(-100).sum()) for b in batches)
                optimizer.zero_grad(set_to_none=True)
                if device.type == 'cuda':
                    torch.cuda.synchronize(device)
                    torch.cuda.reset_peak_memory_stats(device)
                started = time.perf_counter()
                nll_sum = 0.0
                lr_used = optimizer.param_groups[0]['lr']
                for batch in batches:
                    batch = {key: value.to(device) for key, value in batch.items()}
                    with autocast(config, device):
                        logits = model(input_ids=batch['input_ids'], attention_mask=batch['attention_mask'],
                                       use_cache=False).logits
                        active = batch['labels'][:, 1:].ne(-100)
                        targets = batch['labels'][:, 1:][active]
                        nll = torch.nn.functional.cross_entropy(logits[:, :-1, :][active].float(),
                                                                 targets, reduction='sum')
                    if not torch.isfinite(nll):
                        raise FloatingPointError("Неконечный train loss")
                    nll_sum += nll.detach().item()
                    scaler.scale(nll / total_tokens).backward()
                    del logits, nll, batch, targets, active
                scaler.unscale_(optimizer)
                norm = torch.nn.utils.clip_grad_norm_(params, config.max_grad_norm)
                if not torch.isfinite(norm):
                    raise FloatingPointError("Неконечный градиент; шаг не учитывается как выполненный")
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                if device.type == 'cuda':
                    torch.cuda.synchronize(device)
                    peak = torch.cuda.max_memory_allocated(device) / 2**20
                    state['peak_vram_mib'] = max(state['peak_vram_mib'] or 0, peak)
                state['training_seconds'] += time.perf_counter() - started
                state['step'] += 1
                state['micro_step'] += config.gradient_accumulation_steps
                event = {'step': state['step'], 'loss': nll_sum / total_tokens,
                         'answer_tokens': total_tokens, 'learning_rate': lr_used}
                if state['step'] % config.eval_every_steps == 0 or state['step'] == config.max_steps:
                    with preserve_training_state(model), autocast(config, device):
                        metrics = validation_loss(model, make_batches(validation, config.eval_batch_size,
                                                                      config.pad_token_id))
                    event.update(eval_loss=metrics['validation_loss'], eval_answer_tokens=metrics['answer_tokens'])
                state['history'].append(event)
                validation_text = f" validation_loss={event['eval_loss']:.5f}" if 'eval_loss' in event else ''
                print(f"{run_id}: step={state['step']}/{config.max_steps} train_loss={event['loss']:.5f}{validation_text}", flush=True)
                pause = stop_after_steps is not None and state['step'] >= stop_after_steps
                if state['step'] % config.save_every_steps == 0 or state['step'] == config.max_steps or pause:
                    checkpoint = checkpoint_save(folder, model, tokenizer, optimizer, scheduler, scaler, state)
                if pause and state['step'] < config.max_steps:
                    break
            metadata.update(status='trained' if state['step'] == config.max_steps else 'interrupted',
                optimizer_steps=state['step'], training_seconds=state['training_seconds'],
                peak_vram_mib=state['peak_vram_mib'], checkpoint_path=str(checkpoint / 'adapter'),
                tokenizer_path=str(checkpoint / 'tokenizer'),
                training_log_path=str(folder / 'trainer_state.json'))
            atomic_json(folder / 'run.json', metadata)
            return metadata
        except BaseException as exc:
            # Never commit partial gradients/half an optimizer update. Resume the last complete checkpoint.
            metadata.update(status='interrupted' if isinstance(exc, KeyboardInterrupt) else 'error',
                            error=f'{type(exc).__name__}: {exc}',
                            last_checkpoint=str(checkpoint))
            try:
                atomic_json(folder / 'run.json', metadata)
            except OSError as write_error:
                exc.add_note(f"Не удалось записать статус на диск: {write_error}")
            raise
        finally:
            del model, base, optimizer, scheduler, scaler, params
            gc.collect()
            if device.type == 'cuda':
                torch.cuda.empty_cache()


def evaluate_run(run_id, *, config, train_path, validation_path, test_path, root,
                 model_factory=None):
    """Evaluate the saved control adapter and record its actual scaling with the metrics."""
    import torch
    from transformers import AutoTokenizer
    from peft import PeftModel
    from participant4_evaluation import evaluate_checkpoint
    config.validate()
    if config.phase != 'main' or not config.protocol_frozen:
        raise ValueError("Test запрещён для пилота/незамороженного протокола")
    match = re.fullmatch(r'seed(\d+)_r(2|4|8|16|32)', run_id)
    if match is None:
        raise ValueError("Некорректный run_id основной серии")
    seed, rank = map(int, match.groups())
    if seed not in config.planned_seeds or run_id != f'seed{seed}_r{rank}':
        raise ValueError("Запуск отсутствует в плане контрольной серии")
    scaling = config.scaling_for(rank)
    root = Path(root).resolve()
    folder = root / 'runs' / run_id
    with run_lock(folder):
        metadata = relocate_run_metadata(read_json(folder / 'run.json'), root)
        if digest(metadata['config']) != digest(config.as_dict()) or metadata['engine_hash'] != engine_hash():
            raise ValueError("Конфиг/код оценки отличается от обучения")
        if (metadata.get('run_id'), metadata.get('seed'), metadata.get('rank')) != (run_id, seed, rank):
            raise ValueError("Метаданные относятся к другой паре seed/rank")
        if any(metadata.get(key) != value for key, value in scaling.items()):
            raise ValueError("Масштабирование в run.json расходится с протоколом")
        if metadata['status'] not in ('trained', 'completed') or metadata.get('optimizer_steps') != config.max_steps:
            raise ValueError("Обучение ещё не завершено")
        verify_checkpoint(Path(metadata['checkpoint_path']).parent)
        verify_adapter_scaling(metadata['checkpoint_path'], config, rank)
        output = root / 'evaluation_outputs' / f'{run_id}.json'
        if output.exists():
            report = read_json(output)
            if report.get('training_identity') != metadata['identity']:
                raise ValueError("Существующий JSON принадлежит другому запуску")
            if any(report.get(key) != value for key, value in scaling.items()):
                raise ValueError("Масштабирование в существующем JSON оценки расходится с протоколом")
            metadata['status'] = 'completed'
            metadata['evaluation_path'] = str(output)
            atomic_json(folder / 'run.json', metadata)
            return report
        train = load_records(train_path, config.train_sha256, config)
        validation = load_records(validation_path, config.validation_sha256, config)
        test = load_records(test_path, config.test_sha256, config, supervised=False)
        check_disjoint(train, validation, test)
        tokenizer = AutoTokenizer.from_pretrained(metadata['tokenizer_path'], local_files_only=True)
        validate_tokens(validation + test, tokenizer, config)
        device = choose_device(config)
        environment = runtime_info(device)
        trained_env = {k: metadata[k] for k in environment}
        if environment != trained_env:
            raise ValueError("Оценку нужно выполнить в том же окружении/GPU, что обучение")
        generation = {'max_new_tokens': config.max_new_tokens, 'batch_size': config.eval_batch_size,
                      'eos_token_id': config.eos_token_id}
        batches = lambda: make_batches(validation, config.eval_batch_size, config.pad_token_id)
        def score(adapter_path=None):
            # The baseline is released BEFORE loading a fresh adapted model.
            seed_everything(metadata['seed'], config.deterministic)
            base = (model_factory or load_base_model)(config, device)
            model = PeftModel.from_pretrained(base, adapter_path) if adapter_path else base
            try:
                with autocast(config, device):
                    return evaluate_checkpoint(model, tokenizer, batches, test, config.labels, **generation)
            finally:
                del model, base
                gc.collect()
                if device.type == 'cuda':
                    torch.cuda.empty_cache()
        baseline = score()
        adapted = score(metadata['checkpoint_path'])
        report = {'run_id': run_id, 'protocol_id': config.protocol_id, 'phase': config.phase,
            'rank': rank, 'seed': seed, **scaling,
            'primary_metric': config.primary_metric, 'base_model': config.model_id,
            'base_revision': config.model_revision, 'adapter_path': metadata['checkpoint_path'],
            'labels': list(config.labels), 'generation': generation, 'baseline': baseline,
            'adapted': adapted, 'training_identity': metadata['identity'], 'environment': environment}
        atomic_json(output, report)
        metadata.update(status='completed', evaluation_path=str(output))
        atomic_json(folder / 'run.json', metadata)
        return report


def sync_journal(root, config):
    """Write one row per planned control pair after all participants finish."""
    config.validate()
    root = Path(root).resolve()
    rows = []
    fields = ['run_id', 'participant', 'seed', 'rank', 'phase', 'status', 'protocol_id',
              'code_version', 'base_revision', 'dataset_version', 'gpu', 'library_versions',
              'scaling_mode', 'alpha', 'lora_scale', 'learning_rate', 'optimizer_steps',
              'training_seconds', 'peak_vram_mib',
              'trainable_params', 'trainable_fraction', 'validation_loss', 'answer_tokens',
              'test_accuracy', 'test_macro_f1', 'test_invalid_rate', 'test_n', 'checkpoint_path',
              'training_log_path', 'evaluation_path', 'notes']
    expected_config = digest(config.as_dict())
    for seed, rank in product(config.planned_seeds, RANKS):
        run_id = f'seed{seed}_r{rank}'
        path = root / 'runs' / run_id / 'run.json'
        if (path.parent / '.run.lock').exists():
            raise RuntimeError(f"{run_id}: дождитесь окончания записи")
        m = relocate_run_metadata(read_json(path), root)
        c = m['config']
        if ((m.get('run_id'), m.get('seed'), m.get('rank')) != (run_id, seed, rank)
                or digest(c) != expected_config or m.get('status') != 'completed'
                or m.get('optimizer_steps') != config.max_steps):
            raise ValueError(f"{run_id}: запуск не завершён или расходится с контрольным протоколом")
        scaling = config.scaling_for(rank)
        if any(m.get(key) != value for key, value in scaling.items()):
            raise ValueError(f"{run_id}: неверное масштабирование в run.json")
        row = {key: m.get(key, '') for key in fields}
        row.update(participant=config.planned_seeds.index(seed) + 1,
                   protocol_id=c['protocol_id'], code_version=c['code_version'],
                   base_revision=c['model_revision'], dataset_version=c['dataset_version'],
                   learning_rate=c['learning_rate'], notes=m.get('error', ''))
        report = read_json(m['evaluation_path'])
        if (report.get('training_identity') != m['identity']
                or any(report.get(key) != value for key, value in scaling.items())):
            raise ValueError(f"{run_id}: JSON оценки расходится с метаданными запуска")
        validation = report['adapted']['validation']
        metrics = report['adapted']['test']['metrics']
        row.update(validation_loss=validation['validation_loss'], answer_tokens=validation['answer_tokens'],
                   test_accuracy=metrics['accuracy'], test_macro_f1=metrics['macro_f1'],
                   test_invalid_rate=metrics['invalid_rate'], test_n=metrics['n'])
        # CPU is a missing VRAM measurement, not a measured zero.
        if row['peak_vram_mib'] is None:
            row['peak_vram_mib'] = ''
        # Relative CSV paths let the analyst mount the shared folder under another name.
        for field in ('checkpoint_path', 'training_log_path', 'evaluation_path'):
            value = row.get(field)
            if value and Path(value).is_absolute() and Path(value).is_relative_to(root):
                row[field] = str(Path(value).relative_to(root)).replace('\\', '/')
        rows.append(row)
    path = root / 'LoRA_run_journal.csv'
    temp = path.with_name(path.name + '.tmp-' + uuid.uuid4().hex)
    try:
        with temp.open('w', encoding='utf-8-sig', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)
    return path
