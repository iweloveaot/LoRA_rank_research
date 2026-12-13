"""Evaluation functions copied verbatim from participant 4's notebook.
Only imports/function definitions are exported; no journal, tests or project cells run.
Source file SHA256: 08fa406516a2ed03919f0b158fed08b71d0a25402c9f8e3c836ffc67436ad453
"""
import math
import torch
import torch.nn.functional as F

def label_map(labels):
    labels = list(labels)
    if not labels or any(not isinstance(x, str) or not x.strip() for x in labels):
        raise ValueError("Нужен непустой список непустых строковых меток")
    mapping = {x.strip().casefold(): x for x in labels}
    if len(mapping) != len(labels):
        raise ValueError("Метки совпадают после нормализации")
    return mapping


def extract_label(response, labels):
    mapping = label_map(labels)
    return mapping.get(response.strip().casefold()) if isinstance(response, str) else None


def classification_metrics(gold, responses, labels):
    mapping = label_map(labels)
    classes = list(mapping.values())
    gold, responses = list(gold), list(responses)
    if not gold or len(gold) != len(responses):
        raise ValueError("Требуются непустые списки одинаковой длины")
    counts = {label: dict.fromkeys([*classes, None], 0) for label in classes}
    predictions = []
    for target, response in zip(gold, responses):
        if target not in counts:
            raise ValueError(f"Неизвестная эталонная метка {target!r}")
        predicted = mapping.get(response.strip().casefold()) if isinstance(response, str) else None
        counts[target][predicted] += 1
        predictions.append(predicted)

    per_class = {}
    for label in classes:
        tp = counts[label][label]
        support = sum(counts[label].values())
        predicted_count = sum(row[label] for row in counts.values())
        denominator = support + predicted_count
        per_class[label] = {"support": support, "f1": 2 * tp / denominator if denominator else 0.0}
    invalid_count = predictions.count(None)
    return {
        "n": len(gold),
        "accuracy": sum(counts[label][label] for label in classes) / len(gold),
        "macro_f1": sum(row["f1"] for row in per_class.values()) / len(classes),
        "invalid_count": invalid_count,
        "invalid_rate": invalid_count / len(gold),
        "per_class": per_class,
    }, predictions

def validate_loss_batch(input_ids, attention_mask, labels):
    if input_ids.ndim != 2 or labels.shape != input_ids.shape or attention_mask.shape != input_ids.shape:
        raise ValueError("input_ids, attention_mask и labels должны иметь форму [B, T]")
    if not input_ids.shape[0] or input_ids.shape[1] < 2:
        raise ValueError("Нужен непустой батч с последовательностями длиной хотя бы два токена")
    if not ((attention_mask == 0) | (attention_mask == 1)).all():
        raise ValueError("attention_mask должна быть бинарной")
    active = labels.ne(-100)
    if active[:, 0].any() or (active & attention_mask.eq(0)).any():
        raise ValueError("Первый токен и padding должны быть исключены из loss")
    if (active[:, 1:] & attention_mask[:, :-1].eq(0)).any():
        raise ValueError("Перед первым токеном ответа нужен видимый контекст")
    if not active.any(dim=1).all() or not torch.equal(labels[active], input_ids[active]):
        raise ValueError("В каждой строке нужны размеченные токены ответа из input_ids")
    return active[:, 1:]


@torch.inference_mode()
def validation_loss(model, batches):
    model.eval()
    device = model.get_input_embeddings().weight.device
    nll_sums = []
    total_tokens = 0
    for batch in batches:
        input_ids, attention_mask, labels = (
            batch[key].to(device) for key in ("input_ids", "attention_mask", "labels")
        )
        active = validate_loss_batch(input_ids, attention_mask, labels)
        logits = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits
        # Сначала выбираются логиты для токенов ответа, затем они переводятся в FP32.
        selected_logits = logits[:, :-1, :][active].float()
        targets = labels[:, 1:][active].long()
        nll = F.cross_entropy(selected_logits, targets, reduction="none")
        nll_sums.append(nll.sum(dtype=torch.float64).item())
        total_tokens += targets.numel()
    if not total_tokens:
        raise ValueError("Validation не содержит токенов ответа")
    total_nll = math.fsum(nll_sums)
    if not math.isfinite(total_nll):
        raise ValueError("Получен неконечный validation loss")
    return {"validation_loss": total_nll / total_tokens, "answer_tokens": total_tokens, "nll_sum": total_nll}

@torch.inference_mode()
def evaluate(model, tokenizer, examples, labels, *, max_new_tokens, batch_size, eos_token_id):
    classes = label_map(labels)
    rows = list(examples)
    if not rows or any(row["label"] not in classes.values() for row in rows):
        raise ValueError("Нужны примеры с каноническими эталонными метками")
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("ID примеров должны быть уникальны")
    if not isinstance(max_new_tokens, int) or max_new_tokens < 1 or batch_size < 1:
        raise ValueError("max_new_tokens и batch_size должны быть положительными")
    if eos_token_id is None:
        raise ValueError("Нужно указать согласованный EOS")
    pad = tokenizer.pad_token_id
    if pad is None:
        pad = eos_token_id if isinstance(eos_token_id, int) else eos_token_id[0]
    model.eval()
    device = model.get_input_embeddings().weight.device
    responses = []
    # Конфиг генерации задаётся отдельно, чтобы настройки декодирования совпадали у baseline и адаптеров.
    from transformers import GenerationConfig

    config = GenerationConfig(
        do_sample=False, num_beams=1, max_new_tokens=max_new_tokens,
        pad_token_id=pad, eos_token_id=eos_token_id,
    )
    for start in range(0, len(rows), batch_size):
        prompts = [list(row["prompt_input_ids"]) for row in rows[start:start + batch_size]]
        if any(not prompt for prompt in prompts):
            raise ValueError("Пустой prompt после подготовки")
        width = max(map(len, prompts))
        input_ids = torch.tensor(
            [[pad] * (width - len(p)) + p for p in prompts], device=device
        )
        attention = torch.tensor(
            [[0] * (width - len(p)) + [1] * len(p) for p in prompts], device=device
        )
        sequences = model.generate(
            input_ids=input_ids, attention_mask=attention, generation_config=config
        )
        responses.extend(tokenizer.batch_decode(sequences[:, width:].cpu(), skip_special_tokens=True))
    metrics, predictions = classification_metrics([row["label"] for row in rows], responses, labels)
    details = [
        {"id": row["id"], "gold": row["label"], "response": response,
         "prediction": prediction, "correct": prediction == row["label"]}
        for row, response, prediction in zip(rows, responses, predictions)
    ]
    return {"metrics": metrics, "predictions": details}


def evaluate_checkpoint(model, tokenizer, make_validation_batches, test_examples, labels, **generation):
    return {
        "validation": validation_loss(model, make_validation_batches()),
        "test": evaluate(model, tokenizer, test_examples, labels, **generation),
    }


def evaluate_baseline(load_base_model, tokenizer, make_validation_batches, test_examples, labels, **generation):
    return evaluate_checkpoint(
        load_base_model(), tokenizer, make_validation_batches, test_examples, labels, **generation
    )
