"""LoRA rank analysis from saved results, with SVG and PNG plots."""
import csv
import json
import math
import statistics as stats
import subprocess
from collections import Counter, defaultdict
from pathlib import Path
from html import escape
from shutil import which

RANKS = (2, 4, 8, 16, 32)
METRICS = ('validation_loss', 'test_accuracy', 'test_macro_f1', 'test_invalid_rate',
           'trainable_params', 'trainable_fraction', 'training_seconds', 'peak_vram_mib')
IDENTITY = ('protocol_id', 'code_version', 'base_revision', 'dataset_version',
            'library_versions', 'alpha', 'learning_rate', 'optimizer_steps')
CONTROL_PROTOCOL = 'agnews-smollm2-control-scale2-v1'
COMPLETE = {'завершён', 'завершен', 'completed', 'complete', 'finished'}

def number(value):
    if value is None or str(value).strip() == '':
        return None
    result = float(value)
    if not math.isfinite(result):
        raise ValueError('Нечисловое/бесконечное значение: ' + str(value))
    return result

def write_csv(path, rows, fields=None):
    rows = list(rows)
    fields = fields or list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

def read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def load_results(journal_path, evaluation_dir):
    rows = read_csv(journal_path)
    issues, reports = [], {}
    report_paths = sorted(Path(evaluation_dir).glob('*.json')) if evaluation_dir is not None else []
    for path in report_paths:
        report = read_json(path)
        run_id = report.get('run_id')
        if not run_id:
            issues.append(f'{path.name}: нет run_id; файл не подключён')
            continue
        if run_id in reports:
            raise ValueError(f'Несколько JSON для {run_id}; выберите один запуск явно')
        reports[run_id] = report
    seen = set()
    baselines, predictions = [], []
    for row in rows:
        run_id = row.get('run_id', '')
        if not run_id or run_id in seen:
            raise ValueError('Пустой или повторный run_id: ' + run_id)
        seen.add(run_id)
        row['rank'], row['seed'] = int(row['rank']), int(row['seed'])
        if row['rank'] not in RANKS:
            raise ValueError('Неожиданный rank: ' + str(row['rank']))
        for key in METRICS + ('answer_tokens', 'test_n'):
            row[key] = number(row.get(key))
        report = reports.get(run_id)
        if report is None:
            continue
        row['_report_path'] = str(Path(evaluation_dir) / (run_id + '.json'))
        row['_labels'] = json.dumps(report.get('labels'), ensure_ascii=False)
        row['_generation'] = json.dumps(report.get('generation'), sort_keys=True)
        row['_base_model'] = report.get('base_model')
        row['_primary_metric'] = report.get('primary_metric')
        for key in ('protocol_id', 'base_revision'):
            if row.get(key) and report.get(key) and str(row[key]) != str(report[key]):
                raise ValueError(f'{run_id}: {key} различается в журнале и JSON')
            row[key] = row.get(key) or report.get(key)
        adapted = report.get('adapted', {})
        validation = adapted.get('validation', {})
        test = adapted.get('test', {})
        metrics = test.get('metrics', {})
        predictions_for_run = test.get('predictions', [])
        if predictions_for_run:
            ids = [p['id'] for p in predictions_for_run]
            if len(set(ids)) != len(ids):
                raise ValueError(f'{run_id}: повторные ID в предсказаниях')
            if metrics.get('n') != len(predictions_for_run):
                raise ValueError(f'{run_id}: число предсказаний не совпадает с test_n')
            for p in predictions_for_run:
                if p.get('correct') != (p.get('prediction') == p['gold']):
                    raise ValueError(f'{run_id}: неверный флаг correct')
            row['_test_ids'] = json.dumps(sorted(map(str, ids)))
        incoming = {'validation_loss': validation.get('validation_loss'),
                    'answer_tokens': validation.get('answer_tokens'),
                    'test_n': metrics.get('n')}
        incoming.update({'test_' + k: metrics.get(k) for k in ('accuracy', 'macro_f1', 'invalid_rate')})
        for key, value in incoming.items():
            value = number(value)
            if value is None:
                continue
            if row.get(key) is not None and not math.isclose(row[key], value, rel_tol=1e-7, abs_tol=1e-9):
                raise ValueError(f'{run_id}: {key} различается в журнале и JSON')
            row[key] = value
        for p in test.get('predictions', []):
            predictions.append(dict(p, run_id=run_id, rank=row['rank'], seed=row['seed']))
        base = report.get('baseline', {})
        if base:
            b = {'source_run_id': run_id, 'validation_loss': base.get('validation', {}).get('validation_loss')}
            b.update({'test_' + k: base.get('test', {}).get('metrics', {}).get(k)
                      for k in ('accuracy', 'macro_f1', 'invalid_rate')})
            baselines.append(b)
    for run_id in reports.keys() - seen:
        issues.append(f'{run_id}: JSON отсутствует в журнале; не включён в анализ')
    return rows, baselines, predictions, issues

def audit(rows, seeds, primary_metric, protocol_id):
    issues, eligible = [], []
    skipped = defaultdict(list)
    if primary_metric not in ('accuracy', 'macro_f1'):
        raise ValueError('Основная метрика: accuracy или macro_f1')
    if not protocol_id:
        issues.append('Не указан согласованный protocol_id')
    seeds = tuple(seeds)
    if len(seeds) < 3 or len(set(seeds)) != len(seeds):
        raise ValueError('Нужно минимум три различных согласованных seed')
    for row in rows:
        rid = row['run_id']
        pair = row['seed'], row['rank']
        status, phase = row.get('status'), row.get('phase')
        reasons = []
        if str(status or '').strip().lower() not in COMPLETE:
            reasons.append(f'status={status!r} не считается завершённым')
        if str(phase or '').strip().lower() not in ('main', ''):
            reasons.append(f'phase={phase!r} вне основной серии')
        if reasons:
            skipped[pair].append(f'{rid}: ' + ', '.join(reasons))
            continue
        if row['seed'] not in seeds:
            issues.append(f'{rid}: seed вне согласованной основной серии; исключён')
            continue
        eligible.append(row)
        for k in IDENTITY:
            if row.get(k) in ('', None):
                issues.append(f'{rid}: не заполнено {k}')
        if protocol_id and row.get('protocol_id') != protocol_id:
            issues.append(f'{rid}: protocol_id не совпадает с согласованным')
        if row.get('_primary_metric') not in (None, primary_metric):
            issues.append(f'{rid}: основная метрика JSON не совпадает с выбранной')
        for k in ('validation_loss', 'test_' + primary_metric, 'test_invalid_rate', 'test_n', 'answer_tokens'):
            if row.get(k) is None:
                issues.append(f'{rid}: отсутствует {k}')
        for k in ('test_accuracy', 'test_macro_f1', 'test_invalid_rate', 'trainable_fraction'):
            v = row.get(k)
            if v is not None and not 0 <= v <= 1:
                issues.append(f'{rid}: {k} должен лежать в [0, 1]')
        for k in ('validation_loss', 'trainable_params', 'training_seconds', 'peak_vram_mib'):
            if row.get(k) is not None and row[k] < 0:
                issues.append(f'{rid}: отрицательное {k}')
        for k in ('test_n', 'answer_tokens', 'optimizer_steps'):
            v = number(row.get(k))
            if v is not None and (v <= 0 or not v.is_integer()):
                issues.append(f'{rid}: {k} должен быть положительным целым')
    pairs = Counter((r['seed'], r['rank']) for r in eligible)
    for seed in seeds:
        for rank in RANKS:
            n = pairs[seed, rank]
            if n != 1:
                message = f'seed={seed}, rank={rank}: завершённых запусков {n}, требуется 1'
                if n == 0:
                    reasons = skipped[seed, rank]
                    message += '. ' + ('; '.join(reasons) if reasons else 'В прочитанном CSV нет строки для этой пары')
                issues.append(message)
    identity = IDENTITY
    if protocol_id == CONTROL_PROTOCOL:
        identity = tuple(key for key in identity if key != 'alpha')
        for row in eligible:
            rank = row['rank']
            try:
                valid = (row.get('scaling_mode') == 'fixed_scale'
                         and number(row.get('lora_scale')) == 2
                         and number(row.get('alpha')) == 2 * rank)
            except ValueError:
                valid = False
            if not valid:
                issues.append(f"{row['run_id']}: ожидаются fixed_scale, lora_scale=2 и alpha=2*rank")
    for k in identity + ('test_n', 'answer_tokens', '_labels', '_generation', '_base_model', '_test_ids'):
        values = {str(r[k]) for r in eligible if r.get(k) not in ('', None)}
        if len(values) > 1:
            issues.append(f'Между запусками различается {k}: {sorted(values)}')
    for seed in seeds:
        gpus = {r.get('gpu') for r in eligible if r['seed'] == seed}
        if not gpus or None in gpus or '' in gpus:
            issues.append(f'seed={seed}: не указан GPU')
        elif len(gpus) > 1:
            issues.append(f'seed={seed}: использованы разные GPU: {sorted(gpus)}')
    return eligible, issues

def summarize(rows):
    result = []
    for rank in RANKS:
        group = [r for r in rows if r['rank'] == rank]
        row = {'rank': rank, 'n_runs': len(group), 'seeds': ','.join(str(r['seed']) for r in group)}
        for metric in METRICS:
            values = [r[metric] for r in group if r.get(metric) is not None]
            row[metric + '_n'] = len(values)
            row[metric + '_mean'] = stats.mean(values) if values else None
            row[metric + '_std'] = stats.stdev(values) if len(values) >= 2 else None
        result.append(row)
    return result

def paired_differences(rows, metric):
    result = []
    for low, high in zip(RANKS, RANKS[1:]):
        a = {r['seed']: r[metric] for r in rows if r['rank'] == low and r.get(metric) is not None}
        b = {r['seed']: r[metric] for r in rows if r['rank'] == high and r.get(metric) is not None}
        seeds = sorted(a.keys() & b.keys())
        diffs = [b[s] - a[s] for s in seeds]
        result.append({'rank_from': low, 'rank_to': high, 'metric': metric,
                       'n_pairs': len(diffs), 'seeds': ','.join(map(str, seeds)),
                       'mean_delta': stats.mean(diffs) if diffs else None,
                       'std_delta': stats.stdev(diffs) if len(diffs) >= 2 else None})
    return result

def parameter_check(rows, coefficient):
    result = []
    for row in rows:
        actual = row.get('trainable_params')
        expected = coefficient * row['rank'] if coefficient is not None else None
        result.append({'run_id': row['run_id'], 'rank': row['rank'], 'actual': actual,
                       'expected': expected, 'difference': actual - expected if actual is not None and expected is not None else None,
                       'status': 'не проверено' if actual is None or expected is None else ('OK' if actual == expected else 'НЕ СОВПАДАЕТ')})
    return result

def load_curves(rows, root):
    curves, issues = [], []
    for row in rows:
        value = row.get('training_log_path')
        if not value:
            issues.append(row['run_id'] + ': путь к логам не указан')
            continue
        path = Path(value)
        if not path.is_absolute():
            path = Path(root) / path
        if not path.exists():
            issues.append(row['run_id'] + ': лог недоступен: ' + str(path))
            continue
        if path.suffix.lower() == '.csv':
            with path.open(encoding='utf-8-sig', newline='') as f:
                history = list(csv.DictReader(f))
        else:
            data = read_json(path)
            history = data.get('log_history', []) if isinstance(data, dict) else data
        for entry in history:
            step = number(entry.get('step'))
            if step is None:
                continue
            for field in ('loss', 'eval_loss'):
                v = number(entry.get(field))
                if v is not None:
                    curves.append({'run_id': row['run_id'], 'rank': row['rank'], 'seed': row['seed'],
                                   'step': step, 'kind': field, 'value': v})
    return curves, issues

COLORS = ('#0072B2', '#D55E00', '#009E73', '#CC79A7', '#E69F00')
LINE_DASHES = ('', '8 4', '2 3', '8 3 2 3', '12 5')

def save_png(svg_path):
    svg_path = Path(svg_path)
    png_path = svg_path.with_suffix('.png')
    if renderer := which('rsvg-convert'):
        subprocess.run([renderer, '--zoom', '2', '--output', str(png_path), str(svg_path)], check=True)
    else:
        from cairosvg import svg2png
        svg2png(url=str(svg_path), write_to=str(png_path), scale=2)


def linear_ticks(low, high):
    approximate_step = (high - low) / 5
    order = 10 ** math.floor(math.log10(approximate_step))
    step = next(m * order for m in (1, 2, 2.5, 5, 10) if m * order >= approximate_step)
    return [i * step for i in range(math.ceil(low / step), math.floor(high / step) + 1)]


def svg_plot(path, title, xlabel, ylabel, groups, log_x=False, baseline=None, demo=False,
             xticks=None, caption=(), show_legend=True, tick_format=lambda v: f'{v:g}'):
    """Draw one vector plot and save its raster equivalent."""
    all_points = [p for g in groups for p in g['points']]
    all_points += [(x, y + d) for g in groups for x, y, d in g.get('errors', [])]
    all_points += [(x, y - d) for g in groups for x, y, d in g.get('errors', [])]
    all_points += [(x, y) for g in groups for x, y, _ in g.get('means', [])]
    if not all_points:
        return False
    transform = math.log2 if log_x else lambda x: x
    xs, ys = zip(*all_points)
    limit_x = xs + tuple(xticks or ())
    if log_x and min(xs) <= 0:
        raise ValueError('Логарифмическая ось требует x > 0')
    xmin, xmax = min(map(transform, limit_x)), max(map(transform, limit_x))
    ymin, ymax = min(ys), max(ys)
    if baseline is not None:
        ymin, ymax = min(ymin, baseline), max(ymax, baseline)
    dx, dy = xmax - xmin or 1, ymax - ymin or max(abs(ymin) * .1, .01)
    xmin, xmax = xmin - dx * .05, xmax + dx * .05
    ymin, ymax = ymin - dy * .12, ymax + dy * .12
    right = 800 if show_legend else 885
    X = lambda x: 100 + (transform(x) - xmin) / (xmax - xmin) * (right - 100)
    Y = lambda y: 480 - (y - ymin) / (ymax - ymin) * 380
    height = max(590, 120 + 19 * (len(groups) + (baseline is not None))) if show_legend else 590
    width = max(1100, 875 + 8 * max((len(str(g['label'])) for g in groups), default=0)) if show_legend else 965
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
             f'<rect width="{width}" height="{height}" fill="white"/>',
             '<g font-family="DejaVu Sans, Arial, sans-serif" font-size="14" fill="#17212b">']
    def label(x, y, text, anchor='start', size=13):
        parts.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}">{escape(str(text))}</text>')
    label(100, 30, ('ДЕМОНСТРАЦИЯ · ' if demo else '') + title, size=20)
    for i, line in enumerate(caption):
        label(100, 560 + 17 * i, line)
    for v in linear_ticks(ymin, ymax):
        y = Y(v)
        parts.append(f'<line x1="100" y1="{y}" x2="{right}" y2="{y}" stroke="#e4e8eb"/>')
        label(90, y + 4, f'{v:.5g}', 'end')
    ticks = xticks
    if ticks is None:
        ticks = sorted(set(xs)) if len(set(xs)) <= 10 else [min(xs) + (max(xs)-min(xs))*i/5 for i in range(6)]
    for v in ticks:
        label(X(v), 502, tick_format(v), 'middle')
    parts.append(f'<path d="M100 100V480H{right}" fill="none" stroke="#35424e"/>')
    label((100 + right) / 2, 530, xlabel, 'middle')
    label(100, 80, ylabel)
    if show_legend:
        label(825, 80, 'Легенда', size=14)
    if baseline is not None:
        parts.append(f'<line x1="100" y1="{Y(baseline)}" x2="{right}" y2="{Y(baseline)}" stroke="#333" stroke-dasharray="7 5"/>')
    for idx, group in enumerate(groups):
        color = group.get('color', COLORS[idx % len(COLORS)])
        points = sorted(group['points'])
        dash = group.get('dash', '')
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ''
        if group.get('line'):
            coords = ' '.join(f'{X(x)},{Y(y)}' for x,y in points)
            parts.append(f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="1.5" opacity=".7"{dash_attr}/>')
        for x,y,d in group.get('errors', []):
            parts.append(f'<path class="sd-bar" d="M{X(x)} {Y(y-d)}V{Y(y+d)} M{X(x)-5} {Y(y-d)}H{X(x)+5} M{X(x)-5} {Y(y+d)}H{X(x)+5}" stroke="{color}" stroke-width="1.7" opacity=".8"/>')
        if group.get('markers', True):
            ids = group.get('point_ids', {})
            for x,y in points:
                details = f'<title>{escape(ids[(x, y)])}</title>' if (x, y) in ids else ''
                parts.append(f'<circle cx="{X(x)}" cy="{Y(y)}" r="4" fill="{color}" stroke="white" stroke-width=".8">{details}</circle>')
        for x,y,annotation in group.get('means', []):
            parts.append(f'<rect class="mean" x="{X(x)-5.5}" y="{Y(y)-5.5}" width="11" height="11" fill="none" stroke="#17212b" stroke-width="1.8"/>')
            if annotation:
                label(X(x) + 10, Y(y) - 8, annotation)
        if not show_legend:
            continue
        legend_y = 100 + idx * 19
        if group.get('line'):
            parts.append(f'<line x1="825" y1="{legend_y}" x2="855" y2="{legend_y}" stroke="{color}" stroke-width="2"{dash_attr}/>')
        if group.get('markers', True):
            parts.append(f'<circle cx="840" cy="{legend_y}" r="3.4" fill="{color}"/>')
        label(865, legend_y + 4, group['label'])
    if baseline is not None and show_legend:
        legend_y = 100 + len(groups) * 19
        parts.append(f'<line x1="825" y1="{legend_y}" x2="855" y2="{legend_y}" stroke="#333" stroke-width="2" stroke-dasharray="7 5"/>')
        label(865, legend_y + 4, f'Baseline: {baseline:.5g}')
    parts.append('</g></svg>')
    Path(path).write_text('\n'.join(parts), encoding='utf-8')
    save_png(path)
    return True

def rank_metric_groups(rows, summary, metric, scale):
    groups = []
    for i, rank in enumerate(RANKS):
        values = defaultdict(list)
        for row in sorted(rows, key=lambda row: row['seed']):
            if row['rank'] == rank and row.get(metric) is not None:
                values[row[metric] * scale].append(row['run_id'])
        points = {}
        for value, ids in values.items():
            shift = min(.085, .34 / len(ids))
            for idx, run_id in enumerate(ids):
                # Jitter in log₂ coordinates keeps tied runs distinct at every rank.
                x = rank * 2 ** (shift * (idx - (len(ids) - 1) / 2))
                points[x, value] = run_id
        mean, sd = summary[rank][metric + '_mean'], summary[rank][metric + '_std']
        groups.append({'label': f'r={rank}, n={len(points)}', 'color': COLORS[i],
                       'points': list(points), 'point_ids': points,
                       'means': [(rank, mean * scale, '')] if mean is not None else [],
                       'errors': [(rank, mean * scale, sd * scale)] if sd is not None else []})
    return groups


def make_plots(rows, summary, baselines, curves, out, primary, coefficient, demo=False):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    summary = {row['rank']: row for row in summary}
    rank_label = 'Ранг LoRA (шкала log₂)'
    seed_caption = 'Точки — отдельные запуски по seed, квадраты — среднее.'
    sd_caption = 'Отрезки — ±1 выборочное стандартное отклонение по seed.'
    metrics = {
        'test_accuracy': ('Точность на тесте по рангам LoRA', 'Точность на тесте, %', 100),
        'validation_loss': ('Validation loss финального чекпойнта', 'Validation loss', 1),
        'test_invalid_rate': ('Доля невалидных ответов по рангам LoRA', 'Доля невалидных ответов', 1),
    }
    if primary == 'macro_f1':
        metrics['test_macro_f1'] = ('Macro-F1 на тесте по рангам LoRA', 'Macro-F1', 1)
    for metric, (title, ylabel, scale) in metrics.items():
        groups = rank_metric_groups(rows, summary, metric, scale)
        baseline = None
        include_baseline = metric in ('test_invalid_rate', 'test_macro_f1')
        if include_baseline:
            bs = {number(b[metric]) for b in baselines if b.get(metric) is not None}
            baseline = next(iter(bs)) if len(bs) == 1 else None
        limits_caption = ' Ось Y приближена.' if metric == 'test_accuracy' else ''
        svg_plot(out / (metric + '.svg'), title, rank_label, ylabel, groups, log_x=True,
                 baseline=baseline, demo=demo, xticks=RANKS, show_legend=include_baseline,
                 caption=(seed_caption, sd_caption + limits_caption))
    groups = [{'label': 'Факт', 'points': [(r['rank'], r['trainable_params']) for r in rows if r.get('trainable_params') is not None]}]
    if coefficient is not None:
        groups.append({'label': 'Формула', 'points': [(r, coefficient*r) for r in RANKS], 'line': True})
    svg_plot(out / 'parameters.svg', 'Обучаемые параметры', rank_label, 'Параметры',
             groups, log_x=True, demo=demo, xticks=RANKS)
    groups, parameter_counts, issues = [], [], []
    for i, rank in enumerate(RANKS):
        s = summary[rank]
        if s['test_accuracy_mean'] is None:
            continue
        counts = {r.get('trainable_params') for r in rows
                  if r['rank'] == rank and r.get('test_accuracy') is not None}
        if len(counts) != 1 or None in counts or min(counts) <= 0:
            issues.append(f'rank={rank}: для точности по параметрам нужно одно фактическое число параметров на всех seed')
            continue
        count = counts.pop()
        mean, sd = s['test_accuracy_mean'] * 100, s['test_accuracy_std']
        groups.append({'label': f'r={rank}', 'color': COLORS[i], 'points': [],
                       'means': [(count, mean, f'r = {rank}')],
                       'errors': [(count, mean, sd * 100)] if sd is not None else []})
        parameter_counts.append(count)
    svg_plot(out / 'quality_vs_parameters.svg', 'Точность и число обучаемых параметров',
             'Число обучаемых параметров (логарифмическая шкала)', 'Точность на тесте, %',
             groups, log_x=True, demo=demo, xticks=sorted(set(parameter_counts)),
             caption=('Квадраты — средняя точность по seed.', sd_caption), show_legend=False,
             tick_format=lambda v: f'{v:,.0f}'.replace(',', '\u00a0'))
    for metric, title, ylabel in (
        ('training_seconds', 'Время обучения по рангам LoRA', 'Время обучения, с'),
        ('peak_vram_mib', 'Пиковая видеопамять по рангам LoRA', 'Пиковая VRAM, МиБ'),
    ):
        groups = []
        for seed in sorted({r['seed'] for r in rows}):
            subset = [r for r in rows if r['seed'] == seed]
            gpus = ', '.join(sorted({r.get('gpu') or '?' for r in subset}))
            groups.append({'label': f'seed={seed}, {gpus}', 'line': True,
                           'points': [(r['rank'], r[metric]) for r in subset if r.get(metric) is not None]})
        svg_plot(out / (metric + '.svg'), title, rank_label, ylabel, groups,
                 log_x=True, demo=demo, xticks=RANKS,
                 caption=('Сравнение внутри одного seed и GPU.',))
    for kind in ('loss', 'eval_loss'):
        groups = []
        curve_seeds = sorted({c['seed'] for c in curves if c['kind'] == kind})
        for rank in RANKS:
            for idx, seed in enumerate(curve_seeds):
                points = [(c['step'], c['value']) for c in curves if c['rank'] == rank and c['seed'] == seed and c['kind'] == kind]
                if points:
                    groups.append({'label': f'r={rank}, seed={seed}', 'color': COLORS[RANKS.index(rank)],
                                   'points': points, 'line': True, 'dash': LINE_DASHES[idx % len(LINE_DASHES)],
                                   'markers': len(points) == 1})
        title = 'Training loss по шагам оптимизатора' if kind == 'loss' else 'Validation loss по шагам оптимизатора'
        svg_plot(out / ('curves_' + kind + '.svg'), title, 'Шаг оптимизатора', kind,
                 groups, demo=demo, tick_format=lambda v: f'{v:.0f}')
    return issues

def make_plots_from_csv(saved_results, root, out, seeds, primary_metric, protocol_id, coefficient=None):
    """Rebuild figures from a completed analysis and the original training logs."""
    saved_results = Path(saved_results)
    rows, _, _, _ = load_results(saved_results / 'all_runs.csv', None)
    eligible, issues = audit(rows, seeds, primary_metric, protocol_id)
    if issues:
        raise ValueError('\n'.join(issues))
    summary = read_csv(saved_results / 'summary_by_rank.csv')
    expected_rows = summarize(eligible)
    if [int(s['rank']) for s in summary] != [s['rank'] for s in expected_rows]:
        raise ValueError('Ранги в summary_by_rank.csv и all_runs.csv не совпадают')
    for saved, expected in zip(summary, expected_rows):
        saved['rank'] = int(saved['rank'])
        for key in expected.keys() - {'rank', 'seeds'}:
            actual, value = number(saved[key]), expected[key]
            if actual != value and (actual is None or value is None or
                                    not math.isclose(actual, value, rel_tol=1e-10, abs_tol=1e-12)):
                raise ValueError(f"rank={saved['rank']}: {key} различается между сводкой и запусками")
            saved[key] = actual
    baseline_path = saved_results / 'baseline.csv'
    baselines = read_csv(baseline_path) if baseline_path.is_file() else []
    curves, warnings = load_curves(eligible, root)
    warnings += make_plots(eligible, summary, baselines, curves, out, primary_metric, coefficient)
    return warnings


def run_analysis(root, output_dir, seeds, primary_metric, protocol_id, coefficient=None, demo=False):
    root, out = Path(root), Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    # Each run writes into a NEW folder to avoid stale figures from earlier analyses.
    if any(out.iterdir()):
        raise ValueError('Папка вывода непуста: задайте новую, чтобы исключить устаревшие результаты')
    journal = root / 'LoRA_run_journal.csv'
    if not journal.exists():
        (out / 'STATUS.md').write_text('Нет журнала LoRA_run_journal.csv. Реальные результаты не анализировались.', encoding='utf-8')
        return {'ready': False, 'issues': ['Нет журнала запусков'], 'output': str(out)}
    rows, baselines, predictions, loading_issues = load_results(journal, root / 'evaluation_outputs')
    eligible, issues = audit(rows, seeds, primary_metric, protocol_id)
    issues = loading_issues + issues
    # Duplicate rank/seed pairs must never silently change the average.
    if any(n > 1 for n in Counter((r['rank'], r['seed']) for r in eligible).values()):
        raise ValueError('Несколько завершённых запусков одной пары rank/seed; выберите основной в журнале')
    summary = summarize(eligible)
    params = parameter_check(eligible, coefficient)
    issues += [p['run_id'] + ': число параметров не совпадает с формулой' for p in params if p['status'] == 'НЕ СОВПАДАЕТ']
    curves, curve_issues = load_curves(eligible, root)
    allowed = {r['run_id'] for r in eligible}
    predictions = [p for p in predictions if p['run_id'] in allowed]
    baselines = [b for b in baselines if b['source_run_id'] in allowed]
    if not baselines:
        issues.append('Нет результатов baseline')
    warnings = list(curve_issues)
    if coefficient is None:
        warnings.append('Формула параметров не подтверждена; сверка отключена')
    for metric in ('validation_loss', 'test_' + primary_metric):
        bs = {number(b[metric]) for b in baselines if b.get(metric) is not None}
        if len(bs) > 1:
            warnings.append(f'Baseline {metric} различается между файлами; единая линия не построена')
    write_csv(out / 'all_runs.csv', rows)
    write_csv(out / 'summary_by_rank.csv', summary)
    write_csv(out / 'paired_differences.csv', paired_differences(eligible, 'test_' + primary_metric))
    write_csv(out / 'parameter_check.csv', params, ['run_id','rank','actual','expected','difference','status'])
    write_csv(out / 'baseline.csv', baselines, ['source_run_id','validation_loss','test_accuracy','test_macro_f1','test_invalid_rate'])
    errors = [dict(p, analyst_category='', analyst_comment='') for p in predictions if not p.get('correct')]
    write_csv(out / 'errors_for_review.csv', errors, ['run_id','rank','seed','id','gold','response','prediction','correct','analyst_category','analyst_comment'])
    confusion = Counter((p['rank'], p['seed'], p['gold'], p.get('prediction') or '[INVALID]') for p in predictions)
    write_csv(out / 'confusion_counts.csv', [{'rank': k[0], 'seed': k[1], 'gold': k[2], 'prediction': k[3], 'count': v} for k,v in sorted(confusion.items())], ['rank','seed','gold','prediction','count'])
    warnings += make_plots(eligible, summary, baselines, curves, out / 'figures', primary_metric, coefficient, demo)
    ready = not issues and not demo
    lines = ['# ' + ('ДЕМОНСТРАЦИЯ — искусственные данные' if demo else 'Статус анализа'),
             f'Журнал: `{journal.resolve()}`.',
             'Серия прошла проверки сопоставимости.' if ready else 'Итоговые выводы пока не готовы. Таблицы и графики предварительные.',
             f'Завершено запусков основной серии: {len(eligible)} из {len(seeds)*len(RANKS)}.',
             '\n## Нерешённые проверки\n']
    lines += ['- ' + x for x in issues] or ['- Нет.']
    lines += ['\n## Дополнительные замечания\n'] + (['- ' + x for x in warnings] or ['- Нет.'])
    lines += ['\n## Числа для раздела «Результаты»\n', '| rank | n | validation loss | test ' + primary_metric + ' |', '|---|---|---|---|']
    def fmt(row, metric):
        mean, sd = row[metric+'_mean'], row[metric+'_std']
        return 'нет данных' if mean is None else f'{mean:.6f}' + (f' ± {sd:.6f}' if sd is not None else ' (SD не определено)')
    for s in summary:
        lines.append(f"| {s['rank']} | {s['n_runs']} | {fmt(s, 'validation_loss')} | {fmt(s, 'test_'+primary_metric)} |")
    lines += ['\nSD — выборочное стандартное отклонение между seed (n−1), не доверительный интервал.',
              'Разности соседних rank считаются попарно внутри одного seed. Положительная delta означает рост метрики.',
              'Сравнение времени и памяти между разными GPU не изолирует влияние rank.',
              'Ни наибольшее среднее, ни перекрытие SD сами по себе не доказывают статистическую значимость.',
              'Test используется для итогового сравнения; менять настройки по этим результатам нельзя.']
    (out / 'STATUS.md').write_text('\n\n'.join(lines), encoding='utf-8')
    return {'ready': ready, 'issues': issues, 'warnings': warnings, 'output': str(out)}
