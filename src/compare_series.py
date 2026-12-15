"""Compare the two published protocols at matched seeds and LoRA ranks."""
from argparse import ArgumentParser
from pathlib import Path
from statistics import mean, stdev

from analysis_core import CONTROL_PROTOCOL, RANKS, audit, load_results, write_csv

MAIN_PROTOCOL = 'agnews-smollm2-main-42-46-v2'
SEEDS = (42, 43, 44, 45, 46)
METRICS = ('test_accuracy', 'validation_loss')


def load_series(path, protocol):
    rows, _, _, load_issues = load_results(path, None)
    eligible, audit_issues = audit(rows, SEEDS, 'accuracy', protocol)
    if load_issues or audit_issues:
        raise ValueError('\n'.join(load_issues + audit_issues))
    return {(r['seed'], r['rank']): r for r in eligible}


def compare(main_path, control_path):
    main = load_series(main_path, MAIN_PROTOCOL)
    control = load_series(control_path, CONTROL_PROTOCOL)
    for pair, row in main.items():
        for key in ('base_revision', 'dataset_version', 'test_n', '_test_ids', '_generation'):
            if not row.get(key) or row.get(key) != control[pair].get(key):
                raise ValueError(f'{pair}: серии не сопоставимы по {key}')
    summary = []
    for rank in RANKS:
        for metric in METRICS:
            main_values = [main[seed, rank][metric] for seed in SEEDS]
            control_values = [control[seed, rank][metric] for seed in SEEDS]
            deltas = [b - a for a, b in zip(main_values, control_values)]
            summary.append(dict(rank=rank, metric=metric, n_pairs=len(deltas),
                                main_mean=mean(main_values), control_mean=mean(control_values),
                                control_minus_main_mean=mean(deltas),
                                control_minus_main_sd=stdev(deltas)))
    return summary


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('main', type=Path)
    parser.add_argument('control', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    write_csv(args.output, compare(args.main, args.control))
