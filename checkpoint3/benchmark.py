"""Train and compare method families on the same held-out CHASM dates."""
from __future__ import annotations

import argparse
import copy
import itertools
import json
from datetime import date
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy import ndimage as ndi
from scipy.optimize import linear_sum_assignment
from torch.nn import functional as F

from checkpoint3.models import (UNet, fit_linear, legacy_spoca, log_channels, predict_linear,
                                refined_spoca, spoca_scores)


BASELINE = 'SPoCA EDA'
SEEDS = (13, 37, 73)
AUGMENTATIONS = ('none', 'east-west', 'gain', 'combined')
FRACTIONS = (.10, .25, .50, 1.)
THRESHOLDS = np.arange(.05, .96, .05)


def split_dates(dates):
    """Reserve August-September for validation and November-December for test.

    July and October are excluded to separate adjacent periods by >1 rotation.
    Dates from earlier years, when available, are training-only.
    """
    if list(dates) != sorted(set(dates)):
        raise ValueError('Dates must be unique, sorted ISO days')
    last_year = int(dates[-1][:4])
    month = np.array([int(day[5:7]) for day in dates])
    year = np.array([int(day[:4]) for day in dates])
    return {
        'train': np.flatnonzero((year < last_year) | (month <= 6)),
        'val': np.flatnonzero((year == last_year) & (month >= 8) & (month <= 9)),
        'test': np.flatnonzero((year == last_year) & (month >= 11)),
    }


def day_iou(pred, true, disk):
    tp = np.count_nonzero(pred & true & disk, axis=(-2, -1))
    union = np.count_nonzero((pred | true) & disk, axis=(-2, -1))
    return np.divide(tp, union, out=np.ones_like(union, dtype=float), where=union > 0)


def choose_threshold(scores, labels, disk):
    iou = [day_iou(scores >= t, labels, disk).mean() for t in THRESHOLDS]
    return float(THRESHOLDS[np.argmax(iou)])


def confusion(prediction, label, disk):
    pred, target = prediction[disk], label[disk]
    code = 2 * target.astype(np.int8) + pred
    return np.bincount(code, minlength=4)


def count_objects(prediction, target, disk):
    neighbors = np.ones((3, 3))
    pred, n_pred = ndi.label(prediction & disk, structure=neighbors)
    truth, n_truth = ndi.label(target & disk, structure=neighbors)
    if n_pred == 0 or n_truth == 0:
        return 0, n_pred, n_truth
    intersect = np.bincount(truth.ravel() * (n_pred + 1) + pred.ravel(),
                           minlength=(n_truth + 1) * (n_pred + 1)).reshape(n_truth + 1, n_pred + 1)
    union = intersect.sum(axis=1, keepdims=True) + intersect.sum(axis=0) - intersect
    overlaps = intersect[1:, 1:] / union[1:, 1:]
    eligible = overlaps >= .30
    row, col = linear_sum_assignment(-(eligible * (max(n_pred, n_truth) + overlaps)))
    return int(eligible[row, col].sum()), n_pred, n_truth


def metrics(predictions, target, disk, weights, dates, split, method, seed='', threshold=None):
    ious = day_iou(predictions, target, disk)
    rows = []
    for i, (pred, truth) in enumerate(zip(predictions, target)):
        tn, fp, fn, tp = confusion(pred, truth, disk)
        n_match, n_pred, n_true = count_objects(pred, truth, disk)
        rows.append(dict(method=method, seed=seed, split=split, date=dates[i], threshold=threshold,
                         iou=ious[i], tn=tn, fp=fp, fn=fn, tp=tp, matched=n_match,
                         objects_pred=n_pred, objects_true=n_true,
                         cover_pred=weights[pred & disk].sum() / weights[disk].sum(),
                         cover_true=weights[truth & disk].sum() / weights[disk].sum()))
    return rows


def masked_loss(logits, labels, disk):
    bce = F.binary_cross_entropy_with_logits(logits, labels, reduction='none')
    probs = logits.sigmoid() * disk
    truth = labels * disk
    common = (probs * truth).sum((-2, -1))
    denom = (probs + truth).sum((-2, -1))
    dice = (2 * common + 1.0) / (denom + 1.0)
    return .5 * (bce * disk).sum() / (logits.shape[0] * disk.sum()) + .5 * (1 - dice.mean())


def augment(image, target, disk, name, rng):
    # Reflection keeps heliographic latitude. Correlated gain is applied after
    # whole-disk normalization to simulate residual photometric uncertainty.
    if name in ('east-west', 'combined') and rng.uniform() < .5:
        image = image.flip(-1)
        target = target.flip(-1)
    if name in ('gain', 'combined'):
        gain = torch.as_tensor(rng.uniform(-.10, .10, (len(image), 1, 1, 1)),
                               device=image.device, dtype=image.dtype)
        image = (image + gain * disk).clamp(-3.2, 2.8)
    return image, target


@torch.inference_mode()
def probabilities(model, images, batch_size):
    model.eval()
    return np.concatenate([model(batch).sigmoid().cpu().numpy() for batch in images.split(batch_size)])


def train(name, seed, indices, images, target, disk, val, args, device, augmentation='none'):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    model = UNet(context=name == 'U-Net dilated').to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-4)
    valid = disk.cpu().numpy().astype(bool)
    y_val = target[val].cpu().numpy().astype(bool)
    x_val = images[val]
    best_iou, curve = -1., []
    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = []
        shuffled = rng.permutation(indices)
        for start in range(0, len(shuffled), args.batch):
            batch = shuffled[start:start + args.batch]
            x, y = augment(images[batch], target[batch], disk, augmentation, rng)
            optimizer.zero_grad(set_to_none=True)
            loss = masked_loss(model(x), y, disk)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            optimizer.step()
            train_loss.append(float(loss.detach()))
        scheduler.step()
        scores = probabilities(model, x_val, args.batch)
        threshold = choose_threshold(scores, y_val, valid)
        mean_iou = float(day_iou(scores >= threshold, y_val, valid).mean())
        curve.append({'epoch': epoch, 'loss': float(np.mean(train_loss)), 'val_iou': mean_iou})
        if mean_iou > best_iou:
            best_iou = mean_iou
            best = (copy.deepcopy(model.state_dict()), threshold, epoch)
    model.load_state_dict(best[0])
    print(f'{name} seed={seed} {len(indices)} train {augmentation} best epoch={best[2]} val IoU={best_iou:.3f}',
          flush=True)
    return model, best[1], best[2], curve


def ratio(numerator, denominator):
    return float(numerator / denominator) if denominator else 0.


def aggregate(detail):
    rows = []
    for (split, method, seed), g in detail.groupby(['split', 'method', 'seed'], sort=False, dropna=False):
        tp, fp, fn, tn = [g[k].sum() for k in ('tp', 'fp', 'fn', 'tn')]
        rows.append(dict(split=split, method=method, seed=seed, days=len(g), mean_iou=g.iou.mean(),
                         mean_iou_positive=g.loc[g.tp + g.fn > 0, 'iou'].mean(),
                         dice=ratio(2 * tp, 2 * tp + fp + fn), precision=ratio(tp, tp + fp),
                         recall=ratio(tp, tp + fn), tss=ratio(tp, tp + fn) - ratio(fp, fp + tn),
                         object_f1=ratio(2 * g.matched.sum(), g.objects_pred.sum() + g.objects_true.sum()),
                         coverage_mae_pp=100 * np.mean(np.abs(g.cover_pred - g.cover_true))))
    return pd.DataFrame(rows)


def paired_interval(detail, method, seed):
    test = detail[detail.split == 'test']
    base = test[test.method == BASELINE].set_index('date').iou
    alt = test[(test.method == method) & (test.seed == seed)].set_index('date').iou
    delta = (alt - base).sort_index()
    if delta.empty or delta.isna().any():
        raise ValueError('Paired comparison requires identical test dates')
    day = np.array([date.fromisoformat(d).toordinal() for d in delta.index])
    groups = (day - day.min()) // 14
    blocks = [delta.to_numpy()[groups == group] for group in np.unique(groups)]
    rng = np.random.default_rng(42)
    draws = [np.concatenate([blocks[b] for b in sample]).mean()
             for sample in rng.integers(len(blocks), size=(2000, len(blocks)))]
    return dict(method=method, seed=seed, delta_iou=float(delta.mean()), blocks=len(blocks),
                low=float(np.quantile(draws, .025)), high=float(np.quantile(draws, .975)))


def plot_errors(path, images, labels, output_masks, dates, disk, seed):
    unet = output_masks[('U-Net', seed)]
    scores = day_iou(unet, labels, disk)
    worst = scores.argsort()[:4]
    methods = [(BASELINE, ''), ('Logistic', ''), ('U-Net', seed),
               ('U-Net dilated', seed), ('SPoCA enhanced', '')]
    fig, axes = plt.subplots(len(worst), len(methods) + 1, figsize=(11, 1.9 * len(worst)), squeeze=False)
    for row, i in enumerate(worst):
        for col, ax in enumerate(axes[row]):
            plane = np.where(disk, log_channels(images[i], disk)[0], -2.)
            ax.imshow(plane, cmap='gray', origin='lower', vmin=-2., vmax=1.)
            if labels[i].any():
                ax.contour(labels[i], [.5], origin='lower', colors=['#27e0e0'], linewidths=.9)
            if col:
                prediction = output_masks[methods[col - 1]][i]
                if prediction.any():
                    ax.contour(prediction, [.5], origin='lower', colors=['#ff8434'], linewidths=.9)
                ax.set_xlabel(f'IoU {day_iou(prediction, labels[i], disk):.2f}', fontsize=8)
            else:
                ax.set_xlabel(dates[i], fontsize=8)
            if row == 0:
                ax.set_title('SWPC' if not col else methods[col - 1][0], fontsize=10)
            ax.set(xticks=[], yticks=[])
    fig.tight_layout()
    fig.savefig(path, dpi=175, bbox_inches='tight')
    plt.close(fig)


def benchmark(args):
    torch.set_num_threads(args.threads)
    if args.device == 'cuda':
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    device = torch.device(args.device)
    with np.load(args.data) as data:
        dates, images, labels, disk, rho = [data[k] for k in ('dates', 'images', 'target', 'disk', 'rho')]
    splits = split_dates(dates)
    print({k: len(v) for k, v in splits.items()}, flush=True)
    fit, val, test = (splits[key] for key in ('train', 'val', 'test'))
    if len(fit) < 10 or len(val) < 5 or len(test) < 5:
        raise ValueError('Need at least 10 train, 5 validation and 5 test dates')
    if not labels[fit].any() or labels.shape != (len(dates), *disk.shape):
        raise ValueError('Invalid labeled dataset')
    args.out.mkdir(parents=True, exist_ok=True)
    weights = 1 / np.sqrt(np.maximum(1 - rho ** 2, .01))
    detail, runs, masks = [], [], {}
    training = torch.from_numpy(np.stack([log_channels(x, disk) for x in images])).to(device)
    target = torch.tensor(labels, dtype=torch.float32, device=device)
    disk_tensor = torch.tensor(disk, dtype=torch.float32, device=device)

    def record(method, predict, seed='', threshold=None):
        for split, indices in [('val', val), ('test', test)]:
            pred = predict(indices) & disk
            detail.extend(metrics(pred, labels[indices], disk, weights, dates[indices], split,
                                  method, seed, threshold))
            if split == 'test':
                masks[(method, seed)] = pred

    started = perf_counter()
    record(BASELINE, lambda ix: np.stack([legacy_spoca(images[i], disk) for i in ix]))
    print(f'{BASELINE} finished in {perf_counter() - started:.1f} s', flush=True)
    # Cache only observable SPoCA quantities. No test label enters this grid search.
    scored = {i: spoca_scores(images[i], disk, rho) for i in val}
    grid = list(itertools.product((.40, .48, .56, .64), (.53, .62, .71, .80), (-1., 0., 1.)))
    grid = [p for p in grid if p[0] < p[1]]
    scores = [day_iou(np.stack([refined_spoca(scored[i], disk, *p) for i in val]), labels[val], disk).mean()
              for p in grid]
    best = grid[np.argmax(scores)]
    scored.update({i: spoca_scores(images[i], disk, rho) for i in test})
    record('SPoCA enhanced', lambda ix: np.stack([refined_spoca(scored[i], disk, *best) for i in ix]))
    print(f'SPoCA enhanced val grid max={max(scores):.3f}, parameters={best}', flush=True)
    linear = fit_linear(images, labels, disk, rho, fit)
    linear_scores = {i: predict_linear(linear, images[i], disk, rho) for i in np.r_[val, test]}
    threshold = choose_threshold(np.stack([linear_scores[i] for i in val]), labels[val], disk)
    record('Logistic', lambda ix: np.stack([linear_scores[i] >= threshold for i in ix]), threshold=threshold)

    param_counts = {}
    timing = []
    def fit_net(method, seed, indices, fraction=1., augmentation='none', main=False):
        tick = perf_counter()
        model, cutoff, epoch, curve = train(method, seed, indices, training, target, disk_tensor,
                                            val, args, device, augmentation)
        param_counts[method] = sum(p.numel() for p in model.parameters())
        validate = probabilities(model, training[val], args.batch)
        run = dict(method=method, seed=seed, n_train=len(indices), fraction=fraction,
                   augmentation=augmentation, epoch=epoch, cutoff=cutoff,
                   val_iou=float(day_iou(validate >= cutoff, labels[val], disk).mean()),
                   seconds=perf_counter() - tick, history=curve)
        if main:
            record(method, lambda ix: probabilities(model, training[ix], args.batch) >= cutoff, seed, cutoff)
            torch.save({'weights': model.state_dict(), 'cutoff': cutoff, 'method': method,
                        'size': disk.shape[0], 'seed': seed}, args.out / f'{method.replace(" ", "_")}_{seed}.pt')
            if seed == args.seeds[0]:
                cpu_model = model.to('cpu')
                one = training[test[:1]].cpu()
                probabilities(cpu_model, one, 1)
                tick = perf_counter()
                for _ in range(12):
                    probabilities(cpu_model, one, 1)
                timing.append({'method': method, 'cpu_ms': 1000 * (perf_counter() - tick) / 12})
        runs.append(run)
        (args.out / 'training.json').write_text(json.dumps(runs, indent=2))
        return run

    order = np.random.default_rng(110).permutation(fit)
    for method in ('U-Net', 'U-Net dilated'):
        for seed in args.seeds:
            fit_net(method, seed, order, main=True)
    ablation_seed = args.seeds[0]
    for fraction in FRACTIONS[:-1]:
        fit_net('U-Net', ablation_seed, order[:max(1, round(fraction * len(order)))], fraction=fraction)
    for augmentation in AUGMENTATIONS[1:]:
        fit_net('U-Net', ablation_seed, order, augmentation=augmentation)

    # Time each CPU pipeline on identical input after warming. WCS reprojection
    # and disk I/O are excluded. Neural timings include model forward + sigmoid.
    sample = images[test[0]]
    for method, function in [(BASELINE, lambda: legacy_spoca(sample, disk)),
                             ('SPoCA enhanced', lambda: refined_spoca(spoca_scores(sample, disk, rho), disk, *best)),
                             ('Logistic', lambda: predict_linear(linear, sample, disk, rho))]:
        function()
        tick = perf_counter()
        for _ in range(12):
            function()
        timing.append({'method': method, 'cpu_ms': 1000 * (perf_counter() - tick) / 12})

    frame = pd.DataFrame(detail)
    frame.to_csv(args.out / 'per_day.csv', index=False)
    summary = aggregate(frame)
    summary.to_csv(args.out / 'metrics.csv', index=False)
    intervals = [paired_interval(frame, method, seed) for method, seed in masks if method != BASELINE]
    pd.DataFrame(intervals).to_csv(args.out / 'paired.csv', index=False)
    pd.DataFrame(timing).to_csv(args.out / 'timing.csv', index=False)
    plot_errors(args.out / 'worst.png', images[test], labels[test], masks, dates[test], disk, ablation_seed)
    np.savez_compressed(args.out / 'predictions.npz', dates=dates[test], target=labels[test], disk=disk,
                        **{f'{m}_{s}'.rstrip('_').replace(' ', '_'): p for (m, s), p in masks.items()})
    pd.DataFrame({'date': dates, 'split': [next((k for k, ix in splits.items() if i in ix), 'gap')
                                         for i in range(len(dates))]}).to_csv(args.out / 'split.csv', index=False)
    config = dict(deep_parameters=param_counts, epochs=args.epochs, seeds=args.seeds,
                  spoca_selected=dict(zip(('seed_limit', 'grow_limit', 'margin'), best)),
                  spoca_grid=[dict(parameters=p, val_iou=float(s)) for p, s in zip(grid, scores)],
                  train_device=str(device), torch=torch.__version__, batch=args.batch,
                  threads=args.threads, data_file=args.data.name)
    (args.out / 'config.json').write_text(json.dumps(config, indent=2))
    print(summary[summary.split == 'test'].to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--device', choices=('cpu', 'mps', 'cuda'), default='cpu')
    parser.add_argument('--epochs', type=int, default=24)
    parser.add_argument('--batch', type=int, default=12)
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--seeds', type=int, nargs='+', default=list(SEEDS))
    args = parser.parse_args()
    if min(args.epochs, args.batch, args.threads) < 1 or len(set(args.seeds)) != len(args.seeds):
        parser.error('Positive epochs, batch size, threads and distinct seeds are required')
    benchmark(args)


if __name__ == '__main__':
    main()
