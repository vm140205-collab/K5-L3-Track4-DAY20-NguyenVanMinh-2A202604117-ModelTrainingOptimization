"""N20 experiments on UCI Optdigits. Run from the repository root."""

import argparse
import csv
import json
import subprocess
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ARCHIVE = Path('data/optdigits.zip')
RUNS = Path('runs')
FIGURES = Path('figures')
SPLITS = {'train': ('tra', 1934), 'val': ('cv', 946), 'test': ('windep', 1797)}
CONFIGS = ('base', 'momentum', 'cosine', 'translate')
SEEDS = (0, 1, 2, 3)
EPOCHS, BATCH, LR = 20, 64, 0.08


def load_split(split):
    suffix, count = SPLITS[split]
    with ZipFile(ARCHIVE) as archive:
        compressed = archive.read(f'optdigits-orig.{suffix}.Z')
    contents = subprocess.run(['gzip', '-dc'], input=compressed, capture_output=True, check=True).stdout
    lines = contents.splitlines()
    rows = lines[-count * 33:]
    pixels = np.frombuffer(b''.join(line for i, line in enumerate(rows) if i % 33 != 32), dtype=np.uint8)
    labels = np.array([int(line) for line in rows[32::33]], dtype=np.int64)
    if pixels.size != count * 1024 or not np.isin(pixels, (48, 49)).all() or not np.isin(labels, range(10)).all():
        raise ValueError(f'Invalid pixel or label values in {split}')
    images = (pixels.reshape(count, 1, 32, 32) - 48).astype(np.float32)
    return torch.from_numpy(images), torch.from_numpy(labels)


def check_overlap(a, b):
    def keys(images):
        return {row.tobytes() for row in images.numpy()}

    for name, view in [('32x32', lambda x: x), ('8x8', features)]:
        overlap = keys(view(a)) & keys(view(b))
        if overlap:
            raise ValueError(f'{len(overlap)} identical {name} inputs across splits')


def translate(images, dy, dx):
    # Pad with blank pixels before shifting, so nothing wraps around the image.
    py, px = abs(dy), abs(dx)
    h, w = images.shape[-2:]
    padded = F.pad(images, (px, px, py, py))
    return padded[..., py - dy:py - dy + h, px - dx:px - dx + w]


def features(images):
    return F.avg_pool2d(images, kernel_size=4).flatten(1)


def model():
    return nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 10))


@torch.inference_mode()
def evaluate(net, x, y):
    net.eval()
    logits = net(x)
    pred = logits.argmax(1)
    cm = torch.bincount(10 * y + pred, minlength=100).reshape(10, 10)
    correct = cm.diag()
    return {
        'acc': float(correct.sum() / cm.sum()),
        'macro_f1': float((2 * correct / (cm.sum(0) + cm.sum(1)).clamp_min(1)).mean()),
        'loss': float(F.cross_entropy(logits, y)),
    }, pred


def write_json(path, payload):
    path.write_text(json.dumps(payload, indent=2) + '\n', encoding='utf-8')


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def train(config, seed):
    run = RUNS / f'{config}_s{seed}'
    run.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    train_images, y_train = load_split('train')
    val_images, y_val = load_split('val')
    check_overlap(train_images, val_images)
    x_train, x_val = features(train_images), features(val_images)
    torch.manual_seed(seed)
    order = torch.Generator().manual_seed(seed)
    augmentation = torch.Generator().manual_seed(12345 + seed)
    net = model()
    momentum = 0.9 if config == 'momentum' else 0.0
    optimizer = torch.optim.SGD(net.parameters(), lr=LR, momentum=momentum)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS) if config == 'cosine' else None
    best_key = (-1.0, -1.0)
    history = []
    for epoch in range(1, EPOCHS + 1):
        net.train()
        lr = optimizer.param_groups[0]['lr']
        for idx in torch.randperm(len(y_train), generator=order).split(BATCH):
            if config == 'translate':
                dy, dx = torch.randint(-2, 3, (2,), generator=augmentation).tolist()
                batch = features(translate(train_images[idx], dy, dx))
            else:
                batch = x_train[idx]
            optimizer.zero_grad()
            F.cross_entropy(net(batch), y_train[idx]).backward()
            optimizer.step()
        fit, _ = evaluate(net, x_train, y_train)
        val, _ = evaluate(net, x_val, y_val)
        history.append({'epoch': epoch, 'lr': lr, 'train_loss': fit['loss'], 'train_acc': fit['acc'],
                        'val_loss': val['loss'], 'val_acc': val['acc'], 'val_macro_f1': val['macro_f1']})
        key = (val['acc'], val['macro_f1'])
        if key > best_key:
            best_key = key
            best = {'epoch': epoch, **val}
            torch.save(net.state_dict(), run / 'best.pt')
        if scheduler is not None:
            scheduler.step()
    with (run / 'results.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=history[0].keys())
        writer.writeheader()
        writer.writerows(history)
    write_json(run / 'run.json', {
        'args': {'seed': seed, 'config': config, 'epochs': EPOCHS, 'batch': BATCH, 'optimizer': 'SGD',
                 'momentum': momentum, 'initial_lr': LR, 'schedule': 'cosine' if scheduler else 'constant',
                 'translation_pixels': 2 if config == 'translate' else 0},
        'device': 'cpu', 'torch': torch.__version__, 'seconds': time.perf_counter() - start,
        'train_n': len(y_train), 'val_n': len(y_val), 'best_epoch': best['epoch'],
    })
    write_json(run / 'eval_val.json', best)
    print(run, best)


def restore(run):
    net = model()
    net.load_state_dict(torch.load(run / 'best.pt', map_location='cpu', weights_only=True))
    return net


def diagnose():
    import matplotlib.pyplot as plt

    run = RUNS / 'base_s0'
    with (run / 'results.csv').open(newline='', encoding='utf-8') as stream:
        rows = list(csv.DictReader(stream))
    FIGURES.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.3), layout='constrained')
    for ax, field, label in zip(axes, ('loss', 'acc'), ('Cross-entropy', 'Accuracy')):
        for split in ('train', 'val'):
            ax.plot([int(row['epoch']) for row in rows], [float(row[f'{split}_{field}']) for row in rows], label=split)
        ax.axvline(read_json(run / 'eval_val.json')['epoch'], color='gray', linestyle=':', label='checkpoint')
        ax.set(xlabel='Epoch', ylabel=label)
        ax.legend()
    fig.savefig(FIGURES / 'baseline_curves.png', dpi=150)
    plt.close(fig)

    images, y = load_split('val')
    x = features(images)
    _, pred = evaluate(restore(run), x, y)
    errors = torch.nonzero(y != pred).flatten().tolist()
    pairs = Counter((int(y[i]), int(pred[i])) for i in errors)
    examples = [(next(i for i in errors if (int(y[i]), int(pred[i])) == pair), n)
                for pair, n in pairs.most_common(3)]
    fig, axes = plt.subplots(2, len(examples), figsize=(6.2, 4.5), squeeze=False, layout='constrained')
    for col, (idx, count) in enumerate(examples):
        axes[0, col].imshow(images[idx, 0], cmap='gray', vmin=0, vmax=1)
        axes[0, col].set_title(f'Val #{idx}: {y[idx]} → {pred[idx]}')
        axes[1, col].imshow(x[idx].reshape(8, 8), cmap='gray', vmin=0, vmax=1, interpolation='nearest')
        axes[1, col].set_title(f'{count} errors of this pair')
        for ax in axes[:, col]:
            ax.set(xticks=[], yticks=[])
    axes[0, 0].set_ylabel('Original 32×32')
    axes[1, 0].set_ylabel('Model input 8×8')
    fig.savefig(FIGURES / 'baseline_errors.png', dpi=150)
    plt.close(fig)
    print([(i, int(y[i]), int(pred[i]), n) for i, n in examples])


def select():
    candidates = {name: read_json(RUNS / f'{name}_s0' / 'eval_val.json') for name in CONFIGS[1:]}
    winner = max(candidates, key=lambda name: (candidates[name]['acc'], candidates[name]['macro_f1']))
    selection = {'config': winner, 'run': f'{winner}_s0', 'epoch': candidates[winner]['epoch'],
                 'rule': 'Highest seed-0 val accuracy among techniques; macro-F1 tiebreak; final seed fixed at 0.'}
    path = RUNS / 'selection.json'
    with path.open('x', encoding='utf-8') as stream:
        stream.write(json.dumps(selection, indent=2) + '\n')
    print(winner)


def test_once():
    log = RUNS / 'TEST_LOG.txt'
    if log.exists():
        raise SystemExit(f'Test already attempted; see {log}')
    selection = read_json(RUNS / 'selection.json')
    config, name = selection['config'], selection['run']
    for method in ('base', config):
        for seed in SEEDS:
            read_json(RUNS / f'{method}_s{seed}' / 'eval_val.json')
    run = RUNS / name
    net = restore(run)
    with log.open('x', encoding='utf-8') as stream:
        stream.write(f'{datetime.now(timezone.utc):%Y-%m-%d %H:%M:%S}  {name}\n')
    images, targets = load_split('test')
    for split in ('train', 'val'):
        check_overlap(load_split(split)[0], images)
    scores, _ = evaluate(net, features(images), targets)
    write_json(run / 'eval_test.json', {'run': name, 'split': 'test', 'n': len(targets), **scores})
    print(name, scores)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    tasks = parser.add_subparsers(dest='task', required=True)
    fit = tasks.add_parser('train')
    fit.add_argument('config', choices=CONFIGS)
    fit.add_argument('seed', type=int, choices=SEEDS)
    actions = {'diagnose': diagnose, 'select': select, 'test': test_once}
    for task in actions:
        tasks.add_parser(task)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.task == 'train':
        train(args.config, args.seed)
    else:
        actions[args.task]()


if __name__ == '__main__':
    main()
