"""Read-only integration with the submitted evaluation experiment."""
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
import tempfile

from . import FRAMEWORK_ROOT, PROJECT_ROOT


def activate_framework(config=None):
    import revision
    if Path(revision.__file__).resolve().parent != FRAMEWORK_ROOT / 'revision':
        raise RuntimeError('A different revision package is already imported')
    return FRAMEWORK_ROOT


def load_config(path=None):
    path = Path(path or PROJECT_ROOT / 'configs/default.json').expanduser().resolve()
    config = json.loads(path.read_text())
    config['_config_path'] = str(path)
    if config['training']['train_scope'] not in ('router_fused', 'router_only'):
        raise ValueError('This project keeps the encoder and experts frozen')
    if not 0 < config['epsilon'] <= 1:
        raise ValueError('epsilon must be in pixel units in (0,1]')
    activate_framework(config)
    return config


def resolve_path(value):
    value = str(value).format(project=PROJECT_ROOT, evaluation=FRAMEWORK_ROOT,
                             autonomous=PROJECT_ROOT.parents[1])
    path = Path(value).expanduser()
    return (PROJECT_ROOT / path).resolve() if not path.is_absolute() else path.resolve()


def base_output_root(config):
    return resolve_path(os.environ.get('ROBUST_OUTPUT_DIR', config['output_dir']))


def output_root(config):
    root = base_output_root(config)
    return root / 'smoke' if config.get('_smoke', False) else root


def dataset_paths(config, dataset):
    return {key: resolve_path(value) for key, value in config['datasets'][dataset].items()}


def config_hash(config):
    return hashlib.sha256(json.dumps({k: v for k, v in config.items() if not k.startswith('_')},
                                    sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix='.' + path.name, suffix='.tmp', dir=path.parent)
    try:
        with os.fdopen(fd, 'w') as stream:
            json.dump(value, stream, indent=2, allow_nan=False)
            stream.write('\n')
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def split_path(config, dataset):
    return base_output_root(config) / 'splits' / f'{dataset}.json'


def split_hash(config, dataset):
    return sha256(split_path(config, dataset))


def get_rows(config, dataset, split):
    from revision.data import load_metadata
    paths = dataset_paths(config, dataset)
    manifest = json.loads(split_path(config, dataset).read_text())
    if manifest['dataset'] != dataset:
        raise ValueError('Wrong split dataset')
    if manifest['split_seed'] != config['split_seed'] or any(
        len(manifest['partitions'][key]) != count for key,count in config['splits'].items()
    ):
        raise ValueError('Partition settings changed; prepare a separate output directory')
    if manifest['source_manifest_sha256'] != sha256(paths['manifest']):
        raise ValueError('Evaluation manifest changed after split preparation')
    expected_ids = manifest['partitions'][split]
    if split in ('train', 'acquisition'):
        sources = ('train',)
    elif split == 'test':
        sources = ('test_fixed',)
    else:
        sources = ('val',)
    rows = {}
    for source in sources:
        filename = paths['metadata_dir'] / f'{source}.json'
        if sha256(filename) != manifest['metadata_sha256'][source]:
            raise ValueError(f'{source} metadata changed after split preparation')
        records, bundle = load_metadata(dataset, str(paths['metadata_dir']), source)
        rows.update({row['image_id']: row for row in records})
    if len(set(expected_ids)) != len(expected_ids):
        raise ValueError('Duplicate partition image IDs')
    return [rows[key] for key in expected_ids], bundle


def load_base(config, dataset, device='cpu'):
    from revision.adapters import load_csa_model
    paths = dataset_paths(config, dataset)
    model, info = load_csa_model(dataset, str(paths['run_dir']), str(paths['metadata_dir']), str(device))
    if split_path(config,dataset).exists():
        split=json.loads(split_path(config,dataset).read_text())
        if split['base_checkpoint_sha256'] != info['checkpoint_sha256']:
            raise ValueError('Base checkpoint changed after split preparation')
    return model, info
