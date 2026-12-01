"""Configure the driver for experiment tracking after Ray has started its workers."""
import os
import re


def read_api_key(path):
    candidates = re.findall(r'(?<![\w-])(?:wandb_v1_[A-Za-z0-9_-]+|[0-9a-fA-F]{40})(?![\w-])', path.read_text())
    if len(candidates) != 1:
        raise ValueError(f'Expected one W&B API key in {path}')
    return candidates[0]


def configure_tracking(root, directory, config):
    config.update(wandb_project='cua-rl', wandb_entity='wangjing07')
    mode = os.environ.setdefault('WANDB_MODE', 'online')
    directory.mkdir(parents=True, exist_ok=True)
    os.environ['WANDB_DIR'] = str(directory)
    if mode == 'online':
        os.environ['WANDB_BASE_URL'] = 'https://api.wandb.ai'
        os.environ['WANDB_API_KEY'] = read_api_key(root / 'WANDB_API_KEY.txt')
