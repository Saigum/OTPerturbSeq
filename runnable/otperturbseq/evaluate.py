"""Generate expression predictions from a portable checkpoint (no metric scoring)."""
from pathlib import Path
import argparse

import numpy as np
import torch

from .train import build_model


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--control-npy', required=True)
    parser.add_argument('--pertnum-npy', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--config', help='Optional architecture config override; checkpoint config is the default')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--batch-size', type=int, default=4)
    args = parser.parse_args(argv)
    if args.batch_size < 1:
        parser.error('--batch-size must be positive')
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    config = checkpoint['config']
    if args.config:
        import yaml
        config = yaml.safe_load(Path(args.config).expanduser().read_text())
    torch.manual_seed(args.seed)
    transport, _ = build_model(config, checkpoint['genes'], checkpoint['nperts'])
    transport.load_state_dict(checkpoint['transport'])
    transport.to(args.device).eval()
    controls = np.load(args.control_npy, allow_pickle=False)
    ids = np.load(args.pertnum_npy, allow_pickle=False)
    if controls.ndim != 2 or controls.shape[1] != checkpoint['genes']:
        parser.error('Controls must be a 2D array with the checkpoint gene width and original gene order')
    if ids.ndim != 1 or len(ids) != len(controls) or not np.issubdtype(ids.dtype, np.integer):
        parser.error('Perturbation IDs must be an integer vector with one ID per control row')
    if not np.isfinite(controls).all() or (ids < 0).any() or (ids >= checkpoint['nperts']).any():
        parser.error('Expression must be finite and perturbation IDs must be within the checkpoint ID range')
    noise_dim = int(config['model'].get('noise_dim', max(16, checkpoint['genes'] // 64)))
    predictions = []
    with torch.no_grad():
        for start in range(0, len(controls), args.batch_size):
            x = torch.as_tensor(controls[start:start + args.batch_size], dtype=torch.float32, device=args.device)
            q = torch.as_tensor(ids[start:start + args.batch_size], dtype=torch.long, device=args.device)
            noise = torch.randn(len(x), noise_dim, device=args.device)
            predictions.append(transport(torch.cat([x, noise], dim=1), q).cpu().numpy())
    prediction = np.concatenate(predictions) if predictions else np.empty((0, checkpoint['genes']), dtype=np.float32)
    output = Path(args.output).expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)
    np.save(output, prediction)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
