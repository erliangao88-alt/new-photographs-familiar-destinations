"""Explicit one-batch diagnostic for a fixed dual step; never called by training.

No optimizer step or replay data is produced. The declared 5% encoder-gradient
reference is a hyperparameter choice, not a new loss or an adaptive controller.
"""
import argparse
import json
import math
import random
import time

import numpy as np
import torch

from .train import ROOT, tensor_digest, write_json, validate_config
from .model import VUSFAModel
from .vision import FrozenResNet50
from .environment import make_room
from .rollout import Collector
from .ppo import joint_loss_terms


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    cfg = json.loads((ROOT/'configs/single_room.json').read_text(encoding='utf-8'))
    validate_config(cfg)
    torch.set_num_threads(cfg['torch_cpu_threads'])
    torch.set_num_interop_threads(1)
    random.seed(cfg['seed'])
    np.random.seed(cfg['seed'])
    torch.manual_seed(cfg['seed'])
    torch.set_float32_matmul_precision('highest')
    torch.backends.cudnn.allow_tf32 = cfg['tensor_float32']
    device = torch.device('cuda')
    room = None
    started = time.monotonic()
    try:
        vision = FrozenResNet50(ROOT/cfg['vision_weights']).to(device).eval()
        model = VUSFAModel(cfg).to(device)
        before = tensor_digest(model)
        room = make_room(cfg, device)
        print('Collecting one diagnostic batch (no optimizer steps)', flush=True)
        rollout = Collector(room, model, vision, cfg).collect()
        batch = rollout.tensors
        size = len(batch['actions'])
        adv = batch['advantages'].clone()
        if cfg['normalize_advantages']:
            adv = (adv-adv.mean())/(adv.std(unbiased=False)+1e-8)
        gradients = {}
        mean_kl = 0.
        for objective in ('task', 'goal_kl'):
            model.zero_grad(set_to_none=True)
            for begin in range(0, size, cfg['microbatch_size']):
                end = min(size, begin+cfg['microbatch_size'])
                idx = slice(begin, end)
                if objective == 'task':
                    out = model(batch['state'][idx], batch['goal'][idx], epsilon=batch['epsilon'][idx])
                    loss, _ = joint_loss_terms(out, batch, idx, adv, cfg, beta=0.)
                else:
                    loss = model.goal_kl(batch['goal'][idx]).mean()
                    mean_kl += float(loss.detach())*(end-begin)/size
                (loss*((end-begin)/size)).backward()
            gradients[objective] = math.sqrt(sum(float(p.grad.double().square().sum())
                for p in model.encoder.parameters() if p.grad is not None))
        updates = cfg['ppo_epochs']*math.ceil(size/cfg['minibatch_size'])
        constraint = mean_kl-cfg['information_capacity']
        if constraint <= 0 or not all(math.isfinite(g) and g > 0 for g in gradients.values()):
            raise ValueError('Cannot calibrate from a nonpositive constraint or invalid gradients')
        beta_target = .05*gradients['task']/gradients['goal_kl']
        alpha = beta_target/(updates*constraint)
        unchanged = tensor_digest(model) == before
        if not unchanged:
            raise AssertionError('Calibration must never change weights')
        result = dict(config=cfg, samples=size, task_encoder_gradient_norm=gradients['task'],
            kl_encoder_gradient_norm=gradients['goal_kl'], mean_goal_kl_nats=mean_kl,
            mean_constraint=constraint, target_gradient_ratio=.05,
            assumed_optimizer_steps=updates, beta_target=beta_target,
            chosen_dual_learning_rate=alpha, weights_unchanged=unchanged, optimizer_steps=0,
            note='One frozen-initialization gradient reference; not a permanent ratio guarantee under Adam.',
            elapsed_seconds=time.monotonic()-started,
            gpu_peak_allocated_mb=torch.cuda.max_memory_allocated()/2**20,
            gpu_peak_reserved_mb=torch.cuda.max_memory_reserved()/2**20)
        write_json(args.output, result)
        print(json.dumps(result, ensure_ascii=False), flush=True)
    finally:
        if room is not None:
            room.close()


if __name__ == '__main__':
    main()
