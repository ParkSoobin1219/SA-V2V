import random
from os import environ

import numpy as np
import torch
import torch.nn.functional as F


def seed_everything(seed):
    random.seed(seed)
    environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def batch_dict_to_tensor(batch_dict, batch_order):
    batch_tensor = []
    for batch_type in batch_order:
        batch_tensor.append(batch_dict[batch_type])
    batch_tensor = torch.cat(batch_tensor, dim=0)
    return batch_tensor


def batch_tensor_to_dict(batch_tensor, batch_order):
    batch_tensor_chunk = batch_tensor.chunk(len(batch_order))
    batch_dict = {}
    for i, batch_type in enumerate(batch_order):
        batch_dict[batch_type] = batch_tensor_chunk[i]
    return batch_dict


def noise_prev(scheduler, timestep, x_0, noise=None):
    if scheduler.num_inference_steps is None:
        raise ValueError(
            "Number of inference steps is 'None', you need to run 'set_timesteps' after creating the scheduler"
        )

    if noise is None:
        noise = torch.randn_like(x_0).to(x_0)

    # From DDIMScheduler step function
    timestep_i = (scheduler.timesteps == timestep).nonzero(as_tuple=True)[0][0].item()
    if timestep_i + 1 >= scheduler.timesteps.shape[0]:  # We are at t = 0 (ish)
        return x_0
    prev_timestep = scheduler.timesteps[timestep_i + 1:timestep_i + 2]  # Make sure t is not 0-dim

    x_t_prev = scheduler.add_noise(x_0, noise, prev_timestep)
    return x_t_prev


def video_mask_to_tokens(mask, token_grid):
    # [1, C, frames, H, W] in [-1, 1] -> binary [1, 1, video tokens, 1], token_grid: (latent frames, h, w)
    mask = mask.mean(dim=1, keepdim=True)

    # The 3D VAE merges 4 frames into 1 latent frame, but keeps the first of 4k + 1 frames separate
    pad = -mask.size(2) % 4
    mask = torch.cat([mask[:, :, :1]] * pad + [mask], dim=2)

    # A token is selected if most of its pixels are
    mask = F.adaptive_avg_pool3d(mask, token_grid) > 0
    return mask.reshape(1, 1, -1, 1)
