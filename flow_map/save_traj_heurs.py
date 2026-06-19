import pathlib

import dataloader
import numpy as np
import torch
import tqdm
import utils
from algo import FLM
import itertools


def save_traj_heurs(diffusion_model, config, logger, tokenizer):

    checkpoint = config.checkpointing.resume_ckpt_path
    assert utils.fsspec_exists(checkpoint), f"No file at {checkpoint}"
    model: FLM = diffusion_model.load_from_checkpoint(
        checkpoint,
        tokenizer=tokenizer,
        config=config,
        weights_only=False,
    )
    _, valid_ds = dataloader.get_dataloaders(config, tokenizer)
    T, H, W = config.model.fixed_shape
    A, B = config.model.n_agents, config.sampling.num_sample_batches

    vocab_size = 2 + A * config.model.n_actions
    num_tokens = T * H * W
    for steps in tqdm.tqdm(config.sampling.steps, desc="Generating samples"):
        out = pathlib.Path(f"samples/{steps}")
        out.mkdir(parents=True, exist_ok=True)
        for i, batch in enumerate(
            tqdm.tqdm(itertools.islice(valid_ds, 100), total=100, desc=str(steps))
        ):
            valid_mask = batch["meta"]["valid_mask"].cuda()
            pref = generate(
                model,
                valid_mask,
                steps,
                config.sampling.num_sample_batches,
                vocab_size,
                num_tokens,
            )
            valid_mask = valid_mask[..., 2:].view(T, H, W, 5, A)
            pref = torch.where(
                valid_mask,
                pref[..., 2:].view(B, T, H, W, 5, A),
                -torch.inf,
            )
            pref_ext = torch.full((B, T, H, W, A, 8), -1, dtype=torch.int8)
            pref_ext[..., :5] = pref.transpose(-1, -2).argsort(descending=True)
            pref_ext[..., -1] = valid_mask.to(torch.int8).sum(3)
            pref_ext[..., -2] = valid_mask[:, :, :, 0].to(torch.int8)
            s = valid_mask[0].any(-2).movedim(-1, 0).nonzero()[:, 1:].to(torch.int16)
            g = valid_mask[-1].any(-2).movedim(-1, 0).nonzero()[:, 1:].to(torch.int16)
            torch.save(
                {"pref": pref_ext.cpu(), "start": s.cpu(), "goal": g.cpu()},
                f"{out}/{i}.pt",
            )


@torch.autocast("cuda", torch.bfloat16)
@torch.inference_mode()
# @torch.compile(mode="max-autotune-no-cudagraphs")
def generate(
    model: FLM,
    valid_mask: torch.Tensor,
    steps: int = 1024,
    samples: int = 8,
    vocab_size: int = 2 + 5 * 4,
    num_tokens: int = 16 * 8 * 8,
) -> torch.Tensor:
    return model.generate_samples(
        num_samples=samples,
        num_steps=steps,
        vocab_size=vocab_size,
        num_tokens=num_tokens,
        return_logits=True,
        meta={"valid_mask": valid_mask},
    )


def extract_trajectories(
    samples: torch.Tensor,
    valid_mask: torch.Tensor,
    expansion_factor: int = 64,
    timesteps: int = 16,
    height_width: int = 8,
    n_agents: int = 4,
    propagate_iters: int = 2,
    propagate_proportion=0.1,
    n_active_agents: int | None = None,
) -> torch.Tensor | None:
    if n_active_agents is None:
        n_active_agents = n_agents
    trajectory = samples.clone().repeat_interleave(expansion_factor, dim=0)
    total_samples = trajectory.size(0)
    actor_window = (
        trajectory.add(1e-6)
        .mul(valid_mask)[..., 2:]
        .reshape(total_samples, timesteps, height_width * height_width * 5, n_agents)
    )

    multi_window = actor_window.view(
        total_samples, timesteps, height_width, height_width, 5, n_agents
    )
    actor_window /= actor_window.sum(2, keepdim=True) + 1e-10
    move = torch.tensor([[0, 0], [-1, 0], [1, 0], [0, -1], [0, 1]], device="cuda")
    reverse_move = torch.tensor([0, 2, 1, 4, 3], device="cuda")
    perm = torch.stack([torch.randperm(n_agents) for _ in range(total_samples)], dim=1)

    batch_idx = torch.arange(total_samples, device="cuda")
    for i in perm.cuda():
        i = i[batch_idx]
        y, x, a = torch.unravel_index(
            actor_window[batch_idx, 0, :, i].argmax(1),
            (height_width, height_width, 5),
        )

        for _ in range(propagate_iters):
            arrive_prob = (
                multi_window[batch_idx]
                .sum(4)
                .mul(propagate_proportion)
                .add(1 - propagate_proportion)
            )
            multi_window[batch_idx, :-1, :, :, 0] *= arrive_prob[:, 1:]
            multi_window[batch_idx, :-1, 1:, :, 1] *= arrive_prob[:, 1:, :-1]
            multi_window[batch_idx, :-1, :-1, :, 2] *= arrive_prob[:, 1:, 1:]
            multi_window[batch_idx, :-1, :, 1:, 3] *= arrive_prob[:, 1:, :, :-1]
            multi_window[batch_idx, :-1, :, :-1, 4] *= arrive_prob[:, 1:, :, 1:]
            multi_window /= multi_window.sum((2, 3, 4), keepdim=True) + 1e-10
        for t in range(timesteps):
            multi_window[batch_idx, t, y, x, :, :] = 0
            multi_window[batch_idx, t, :, :, :, i] = 0
            multi_window[batch_idx, t, y, x, a, i] = 1
            if t == timesteps - 1:
                break

            dy, dx = move[a].unbind(1)
            y += dy
            x += dx
            multi_window[batch_idx, t, y, x, reverse_move[a], :] = 0
            multi_window[batch_idx, t, y, x, reverse_move[a], i] = (a == 0).float()

            a_prob = multi_window[batch_idx, t + 1, y, x, :, i]
            if t + 2 < timesteps:
                arrive_prob = multi_window[batch_idx, t + 2].sum(-2)
                partial_batch = torch.arange(arrive_prob.size(0), device="cuda")
                a_prob[:, 0] *= arrive_prob[partial_batch, y, x, i]
                a_prob[:, 1] *= arrive_prob[partial_batch, (y - 1).clamp_min(0), x, i]
                a_prob[:, 2] *= arrive_prob[
                    partial_batch,
                    (y + 1).clamp_max(height_width - 1),
                    x,
                    i,
                ]
                a_prob[:, 3] *= arrive_prob[partial_batch, y, (x - 1).clamp_min(0), i]
                a_prob[:, 4] *= arrive_prob[
                    partial_batch,
                    y,
                    (x + 1).clamp_max(height_width - 1),
                    i,
                ]
            failed = a_prob.amax(1).eq(0)
            batch_idx = batch_idx[~failed]
            if not len(batch_idx):
                return None
            x, y, i = x[~failed], y[~failed], i[~failed]
            a = a_prob.argmax(1)[~failed]

    actor_window[..., n_active_agents:] = 0
    trajectory[..., 2:] = actor_window.view(
        total_samples, timesteps * height_width * height_width, 5 * n_agents
    )
    trajectory[..., :2] = trajectory[..., :2] == trajectory[..., :2].amax(
        -1, keepdim=True
    )
    trajectory[..., :2] *= (
        actor_window.view(
            total_samples, timesteps * height_width * height_width, 5 * n_agents
        )
        .gt(0.5)
        .any(-1, keepdim=True)
        .logical_not()
    )
    # dedup_trajectories = []
    # for zz_cand in trajectory[batch_idx].argmax(-1).to(torch.uint16):
    #     if all(not torch.allclose(zz_cand, zz_alt) for zz_alt in dedup_trajectories):
    #         dedup_trajectories.append(zz_cand)
    #
    # dedup_trajectories = torch.stack(dedup_trajectories).cpu()
    dedup_trajectories = trajectory[batch_idx].argmax(-1).to(torch.uint16)
    return dedup_trajectories.view(-1, timesteps, height_width, height_width)
