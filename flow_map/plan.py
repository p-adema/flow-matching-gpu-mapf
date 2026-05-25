import dataloader
import torch
import utils
from algo import FLM
import tqdm


def plan(diffusion_model, config, logger, tokenizer):

    checkpoint = config.checkpointing.resume_ckpt_path
    assert utils.fsspec_exists(checkpoint), f"No file at {checkpoint}"
    model: FLM = diffusion_model.load_from_checkpoint(
        checkpoint,
        tokenizer=tokenizer,
        config=config,
        weights_only=False,
    )
    _, valid_ds = dataloader.get_dataloaders(config, tokenizer)
    success = 0
    bar = tqdm.tqdm(valid_ds)
    for total, batch in enumerate(bar, 1):
        valid_mask = batch["meta"]["valid_mask"].cuda()
        samples = generate(model, valid_mask, config.sampling.steps[0])
        traj = extract_trajectories(samples, valid_mask)
        success += traj is not None
        bar.set_postfix(
            success=success / total,
            unique=0 if traj is None else traj.size(0),
            failed=total - success,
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
    expansion_factor: int = 2,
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

    failed = torch.zeros(total_samples, dtype=torch.bool, device="cuda")
    batch_idx = torch.arange(total_samples, device="cuda")
    for i in perm.cuda():
        y, x, a = torch.unravel_index(
            actor_window[batch_idx, 0, :, i].argmax(1),
            (height_width, height_width, 5),
        )

        for _ in range(propagate_iters):
            arrive_prob = (
                multi_window.sum(4)
                .mul(propagate_proportion)
                .add(1 - propagate_proportion)
            )
            multi_window[:, :-1, :, :, 0] *= arrive_prob[:, 1:]
            multi_window[:, :-1, 1:, :, 1] *= arrive_prob[:, 1:, :-1]
            multi_window[:, :-1, :-1, :, 2] *= arrive_prob[:, 1:, 1:]
            multi_window[:, :-1, :, 1:, 3] *= arrive_prob[:, 1:, :, :-1]
            multi_window[:, :-1, :, :-1, 4] *= arrive_prob[:, 1:, :, 1:]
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
                arrive_prob = multi_window[:, t + 2].sum(-2)
                a_prob[:, 0] *= arrive_prob[batch_idx, y, x, i]
                a_prob[:, 1] *= arrive_prob[batch_idx, (y - 1).clamp_min(0), x, i]
                a_prob[:, 2] *= arrive_prob[
                    batch_idx,
                    (y + 1).clamp_max(height_width - 1),
                    x,
                    i,
                ]
                a_prob[:, 3] *= arrive_prob[batch_idx, y, (x - 1).clamp_min(0), i]
                a_prob[:, 4] *= arrive_prob[
                    batch_idx,
                    y,
                    (x + 1).clamp_max(height_width - 1),
                    i,
                ]
            failed |= a_prob.amax(1).eq(0)
            if failed.all():
                return None
            a = a_prob.argmax(1)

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
    dedup_trajectories = []
    for zz_cand in trajectory[~failed].argmax(-1).to(torch.uint16):
        if all(not torch.allclose(zz_cand, zz_alt) for zz_alt in dedup_trajectories):
            dedup_trajectories.append(zz_cand)

    dedup_trajectories = torch.stack(dedup_trajectories).cpu()
    return dedup_trajectories
