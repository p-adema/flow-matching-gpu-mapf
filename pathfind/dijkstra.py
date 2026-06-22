# Not the most efficient, but it's precomputed per instance.
import torch


def dijkstra(is_free: torch.Tensor) -> torch.Tensor:
    """bool[H, W] -> i32[Hstart, Wstart, Hend, Wend]"""
    H, W = is_free.shape
    unreachable = torch.iinfo(torch.int32).max - 1
    dist = torch.full((H, W, H, W), unreachable, dtype=torch.int32)
    torch.diagonal(torch.diagonal(dist, dim1=0, dim2=2), dim1=0, dim2=1).fill_(0)
    dist = torch.where(is_free, dist, unreachable)
    while True:
        new_dist = dist.clone()
        d1 = new_dist[:, :, 1:, :] + 1
        d2 = new_dist[:, :, :-1, :] + 1
        d3 = new_dist[:, :, :, 1:] + 1
        d4 = new_dist[:, :, :, :-1] + 1

        new_dist[:, :, :-1] = new_dist[:, :, :-1].minimum(d1)
        new_dist[:, :, 1:] = new_dist[:, :, 1:].minimum(d2)
        new_dist[:, :, :, :-1] = new_dist[:, :, :, :-1].minimum(d3)
        new_dist[:, :, :, 1:] = new_dist[:, :, :, 1:].minimum(d4)

        new_dist = torch.where(is_free, new_dist, unreachable)
        if torch.allclose(dist, new_dist):
            return dist

        dist = new_dist


def single_agent_preferences(dist: torch.Tensor, goals: torch.Tensor):
    """int[Hstart, Wstart, Hend, Wend], int[Agents, 2] -> int8[H, W, Agents, 8]"""
    H, W = dist.shape[:2]
    A = goals.shape[0]
    ag_dist = dist[:, :, goals[:, 0], goals[:, 1]]
    assert ag_dist.shape == (H, W, A), f"{ag_dist.shape=}"
    heur = torch.full((H, W, A, 5), 2, dtype=torch.int32)
    heur[:, :, :, 0].fill_(0)
    heur[1:, :, :, 1] = ag_dist[:-1] - ag_dist[1:]
    heur[:-1, :, :, 2] = ag_dist[1:] - ag_dist[:-1]
    heur[:, 1:, :, 3] = ag_dist[:, :-1] - ag_dist[:, 1:]
    heur[:, :-1, :, 4] = ag_dist[:, 1:] - ag_dist[:, :-1]
    pref_ext = torch.full((H, W, A, 8), -1, dtype=torch.int8)
    pref_ext[..., :5] = heur.argsort()
    pref_ext[..., -1] = (heur < 2).to(torch.int8).sum(3)
    pref_ext[..., -2] = 1

    return pref_ext


def cached_agent_preferences(dist: torch.Tensor) -> torch.Tensor:
    """int[Hstart, Wstart, Hend, Wend] -> int8[H, W, Hend, Wend, 8]"""
    H, W = dist.shape[:2]
    assert dist.shape == (H, W, H, W), f"{dist.shape=}"
    heur = torch.full((H, W, H, W, 5), 2, dtype=torch.int32)
    heur[:, :, :, :, 0].fill_(0)
    heur[1:, :, :, :, 1] = dist[:-1] - dist[1:]
    heur[:-1, :, :, :, 2] = dist[1:] - dist[:-1]
    heur[:, 1:, :, :, 3] = dist[:, :-1] - dist[:, 1:]
    heur[:, :-1, :, :, 4] = dist[:, 1:] - dist[:, :-1]
    pref_ext = torch.full((H, W, H, W, 8), -1, dtype=torch.int8)
    pref_ext[..., :5] = heur.argsort()
    pref_ext[..., -1] = (heur < 2).to(torch.int8).sum(4)
    pref_ext[..., -2] = 1

    return pref_ext


def example():
    ex_mask = torch.tensor(
        [
            [True, False, True],
            [True, False, True],
            [True, True, True],
        ],
        dtype=torch.bool,
    )
    ex_dist = dijkstra(ex_mask)
    print(ex_dist)
    ex_goals = torch.tensor([[0, 2]], dtype=torch.int32)
    ex_pref = single_agent_preferences(ex_dist, ex_goals)
    print(ex_pref)


if __name__ == "__main__":
    example()
