import pathlib

import torch


def get_lacam():
    pathlib.Path("lacam3/__init__.py").touch(exist_ok=True)
    try:
        import lacam3.build.bindings.lacam  # ty:ignore[unresolved-import]
    except ImportError as e:
        e.add_note("Might need to run `cmake -B build` and `make -C build -j4` first")
        raise

    return lacam3.build.bindings.lacam


lacam = get_lacam()


def load_example():
    T = 40
    H = W = 20
    A = 64

    problem = torch.load("ex_problem.pt", map_location="cpu", weights_only=True)
    valid_mask = problem["meta"]["valid_mask"][..., 2:].view(T, H, W, 5, A)

    is_free = torch.where(valid_mask[:, :, :, 0, :].any(-1).any(0), 0, -1).tolist()
    start = valid_mask[0].any(-2).movedim(-1, 0).nonzero()[:, 1:].tolist()
    goal = valid_mask[-1].any(-2).movedim(-1, 0).nonzero()[:, 1:].tolist()
    return is_free, start, goal


def parse_solution(solution: list):
    actions = torch.asarray(solution, dtype=torch.int32).diff(dim=1)
    lookup = torch.tensor(
        [
            [0, 0],
            [-1, 0],
            [1, 0],
            [0, -1],
            [0, 1],
        ],
        dtype=torch.int32,
    ).view(5, 1, 1, 2)
    act_id = (actions == lookup).all(-1).to(torch.uint8).argmax(0)
    return act_id.transpose(0, 1)


def example():
    timelimit = 0.01
    is_free, start, goal = load_example()
    solution = lacam.solve(is_free, start, goal, timelimit)
    if not solution:
        print("failed with timelimit", timelimit)
        return

    actions = parse_solution(solution)
    torch.save(
        (torch.asarray(start), torch.asarray(goal), actions, torch.tensor([-1])),
        "ex_lacam_solution.pt",
    )
    print("solved with timelimit", timelimit)


if __name__ == "__main__":
    example()
