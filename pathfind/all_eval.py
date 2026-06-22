import itertools
from pathlib import Path

import evaluate
import tqdm

for map_name in ("empty-room", "empty-map"):
    map_path = Path(f"maps/{map_name}.pt")
    # print("running baseline on", map_name)
    # evaluate.evaluate(
    #     evaluate.Lacam3Solver,
    #     map_path,
    #     Path(f"samples/{map_name}/1"),
    #     Path(f"scores/lacam3/{map_name}.csv"),
    #     q=True,
    # )
    for algo, small in tqdm.tqdm(
        list(
            itertools.product(
                (
                    # "mpibt-flow",
                    "mpibt-flow-dist",
                    # "mpibt-dijkstra",
                    "mpibt-dijkstra-dist",
                ),
                ("", "-s"),
            )
        ),
        desc=map_name,
    ):
        steps = (1, 2, 4, 8, 16) if "dijkstra" not in algo else (1,)
        for num_steps in tqdm.tqdm(steps, desc="steps"):
            evaluate.evaluate(
                evaluate.SOLVERS[algo],
                map_path,
                Path(f"samples/{map_name}{small}/{num_steps}"),
                Path(f"scores/{algo}/{map_name}{small}/{num_steps}.csv"),
                q=True,
            )
