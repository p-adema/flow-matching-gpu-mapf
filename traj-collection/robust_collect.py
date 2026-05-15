from subprocess import run
from sys import argv

seed = int(argv[1])

while True:
    print(f"Starting collect with {seed=}")
    run(
        [
            "uv",
            "run",
            "traj-collection/collect.py",
            "num_samples=500000",
            "save_animation=False",
            f"seed={seed}",
            "expert.cfg.timeouts=[30]",
        ]
    )
    seed += 10
