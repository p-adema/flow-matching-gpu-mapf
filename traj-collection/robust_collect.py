from subprocess import run
from sys import argv, executable


seed = int(argv[1])

while True:
    print(f"===\nStarting collect with {seed=}\n===")
    run(
        [
            executable,
            "collect.py",
            "num_samples=500000",
            "save_animation=False",
            f"seed={seed}",
            "expert.cfg.timeouts=[5]",
        ]
    )
    seed += 1000
