"""
Collect training data using distill-lagat

The collection mechanism is based on distill-lagat/scripts/collect_expert_trajectories.py,
with some modifications on what data is saved.
"""

import csv
import numpy as np
from tqdm import tqdm
from loguru import logger
import pogema

import hydra
from hydra.utils import instantiate
from pathlib import Path

from lagat.run_planners import (
    get_solution_quality,
    run_full_horizon_planner as run_expert,
)
import h5py


def monkeypatch_lagat():
    # I don't want to keep a copy of lagat in this repository, so need to fix it
    # so that it works as a library instead of just as a script
    proj_path = Path(__file__).parent / "distill-lagat" / "pyproject.toml"
    proj_path = proj_path.resolve(strict=True)
    assert proj_path.exists(), "Make sure to clone submodules"
    orig_proj = proj_path.read_text()
    bad_torch = """torch = { index = "pytorch-cu130" }"""
    darwin_torch = (
        """torch = { index = "pytorch-cu130", marker = "sys_platform != 'darwin'" }"""
    )
    if bad_torch in orig_proj:
        proj_path.write_text(orig_proj.replace(bad_torch, darwin_torch))

    from lagat.interfaces import cpp_build_config

    cpp_build_config._find_repo_root = lambda _: proj_path.parent


monkeypatch_lagat()


def save_trajectory(all_observations, all_actions, out_path: str | Path, idx: int):
    assert len(all_observations[0]) + 2 <= 255, "Currently using uint8 storage"
    obstacles: npt.NDArray = all_observations[0][0]["global_obstacles"]
    all_actions = np.array(all_actions)
    obstacles = obstacles.astype(np.uint8)
    timesteps = len(all_observations)

    goal = obstacles.copy()
    for a, obs_a in enumerate(all_observations[0], start=2):
        x, y = obs_a["global_target_xy"]
        assert goal[x, y] == 0, "Can't be in a wall!"
        goal[x, y] = a

    traj = obstacles[None].repeat(timesteps, axis=0)
    act = np.full_like(traj, 5)
    for t, obs_t in enumerate(all_observations):
        for a, obs_a in enumerate(obs_t):
            x, y = obs_a["global_xy"]
            action = all_actions[t, a]
            assert traj[t, x, y] == 0, "Can't be in a wall!"
            assert action in (0, 1, 2, 3, 4), "Invalid action!"
            traj[t, x, y] = a + 2  # 0 = free, 1 = wall, 2+ = agent
            act[t, x, y] = action

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with h5py.File(out_path, "a") as out_file:
            item = out_file.create_group(str(idx))
            item["goal"] = goal
            item["traj"] = traj
            item["act"] = act
    except KeyboardInterrupt:
        out_path.unlink(missing_ok=True)
        raise


@hydra.main(
    version_base=None,
    config_path="distill-lagat/scripts/conf",
    config_name="collect_expert_trajectories",
)
def main(cfg):
    log_dir = Path(hydra.core.hydra_config.HydraConfig.get()["runtime"]["output_dir"])
    if cfg.save_animation:
        (log_dir / "animation").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(cfg.seed)
    expert = instantiate(cfg.expert)
    grid_config_generator = instantiate(cfg.grid_config)

    logger.info(f"start solving {cfg.num_samples} instances (seed {cfg.seed})")
    result_file_num = 0
    num_data = 0
    num_success = 0
    csv_path = log_dir / "solution_quality.csv"

    num_instances = 0
    with open(csv_path, "w", newline="") as csv_file:
        csv_writer = csv.DictWriter(
            csv_file,
            fieldnames=[
                "instance_id",
                "seed",
                "num_agents",
                "solved",
                "sum_of_costs",
                "sum_of_costs_lb",
                "sum_of_costs_subopt",
                "makespan",
                "makespan_lb",
                "makespan_subopt",
            ],
        )
        csv_writer.writeheader()
        grid_config = pogema.GridConfig(
            #             map="""
            # ....#...
            # ....#...
            # ........
            # ....#...
            # #.###...
            # ....##.#
            # ....#...
            # ........
            # """,
            # num_agents=4,
            # observation_type="MAPF",
            # on_target="nothing",
            # collision_system="soft",
            # max_episode_steps=32,
            #         map="""
            # #########################
            # #.....#...........#.....#
            # #..##...##..#.##..#.#.#.#
            # #..##.#.#.#.#.###.#.###.#
            # #.##..#.###.#.##..#.#.#.#
            # #.....#.....#...........#
            # ###.###.#######.######.##
            # #.....#.....#.....#.....#
            # #.#.#.#.###.#.###...###.#
            # #..##.#.###.#.#.#.#.#.#.#
            # #..##...###.#.###.#.###.#
            # #.....#...........#.....#
            # #####.####.######.#####.#
            # #.....#.....#.....#.....#
            # #..#..#..##.#..#..#.##..#
            # #.#.#...###.#..##.#..##.#
            # #..#..#.......#.#...###.#
            # #.....#.....#.....#.....#
            # #.#####.#########.#####.#
            # #...........#.....#.....#
            # #.##..#..##.#.##.....##.#
            # #.###.#.#.#.#..##.#.#...#
            # #.###.#.#.#...###.#..##.#
            # #.....#.....#.....#.....#
            # #########################
            # """,
            #         num_agents=96,
            map="""
    ....................
    ....................
    ....................
    ....................
    ....................
    ....................
    ....................
    ....................
    ....................
    ....................
    ....................
    ....................
    ....................
    ....................
    ....................
    ....................
    ....................
    ....................
    ....................
    ....................
            """,
    #         map="""
    # #########################
    # #.....#...........#.....#
    # #...........#.....#.....#
    # #.....#.....#.....#.....#
    # #.....#.....#.....#.....#
    # #.....#.....#...........#
    # ###.###.#######.######.##
    # #.....#.....#.....#.....#
    # #.....#.....#...........#
    # #.....#.....#.....#.....#
    # #...........#.....#.....#
    # #.....#...........#.....#
    # #####.####.######.#####.#
    # #.....#.....#.....#.....#
    # #.....#.....#.....#.....#
    # #...........#.....#.....#
    # #.....#.................#
    # #.....#.....#.....#.....#
    # #.#####.#########.#####.#
    # #...........#.....#.....#
    # #.....#.....#...........#
    # #.....#.....#.....#.....#
    # #.....#...........#.....#
    # #.....#.....#.....#.....#
    # #########################
    # """,
            num_agents=64,
            observation_type="MAPF",
            on_target="nothing",
            collision_system="soft",
            max_episode_steps=100,
        )
        Path(f"{log_dir}/lock").touch(exist_ok=False)
        with tqdm(total=cfg.num_samples, desc=f"gen #{cfg.seed}") as pbar:
            while num_success < cfg.num_samples:
                num_instances += 1
                seed = rng.integers(np.iinfo(np.int64).max)
                # grid_config = grid_config_generator(seed)
                env, all_actions, all_observations, all_terminated = run_expert(
                    expert,
                    grid_config=grid_config,
                    animation=cfg.save_animation,
                )
                if cfg.save_animation:
                    env.save_animation(log_dir / f"animation/{num_instances:06d}.svg")

                quality = get_solution_quality(
                    all_actions,
                    all_observations,
                    all_terminated,
                )
                csv_writer.writerow(
                    {
                        "instance_id": num_instances,
                        "seed": int(seed),
                        "num_agents": len(all_observations[0]),
                        **quality,
                    }
                )
                csv_file.flush()

                success = quality["solved"]
                if success:
                    num_data += len(all_observations)
                    save_trajectory(
                        all_observations,
                        all_actions,
                        f"{log_dir}/data.h5",
                        num_success,
                    )
                    num_success += 1
                pbar.set_postfix(
                    success_rate=f"{num_success / num_instances:.2f}",
                    num_data=num_data,
                    num_instances=num_instances,
                    result_file_num=result_file_num,
                )
                pbar.update(1 if success else 0)

    logger.info(
        f"{cfg.num_samples} samples ({num_data} configurations) were successfully added to the dataset"
    )

    logger.info(f"save data in {log_dir}")


if __name__ == "__main__":
    main()
