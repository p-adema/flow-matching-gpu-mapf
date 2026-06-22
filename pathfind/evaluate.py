import argparse
import time
from pathlib import Path
from functools import partial

import baseline_lacam3
import cuda.bindings.driver as cuda  # ty:ignore[unresolved-import]
import cutlass
import dijkstra
import gpu_pibt_deadline
import pogema
import polars as pl
import torch
import tqdm
from cutlass import cute


class Lacam3Solver:
    def __init__(self, map_path: Path, example_problem_path: Path):
        is_free = torch.load(map_path, weights_only=True, map_location="cpu")
        assert example_problem_path.exists()
        self.is_free = torch.where(is_free, 0, -1).tolist()
        self._solve = baseline_lacam3.lacam.solve

    def solve(self, sample_path: Path, approx_timelimit_ms: float):
        vals = torch.load(sample_path, weights_only=True, map_location="cpu")
        start, goal = vals["start"].tolist(), vals["goal"].tolist()
        solution = self._solve(self.is_free, start, goal, approx_timelimit_ms / 1_000)
        if not solution:
            return None
        actions = baseline_lacam3.parse_solution(solution)
        return actions


class MPIBTSolver:
    def __init__(
        self,
        map_path: Path,
        example_sample_path: Path,
        flow_heur: bool = True,
        goal_dist: bool = False,
    ):
        self.heur_cache: torch.Tensor | None = None
        torch_args, kernel_args = self.prepare_args(example_sample_path, 1.0)
        self.kernel = cute.compile[cute.PtxasOptions("--maxrregcount=40")](
            gpu_pibt_deadline.PIBTKernel(), *kernel_args, goal_dist
        )
        self.pref_shape = torch_args[3].shape

        if not flow_heur:
            is_free = torch.load(map_path)
            self.dist = dijkstra.dijkstra(is_free)
            self.heur_cache = dijkstra.cached_agent_preferences(self.dist)

    def solve(self, sample_path: Path, approx_timelimit_ms: float):
        torch_args, kernel_args = self.prepare_args(sample_path, approx_timelimit_ms)
        self.kernel(*kernel_args)
        torch.cuda.synchronize()
        actions = torch_args[4].flatten(0, 1)
        costs = torch_args[5].flatten(0, 1).cpu()
        low_cost = torch.min(torch.where(costs == -99, 99999999, costs), dim=0)
        if low_cost.values >= 99999999:
            # print(f"failed {sample_path} with {approx_timelimit_ms=}")
            return None
        return actions[low_cost.indices].cpu()

    def prepare_args(self, sample_path: Path, approx_timelimit_ms: float):
        vals = torch.load(sample_path, weights_only=True, map_location="cuda")
        start, goal = vals["start"], vals["goal"]
        if self.heur_cache is not None:
            T, _H, _W, A, _8 = self.pref_shape
            g = goal.to(device="cpu", dtype=torch.int32)
            pref = self.heur_cache[:, :, g[:, 0], g[:, 1]]
            # alt_pref = dijkstra.single_agent_preferences(self.dist, goal.cpu().int())

            pref = pref.expand(T, -1, -1, -1, -1).cuda()
            assert pref.shape == self.pref_shape
        else:
            pref = vals["pref"][0]
            T, _H, _W, A, _8 = pref.shape
        grids = cutlass.utils.HardwareInfo().get_device_multiprocessor_count()
        if A <= 768:
            grids *= 768 // A
        actions = torch.full((grids, 2, T, A), -99, dtype=torch.int32).cuda()
        costs = torch.full((grids, 2), -99, dtype=torch.int32).cuda()
        torch_stream = torch.cuda.current_stream()
        stream = cuda.CUstream(torch_stream.cuda_stream)
        keepalive = (torch_stream, start, goal, pref, actions, costs)
        kernel_args = (
            cute.runtime.from_dlpack(start),
            cute.runtime.from_dlpack(goal),
            cute.runtime.from_dlpack(pref),
            cute.runtime.from_dlpack(actions),
            cute.runtime.from_dlpack(costs),
            T,
            int(approx_timelimit_ms * 1_000),
            gpu_pibt_deadline.RNG(),
            stream,
        )
        torch.cuda.synchronize()
        return keepalive, kernel_args


SOLVERS = {
    "lacam3": Lacam3Solver,
    "mpibt-flow": partial(MPIBTSolver, flow_heur=True),
    "mpibt-flow-dist": partial(MPIBTSolver, flow_heur=True, goal_dist=True),
    "mpibt-dijkstra": partial(MPIBTSolver, flow_heur=False),
    "mpibt-dijkstra-dist": partial(MPIBTSolver, flow_heur=False, goal_dist=True),
}


class QualityCalculator:
    def __init__(self, map_path: Path, sample_path: Path):
        self.grid = torch.where(torch.load(map_path), 0, 1)
        vals = torch.load(sample_path, weights_only=True, map_location="cpu")
        self.start, self.goal = vals["start"], vals["goal"]
        max_steps = vals["pref"].size(1)
        dist = torch.abs(self.start - self.goal)
        self.makespan_lb = dist.max()
        self.soc_lb = dist.sum()
        cfg = pogema.GridConfig(
            map=self.grid.tolist(),
            num_agents=64,
            observation_type="MAPF",
            on_target="nothing",
            collision_system="soft",
            max_episode_steps=max_steps,
            agents_xy=self.start.tolist(),
            targets_xy=self.goal.tolist(),
        )
        self.env = pogema.pogema_v0(cfg)
        self.paths = (map_path, sample_path)

    def run(self, actions: torch.Tensor | None) -> tuple[int, int]:
        if actions is None:
            return -1, -1
        _, info = self.env.reset()
        for t, a_t in enumerate(actions.clone()):
            obs, _, terminated, truncated, info = self.env.step(a_t)

            changed = torch.nonzero(a_t != actions[t]).flatten().tolist()
            if changed:
                error = ValueError(f"error {t=}: actions changed {changed}")
                for a in changed:
                    error.add_note(
                        f"\t{a} at {obs[a]['global_xy'][0] - 5}"
                        f" : {obs[a]['global_xy'][1] - 5} moving {actions[t, a]}"
                    )
                error.add_note(f"map: {self.paths[0]}")
                error.add_note(f"sample: {self.paths[1]}")
                err_path = Path("invalid-actions.pt").resolve()
                torch.save(
                    (self.grid, self.start, self.goal, actions), err_path
                )
                error.add_note(f"saved invalid trajectory to {err_path}")
                raise error

            if all(terminated) or all(truncated):
                break
        metrics = info[0]["metrics"]
        if metrics["CSR"] != 1.0:
            # Lacam3 can return results which require more than `max_steps` timesteps
            raise ValueError("error: not all agents achieved goal")

        assert metrics["ISR"] == 1.0, f"Failed {metrics}"
        return metrics["SoC"] / self.soc_lb, metrics["makespan"] / self.makespan_lb


def evaluate(solve_cls, map_path: Path, samples_dir: Path, output_path: Path, q=False):
    assert map_path.exists(), f"Must have is_free matrix at {map_path=}"
    assert samples_dir.is_dir(), f"Must have directory for samples at {samples_dir=}"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    solver = solve_cls(map_path, next(samples_dir.glob("*.pt")))
    timelimits = torch.logspace(-2, 2, steps=30).tolist()
    scores = []

    bar = tqdm.tqdm(sorted(samples_dir.glob("*.pt")), disable=q)
    for s_nr, sample_path in enumerate(bar):
        qual = QualityCalculator(map_path, sample_path)
        for approx_timelimit_ms in timelimits:
            start = time.perf_counter()
            actions = solver.solve(sample_path, approx_timelimit_ms)
            duration = time.perf_counter() - start
            try:
                soc, makespan = qual.run(actions)
            except ValueError:
                if not q:
                    print("Encountered error for", sample_path, approx_timelimit_ms)
                actions, soc, makespan = None, -2, -2
            scores.append(
                {
                    "sample_nr": s_nr,
                    "approx_timelimit_ms": approx_timelimit_ms,
                    "duration": duration,
                    "soc": soc,
                    "makespan": makespan,
                    "solved": actions is not None,
                }
            )

    pl.DataFrame(scores).write_csv(output_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--solver", choices=SOLVERS.keys(), default="lacam3")
    parser.add_argument("--map", type=Path, required=True)
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    evaluate(SOLVERS[args.solver], args.map, args.samples, args.output)
