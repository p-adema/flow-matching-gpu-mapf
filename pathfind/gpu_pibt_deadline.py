# WORK IN PROGRESS: it's functional, but not very pretty.
import time
from typing import NamedTuple

import cuda.bindings.driver as cuda  # ty:ignore[unresolved-import]
import cutlass
import torch
from cutlass import cute

import dijkstra


class RNG(NamedTuple):
    seed: cutlass.Uint64 = cutlass.Uint64(42)
    # Workaround compiler error, I reported it at https://github.com/NVIDIA/cutlass/issues/3312
    splitmix_0: cutlass.Uint64 = cutlass.Uint64(0x9E3779B97F4A7C15)
    splitmix_1: cutlass.Uint64 = cutlass.Uint64(0xBF58476D1CE4E5B9)
    splitmix_2: cutlass.Uint64 = cutlass.Uint64(0x94D049BB133111EB)
    perf_counter: cute.Tensor | None = None

    def init_state(self) -> cute.Tensor:
        z = self.seed + cutlass.Uint64(cute.arch.thread_idx()[0])
        z = z + cutlass.Uint64(cute.arch.block_idx()[0] * cute.arch.block_dim()[0])
        z = z + self.splitmix_0
        z = (z ^ (z >> 30)) * self.splitmix_1
        z = (z ^ (z >> 27)) * self.splitmix_2
        z = z ^ (z >> 31)
        state = cute.make_rmem_tensor(3, cute.Uint64)
        state[0] = state[1] = z
        state[2] = 0
        return state

    @cute.jit
    def random_priority(
        self, state: cute.Tensor, dst: cutlass.Int32 | None
    ) -> cutlass.Uint32:
        def rotl(x, k: int, width: int = 64):
            return (x << k) | (x >> (width - k))  # ty:ignore[unsupported-operator]

        if state[2] == 0:
            s0, s1 = state[0], state[1]
            state[2] = rotl(s0 + s1, 17) + s0  # ty:ignore[unsupported-operator]
            s1 ^= s0  # ty:ignore[unsupported-operator]
            state[0] = rotl(s0, 49) ^ s1 ^ (s1 << 21)  # ty:ignore[unsupported-operator, invalid-argument-type]
            state[1] = rotl(s1, 28)

        if cutlass.const_expr(dst is not None):
            log_distance = cute.math.log2(cutlass.Float32(dst + 1), fastmath=True)  # ty:ignore[unsupported-operator]
            dist_bits = min(cutlass.Int32(log_distance), 0b111)
            prio = (dist_bits << 8) | (state[2] & 0b111_1111_1111)  # ty:ignore[unsupported-operator, unsupported-operator]
        else:
            prio = state[2] & 0b111_1111_1111  # ty:ignore[unsupported-operator]

        # 0x7FF is reserved for trailing max makespan (must move) priority
        prio = min(prio, 0x7FE)

        state[2] >>= 16  # ty:ignore[unsupported-operator]

        # 11 bits for random prio, 10 bits for agent nr, 11 bits for inheritance
        return cutlass.Uint32(
            (prio << 21) | (cute.arch.thread_idx()[0] << 11) | 16 | 0x400
        )


class Flags(NamedTuple):
    # [Outer running, Inner running, Plan failure, Deadline, Output side]
    inner: cute.Tensor

    @classmethod
    def new_in(cls, alloc: cutlass.utils.SmemAllocator):
        flags = alloc.allocate_tensor(cutlass.Int32, cute.make_layout(5))
        flags[3] = 0
        flags[4] = 0
        return cls(flags)

    def reset_not_at_goal(self):
        self.inner[0] = cutlass.Int32(0)

    def mark_not_at_goal(self):
        self.inner[0] = cutlass.Int32(1)

    def check_any_not_at_goal(self):
        return self.inner[0] == 1

    def reset_action_changed(self):
        self.inner[1] = cutlass.Int32(0)

    def mark_action_changed(self):
        self.inner[1] = cutlass.Int32(1)

    def check_any_changed_action(self):
        return self.inner[1] == 1

    def reset_makespan_failed(self):
        self.inner[2] = cutlass.Int32(0)

    def mark_makespan_failed(self):
        self.inner[2] = cutlass.Int32(1)

    def check_any_makespan_failed(self):
        return self.inner[2] == 1

    def set_deadline_elapsed(self):
        self.inner[3] = cutlass.Int32(1)

    def check_any_deadline_elapsed(self):
        return self.inner[3] == 1

    def get_output_side(self):
        return self.inner[4]

    def set_output_side(self, side: cutlass.Int32 | int):
        self.inner[4] = cutlass.Int32(side)

    def reset_cost(self):
        self.inner[5] = cutlass.Int32(0)

    def add_cost(self, cost: int):
        cute.arch.atomic_add(
            self.inner.iterator + 5,  # ty:ignore[unsupported-operator]
            cutlass.Int32(cost),
            sem="relaxed",
            scope="cta",
        )

    def read_sum_of_cost(self):
        return self.inner[5]


class Deadline(NamedTuple):
    deadline_time_nanoseconds: cutlass.Int64

    @staticmethod
    def get_time() -> cutlass.Int64:
        t = cutlass.Int64(cute.arch.nvvm.read_ptx_sreg_globaltimer(cute.arch.T.i64()))
        return t

    @classmethod
    def set(cls, max_duration_microseconds: cutlass.Int64):
        deadline_time_nanoseconds = cls.get_time() + 1000 * max_duration_microseconds
        return cls(deadline_time_nanoseconds)

    def is_elapsed(self):
        return self.get_time() > self.deadline_time_nanoseconds


class PIBTKernel:
    @cute.jit
    def __call__(
        self,
        start: cute.Tensor,  # [A, 2]
        goal: cute.Tensor,  # [A, 2]
        pref: cute.Tensor,  # [T, H, W, A, 5]
        actions: cute.Tensor,  # [N, 2, T, A]
        costs: cute.Tensor,  # [N, 2]
        max_makespan: cutlass.Int32,  # == T, just dynamic to prevent unrolling
        max_duration_microseconds: cutlass.Int64,
        rng: RNG,
        stream: cuda.CUstream,
        prioritize_goal_distance: cutlass.Constexpr[bool] = False  # ty:ignore[invalid-parameter-default]
    ):
        if cutlass.const_expr(cute.size(start, mode=[0]) > 1024):
            raise ValueError("Too many agents, can't handle more than 1024 agents")
        if cutlass.const_expr(cute.size(pref, mode=[1]) >= 2**16):
            raise ValueError("Too tall map, height can't fit in u16")
        if cutlass.const_expr(cute.size(pref, mode=[2]) >= 2**16):
            raise ValueError("Too wide map, width can't fit in u16")
        N = cute.size(actions, mode=[0])
        A = cute.size(pref, mode=[3])

        self._kernel(
            start,
            goal,
            pref,
            actions,
            costs,
            max_makespan,
            max_duration_microseconds,
            rng,
            prioritize_goal_distance,
        ).launch(
            grid=(N, 1, 1),  # persistent kernels
            block=(A, 1, 1),  # number of threads
            stream=stream,
        )

    @cute.kernel
    def _kernel(
        self,
        g_start: cute.Tensor,  # [A, 2]
        g_goal: cute.Tensor,  # [A, 2]
        g_pref: cute.Tensor,  # [T, H, W, A, 5]
        g_actions: cute.Tensor,  # [N, 2, T, A]
        g_costs: cute.Tensor,  # [N, 2]
        max_makespan: cutlass.Int32,
        max_duration_microseconds: cutlass.Int64,
        rng: RNG,
        prioritize_goal_distance: cutlass.Constexpr[bool]
    ):
        deadline = Deadline.set(max_duration_microseconds)

        H = cute.size(g_pref, mode=[1])
        W = cute.size(g_pref, mode=[2])

        alloc = cutlass.utils.SmemAllocator()
        s_grid = alloc.allocate_tensor(cutlass.Uint32, cute.make_layout((H, W)))

        grid_nr = cute.arch.block_idx()[0]
        agent = cute.arch.thread_idx()[0]
        r_start = cute.make_rmem_tensor(2, cutlass.Int16)
        r_goal = cute.make_rmem_tensor(2, cutlass.Int16)
        cute.autovec_copy(src=g_start[agent, None], dst=r_start)
        cute.autovec_copy(src=g_goal[agent, None], dst=r_goal)
        r_goal = (cutlass.Int32(r_goal[0]) << 16) | (cutlass.Int32(r_goal[1]))
        rng_state = rng.init_state()
        flags = Flags.new_in(alloc)

        cute.arch.sync_threads()
        while not flags.check_any_deadline_elapsed():
            timestep = 0
            cost = 0
            if agent == 0:
                flags.mark_not_at_goal()
                flags.reset_makespan_failed()
                flags.reset_cost()

            cute.arch.sync_threads()
            r_pos = (cutlass.Int32(r_start[0]), cutlass.Int32(r_start[1]))

            while (
                timestep < max_makespan
                and flags.check_any_not_at_goal()
                and not flags.check_any_makespan_failed()
            ):
                flat_grid = cute.group_modes(s_grid, begin=0, end=2)
                for i in range(
                    agent,
                    cute.size(flat_grid),
                    cute.arch.block_dim()[0],
                ):
                    flat_grid[i] = 0
                cute.arch.sync_threads()
                if agent == 0:
                    flags.mark_action_changed()
                    flags.reset_not_at_goal()

                r_pref_ext_i8 = cute.make_rmem_tensor(8, cutlass.Int8)
                cute.autovec_copy(
                    src=g_pref[timestep, r_pos[0], r_pos[1], agent, None],
                    dst=r_pref_ext_i8,
                )
                num_valid = cutlass.Int32(r_pref_ext_i8[7])
                # does the makespan require movement?
                can_stand_still = cutlass.Int32(r_pref_ext_i8[6])
                r_pref_ext = cute.make_rmem_tensor(6, cutlass.Int32)
                for i in cutlass.range_constexpr(5):  # ty:ignore[not-iterable]
                    r_pref_ext[i] = cutlass.Int32(r_pref_ext_i8[i])
                r_pref_ext[num_valid] = 0

                if num_valid == 0:
                    flags.mark_makespan_failed()

                act_nr = cutlass.Int32(r_pref_ext[0])
                next_pref_idx = 1

                if cutlass.const_expr(prioritize_goal_distance):
                    dst = abs(r_pos[0] - (r_goal >> 16))  # ty:ignore[unsupported-operator]
                    dst += abs(r_pos[1] - (r_goal & 0x0000_FFFF))  # ty:ignore[unsupported-operator]
                else:
                    dst = None
                priority = rng.random_priority(rng_state, dst=dst)
                illegal_swap = -1

                cute.arch.sync_threads()
                while (
                    flags.check_any_changed_action()
                    and not flags.check_any_makespan_failed()
                ):
                    cute.arch.sync_threads()
                    if agent == 0:
                        flags.reset_action_changed()
                    cute.arch.sync_threads()

                    grid_prio = s_grid[r_pos]
                    inh_priority, inh_illegal_swap = self._inherit_from(grid_prio)
                    if grid_prio != 0 and inh_priority > priority:
                        priority, illegal_swap = inh_priority, inh_illegal_swap
                        act_nr = cutlass.Int32(r_pref_ext[0])
                        next_pref_idx = 1

                    if priority & cute.Uint32(0x600) == cute.Uint32(0x400):
                        # We are an original, need to indicate illegal swap
                        priority &= cute.Uint32(0xFFFFFC00)
                        priority |= cute.Uint32(16 + act_nr)

                    act_y, act_x = self._action_lookup(act_nr)
                    next_pos = (r_pos[0] + act_y, r_pos[1] + act_x)
                    ptr = cute.local_tile(s_grid, (1, 1), next_pos).iterator
                    destination_priority = cute.arch.atomic_max(
                        ptr, priority, sem="relaxed", scope="cta"
                    )
                    if priority != destination_priority:
                        flags.mark_action_changed()

                    if priority < destination_priority or act_nr == illegal_swap:
                        #    Collision                 or       swap,   next preference
                        act_nr = cutlass.Int32(r_pref_ext[next_pref_idx])
                        next_pref_idx += 1

                        if next_pref_idx > num_valid:
                            # We ran out of actions, must force a change
                            flags.mark_action_changed()
                            # We will increase in priority, no longer inheritor
                            illegal_swap = -1

                            if can_stand_still:
                                # We are an inheritor, so we need to signal 'backtrack',
                                # must stand still v.s. others of the same origin.
                                priority |= cute.Uint32(0x7FF)
                                act_nr = cutlass.Int32(0)
                                next_pref_idx = num_valid
                            else:
                                high_prio = cutlass.Uint32(
                                    0xFFE00000
                                    | (cute.arch.thread_idx()[0] << 11)
                                    | 16
                                    | 0x400
                                )
                                if priority >= high_prio:
                                    flags.mark_makespan_failed()
                                priority = high_prio
                                act_nr = cutlass.Int32(r_pref_ext[0])
                                next_pref_idx = 1

                    cute.arch.sync_threads()

                if (r_pos[0] << 16) | r_pos[1] != r_goal:
                    cost = timestep + 1
                    flags.mark_not_at_goal()

                if deadline.is_elapsed():
                    flags.mark_makespan_failed()
                    flags.set_deadline_elapsed()

                cute.arch.sync_threads()
                act_y, act_x = self._action_lookup(act_nr)
                r_pos = (r_pos[0] + act_y, r_pos[1] + act_x)
                g_actions[grid_nr, flags.get_output_side(), timestep, agent] = act_nr

                timestep += 1

            if (
                not flags.check_any_not_at_goal()
                and not flags.check_any_makespan_failed()
            ):
                warp_cost = cute.arch.warp_redux_sync(cost, "add")
                if agent % 32 == 0:
                    flags.add_cost(warp_cost)
                cute.arch.sync_threads()

                if agent == 0:
                    if cutlass.const_expr(rng.perf_counter is not None):
                        cute.arch.atomic_add(
                            rng.perf_counter.iterator,  # ty:ignore[invalid-argument-type]
                            cutlass.Int32(1),
                            sem="relaxed",
                            scope="gpu",
                        )

                    side = flags.get_output_side()
                    sum_of_cost = flags.read_sum_of_cost()
                    other_soc = g_costs[grid_nr, 1 - side]
                    if other_soc < 0 or other_soc > sum_of_cost:  # ty:ignore[unsupported-operator]
                        g_costs[grid_nr, side] = sum_of_cost  # ty:ignore[invalid-assignment]
                        g_costs[grid_nr, 1 - side] = cutlass.Int32(-99)
                        flags.set_output_side(1 - side)

    @staticmethod
    @cute.jit
    def _inherit_from(grid_prio):
        prio = grid_prio - 1
        illegal_swap = 0

        if grid_prio & 0x400 != 0:
            # We are inheriting from the original, must determine which move is a swap.
            # We set our 'original' bit to zero and the 'inheritance' bits to 0x3FF
            prio = (grid_prio ^ 0x400) | 0x3FE
            original_move = grid_prio & 0b111
            illegal_swap = cutlass.Int32(1 + ((original_move - 1) ^ 1))
        else:
            pass
            # We are inheriting from an inheritor, swap detection is implied.

        return prio, illegal_swap

    @staticmethod
    @cute.jit
    def _action_lookup(action_nr):
        x, y = 0, 0
        if action_nr == 1:
            x = -1
        if action_nr == 2:
            x = 1
        if action_nr == 3:
            y = -1
        if action_nr == 4:
            y = 1
        return x, y


def load_example_preferences(flow_heur: bool = True) -> tuple[torch.Tensor, ...]:
    T = 40
    H = W = 20
    A = 64
    grids = cutlass.utils.HardwareInfo().get_device_multiprocessor_count()
    if A <= 768:
        grids *= 2 * 768 // A

    problem = torch.load("ex_problem.pt", map_location="cpu")
    valid_mask = problem["meta"]["valid_mask"][..., 2:].view(T, H, W, 5, A)
    start = valid_mask[0].any(-2).movedim(-1, 0).nonzero()[:, 1:].to(torch.int16)
    goal = valid_mask[-1].any(-2).movedim(-1, 0).nonzero()[:, 1:].to(torch.int16)
    if flow_heur:
        pref = torch.load("samples_empty_map_v1s.pt", map_location="cpu")[0]
        pref = torch.where(valid_mask, pref[..., 2:].view(T, H, W, 5, A), -torch.inf)
        pref_ext = torch.full((T, H, W, A, 8), -1, dtype=torch.int8)
        pref_ext[..., :5] = pref.transpose(-1, -2).argsort(descending=True)
        pref_ext[..., -1] = valid_mask.to(torch.int8).sum(3)
        pref_ext[..., -2] = valid_mask[:, :, :, 0].to(torch.int8)
    else:
        is_free = valid_mask[:, :, :, 0, :].any(-1).any(0)
        dist = dijkstra.dijkstra(is_free)
        pref_ext = dijkstra.single_agent_preferences(dist, goal.int())
        pref_ext = pref_ext.expand(T, -1, -1, -1, -1)

    actions = torch.full((grids, 2, T, A), -99, dtype=torch.int32)
    costs = torch.full((grids, 2), -99, dtype=torch.int32)
    return (
        start.contiguous().cuda(),
        goal.contiguous().cuda(),
        pref_ext.cuda(),
        actions.cuda(),
        costs.cuda(),
    )


def load_specific_preferences(
    path: str, flow_heur: bool = True
) -> tuple[torch.Tensor, ...]:
    vals = torch.load(path, weights_only=True, map_location="cuda")
    start, goal, pref = vals["start"], vals["goal"], vals["pref"][0]
    dist = torch.abs(start - goal)
    print(f"Makespan LB = {dist.max()}, SoC LB = {dist.sum()}")
    # start = start[:64]
    # goal = goal[:64]
    # pref = pref[..., :64, :]
    # print(start.shape, goal.shape, pref.shape)
    T, H, W, A, _8 = pref.shape
    if not flow_heur:
        is_free = torch.load("maps/empty-room.pt")
        dist = dijkstra.dijkstra(is_free)
        pref = dijkstra.single_agent_preferences(dist, goal.cpu().int())
        pref = pref.expand(T, -1, -1, -1, -1).cuda()
    grids = cutlass.utils.HardwareInfo().get_device_multiprocessor_count()
    if A <= 768:
        grids *= 2 * 768 // A
    actions = torch.full((grids, 2, T, A), -99, dtype=torch.int32).cuda()
    costs = torch.full((grids, 2), -99, dtype=torch.int32).cuda()
    return start, goal, pref, actions, costs


def example():
    torch_stream = torch.cuda.current_stream()
    stream = cuda.CUstream(torch_stream.cuda_stream)
    # start, goal, pref, actions, costs = load_example_preferences(flow_heur=True)
    path = "samples/empty-room/1/0.pt"  # noqa: E501
    start, goal, pref, actions, costs = load_specific_preferences(path, flow_heur=False)

    align = 16
    cu_start = cute.runtime.from_dlpack(start, assumed_align=align)
    cu_goal = cute.runtime.from_dlpack(goal, assumed_align=align)
    cu_pref = cute.runtime.from_dlpack(pref, assumed_align=align)
    cu_actions = cute.runtime.from_dlpack(actions, assumed_align=align)
    cu_costs = cute.runtime.from_dlpack(costs, assumed_align=align)
    max_makespan = pref.size(0)

    counter = torch.zeros((1,), dtype=torch.int32).cuda()
    cu_counter = cute.runtime.from_dlpack(counter, assumed_align=align)
    # 1 iter ~= 2 us
    max_duration_microseconds = 200
    rng = RNG(perf_counter=cu_counter)
    kernel_args = (
        cu_start,
        cu_goal,
        cu_pref,
        cu_actions,
        cu_costs,
        max_makespan,
        max_duration_microseconds,
        rng,
        stream,
    )

    kernel = cute.compile[cute.PtxasOptions("--maxrregcount=40")](
        PIBTKernel(), *kernel_args, True
    )
    print(f"Starting... ({len(costs)} PIBT runs)")
    print("first run")
    start_time = time.perf_counter()
    kernel(*kernel_args)
    torch.cuda.synchronize()
    print(f"{(time.perf_counter() - start_time) * 1000:.2f}ms")
    costs.fill_(-99)
    actions.fill_(-99)
    counter.fill_(0)
    torch.cuda.synchronize()
    print("second run, timed!")
    start_time = time.perf_counter()
    kernel(*kernel_args)
    torch.cuda.synchronize()
    print(f"{(time.perf_counter() - start_time) * 1000:.2f}ms")
    costs = costs.flatten(0, 1)
    actions = actions.flatten(0, 1)
    print(costs.shape, costs)
    best_idx = torch.where(costs == -99, torch.inf, costs).argmin()
    print(f"{best_idx=} {costs[best_idx]=}")
    print(f"{counter.item() / 1e3}K iterations")
    torch.save(
        (start, goal, actions, costs),
        "ex_solve.pt",
    )


if __name__ == "__main__":
    example()
    print("Done")
