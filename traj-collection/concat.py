import time

import pathlib
import h5py
import numpy.typing as npt
import tqdm
import argparse
import random
from h5py import File


def load(
    path: str, crop: tuple[int, int]
) -> tuple[npt.NDArray, npt.NDArray, npt.NDArray]:
    with h5py.File(path) as file:
        return (
            file["traj"][:, crop[0] : crop[1], crop[0] : crop[1]],
            file["goal"][crop[0] : crop[1], crop[0] : crop[1]],
            file["act"][:, crop[0] : crop[1], crop[0] : crop[1]],
        )


def try_save(
    crop: tuple[int, int],
    failures: int,
    file: str,
    item: File,
    out: File,
) -> int:
    try:
        traj, goal, act = load(file, crop)
    except OSError:
        print("Invalid file", file)
        raise

    for _ in range(5):
        try:
            item["traj"] = traj
            item["goal"] = goal
            item["act"] = act
            break
        except OSError:
            time.sleep(0.01)
            out.flush()
    else:
        print(f"Failed to save {file} to {item=}")
        failures += 1
        if failures >= 5:
            raise ValueError
    return failures


def main(
    out_path: pathlib.Path,
    in_dirs: list[pathlib.Path],
    train_size: int,
    crop: tuple[int, int],
):
    files: list[str] = []
    print("Finding files...")
    for directory in in_dirs:
        before = len(files)
        # files.extend(map(str, directory.glob("*/data/*.h5")))
        files.extend(directory.read_text().splitlines())
        print(directory.resolve(), "->", len(files) - before, ".h5 files")

    # random.seed(42)
    # random.shuffle(files)

    failures = 0
    with h5py.File(out_path, "w") as out:
        train = out.create_group("train", track_order=True, track_times=False)
        for i in tqdm.trange(train_size, desc="Train"):
            item = train.create_group(str(i), track_order=False, track_times=False)
            failures = try_save(crop, failures, files[i], item, out)

        test = out.create_group("test", track_order=True, track_times=False)
        for ip, i in enumerate(tqdm.trange(train_size, len(files), desc="Test")):
            item = test.create_group(str(ip), track_order=False, track_times=False)
            failures = try_save(crop, failures, files[i], item, out)

    print(len(files), "trajectories stacked into", out_path.resolve())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_path", type=pathlib.Path, required=True)
    parser.add_argument("in_dirs", nargs="+", type=pathlib.Path)
    parser.add_argument("--train_size", type=int, default=2_000_000)
    parser.add_argument("--crop", type=int, nargs=2, default=[5, 25])
    args = parser.parse_args()
    main(args.out_path, args.in_dirs, args.train_size, tuple(args.crop))
