import os
import shutil
import random
from dataclasses import dataclass
import pyrallis


@dataclass
class Config:
    target_size: int
    seed: int = 0
    full_dataset: str = "trajectories"


def copy_random_files(src_dir, dest_dir, subset_size):
    if not os.path.isdir(src_dir):
        raise ValueError(f"Source directory does not exist: {src_dir}")

    files = sorted(
        filename
        for filename in os.listdir(src_dir)
        if filename.endswith(".npz") and os.path.isfile(os.path.join(src_dir, filename))
    )

    if not files:
        raise FileNotFoundError(f"No .npz files found in {src_dir}")
    if subset_size > len(files):
        raise ValueError(
            f"Requested {subset_size} files, but {src_dir} contains only {len(files)}"
        )

    selected_files = random.sample(files, subset_size)
    os.makedirs(dest_dir, exist_ok=True)
    for file in selected_files:
        src_path = os.path.join(src_dir, file)
        dest_path = os.path.join(dest_dir, file)
        shutil.copy2(src_path, dest_path)
        print(f"Copied: {file}")

    print(f"\nSuccessfully copied {subset_size} files to {dest_dir}")


@pyrallis.wrap()
def main(args: Config):
    random.seed(args.seed)
    source_dir, source_name = os.path.split(os.path.normpath(args.full_dataset))
    target_name = os.path.join(source_dir, source_name.split('_')[0] + f"_{args.target_size}_1")
    copy_random_files(args.full_dataset, target_name, args.target_size)


if __name__ == "__main__":
    main()
