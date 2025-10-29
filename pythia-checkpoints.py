from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from subprocess import DEVNULL, Popen

from tqdm import tqdm


def pythia_checkpoint_sampling(max_steps=143000):
    checkpoints = set()

    # Very early steps
    early_steps = [0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512]
    checkpoints.update(early_steps)

    # Every 10k steps from 1k onwards
    regular = range(1000, max_steps + 1, 10000)
    checkpoints.update(regular)

    # Ensure we get the final checkpoint
    checkpoints.add(max_steps)
    checkpoints.add(93000)
    checkpoints.update([92000])
    checkpoints.update(range(94000, 101_000, 1000))

    return sorted(list(checkpoints))


def run_command(step, _cuda):
    proc = Popen(
        [
            "python",
            "/home/baber/gpt-neox/compare_script.py",
            "--step",
            str(step),
            "--cuda",
            str(_cuda),
        ],
        stdout=DEVNULL,
        stderr=DEVNULL,
    )
    proc.wait()
    return str(step), _cuda


def read_already_done(dir):
    import json
    from pathlib import Path

    done_steps = set()
    files = Path(dir).glob("*.jsonl")
    for file in files:
        with open(file, "r") as f:
            for line in f:
                record = json.loads(line)
                done_steps.add(record["step"])
    return done_steps


if __name__ == "__main__":
    already_done = read_already_done("checkpoint_comparisons")
    print(f"Already done {len(already_done)} checkpoints.")
    checkpoints = [
        ckpt for ckpt in pythia_checkpoint_sampling(143000) if ckpt not in already_done
    ]
    print(checkpoints)
    pbar = tqdm(total=len(checkpoints))
    print(f"Need to do {len(checkpoints)} checkpoints.")
    paths = checkpoints
    save_path = "checkpoint_comparisons"

    max_workers = 8
    int_queue = deque([0, 1, 2, 3, 4, 5, 6, 7])

    # Keep track of paths that still need to be processed
    pending_paths = deque(paths)

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {}

        # Submit initial batch - pair each path with an int from queue
        while pending_paths and int_queue:
            path = pending_paths.popleft()
            num = int_queue.popleft()
            future = executor.submit(run_command, path, num)
            futures[future] = (path, num)

        # Process as they complete
        while futures:
            for future in as_completed(futures):
                path, used_num = futures.pop(future)
                result, num_cuda = future.result()
                # print(result.decode("utf-8"))
                pbar.update(1)

                # Return the resource to the queue
                int_queue.append(num_cuda)

                # Submit a new task if there are pending paths and available resources
                if pending_paths and int_queue:
                    next_path = pending_paths.popleft()
                    next_num = int_queue.popleft()
                    new_future = executor.submit(run_command, next_path, next_num)
                    futures[new_future] = (next_path, next_num)
