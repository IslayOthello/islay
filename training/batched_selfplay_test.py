"""Verify whole-cohort generation and byte-identical replay after resume."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("worker", "verifier", "model"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--checkpoint")
    parser.add_argument("--backend", default="torch-mps")
    parser.add_argument("--openings")
    args = parser.parse_args()
    script = Path(__file__).with_name("batched_selfplay.py")
    command = [sys.executable, "-B", str(script), "--worker", args.worker, "--verifier", args.verifier,
               "--model", args.model, "--backend", args.backend, "--workers", "4"]
    if args.checkpoint:
        command.extend(("--checkpoint", args.checkpoint))
    if args.openings:
        command.extend(("--openings", args.openings, "--opening-prob", "1"))

    def generate(path, games):
        subprocess.run([*command, "--output", str(path), "--games", str(games), "--simulations", "8"],
                       check=True, timeout=120)
        return {sample.parent.name: sample.read_bytes() for sample in path.glob("shard-*/samples.bin")}

    with tempfile.TemporaryDirectory(prefix="islay-batch-test-") as directory:
        root = Path(directory)
        fresh = generate(root / "fresh", 8)
        first = generate(root / "resumed", 4)
        resumed = generate(root / "resumed", 8)
        assert len(fresh) == 2 and len(first) == 1
        assert first == {name: resumed[name] for name in first}
        assert resumed == fresh

        single = root / "single" / "data.bin"
        single_command = [*command, "--output", str(single), "--games", "8", "--simulations", "8", "--max-mib", "1"]
        result = subprocess.run(single_command, check=True, capture_output=True, text=True, timeout=120)
        events = [json.loads(line) for line in result.stdout.splitlines() if line.startswith('{"generated_games"')]
        assert [event["generated_games"] for event in events] == [4, 8]
        assert events[-1]["percent"] == 100.0 and events[-1]["eta_seconds"] == 0.0
        expected = b"".join(fresh[name] for name in sorted(fresh))
        assert single.read_bytes() == expected and list(single.parent.iterdir()) == [single]
        duplicate = subprocess.run(single_command, capture_output=True, text=True, timeout=120)
        assert duplicate.returncode and "replay output already exists" in duplicate.stderr
        assert single.read_bytes() == expected

        large = [*command, "--output", str(root / "large.bin"), "--games", "8",
                 "--simulations", "50000", "--worker-mib", "4"]
        rejected = subprocess.run(large, capture_output=True, text=True, timeout=120)
        assert rejected.returncode and "need --worker-mib" in rejected.stderr
        assert not (root / "large.bin").exists()
    print("Batched replay, resume and single-file checks passed")


if __name__ == "__main__":
    main()
