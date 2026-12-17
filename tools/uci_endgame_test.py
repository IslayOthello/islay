"""Run with python3 tools/uci_endgame_test.py build/islay."""

import asyncio
import sys
from pathlib import Path


FEN = "XXOO-XO-XXXXXXO-O-OXXX---OXXOXX--XXOXO--OOOOOOO-XXXXXXX-XXXXX--- X"
LEGAL_MOVES = {"e1", "h1", "h2", "b3", "h3", "a4", "a5", "g5", "h5", "h7"}


async def test(binary):
    engine = await asyncio.create_subprocess_exec(
        str(binary.resolve()), stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE
    )

    async def send(*commands):
        engine.stdin.write(("\n".join(commands) + "\n").encode())
        await engine.stdin.drain()

    async def read_until(prefix):
        lines = []
        while line := await engine.stdout.readline():
            lines.append(line.decode().strip())
            if lines[-1].startswith(prefix):
                return lines
        raise AssertionError(f"Engine exited before {prefix!r}: {lines}")

    async def bestmove(reason):
        lines = await read_until("bestmove ")
        assert lines[-1].split()[1] in LEGAL_MOVES, lines
        summary = next((line for line in lines if line.startswith(f"info string search {reason} Q ")), None)
        assert summary is not None, lines
        return lines[-1], summary

    try:
        await send(f"position fen {FEN}", "go movetime 1")
        await bestmove("time")

        for batch in (1, 12):
            await send(f"setoption name MctsBatch value {batch}", f"position fen {FEN}", "go infinite", "isready")
            await read_until("readyok")
            await send("stop")
            await bestmove("stop")

        await send(f"position fen {FEN}", "go nodes 128")
        move, summary = await bestmove("nodes")
        assert move == "bestmove e1" and summary.endswith(" exact +16"), (move, summary)
        await send("quit")
        assert await engine.wait() == 0
    finally:
        if engine.returncode is None:
            engine.kill()
            await engine.wait()


if __name__ == "__main__":
    asyncio.run(asyncio.wait_for(test(Path(sys.argv[1])), timeout=15))
    print("UCI endgame checks passed")
