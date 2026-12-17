#!/usr/bin/env python3
"""Generate deduplicated, balanced Othello openings for datagen."""

import argparse
from pathlib import Path
import random
import numpy as np

from replay import encode_planes


MASK_NOT_A = 0xFEFEFEFEFEFEFEFE
MASK_NOT_H = 0x7F7F7F7F7F7F7F7F
ALL_ONES = 0xFFFFFFFFFFFFFFFF

DIRS = (
    (1, MASK_NOT_A),
    (-1, MASK_NOT_H),
    (8, ALL_ONES),
    (-8, ALL_ONES),
    (9, MASK_NOT_A),
    (-7, MASK_NOT_A),
    (7, MASK_NOT_H),
    (-9, MASK_NOT_H),
)


def shift(bb, delta, mask):
    if delta > 0:
        return ((bb << delta) & ALL_ONES) & mask
    return (bb >> (-delta)) & mask


def legal_moves(player, opponent):
    empty = (~(player | opponent)) & ALL_ONES
    moves = 0
    for delta, mask in DIRS:
        g = shift(player, delta, mask) & opponent
        for _ in range(5):
            g |= shift(g, delta, mask) & opponent
        moves |= shift(g, delta, mask) & empty
    return moves


def play_move(player, opponent, sq):
    move_bb = 1 << sq
    flips = 0
    for delta, mask in DIRS:
        ray = 0
        cur = shift(move_bb, delta, mask)
        while cur & opponent:
            ray |= cur
            cur = shift(cur, delta, mask)
        if cur & player:
            flips |= ray
    return opponent ^ flips, player | move_bb | flips


def sym_transform(bb, sym):
    out = 0
    while bb:
        lsb = bb & -bb
        sq = lsb.bit_length() - 1
        bb ^= lsb
        x, y = sq & 7, sq >> 3
        if sym & 1:
            x = 7 - x
        if sym & 2:
            y = 7 - y
        if sym & 4:
            x, y = y, x
        out |= 1 << (y * 8 + x)
    return out


def canonical_key(black, white):
    best = (black, white)
    for sym in range(1, 8):
        cand = (sym_transform(black, sym), sym_transform(white, sym))
        if cand < best:
            best = cand
    return best


def board_to_fen(black, white):
    chars = []
    for sq in range(64):
        bit = 1 << sq
        if black & bit:
            chars.append("X")
        elif white & bit:
            chars.append("O")
        else:
            chars.append("-")
    return "fen " + "".join(chars) + " black"


def boards_to_tensor(pairs):
    n = len(pairs)
    arr = np.zeros((n, 2, 8, 8), dtype=np.uint8)
    for i, (player, opponent) in enumerate(pairs):
        for sq in range(64):
            bit = 1 << sq
            r, c = sq >> 3, sq & 7
            if player & bit:
                arr[i, 0, r, c] = 1.0
            elif opponent & bit:
                arr[i, 1, r, c] = 1.0
    return arr


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=20000, help="target number of openings")
    parser.add_argument("--plies", type=int, default=8, help="even number of random plies (default: 8)")
    parser.add_argument("--model", type=Path, help="optional ONNX model for balance filter")
    parser.add_argument("--max-abs-wdl", type=float, default=0.35, help="max |wdl| to keep opening")
    parser.add_argument("--seed", type=int, default=20261203, help="RNG seed")
    parser.add_argument("--base", type=Path, help="optional existing openings to seed")
    parser.add_argument("--output", type=Path, default=Path("openings_20k.txt"), help="output openings file")
    args = parser.parse_args()

    if args.plies % 2 != 0 or args.plies < 2:
        parser.error("--plies must be an even integer >= 2")
    if args.count < 1 or not 0 <= args.max_abs_wdl <= 1:
        parser.error("expected a positive count and a WDL limit in [0, 1]")
    if args.model is not None and not args.model.is_file():
        parser.error(f"ONNX model not found: {args.model}")

    rng = random.Random(args.seed)
    seen = set()
    lines = []

    if args.base and args.base.is_file():
        for raw in args.base.read_text().splitlines():
            parts = raw.strip().split()
            if len(parts) == 3 and parts[0] == "fen" and len(parts[1]) == 64 and parts[2] == "black":
                b, w = 0, 0
                for sq, ch in enumerate(parts[1]):
                    if ch in ("X", "x", "*"):
                        b |= 1 << sq
                    elif ch in ("O", "o"):
                        w |= 1 << sq
                key = canonical_key(b, w)
                if key not in seen:
                    seen.add(key)
                    lines.append(raw.strip())

    sess = None
    planes = None
    if args.model and args.model.is_file():
        import onnxruntime as ort
        sess = ort.InferenceSession(str(args.model), providers=["CPUExecutionProvider"])
        shape = sess.get_inputs()[0].shape[1:]
        if shape not in ([2, 8, 8], [6, 8, 8]):
            parser.error("expected an Islay ONNX model with two or six board planes")
        planes = shape[0]

    start_b = (1 << 28) | (1 << 35)
    start_w = (1 << 27) | (1 << 36)

    pending = []
    attempts = 0
    max_attempts = args.count * 25

    def flush_pending():
        if not pending:
            return
        if sess is None:
            for b, w in pending:
                if len(lines) >= args.count:
                    break
                lines.append(board_to_fen(b, w))
            pending.clear()
            return
        x = encode_planes(boards_to_tensor(pending), planes)
        _, wdl, _ = sess.run(None, {"board": x})
        for (b, w), val in zip(pending, wdl[:, 0]):
            if abs(float(val)) <= args.max_abs_wdl:
                lines.append(board_to_fen(b, w))
                if len(lines) >= args.count:
                    break
        pending.clear()

    while len(lines) < args.count and attempts < max_attempts:
        attempts += 1
        p, o = start_b, start_w
        stm = 0
        ok = True
        for _ in range(args.plies):
            m = legal_moves(p, o)
            if not m:
                p, o = o, p
                stm ^= 1
                m = legal_moves(p, o)
                if not m:
                    ok = False
                    break
            choices = []
            while m:
                lsb = m & -m
                choices.append(lsb.bit_length() - 1)
                m ^= lsb
            sq = rng.choice(choices)
            p, o = play_move(p, o, sq)
            stm ^= 1
        if not ok or stm != 0:
            continue
        if not legal_moves(p, o) and not legal_moves(o, p):
            continue
        key = canonical_key(p, o)
        if key in seen:
            continue
        seen.add(key)
        pending.append((p, o))
        if len(pending) >= min(512, max(32, args.count - len(lines))):
            flush_pending()

    flush_pending()
    args.output.write_text("\n".join(lines[: args.count]) + "\n")
    print(f"Wrote {min(len(lines), args.count)} unique openings to {args.output} (attempts={attempts})")


if __name__ == "__main__":
    main()
