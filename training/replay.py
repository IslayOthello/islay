"""Versioned, checksummed, mmap-backed replay with vectorized batch decoding."""
import hashlib
import json
from pathlib import Path

import numpy as np

RECORD_BYTES = 560
DTYPE = np.dtype([("game_id", "<u8"), ("player", "<u8"), ("opponent", "<u8"), ("legal", "<u8"),
                  ("visits", "<u4", (65,)), ("priors", "<f4", (65,)), ("ply", "<u2"),
                  ("action", "u1"), ("stm", "u1"), ("outcome", "i1"), ("temperature", "u1"),
                  ("pass", "u1"), ("value_format", "u1")])
assert DTYPE.itemsize == RECORD_BYTES
SCHEMA_V1 = "islay-replay-v1"
SCHEMA = "islay-replay-v2"
VALUE_TARGET = "tanh-disc-margin-15-q7-v1"


def sha256(path):
    with open(path, "rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def mix64(value):
    value &= (1 << 64) - 1
    value = ((value ^ (value >> 30)) * 0xbf58476d1ce4e5b9) & ((1 << 64) - 1)
    value = ((value ^ (value >> 27)) * 0x94d049bb133111eb) & ((1 << 64) - 1)
    return value ^ (value >> 31)


def game_seed(master, game_id):
    return mix64(master ^ mix64(game_id + 0x9e3779b97f4a7c15))


def validation_game(game_id, seed):
    # Stable by game, before sampling/augmentation; resumed games cannot cross splits.
    return mix64(game_id ^ seed ^ 0x53504c4954) % 10 == 0


def manifest(root):
    data = json.loads((Path(root) / "manifest.json").read_text())
    if (data.get("schema") not in (SCHEMA_V1, SCHEMA) or data.get("record_bytes") != RECORD_BYTES
            or data.get("rule") != "Othello" or data.get("encoding") != "relative-2x8x8-a1-v1"
            or data.get("policy") != "visits-tau1-prefix-tau0-lowest-v1"
            or (data.get("schema") == SCHEMA and data.get("value_target") != VALUE_TARGET)):
        raise ValueError("unsupported replay manifest")
    return data


def shards(root, meta, verify=True):
    root = Path(root)
    result, expected = [], 0
    identity = hashlib.sha256(json.dumps(meta, sort_keys=True).encode()).hexdigest()
    for directory in sorted(root.glob("shard-*")):
        if directory.is_symlink() or not directory.is_dir():
            raise ValueError("invalid shard path")
        info = json.loads((directory / "index.json").read_text())
        path = directory / "samples.bin"
        if (info["start"] != expected or directory.name != f"shard-{expected:012d}"
                or info["dataset"] != identity or path.is_symlink() or not 0 < info["games"] <= 1024
                or not info["games"] <= info["samples"] <= info["games"] * 128
                or len(info["lengths"]) != info["games"] or sum(info["lengths"]) != info["samples"]
                or any(not 1 <= n <= 128 for n in info["lengths"])
                or path.stat().st_size != info["samples"] * RECORD_BYTES):
            raise ValueError("invalid shard index/length/identity")
        if verify and sha256(path) != info["sha256"]:
            raise ValueError("replay checksum mismatch")
        result.append((path, info))
        expected += info["games"]
    return result


def symmetry_maps():
    result = []
    for s in range(8):
        forward = []
        for a in range(64):
            x, y = a % 8, a // 8
            if s & 1: x = 7 - x
            if s & 2: y = 7 - y
            if s & 4: x, y = y, x
            forward.append(y * 8 + x)
        result.append(forward + [64])
    return np.asarray(result)


FORWARD = symmetry_maps()
INVERSE = np.argsort(FORWARD, axis=1)


_NOT_A = np.uint64(0xFEFEFEFEFEFEFEFE)
_NOT_H = np.uint64(0x7F7F7F7F7F7F7F7F)
_ALL64 = np.uint64(0xFFFFFFFFFFFFFFFF)
_U64_DIRS = (
    (1, _NOT_A),
    (-1, _NOT_H),
    (8, _ALL64),
    (-8, _ALL64),
    (9, _NOT_A),
    (-7, _NOT_A),
    (7, _NOT_H),
    (-9, _NOT_H),
)


def _u64_shift(bb, delta, mask):
    if delta > 0:
        return (bb << np.uint64(delta)) & mask
    return (bb >> np.uint64(-delta)) & mask


def _u64_legal(player, opponent, empty):
    moves = np.zeros_like(player)
    for delta, mask in _U64_DIRS:
        g = _u64_shift(player, delta, mask) & opponent
        for _ in range(5):
            g |= _u64_shift(g, delta, mask) & opponent
        moves |= _u64_shift(g, delta, mask) & empty
    return moves


def encode_planes(board_2x8x8, input_planes=2):
    if input_planes == 2:
        return board_2x8x8.astype(np.float32, copy=False)
    if input_planes != 6:
        raise ValueError(f"unsupported input_planes: {input_planes}")
    n = board_2x8x8.shape[0]
    bits_u8 = np.packbits(board_2x8x8.reshape(n, 2, 64), axis=2, bitorder="little")
    u64 = np.ascontiguousarray(bits_u8).view("<u8").reshape(n, 2)
    p = u64[:, 0]
    o = u64[:, 1]
    occ = p | o
    empty = (~occ) & _ALL64
    leg_p = _u64_legal(p, o, empty)
    leg_o = _u64_legal(o, p, empty)
    frontier = np.zeros_like(p)
    for delta, mask in _U64_DIRS:
        frontier |= _u64_shift(empty, delta, mask)
    frontier &= occ
    empties_odd = ((64 - board_2x8x8.sum(axis=(1, 2, 3))) & 1).astype(np.uint64)
    parity = np.where(empties_odd != 0, _ALL64, np.uint64(0))
    packed6 = np.stack((p, o, leg_p, leg_o, frontier, parity), axis=1).astype("<u8", copy=False)
    unpacked = np.unpackbits(packed6.view(np.uint8).reshape(n, 48), axis=1, bitorder="little")
    return unpacked.reshape(n, 6, 8, 8).astype(np.float32)


def decode(records, symmetries=None, soft_policy=True, input_planes=2):
    """Decode an entire gathered batch; bitboards stay packed on disk."""
    n = len(records)
    bits = np.stack((records["player"], records["opponent"]), axis=1).astype("<u8", copy=False)
    board = np.unpackbits(bits.view(np.uint8).reshape(n, 16), axis=1, bitorder="little").reshape(n, 2, 64)
    packed_legal = np.ascontiguousarray(records["legal"], dtype="<u8")
    legal = np.concatenate((np.unpackbits(packed_legal.view(np.uint8).reshape(n, 8), axis=1,
                                          bitorder="little"), records["pass"][:, None]), axis=1).astype(bool)
    visits = records["visits"].astype(np.float32)
    totals = visits.sum(axis=1, keepdims=True)
    if n and (np.any(totals <= 0) or np.any((records["temperature"] != 0) & (records["temperature"] != 1))):
        raise ValueError("invalid visits/temperature")
    policy = visits / totals
    if not soft_policy:
        cold = records["temperature"] == 0
        policy[cold] = 0
        policy[np.flatnonzero(cold), visits[cold].argmax(axis=1)] = 1
    priors = records["priors"].copy()
    actions = records["action"].astype(np.int64)
    if symmetries is not None:
        symmetries = np.asarray(symmetries)
        if symmetries.shape != (n,) or np.any(symmetries < 0) or np.any(symmetries > 7):
            raise ValueError("invalid batch symmetries")
        mapping = INVERSE[symmetries]
        board = np.take_along_axis(board, mapping[:, None, :64], axis=2)
        legal = np.take_along_axis(legal, mapping, axis=1)
        policy = np.take_along_axis(policy, mapping, axis=1)
        priors = np.take_along_axis(priors, mapping, axis=1)
        actions = FORWARD[symmetries, actions]
    margin_format = records["value_format"] >= 1
    margin = records["outcome"].astype(np.float32)
    margin[margin_format] /= 127.0
    wdl = np.sign(margin)
    policy_mask = ((records["value_format"] != 2) & (legal.sum(axis=1) > 1)).astype(np.float32)
    return {"board": encode_planes(board.reshape(n, 2, 8, 8), input_planes=input_planes), "legal": legal,
            "policy": policy, "wdl": wdl.reshape(n, 1), "margin": margin.reshape(n, 1), "policy_mask": policy_mask,
            "priors": priors, "action": actions, "game_id": records["game_id"].copy(), "ply": records["ply"].copy()}


class Replay:
    def __init__(self, root):
        self.meta = manifest(root)
        self.shards = shards(root, self.meta)
        self.arrays = [np.memmap(path, dtype=DTYPE, mode="r") for path, _ in self.shards]
        self.ends = np.cumsum([len(a) for a in self.arrays], dtype=np.int64)
        train, validation = [], []
        offset = 0
        for _, info in self.shards:
            for game, length in enumerate(info["lengths"], info["start"]):
                dest = validation if validation_game(game, self.meta["seed"]) else train
                dest.extend(range(offset, offset + length))
                offset += length
        for array, (_, info) in zip(self.arrays, self.shards):
            cursor = 0
            for game, length in enumerate(info["lengths"], info["start"]):
                records = array[cursor:cursor + length]
                value_format = records["value_format"]
                outcomes = records["outcome"].astype(int)
                if (np.any(records["game_id"] != game) or np.any(records["ply"] != records["ply"][0] + np.arange(length))
                        or np.any(value_format > 2) or np.any((value_format == 0) & (np.abs(outcomes) > 1))
                        or np.any((value_format >= 1) & (outcomes == -128))):
                    raise ValueError("shard index/sample mismatch")
                cursor += length
        self.indices = {"train": np.asarray(train, dtype=np.int64), "validation": np.asarray(validation, dtype=np.int64)}

    def gather(self, indices):
        indices = np.asarray(indices, dtype=np.int64)
        if indices.ndim != 1 or (len(indices) and (not len(self.ends) or indices.min() < 0 or indices.max() >= self.ends[-1])):
            raise ValueError("replay index outside dataset")
        which = np.searchsorted(self.ends, indices, side="right")
        result = np.empty(len(indices), dtype=DTYPE)
        for shard in np.unique(which):
            mask = which == shard
            offset = 0 if shard == 0 else self.ends[shard - 1]
            result[mask] = self.arrays[shard][indices[mask] - offset]
        return result

    def sample(self, batch, rng, split="train", augment=True):
        if batch < 1 or batch > 65536 or split not in self.indices or not len(self.indices[split]):
            raise ValueError("invalid batch or empty replay split")
        indices = rng.choice(self.indices[split], size=batch, replace=True)
        return decode(self.gather(indices), rng.integers(0, 8, size=batch) if augment else None)

    def torch_batch(self, batch, rng, split="train", augment=True):
        import torch
        return {k: torch.from_numpy(v) for k, v in self.sample(batch, rng, split, augment).items()}
