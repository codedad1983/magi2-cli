"""Compare native direct reads from PRIMARY alone and with its verified copies.

Run python tests/bench_drives.py PRIMARY after registering with engine/replicas.py.
Samples head-sized runs of 384 KiB requests across the file. Measures loader
throughput, not inference speed. Separate volumes may share physical hardware.
"""
import argparse
import ctypes
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine import loader, replicas


def measure(single, multi, size, rounds, batches):
    count = min(256, size // loader.UNIT)
    if count < len(multi.fds):
        raise ValueError("need at least one full 384 KiB request per volume")
    length = count * loader.UNIT
    buffers = [memoryview(loader.pages(length)).cast("B") for _ in range(2)]
    addresses = [ctypes.addressof(ctypes.c_char.from_buffer(buf)) for buf in buffers]
    for i, address in enumerate(addresses):
        ctypes.memset(address, i, length)  # fault in both buffers before timing

    rates = [[], []]
    readers = single, multi
    last = (size - length) // loader.PAGE
    for r in range(rounds + 1):  # one untimed warm-up pair
        seconds = [0., 0.]
        for b in range(batches if r else 1):
            # Spread each round over the file and shift its samples between rounds.
            page = ((b * rounds + r - 1) * last // (rounds * batches - 1)) if r else last // 2
            for i in (0, 1) if r % 2 else (1, 0):
                pieces = [(page * loader.PAGE + j, loader.UNIT, addresses[i] + j)
                          for j in range(0, length, loader.UNIT)]
                start = perf_counter()
                readers[i].submit(pieces)
                readers[i].wait()
                seconds[i] += perf_counter() - start
                if not multi.slots:
                    raise OSError("loader fell back to the primary during the benchmark")
            # Compare outside the timed interval, without copying a whole head.
            for j in range(0, length, loader.UNIT):
                if buffers[0][j:j + loader.UNIT].tobytes() != buffers[1][j:j + loader.UNIT].tobytes():
                    raise OSError(f"byte mismatch in request at offset {page * loader.PAGE + j}")
        if r:
            for i in range(2):
                rates[i].append(length * batches / seconds[i] / 1e9)
    return length * batches, median(rates[0]), median(rates[1])


def benchmark(primary, rounds, batches, threads):
    if rounds < 2 or rounds % 2 or batches < 1 or not 1 <= threads <= 256:
        raise ValueError("use positive even rounds, positive batches and 1–256 threads")
    copies = replicas.verified(primary)
    if not copies:
        raise ValueError("no verified copies for this primary; register with engine/replicas.py")
    size = copies[0].primary[2]
    if size > loader.FILE:
        raise ValueError("file exceeds the loader's 40-bit offset range")
    fd, direct = loader.open_direct(primary)
    fds = [fd]
    try:
        if not direct:
            raise OSError("primary does not support direct reads")
        lib = loader.library()
        if lib.name != "c":
            raise OSError("native reader required")
        single = loader.Reads(lib, fds, threads)
        multi = loader._readers(lib, fds, threads, [primary])
        if not isinstance(multi, loader.MultiReads) or len(fds) != len(copies) + 1:
            raise OSError("could not open all verified copies for direct reads")
        total, one, many = measure(single, multi, size, rounds, batches)
        print(f"Matched bytes. {rounds} rounds per mode, {total / 2**20:g} MiB per round, {threads} threads.")
        print(f"Median GB/s: primary {one:.3f}, {len(fds)} volumes {many:.3f}, ratio {many / one:.3f}x")
    finally:
        for fd in fds:
            loader.close_file(fd)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("primary", metavar="PRIMARY")
    parser.add_argument("--rounds", type=int, default=6, help="even number of timed rounds (default 6)")
    parser.add_argument("--batches", type=int, default=8, help="batches per round (default 8)")
    parser.add_argument("--threads", type=int, default=loader.THREADS, help="reader threads per mode")
    try:
        benchmark(**vars(parser.parse_args()))
    except (OSError, ValueError, MemoryError) as error:
        parser.error(str(error))
