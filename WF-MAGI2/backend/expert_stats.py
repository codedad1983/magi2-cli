"""Measure expert use from existing router counts without extra GPU synchronizations."""
import logging


class ExpertStats:
    def __init__(self, layers, mode="standard", expand_cache=False, *, steps=4):
        from .nvme_io import ExpertStream
        self.io = ExpertStream(mode, layers)
        self.expand_cache = expand_cache and self.io.enabled
        self.layers = tuple(layers)
        self.step = 0
        self.steps = steps
        # Per-request observations for the sampler UI. Do not infer usage from settings.
        self.fast_cpus = 0
        self.expert_rows = 0
        self.previous = {}
        self.current = {}
        self.transferred = 0

    def record(self, layer, head, counts, batch):
        self.current[layer, head] = tuple(counts)
        self.transferred += sum(len(counts[i:i + batch]) for i in range(0, len(counts), batch)
                                if any(counts[i:i + batch]))

    def finish_layer(self, layer):
        if layer != self.layers[-1] or not self.current:
            return
        self.step += 1
        active = total = calls = top = repeated = 0
        for key, counts in self.current.items():
            active += sum(n > 0 for n in counts)
            total += len(counts)
            calls += sum(counts)
            top += sum(sorted(counts, reverse=True)[:8])
            repeated += sum(a > 0 and b > 0 for a, b in zip(counts, self.previous.get(key, ())))
        logging.getLogger(__name__).info(
            "MAGI-2 MoE step %d: active %d/%d, batch slots %d, also active last step %d, "
            "top 8/head cover %.2f%% of %d assignments",
            self.step, active, total, self.transferred, repeated, top * 100 / max(calls, 1), calls)
        self.io.report()
        self.previous, self.current = self.current, {}
        self.transferred = 0

