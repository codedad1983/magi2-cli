"""Several clips in one pass. Each must get the result it gets alone."""
import unittest

import torch


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class ClipsTests(unittest.TestCase):
    def test_wait_for_pinned_state_before_split(self):
        from types import SimpleNamespace
        from backend.clips import JoinedClips

        device = torch.device("cuda")
        state = torch.empty((6, 8), pin_memory=True)
        hidden = [torch.zeros_like(state[:3]) for _ in range(2)]
        ctx = SimpleNamespace(perm=torch.arange(3, device=device), valid=3, sizes=[2, 1])
        values = torch.ones_like(state, device=device)

        def last_layer(x, rope, ctx):
            torch.cuda._sleep(10_000_000)
            return x.copy_(values, non_blocking=True)

        runner = SimpleNamespace(device=device, buffer=lambda *args: state,
                                 model=SimpleNamespace(block=SimpleNamespace(layers=[last_layer])))
        result = JoinedClips.__call__(runner, hidden, [values[:3]] * 2, [ctx] * 2)
        for clip in result:
            self.assertTrue(torch.all(clip == 1))

    @torch.no_grad()
    def test_same_as_alone(self):
        from backend import pipeline
        from backend.clips import JoinedClips

        # Different batch sizes can select different BF16 split-K reductions.
        # Use FP32 accumulation for this comparison and restore the caller's setting.
        matmul = torch.backends.cuda.matmul
        self.addCleanup(setattr, matmul, "allow_bf16_reduced_precision_reduction",
                        matmul.allow_bf16_reduced_precision_reduction)
        matmul.allow_bf16_reduced_precision_reduction = False
        pipeline.ensure_magi2_imports(None)
        from backend.native import transformer as T
        from backend.native.config import load_config

        config = load_config(str(pipeline.NATIVE_CONFIG)).arch_config

        class SmallBlock(torch.nn.Module):
            def __init__(self, c):
                super().__init__()
                self.layers = torch.nn.ModuleList([T.TransformerLayer(c, 0)])

        original, T._Block = T._Block, SmallBlock
        try:
            with torch.device("cuda"):
                model = T.Magi2Transformer(config)
        finally:
            T._Block = original
        torch.manual_seed(0)
        for name, p in model.named_parameters():
            p.data = torch.ones_like(p) if "norm" in name else torch.randn_like(p) * (0.02 if p.dim() > 1 else 1)
        model.reset_buffers()
        hiddens, ropes, ctxs, alone = [], [], [], []
        for rows, valid, text in ((9000, 8990, 400), (5000, 5000, 90), (7000, 6900, 777)):
            modality = torch.full((rows,), T.VIDEO, device="cuda")
            modality[:text], modality[rows - 500:] = T.TEXT, T.AUDIO
            ctxs.append(T.ForwardContext(modality, valid))
            ropes.append(model.pre_adapter.rope(torch.rand(rows, 10, device="cuda") * 20 + 2))
            hiddens.append((torch.randn(rows, model.pre_adapter.width, device="cuda") * 0.5).bfloat16())
            alone.append(model.block.layers[0](hiddens[-1].clone(), ropes[-1], ctxs[-1]))
        for card in (torch.device("cuda"), None):
            together = JoinedClips(model, torch.device("cuda"), card)([h.clone() for h in hiddens], ropes, ctxs)
            for one, same, ctx in zip(alone, together, ctxs):
                self.assertFalse(same.isnan().any())
                self.assertLess(((one.float() - same.float()).norm() / one.float().norm()).item(), 5e-3)


if __name__ == "__main__":
    unittest.main()
