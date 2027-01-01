"""A long video keeps the state of the model in RAM. The result must be the one of the normal way."""
import unittest

import torch


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class LongVideoTests(unittest.TestCase):
    @torch.no_grad()
    def test_same_result(self):
        from backend import long_video, pipeline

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
        rows, valid = 9000, 8990
        modality = torch.full((rows,), T.VIDEO, device="cuda")
        modality[:400], modality[8400:] = T.TEXT, T.AUDIO  # the text is first in the sequence, the layers sort by type
        args = (torch.randn(rows, 64, device="cuda"), torch.randn(400, config.text_in_channels, device="cuda"),
                torch.rand(rows, 10, device="cuda") * 20 + 2, modality, torch.randn(rows, 256, device="cuda"), valid)
        normal = model(*args)[:valid]
        parked = long_video.enable(model)(*args)[:valid]
        self.assertFalse(parked.isnan().any())
        self.assertLess(((normal - parked).norm() / normal.norm()).item(), 5e-3)

    def test_parts_never_mix_types(self):
        from backend.long_video import segments

        parts = list(segments([9000, 0, 300], 4096))
        self.assertEqual([(a, b) for a, b, _ in parts], [(0, 4096), (4096, 8192), (8192, 9000), (9000, 9300)])
        self.assertEqual(parts[-1][2], [0, 0, 300])


if __name__ == "__main__":
    unittest.main()
