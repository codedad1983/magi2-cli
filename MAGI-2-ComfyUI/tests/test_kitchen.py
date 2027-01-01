"""The fast 8-bit kernels give the result of the slow ones, also when ComfyUI turned them off."""
import unittest

import torch


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class KitchenTests(unittest.TestCase):
    def test_turned_off_by_comfyui(self):
        import comfy_kitchen as ck

        from backend import kitchen

        device = torch.device("cuda:0")
        if not ck.list_backends()["cuda"]["available"]:
            self.skipTest("comfy-kitchen without CUDA kernels")
        kitchen._native.cache_clear()
        self.assertIsNone(kitchen._native(str(device)))  # on: the library chooses itself
        ck.registry.disable("cuda")
        try:
            kitchen._native.cache_clear()
            fast = kitchen.function("w4a8_int8_linear", device)
            self.assertEqual(fast.__module__, "comfy_kitchen.backends.cuda")
            for rows, n, k in ((4096, 10240, 6144), (1024, 6144, 2048), (3000, 6144, 8192), (7, 4096, 6144)):
                weight = torch.randint(-128, 128, (n, k // 2), dtype=torch.int8, device=device)
                scale = (torch.rand(n, k // 16, device=device) * 8 + 8).to(torch.float8_e4m3fn)
                args = (torch.randn(rows, k, device=device).bfloat16(), weight, scale, torch.rand(n, device=device) * 0.01)
                more = dict(codebook=torch.linspace(-7.5, 7.5, 16, device=device), group_size=16, convrot_groupsize=256)
                a, b = fast(*args, **more).float(), ck.w4a8_int8_linear(*args, **more).float()
                full = ck.dequantize_w4a8_int8_weight(*args[1:], **more).float()
                exact = args[0].float() @ full.mT
                off_a, off_b = (((y - exact).norm() / exact.norm()).item() for y in (a, b))
                print((rows, n, k), f"fast {off_a:.5f}, slow {off_b:.5f} from the exact result")
                self.assertLess(off_b, 0.05)  # the comparison itself is sound
                self.assertLess(off_a, 1.1 * off_b + 1e-4, (rows, n, k))
        finally:
            ck.registry.enable("cuda")
            kitchen._native.cache_clear()


if __name__ == "__main__":
    unittest.main()
