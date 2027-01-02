"""Project-side ConvRot INT8 shim must equal dequantising and un-rotating the upstream W_rot."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _alisson():
    import cli_alisson as cli
    if str(cli.UPSTREAM_DIR) not in sys.path:
        sys.path.insert(0, str(cli.UPSTREAM_DIR))
    import compat
    compat.install_compat()
    return cli


class ConvRotInt8Tests(unittest.TestCase):
    def test_convrot_online_rotation_matches_unrotated_reference(self):
        import torch
        from torch import nn
        import torch.nn.functional as F

        cli = _alisson()
        from backend.w4a8_ops import rotate_groups

        torch.manual_seed(0)
        for group in (16, 64, 256):
            out_f, in_f = 12, 2 * group
            w = torch.randn(out_f, in_f)
            w_rot = rotate_groups(w, group)  # stored layout of LatentFlow ConvRot
            scale = w_rot.abs().amax(dim=1, keepdim=True).clamp_min(1e-6) / 127.0
            q = torch.round(w_rot / scale).clamp(-127, 127).to(torch.int8)

            mod = nn.Linear(in_f, out_f, bias=False)
            cli.bind_int8_tensorwise(mod, q, scale, None, convrot_groupsize=group)
            x = torch.randn(5, in_f) * 0.2
            got = mod(x)

            ref_w = rotate_groups(q.float() * scale.float(), group)
            ref = F.linear(x, ref_w)
            self.assertEqual(got.shape, ref.shape)
            # Activations and weights run in bf16 inside the real model.
            self.assertLess((got.float() - ref).abs().max().item(), 8e-2,
                            f"ConvRot mismatch for group={group}")

    def test_plain_int8_path_without_convrot(self):
        import torch
        from torch import nn
        import torch.nn.functional as F

        cli = _alisson()

        torch.manual_seed(1)
        w = torch.randn(8, 32)
        scale = w.abs().amax(dim=1, keepdim=True) / 127.0
        q = torch.round(w / scale).clamp(-127, 127).to(torch.int8)
        bias = (torch.randn(8) * 0.1).to(torch.bfloat16)
        mod = nn.Linear(32, 8, bias=True)
        cli.bind_int8_tensorwise(mod, q, scale, bias, convrot_groupsize=0)
        x = torch.randn(3, 32, dtype=torch.bfloat16)
        got = mod(x)
        ref = F.linear(x, (q.float() * scale.float()).to(torch.bfloat16), bias)
        self.assertLess((got.float() - ref.float()).abs().max().item(), 2e-2)

    def test_convrot_rejects_indivisible_group(self):
        import torch
        from torch import nn

        cli = _alisson()

        q = torch.zeros(4, 30, dtype=torch.int8)
        scale = torch.ones(4, 1)
        with self.assertRaises(ValueError):
            cli.bind_int8_tensorwise(nn.Linear(30, 4, bias=False), q, scale, None, convrot_groupsize=16)

    def test_upstream_qwen_binding_is_replaced_by_compat_only(self):
        cli = _alisson()
        from backend import qwen_w4a8

        bound = qwen_w4a8._MetaLinearW4A8.bind_int8_tensorwise
        # Staticmethod on the class: it resolves to the shim installed by shared compat.py, not upstream's.
        self.assertEqual(getattr(bound, "__module__", ""), "compat")
        self.assertTrue(getattr(qwen_w4a8._MetaLinearW4A8, "_magi2_cli_convrot_patched", False))
        loader = qwen_w4a8.W4A8JointTextEncoder._load_submodule_keys
        self.assertEqual(loader.__name__, "_load_submodule_keys")


if __name__ == "__main__":
    unittest.main()
