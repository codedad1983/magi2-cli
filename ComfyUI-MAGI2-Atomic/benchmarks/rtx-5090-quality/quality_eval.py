"""Local evaluation for the three saved MAGI-2 MP4s. No generation or video upload."""
import argparse
import hashlib
import json
from pathlib import Path
import urllib.request
from functools import partial

import av
import cv2
import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as T


SOURCES = {
    'B32.pt': ('40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af',
               'https://openaipublic.azureedge.net/clip/models/40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af/ViT-B-32.pt'),
    'L14.pt': ('b8cca3fd41ae0c99ba7e8951adf17d267cdb84cd88be6f7c2e0eca1737a03836',
               'https://openaipublic.azureedge.net/clip/models/b8cca3fd41ae0c99ba7e8951adf17d267cdb84cd88be6f7c2e0eca1737a03836/ViT-L-14.pt'),
    'aesthetic.pt': ('2cd4e60f4f24ae3bcd57b847b13c1f3ba27edc28cc1a7f9ce74ee9f421243cba',
                     'https://raw.githubusercontent.com/LAION-AI/aesthetic-predictor/main/sa_0_4_vit_l_14_linear.pth'),
    'dino.pth': ('bf34ad0f424b9029b593e8dc3ed553bf26e88bcba0d32bf3e62a6209cb64c85e',
                 'https://dl.fbaipublicfiles.com/dino/dino_vitbase16_pretrain/dino_vitbase16_pretrain.pth'),
    'spaq-hf.pth': ('358bb6af275e28ea56821d44fb55c6cb83645db11f394d3ad65b2d149965ab50',
                    'https://huggingface.co/chaofengc/IQA-PyTorch-Weights/resolve/f480f1d8f73dfa374670097cb4098d4a13704165/musiq_spaq_ckpt-358bb6af.pth'),
}


def checksum(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def weights(cache):
    cache.mkdir(parents=True, exist_ok=True)
    for name, (digest, url) in SOURCES.items():
        dest = cache / name
        if not dest.is_file():
            tmp = dest.with_suffix('.partial')
            urllib.request.urlretrieve(url, tmp)
            if checksum(tmp) != digest:
                raise ValueError(f'Bad download for {name}')
            tmp.replace(dest)
        if checksum(dest) != digest:
            raise ValueError(f'Digest mismatch for {name}')


def read(path):
    expected = json.loads((path.parent / 'metrics.json').read_text())['mp4_sha256']
    if checksum(path) != expected:
        raise ValueError(f'MP4 hash mismatch for {path}')
    with av.open(str(path)) as c:
        rgb = np.stack([f.to_ndarray(format='rgb24') for f in c.decode(video=0)])
    with av.open(str(path)) as c:
        pcm = np.concatenate([f.to_ndarray() for f in c.decode(audio=0)], axis=1)[:, :229320]
    if rgb.shape != (65, 352, 640, 3) or pcm.shape != (2, 229320):
        raise ValueError('Expected 5.2 s, 640 x 352, stereo 44.1 kHz')
    return torch.from_numpy(rgb).permute(0, 3, 1, 2), pcm.astype(np.float64)


def dino_model(folder):
    from timm.models.vision_transformer import VisionTransformer
    # ViT-B/16 with the non-square position interpolation used by DINO.
    model = VisionTransformer(img_size=(224, 400), patch_size=16, num_classes=0,
                              embed_dim=768, depth=12, num_heads=12, mlp_ratio=4,
                              qkv_bias=True, norm_layer=partial(torch.nn.LayerNorm, eps=1e-6))
    state = torch.load(folder / 'dino.pth', map_location='cpu', weights_only=True)
    pos = state['pos_embed']
    patch = pos[:, 1:].reshape(1, 14, 14, 768).permute(0, 3, 1, 2)
    patch = F.interpolate(patch, scale_factor=(14.1 / 14, 25.1 / 14), mode='bicubic', align_corners=False)
    state['pos_embed'] = torch.cat((pos[:, :1], patch.permute(0, 2, 3, 1).flatten(1, 2)), 1)
    model.load_state_dict(state, strict=True)
    return model.eval()


def consistency(feats):
    normal = F.normalize(feats.float(), dim=1)
    first = (normal[1:] * normal[:1]).sum(1).clamp(min=0)
    previous = (normal[1:] * normal[:-1]).sum(1).clamp(min=0)
    return ((first + previous) * 0.5).tolist()


def sequence(x, function, device, batch=8):
    return torch.cat([function(z.to(device)).float().cpu() for z in x.split(batch)])


def subject(model, frames, device):
    x = T.Resize(224, antialias=False)(frames.float()).div(255)
    x = T.Normalize((.485, .456, .406), (.229, .224, .225))(x)
    # A width-407 input gives 25 complete patch columns. The last 7 pixels
    # fall outside the stride-16 projection in the original implementation.
    return consistency(sequence(x[:, :, :, :400], model, device))


def clip_frames(frames):
    x = T.Resize(224, interpolation=T.InterpolationMode.BICUBIC, antialias=False)(frames.float())
    x = T.CenterCrop(224)(x).float().div(255)
    return T.Normalize((.48145466, .4578275, .40821073), (.26862954, .26130258, .27577711))(x)


def motion(frames):
    grey = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in frames.permute(0, 2, 3, 1).numpy()]
    yy, xx = np.mgrid[:352, :640].astype('float32')
    estimator = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    flow_error, movement, sharpness = [], [], []
    for i, current in enumerate(grey):
        sharpness.append(float(cv2.Laplacian(current, cv2.CV_32F).var()))
        if not i:
            continue
        before = grey[i - 1]
        flow = estimator.calc(current, before, None)
        xp, yp = xx + flow[:, :, 0], yy + flow[:, :, 1]
        valid = (xp >= 0) & (xp < 639) & (yp >= 0) & (yp < 351)
        warped = cv2.remap(before.astype('float32'), xp, yp, interpolation=cv2.INTER_LINEAR)
        flow_error.append(float(np.abs(warped[valid] - current[valid]).mean()))
        movement.append(float(np.percentile(np.linalg.norm(flow, axis=-1), 90)))
    return dict(flow_residual_mae=flow_error, motion_p90_px=movement, laplacian_variance=sharpness)


def audio(pcm):
    level = lambda a: float(20 * np.log10(max(a, 1e-12)))
    return dict(rms_dbfs=level(np.sqrt(np.mean(pcm**2))), peak_dbfs=level(np.max(np.abs(pcm))),
                clipped_fraction=float((np.abs(pcm) >= 1).mean()),
                left_right_corr=float(np.corrcoef(pcm)[0, 1]))


def report(rows, out, meta):
    obj = {'protocol': meta, 'metrics': {}, 'series': rows}
    for key, d in rows.items():
        obj['metrics'][key] = {k: float(np.mean(v)) for k, v in d.items()}
    path = out.with_suffix('.new')
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')
    path.replace(out)
    print(json.dumps(obj['metrics'], default=str), flush=True)


@torch.inference_mode()
def run(source, cache, out, device, chosen):
    import clip
    weights(cache)
    torch.manual_seed(0)
    torch.set_num_threads(6)
    cv2.setNumThreads(3)
    files = [source / q / 'labrador.mp4' for q in chosen]
    clips = {p.parent.name: read(p) for p in files}
    prompts = {json.loads((p.parent / 'workflow.json').read_text())['1']['inputs']['prompts'] for p in files}
    if len(prompts) != 1:
        raise ValueError('Use identical prompts for the three runs')
    prompt = prompts.pop()
    visual = prompt.split(' Low tracking shot')[0]
    meta = dict(visual_prompt=visual, full_prompt=prompt, frames=65, device=device,
                models={k: v[0] for k, v in SOURCES.items()},
                video_sha256={p.parent.name: checksum(p) for p in files})
    results = {q: {**audio(w), **motion(f)} for q, (f, w) in clips.items()}
    report(results, out, meta)
    dino = dino_model(cache).to(device)
    for q, (frames, _) in clips.items():
        results[q]['subject_consistency'] = subject(dino, frames, device)
    del dino
    report(results, out, meta)
    for name in ['B32', 'L14']:
        model, _ = clip.load(str(cache / (name + '.pt')), device='cpu', jit=False)
        model = model.float().eval().to(device)
        text = F.normalize(model.encode_text(clip.tokenize([visual, prompt]).to(device)).float().cpu(), dim=1)
        if name == 'L14':
            head = torch.nn.Linear(768, 1)
            head.load_state_dict(torch.load(cache / 'aesthetic.pt', map_location='cpu', weights_only=True))
            head.eval()
        for q, (frames, _) in clips.items():
            feat = F.normalize(sequence(clip_frames(frames), model.encode_image, device), dim=1)
            results[q]['visual_clip_' + name] = (feat @ text[0]).tolist()
            results[q]['full_clip_' + name] = (feat @ text[1]).tolist()
            if name == 'B32':
                results[q]['background_consistency'] = consistency(feat)
            else:
                results[q]['aesthetic_0_10'] = head(feat).flatten().tolist()
        del model
        report(results, out, meta)
    from pyiqa.archs.musiq_arch import MUSIQ
    iqa = MUSIQ(pretrained_model_path=str(cache / 'spaq-hf.pth')).eval().to(device)
    for q, (frames, _) in clips.items():
        x = T.Resize((281, 512), antialias=False)(frames.float()).div(255)
        results[q]['musiq_spaq_0_100'] = sequence(x, iqa, device, batch=4).reshape(-1).tolist()
        results[q]['musiq_native_0_100'] = sequence(frames.float() / 255, iqa, device, batch=4).reshape(-1).tolist()
        report(results, out, meta)


if __name__ == '__main__':
    a = argparse.ArgumentParser()
    a.add_argument('--source', type=Path, default=Path(__file__).resolve().parent.parent / 'rtx-5090-single')
    a.add_argument('--cache', type=Path, default=Path.home() / '.cache/atomic-magi2-quality')
    a.add_argument('--output', type=Path, default=Path('evaluation.json'))
    a.add_argument('--device', default='cpu')
    a.add_argument('--clips', nargs='+', choices=['q2', 'q3', 'q4'], default=['q2', 'q3', 'q4'])
    opts = a.parse_args()
    run(opts.source, opts.cache, opts.output, opts.device, opts.clips)
