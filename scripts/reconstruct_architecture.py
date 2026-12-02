"""Enumerate structural hypotheses constrained by the paper's rounded count.

No candidate is certified as the original model or selected using test scores.
The paper's MACs/FLOPs column does not identify counting scope or convention.
"""
import argparse
import json
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lytime_paper.model import LyTimeT


def counts(width, depth, ffn_width):
    # Two biased QKV/output attention projections, three LayerNorms, one MLP.
    block = 8 * width**2 + 2 * width * ffn_width + 15 * width + ffn_width
    encoder = depth * block + 3 * 16**2 * width + width + 80 * width + 2 * width + 64 * width + 64
    decoder = 438915 + 64 * (width - 768)
    return dict(encoder=encoder, full=encoder + decoder + 33216 + 4096)


def verify_count(width, depth, ffn_width):
    with torch.device('meta'):
        model = LyTimeT(embed_dim=width, depth=depth, heads=8,
            mlp_ratio=ffn_width / width, max_frames=16, decoder_channels=64,
            lyapunov_matrix='learned')
    actual = sum(p.numel() for p in model.parameters())
    expected = counts(width, depth, ffn_width)['full']
    if actual != expected:
        raise AssertionError((actual, expected))
    return actual


def search():
    candidates = []
    for width in range(256, 1025, 32):
        for depth in range(4, 25):
            for ffn_width in range(1024, 4097, 256):
                # The current constructor uses int(width * ratio). Exclude
                # ratios that truncate a nominal integer because of float error.
                if int(width * (ffn_width / width)) != ffn_width:
                    continue
                values = counts(width, depth, ffn_width)
                scopes = [scope for scope, value in values.items() if 101500000 <= value < 102500000]
                if not scopes:
                    continue
                verify_count(width, depth, ffn_width)
                tokens, frames, patches = 1024, 16, 64
                macs = depth * (tokens * (8 * width**2 + 2 * width * ffn_width)
                    + 2 * patches * frames**2 * width + 2 * frames * patches**2 * width)
                macs += tokens * (3 * 16**2 * width)
                candidates.append(dict(embed_dim=width, depth=depth, ffn_width=ffn_width,
                    mlp_ratio=ffn_width/width, compatible_heads=[h for h in (4,8,12,16) if width%h==0],
                    parameter_counts=values, matching_count_scopes=scopes,
                    encoder_dense_matmul_macs_per_clip=macs))
    return dict(paper='https://arxiv.org/html/2510.19716v1',
        inference_status='structural hypotheses, not recovered original settings',
        assumptions=dict(patch_size=16, image_size=[128,128], frames=16, latent_dim=64,
            decoder_channels=64, transition_hidden_dim=128, transition_depth=2,
            learned_W=True, uniform_factorized_blocks=True,
            reported_102M_interpreted_as_nearest_million=True),
        limitations=['Parameter count does not determine attention head count.',
            'Latent/decoder widths and patch size remain hypotheses.',
            'MAC estimate excludes decoder, normalization, activation and softmax operations.',
            '112G MACs/FLOPs has ambiguous scope; no hard filter or fabricated agreement is applied.',
            'No test metrics were used to rank or choose candidates.'],
        candidates=candidates, candidate_count=len(candidates))


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',required=True)
    args=parser.parse_args()
    result=search()
    Path(args.output).write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'candidate_count':result['candidate_count'], 'output':args.output}))
