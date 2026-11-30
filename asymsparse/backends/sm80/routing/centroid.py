"""SM80 adapters injected through the existing router extension points.

The parent routing algorithm is unchanged. SM80 owns its input contract,
grouping cache/imports and native selector compilation.
"""
import torch
from asymsparse.backends.sm90.routing.centroid import CentroidRouter
from .cluster_q import cluster, cluster_qk as mutual_cluster_qk
from .grouping import cluster_qk
from .native_select import NativeSelector


class SM80Router(CentroidRouter):
    def __init__(self, **kwargs):
        # The validated SM80 path uses BF16 scores. The parent's historical
        # FP32 no-workspace branch directly constructs its SM90 selector.
        if kwargs.get('score_backend', 'tensor_bf16') != 'tensor_bf16' or kwargs.get('score_dtype', 'bfloat16') != 'bfloat16':
            raise ValueError('SM80 routing requires tensor_bf16 / bfloat16 scores')
        if kwargs.get('grouper') is None and not kwargs.get('cluster_k', False):
            kwargs['grouper'] = cluster
        if kwargs.get('joint_grouper') is None:
            kwargs['joint_grouper'] = (cluster_qk if kwargs.get('grouping_algorithm', 'v5') == 'v5'
                                      else mutual_cluster_qk)
        if kwargs.get('selector_factory') is None:
            kwargs['selector_factory'] = NativeSelector
        super().__init__(**kwargs)

    @staticmethod
    def validate_inputs(q, k, budget, max_sequence_length=65535, prefix=512):
        if (q.ndim != 3 or k.shape != q.shape or not q.is_cuda
                or k.device != q.device or q.dtype != torch.bfloat16
                or k.dtype != q.dtype or not q.is_contiguous() or not k.is_contiguous()):
            raise ValueError('Expected contiguous same-device BF16 Q/K [N,H,128]')
        n, h, d = q.shape
        if prefix != 512 or not prefix < n <= min(max_sequence_length, 65535) or h < 1 or n*h > 2147483647 or d != 128:
            raise ValueError('SM80 route requires prefix512, 512<N<=65535, H>0, N*H<=int32, D128')
        if torch.cuda.get_device_capability(q.device) != (8, 0):
            raise ValueError('SM80 router requires compute capability (8, 0)')
        fixed = prefix*n + (n-prefix)*prefix
        if not 0 < budget <= 1 or int(budget*n*n) < fixed:
            raise ValueError('Budget must cover protected prefix pairs and be <=1')
