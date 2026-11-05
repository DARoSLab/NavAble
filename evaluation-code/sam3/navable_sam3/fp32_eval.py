"""Keep the ViT MLP blocks in FP32 at evaluation time.

Under torch.no_grad, sam3.model.vitdet.Mlp uses the fused `addmm_act`, which casts
to BF16. For FP32 evaluation the unfused operations are used instead; weights and
model structure are unchanged.
"""
import torch


def fp32_mlp_forward(self, x):
    assert x.dtype == self.fc1.weight.dtype == self.fc2.weight.dtype == torch.float32
    x = self.fc1(x)
    x = self.act(x)
    x = self.drop1(x)
    x = self.norm(x)
    x = self.fc2(x)
    x = self.drop2(x)
    return x


def install_fp32_mlp():
    from sam3.model import vitdet
    vitdet.Mlp.forward = fp32_mlp_forward
