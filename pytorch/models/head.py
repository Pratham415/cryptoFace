import math
import torch
import torch.nn as nn

class ArcFace(nn.Module):
    """
    ArcFace: Additive Angular Margin Loss Head for Deep Face Recognition.
    """
    def __init__(self, embedding_dim: int, num_classes: int, s: float = 64.0, m: float = 0.5):
        super(ArcFace, self).__init__()
        self.embedding_dim = embedding_dim
        self.num_classes = num_classes
        self.s = s
        self.m = m
        self.eps = 1e-7

        self.kernel = nn.Parameter(torch.Tensor(embedding_dim, num_classes))
        nn.init.normal_(self.kernel, std=0.01)

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor):
        """
        :param embeddings: Feature embeddings (B, embedding_dim)
        :param labels: Target class labels (B,)
        :return: Scaled logits with angular margin applied
        """
        embeddings_norm = torch.norm(embeddings, p=2, dim=1, keepdim=True)
        embeddings_normalized = torch.divide(embeddings, embeddings_norm + 1e-10)
        
        kernel_norm = torch.norm(self.kernel, p=2, dim=0, keepdim=True)
        kernel_normalized = torch.divide(self.kernel, kernel_norm + 1e-10)

        cosine = embeddings_normalized @ kernel_normalized
        cosine = cosine.clamp(-1 + self.eps, 1 - self.eps)

        theta = cosine.acos()
        
        m_hot = torch.zeros_like(cosine)
        m_hot.scatter_(1, labels.view(-1, 1), self.m)

        theta_m = torch.clamp(theta + m_hot, min=self.eps, max=math.pi - self.eps)
        cosine_m = theta_m.cos()
        logits = cosine_m * self.s

        return logits