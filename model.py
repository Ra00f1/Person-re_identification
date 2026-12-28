"""ResNet-50 embedding model and the cross-camera triplet loss."""
import torch
from torch import nn
from torchvision import transforms
from torchvision.models import ResNet50_Weights, resnet50

IMAGE_SIZE = (256, 128)  # height, width: people are tall
_normalize = [transforms.ToTensor(), transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])]

# Both take RGB uint8 arrays
eval_transform = transforms.Compose([transforms.ToPILImage(), transforms.Resize(IMAGE_SIZE), *_normalize])
train_transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize(IMAGE_SIZE),
    transforms.RandomHorizontalFlip(),
    transforms.Pad(10),
    transforms.RandomCrop(IMAGE_SIZE),
    transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.05),
    *_normalize,
    transforms.RandomErasing(p=0.5),
])


class ReIDModel(nn.Module):
    """mode "baseline": plain ImageNet features, nothing to train.
    mode "frozen": ResNet-50 stays fixed, only the embedding layer learns.
    mode "finetune": the last ResNet block learns too.
    """

    def __init__(self, mode, num_people=0, dim=512, pretrained=True):
        super().__init__()
        net = resnet50(weights=ResNet50_Weights.IMAGENET1K_V1 if pretrained else None)
        self.mode = mode
        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool, net.layer1, net.layer2, net.layer3)
        self.last_block = net.layer4
        self.stem.requires_grad_(False)
        self.last_block.requires_grad_(mode == "finetune")
        if mode != "baseline":
            self.embed = nn.Linear(2048, dim)
            self.norm = nn.BatchNorm1d(dim)
            self.classifier = nn.Linear(dim, num_people, bias=False)

    def train(self, training=True):
        # Frozen parts stay in eval mode so their batch norm statistics don't drift
        super().train(training)
        self.stem.eval()
        if self.mode != "finetune":
            self.last_block.eval()
        return self

    def forward(self, x):
        """Training: (embedding for the triplet loss, person logits). Eval: embedding for matching."""
        with torch.no_grad():
            x = self.stem(x)
        x = self.last_block(x).mean(dim=(2, 3))  # global average pooling
        if self.mode == "baseline":
            return x
        x = self.embed(x)
        normed = self.norm(x)
        return (x, self.classifier(normed)) if self.training else normed


def cross_camera_triplet_loss(embeddings, labels, cams, margin=0.3):
    """Batch-hard triplet loss where the positive must come from the other camera."""
    embeddings = embeddings.float()
    squared = (embeddings[:, None] - embeddings[None]).pow(2).sum(dim=2)
    distance = squared.clamp(min=1e-12).sqrt()
    same = labels[:, None] == labels[None]
    positive = same & (cams[:, None] != cams[None])
    hardest_positive = distance.masked_fill(~positive, float("-inf")).max(dim=1).values
    hardest_negative = distance.masked_fill(same, float("inf")).min(dim=1).values
    return (hardest_positive - hardest_negative + margin).clamp(min=0).mean()
