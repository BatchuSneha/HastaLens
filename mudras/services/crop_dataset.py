"""Image dataset for CNN training. Kept free of Django model imports: DataLoader worker processes (spawned on
macOS) import this module without Django being set up."""
from .classifiers.cnn import MEAN, SIZE, STD


class CropDataset:
    """Module-level (picklable) so DataLoader worker processes can use it on macOS (spawn start method)."""

    def __init__(self, root, paths, y, train):
        from torchvision import transforms as T
        self.root, self.paths, self.y = str(root), list(paths), [int(v) for v in y]
        self.tf = T.Compose(([T.RandomResizedCrop(SIZE, scale=(0.75, 1.0), ratio=(0.9, 1.1)),
                              T.RandomRotation(12), T.ColorJitter(0.3, 0.3, 0.3, 0.05)] if train else [T.Resize(SIZE)]) +
                            [T.ToTensor(), T.Normalize(MEAN.tolist(), STD.tolist())])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        from PIL import Image
        return self.tf(Image.open(f"{self.root}/{self.paths[i]}").convert("RGB")), self.y[i]
