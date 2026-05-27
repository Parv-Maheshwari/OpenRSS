import os, torch
from torch.utils.data.dataset import Dataset
import numpy as np
import PIL
from PIL import Image


class MF_dataset(Dataset):

    def __init__(self, data_dir, split, input_h=None, input_w=None, transform=[],
                 mask_modality="none"):
        # input_h/input_w default to None — when unset the 4-channel RGB+T PNG
        # is loaded at its native shape with no resize. Pass explicit
        # (input_h, input_w) to score on a custom grid.
        # Returns the standard 3-tuple `(image (4,H,W) float, label (H,W) int64,
        # name str)` — earlier revisions also emitted a (3,H,W) jet-colormapped
        # `th` viz tensor, but every consumer (own_MF.py, OpenRSS run_eval, OTAS
        # eval_common) discarded it. The matplotlib import + colormap+resize per
        # frame was therefore pure overhead and has been removed.
        super(MF_dataset, self).__init__()

        assert split in ['train', 'val', 'test', 'test_day', 'test_night', 'val_test', 'most_wanted'], \
            'split must be "train"|"val"|"test"|"test_day"|"test_night"|"val_test"|"most_wanted"'  # test_day, test_night
        # Modality-ablation switch (parallels GOD_dataset). MFNet ships 4-channel RGB+T PNGs;
        # we zero one modality before the forward pass so the same SAM-LoRA forward is exercised
        # with only one input source. Used by the qualitative grid overlay analysis.
        if mask_modality not in {"none", "rgb_only", "thermal_only"}:
            raise ValueError(f"mask_modality must be one of none|rgb_only|thermal_only, got {mask_modality!r}")
        self.mask_modality = mask_modality

        with open(os.path.join(data_dir, split + '.txt'), 'r') as f:
            self.names = [name.strip() for name in f.readlines()]

        self.data_dir = data_dir
        self.split = split
        self.input_h = input_h
        self.input_w = input_w
        self.transform = transform
        self.n_data = len(self.names)

    def read_image(self, name, folder):
        file_path = os.path.join(self.data_dir, '%s/%s.png' % (folder, name))
        image = np.asarray(PIL.Image.open(file_path))
        return image

    def __getitem__(self, index):
        name = self.names[index]
        image = self.read_image(name, 'images')
        label = self.read_image(name, 'labels')
        for func in self.transform:
            image, label = func(image, label)
        # Apply modality mask so the model receives the masked channels.
        if self.mask_modality == "rgb_only":
            image = image.copy()
            image[:, :, 3] = 0
        elif self.mask_modality == "thermal_only":
            image = image.copy()
            image[:, :, :3] = 0

        if self.input_h is not None and self.input_w is not None:
            image = np.asarray(PIL.Image.fromarray(image).resize((self.input_w, self.input_h)))
            label = np.asarray(PIL.Image.fromarray(label).resize((self.input_w, self.input_h),
                                                                  resample=PIL.Image.NEAREST))
        image = image.astype(np.float32).transpose((2, 0, 1)) / 255
        label = label.astype(np.int64)
        return torch.tensor(image), torch.tensor(label), name

    def __len__(self):
        return self.n_data


if __name__ == '__main__':
    train_dataset = MF_dataset(data_dir="../../../a_dataset/MFNet_dataset", split='train')
    val_dataset = MF_dataset(data_dir="../../../a_dataset/MFNet_dataset", split='val')
    test_dataset = MF_dataset(data_dir="../../../a_dataset/MFNet_dataset", split='test')
    trainloader = torch.utils.data.DataLoader(train_dataset, batch_size=4)

