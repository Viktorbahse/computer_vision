import random
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import albumentations as A
import cv2
import numpy as np
import torch
from albumentations import Compose, DualTransform, PadIfNeeded, RandomCrop
from torch import nn
from torch.optim.swa_utils import AveragedModel
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.models import convnext_tiny, ConvNeXt_Tiny_Weights
from torchvision.models.segmentation.deeplabv3 import DeepLabV3, DeepLabHead
from torchvision.models.mobilenetv3 import MobileNet_V3_Large_Weights
from torchvision.models.segmentation import deeplabv3_mobilenet_v3_large
from tqdm import tqdm

from utils.datasets import CocoLvisDataset
from utils.misc import draw_points, draw_probmap, save_checkpoint
from utils.points_sampler import MultiPointSampler
from utils.clicker import Clicker


class MyLoss(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, logits, targets):
        valid = targets >= 0
        targets_safe = torch.where(valid, targets, torch.zeros_like(targets))
        loss = nn.functional.binary_cross_entropy_with_logits(logits, targets_safe, reduction='none')
        p = torch.sigmoid(logits)
        temp = p * targets_safe + (1-p) * (1 - targets_safe)
        focal = ((0.25 * targets_safe + 0.75 * (1-targets_safe))* (1-temp).pow(2)* loss)
        valid_f = valid.float()
        focal = (focal * valid_f).sum()/valid_f.sum().clamp_min(1.0)
        p_v = p*valid_f
        t_v = targets_safe*valid_f
        dice = 1.0-(2*(p_v*t_v).sum() + 1e-6)/(p_v.sum()+t_v.sum()+1e-6)
        return 0.5*(focal+dice)

class ConvNext(nn.Module):
    def __init__(self):
        super().__init__()
        weights = ConvNeXt_Tiny_Weights.IMAGENET1K_V1
        convnext = convnext_tiny(weights=weights)

        self.feat = convnext.features

        old = self.feat[0]
        old_conv = old[0]
        new_conv = nn.Conv2d(old_conv.in_channels+3, old_conv.out_channels, old_conv.kernel_size, stride=old_conv.stride, padding=old_conv.padding, bias=old_conv.bias is not None)

        with torch.no_grad():
            new_conv.weight[:,:old_conv.in_channels] = old_conv.weight
            new_conv.weight[:, old_conv.in_channels:] = 0
            if old_conv.bias is not None:
                new_conv.bias[:] = old_conv.bias
        self.feat[0] = nn.Sequential(new_conv, old[1])

    def forward(self, x):
        return {'out': self.feat(x)}


class ISModel(nn.Module):
    # Your model should not have required parameters for init
    def __init__(
        self,
        pretrained=False,
    ):
        super().__init__()

        self.normalization = BatchImageNormalize(
            [0.485, 0.456, 0.406],
            [0.229, 0.224, 0.225],
        )

        # Positive, Negative and Previous Mask
        self.coord_feature_ch = 3
        self.dist_maps = DistMaps(
            norm_radius=5,
            spatial_scale=1.0,
            use_disks=True,
        )

        bacbone = ConvNext()
        classifire = DeepLabHead(768, num_classes=1)

        self.feature_extractor = DeepLabV3(bacbone, classifire)
        self.feature_extractor.classifier[0].project[3] = nn.Identity()
        '''
        weights = MobileNet_V3_Large_Weights.IMAGENET1K_V1 if pretrained else None
        self.feature_extractor = deeplabv3_mobilenet_v3_large(
            num_classes=1,
            weights_backbone=weights,
        )

        # Add user clicks and mask on input
        old_conv = self.feature_extractor.backbone["0"][0]

        new_conv = nn.Sequential(
            nn.Conv2d(
                old_conv.in_channels + self.coord_feature_ch,
                old_conv.out_channels,
                kernel_size=1,
                bias=False,
            ),
            nn.BatchNorm2d(old_conv.out_channels),
            nn.LeakyReLU(negative_slope=0.2),
            nn.Conv2d(
                old_conv.out_channels,
                old_conv.out_channels,
                kernel_size=(3, 3),
                stride=(2, 2),
                padding=(1, 1),
                bias=False,
            ),
        )

        self.feature_extractor.backbone["0"][0] = new_conv

        # Remove Dropout layer
        self.feature_extractor.classifier[0].project[3] = nn.Identity()
        '''
        # Will be used in testing
        self.pred_thr = 0.5

    def freeze(self, freeze = True):
        for p in self.parameters():
            p.requires_grad = not freeze 
        if freeze:
            for p in self.feature_extractor.backbone.feat[0].parameters():
                p.requires_grad = True
            for p in self.feature_extractor.classifier.parameters():
                p.requires_grad = True

    def forward(self, image, points):
        image, prev_mask = self.prepare_input(image)
        coord_features = self.get_coord_features(image, prev_mask, points)
        outputs = self.backbone_forward(image, coord_features)
        return outputs

    def prepare_input(self, image):
        prev_mask = image[:, 3:, :, :]
        image = image[:, :3, :, :]
        image = self.normalization(image)
        return image, prev_mask

    def backbone_forward(self, image, coord_features):
        net_input = torch.cat((image, coord_features), dim=1)
        net_outputs = self.feature_extractor(net_input)["out"]
        return {"instances": net_outputs}

    def get_coord_features(self, image, prev_mask, points):
        coord_features = self.dist_maps(image, points)
        coord_features = torch.cat((prev_mask, coord_features), dim=1)
        return coord_features

    def restore_from_checkpoint(self, checkpoint_path, device):
        checkpoint = torch.load(checkpoint_path, weights_only=True, map_location=device)
        self.load_state_dict(checkpoint["state_dict"])
        return self


class Predictor:
    def __init__(self, model, device):
        self.original_image = None
        self.device = device
        self.prev_prediction = None
        self.net = model
        self.to_tensor = transforms.ToTensor()

    def set_input_image(self, image):
        image_nd = self.to_tensor(image)
        self.original_image = image_nd.to(self.device)
        if len(self.original_image.shape) == 3:
            self.original_image = self.original_image.unsqueeze(0)
        self.prev_prediction = torch.zeros_like(self.original_image[:, :1, :, :])

    def get_prediction(self, clicker, prev_mask=None):
        clicks_list = deepcopy(clicker.get_clicks())

        input_image = self.original_image
        if prev_mask is None:
            prev_mask = self.prev_prediction

        input_image = torch.cat((input_image, prev_mask), dim=1)

        prev_size = input_image.shape[2:]
        input_image = torch.nn.functional.interpolate(
            input_image,
            (400, 400),
            mode="bilinear",
            align_corners=True,
        )

        # Scale clicks too
        for click in clicks_list:
            click.coords = (
                click.coords[0] / (prev_size[0] / 400.0),
                click.coords[1] / (prev_size[1] / 400.0),
            )

        prediction = self._get_prediction(input_image, [clicks_list])
        prediction = torch.nn.functional.interpolate(
            prediction,
            prev_size,
            mode="bilinear",
            align_corners=True,
        )
        prediction = torch.sigmoid(prediction)

        self.prev_prediction = prediction
        return prediction.cpu().numpy()[0, 0]

    def _get_prediction(self, image_nd, clicks_lists):
        points_nd = self.get_points_nd(clicks_lists)
        return self.net(image_nd, points_nd)["instances"]

    def get_points_nd(self, clicks_lists):
        total_clicks = []
        num_pos_clicks = [
            sum(click.is_positive for click in clicks_list)
            for clicks_list in clicks_lists
        ]
        num_neg_clicks = [
            len(clicks_list) - num_pos
            for clicks_list, num_pos in zip(clicks_lists, num_pos_clicks)
        ]
        num_max_points = max(num_pos_clicks + num_neg_clicks)
        num_max_points = max(1, num_max_points)

        for clicks_list in clicks_lists:
            neg_clicks, pos_clicks = targets = [], []
            for click in clicks_list:
                targets[click.is_positive].append(click.coords_and_indx)

            pos_padding = num_max_points - len(pos_clicks)
            pos_clicks = pos_clicks + pos_padding * [(-1, -1, -1)]

            neg_padding = num_max_points - len(neg_clicks)
            neg_clicks = neg_clicks + neg_padding * [(-1, -1, -1)]

            total_clicks.append(pos_clicks + neg_clicks)

        return torch.tensor(total_clicks, device=self.device)


class DistMaps(torch.nn.Module):
    def __init__(self, norm_radius=5, spatial_scale=1.0, use_disks=True):
        super().__init__()
        self.spatial_scale = spatial_scale
        self.norm_radius = norm_radius
        self.use_disks = use_disks

    def get_coord_features(self, points, rows, cols):
        num_points = points.shape[1] // 2
        points = points.view(-1, points.size(2))
        points, _ = torch.split(points, [2, 1], dim=1)

        invalid_points = torch.max(points, dim=1, keepdim=False)[0] < 0
        row_array = torch.arange(
            start=0,
            end=rows,
            step=1,
            dtype=torch.float32,
            device=points.device,
        )
        col_array = torch.arange(
            start=0,
            end=cols,
            step=1,
            dtype=torch.float32,
            device=points.device,
        )

        coord_rows, coord_cols = torch.meshgrid(
            row_array,
            col_array,
            indexing="ij",
        )
        coords = torch.stack((coord_rows, coord_cols), dim=0)
        coords = coords.unsqueeze(0).repeat(points.size(0), 1, 1, 1)

        add_xy = points * self.spatial_scale
        add_xy = add_xy.view(points.size(0), points.size(1), 1, 1)
        coords.add_(-add_xy)
        if not self.use_disks:
            coords.div_(self.norm_radius * self.spatial_scale)
        coords.mul_(coords)

        coords[:, 0] += coords[:, 1]
        coords = coords[:, :1]

        coords[invalid_points, :, :, :] = 1e6

        coords = coords.view(-1, num_points, 1, rows, cols)
        coords = coords.min(dim=1)[0]  # -> (bs * num_masks * 2) x 1 x h x w
        coords = coords.view(-1, 2, rows, cols)

        if self.use_disks:
            coords = (coords <= (self.norm_radius * self.spatial_scale) ** 2).float()
        else:
            coords.sqrt_().mul_(2).tanh_()

        return coords

    def forward(self, x, coords):
        return self.get_coord_features(coords, x.shape[2], x.shape[3])


class BatchImageNormalize:
    def __init__(self, mean, std, dtype=torch.float):
        self.mean = torch.as_tensor(mean, dtype=dtype)[None, :, None, None]
        self.std = torch.as_tensor(std, dtype=dtype)[None, :, None, None]

    def __call__(self, tensor):
        tensor = tensor.clone()

        tensor.sub_(self.mean.to(tensor.device))
        tensor.div_(self.std.to(tensor.device))
        return tensor


def get_next_points(pred, gt, points, click_indx, pred_thresh=0.5):
    """Simulate click to the area with largest error"""
    assert click_indx > 0
    pred = pred.cpu().numpy()[:, 0, :, :]
    gt = gt.cpu().numpy()[:, 0, :, :] > 0.5

    fn_mask = gt & (pred < pred_thresh)
    fp_mask = ~gt & (pred > pred_thresh)

    fn_mask = np.pad(fn_mask, ((0, 0), (1, 1), (1, 1)), "constant").astype(np.uint8)
    fp_mask = np.pad(fp_mask, ((0, 0), (1, 1), (1, 1)), "constant").astype(np.uint8)
    num_points = points.size(1) // 2
    points = points.clone()

    for bindx in range(fn_mask.shape[0]):
        fn_mask_dt = cv2.distanceTransform(fn_mask[bindx], cv2.DIST_L2, 5)[1:-1, 1:-1]
        fp_mask_dt = cv2.distanceTransform(fp_mask[bindx], cv2.DIST_L2, 5)[1:-1, 1:-1]

        fn_max_dist = np.max(fn_mask_dt)
        fp_max_dist = np.max(fp_mask_dt)

        is_positive = (fn_max_dist > fp_max_dist).item()
        dt = fn_mask_dt if is_positive else fp_mask_dt
        inner_mask = dt > max(fn_max_dist, fp_max_dist) / 2.0
        indices = np.argwhere(inner_mask)
        if len(indices) > 0:
            coords = indices[np.random.randint(0, len(indices))]
            if is_positive:
                points[bindx, num_points - click_indx, 0] = float(coords[0])
                points[bindx, num_points - click_indx, 1] = float(coords[1])
                points[bindx, num_points - click_indx, 2] = float(click_indx)
            else:
                points[bindx, 2 * num_points - click_indx, 0] = float(coords[0])
                points[bindx, 2 * num_points - click_indx, 1] = float(coords[1])
                points[bindx, 2 * num_points - click_indx, 2] = float(click_indx)

    return points


class ISTrainer:
    def __init__(
        self,
        model,
        cfg,
        instance_loss,
        trainset,
        valset,
        image_dump_interval=10,
        checkpoint_interval=10,
        max_initial_points=0,
        max_interactive_clicks=0,
    ):
        self.cfg = cfg
        self.max_initial_points = max_initial_points
        self.instance_loss = instance_loss
        self.max_interactive_clicks = max_interactive_clicks
        self.checkpoint_interval = checkpoint_interval
        self.image_dump_interval = image_dump_interval
        self.trainset = trainset
        self.valset = valset
        self.best_iou3 = -1.0

        train_size = trainset.get_samples_number()
        print(f"Dataset of {train_size} samples was loaded for training.")
        val_size = valset.get_samples_number()
        print(f"Dataset of {val_size} samples was loaded for validation.")

        self.train_data = DataLoader(
            trainset,
            batch_size=cfg.batch_size,
            shuffle=True,
            drop_last=True,
            pin_memory=True,
            num_workers=4,
        )

        self.val_data = DataLoader(
            valset,
            batch_size=cfg.val_batch_size,
            shuffle=False,
            drop_last=True,
            pin_memory=True,
            num_workers=4,
        )

        self.device = cfg.device
        self.net = model.to(self.device)
        self.optim = torch.optim.AdamW(self.net.parameters(), lr=3e-4)
        self.scaler = torch.amp.GradScaler("cuda", enabled=True) 

        self.ema = AveragedModel(self.net, avg_fn=self.ema_avg, use_buffers=True).to(self.device)

    def ema_avg(self, avg, cur, n):
        if n<1000:
            return cur
        return 0.999 * avg + 0.001 * cur

    def run(self, num_epochs, validation=True):
        print(f"Total Epochs: {num_epochs}")

        number_of_steps = len(self.train_data)
        all_steps = num_epochs * number_of_steps
        steps_for_warmup = max(1, number_of_steps)

        warmup = torch.optim.lr_scheduler.LinearLR(
            self.optim, start_factor=0.1, total_iters=steps_for_warmup
        )
        cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optim, T_max=all_steps - steps_for_warmup, eta_min=1e-5
        )
        self.scheduler = torch.optim.lr_scheduler.SequentialLR(
            self.optim, schedulers=[warmup, cosine], milestones=[steps_for_warmup]
        )

        for epoch in range(num_epochs):
            if epoch == 0:
                self.net.freeze(freeze=True)
            else:
                self.net.freeze(freeze=False)
            self.training(epoch)
            if validation:
                self.validation(epoch)

    def training(self, epoch):
        tbar = tqdm(self.train_data, ncols=100)
        self.net.train()
        train_loss = 0.0

        for i, batch_data in enumerate(tbar):
            global_step = epoch * len(self.train_data) + i

            with torch.amp.autocast("cuda", dtype=torch.float16):
                loss, splitted_batch_data, outputs = self.batch_forward(batch_data, epoch=epoch)
            self.optim.zero_grad()
            self.scaler.scale(loss).backward()
            self.scaler.step(self.optim)
            self.scaler.update()
            self.ema.update_parameters(self.net)
            self.scheduler.step()
            train_loss += loss.item()

            if (
                self.image_dump_interval > 0
                and global_step % self.image_dump_interval == 0
            ):
                self.save_visualization(
                    splitted_batch_data,
                    outputs,
                    global_step,
                    prefix="train",
                )

            tbar.set_description(f"Epoch {epoch}, training loss {train_loss/(i+1):.4f}")

        save_checkpoint(self.net, self.cfg.CHECKPOINTS_PATH, epoch=None)

        if epoch % self.checkpoint_interval == 0:
            save_checkpoint(self.net, self.cfg.CHECKPOINTS_PATH, epoch=epoch)

    def calculate_iou3(self, predictor, img, mask):
        gt_mask = (mask == 1)                       
        clicker = Clicker(gt_mask=gt_mask)
        pred_mask = np.zeros_like(gt_mask)         
        with torch.no_grad():
            predictor.set_input_image(img)
            for _ in range(3):
                clicker.make_next_click(pred_mask)
                probs = predictor.get_prediction(clicker)
                pred_mask = probs > 0.5     

        union = (pred_mask | gt_mask).sum()
        if union == 0:
            return None   
        return (pred_mask & gt_mask).sum() / union


    def validation(self, epoch):
        tbar = tqdm(self.val_data, ncols=100)
        self.ema.eval()  
        predictor = Predictor(self.ema, self.device)
        iou3 = 0
        n = 0
        for i, batch_data in enumerate(tbar):
            imgs = batch_data["images"]
            masks = batch_data["instances"]

            for j in range(imgs.size(0)):
                img = imgs[j,:3].detach().cpu().permute(1,2,0).numpy()
                mask = masks[j,0].detach().cpu().numpy()
                iou = self.calculate_iou3(predictor, img, mask)
                if iou is not None:
                    iou3 += iou
                    n+=1


            tbar.set_description(f"Epoch {epoch} IoU@3: {iou3/max(n,1)}")

        mean_iou3 = iou3/max(n,1)
        print(f"Epoch {epoch}: IoU@3 {mean_iou3}")

        if mean_iou3 > self.best_iou3:
            self.best_iou3 = mean_iou3
            torch.save(
                {"state_dict": self.ema.module.state_dict()},
                str(self.cfg.CHECKPOINTS_PATH / "best_checkpoint.pt"),
            )
            print(f"New best_checkpoint.pt with IoU@3={mean_iou3:.4f}")

    def batch_forward(self, batch_data, validation=False, epoch=0):
        with torch.set_grad_enabled(not validation):
            batch_data = {k: v.to(self.device) for k, v in batch_data.items()}
            image, gt_mask, points = (
                batch_data["images"],
                batch_data["instances"],
                batch_data["points"],
            )

            prev_output = torch.zeros_like(image, dtype=torch.float32)[:, :1, :, :]

            # Make interactive steps
            with torch.no_grad():
                if validation:
                    num_iters = 3
                else:
                    if epoch == 0:
                        num_iters = random.randint(0, self.max_interactive_clicks)
                    elif epoch<2:
                        num_iters = random.randint(1, self.max_interactive_clicks)
                    elif epoch<3:
                        num_iters = random.randint(2, self.max_interactive_clicks)
                    else:
                        num_iters = 3


                for click_indx in range(num_iters):
                    if not validation:
                        self.net.eval()

                    net_input = torch.cat((image, prev_output), dim=1)
                    prev_output = self.net(net_input, points)["instances"]
                    prev_output = torch.sigmoid(prev_output)

                    points = get_next_points(
                        prev_output,
                        gt_mask,
                        points,
                        click_indx + 1,
                    )

                    if not validation:
                        self.net.train()

            batch_data["points"] = points

            net_input = torch.cat((image, prev_output), dim=1)
            output = self.net(net_input, points)

            loss = self.instance_loss(output["instances"], batch_data["instances"])
            loss = torch.mean(loss)

        return loss, batch_data, output

    def save_visualization(
        self,
        splitted_batch_data,
        outputs,
        global_step,
        prefix,
    ):
        output_images_path = self.cfg.VIS_PATH / prefix

        if not output_images_path.exists():
            output_images_path.mkdir(parents=True)
        image_name_prefix = f"{global_step:06d}"

        def _save_image(suffix, image):
            cv2.imwrite(
                str(output_images_path / f"{image_name_prefix}_{suffix}.jpg"),
                image,
                [cv2.IMWRITE_JPEG_QUALITY, 85],
            )

        images = splitted_batch_data["images"]
        points = splitted_batch_data["points"]
        instance_masks = splitted_batch_data["instances"]

        gt_instance_masks = instance_masks.cpu().numpy()
        predicted_instance_masks = (
            torch.sigmoid(outputs["instances"]).detach().cpu().numpy()
        )
        points = points.detach().cpu().numpy()

        image_blob, points = images[0], points[0]
        gt_mask = np.squeeze(gt_instance_masks[0], axis=0)
        predicted_mask = np.squeeze(predicted_instance_masks[0], axis=0)

        image = image_blob.cpu().numpy() * 255
        image = image.transpose((1, 2, 0))

        image_with_points = draw_points(
            image,
            points[: self.max_initial_points],
            (0, 255, 0),
        )
        image_with_points = draw_points(
            image_with_points,
            points[self.max_initial_points :],
            (255, 0, 0),
        )

        gt_mask[gt_mask < 0] = 0.25
        gt_mask = draw_probmap(gt_mask)
        predicted_mask = draw_probmap(predicted_mask)
        viz_image = np.hstack((image_with_points, gt_mask, predicted_mask))
        viz_image = viz_image.astype(np.uint8)

        _save_image("instance_segmentation", viz_image[:, :, ::-1])


class UniformRandomResize(DualTransform):
    """Example of how to implement spatial augmentations.

    Note that we need to recalculate click (keypoint) positions!
    """

    def __init__(
        self,
        scale_range,
        interpolation=cv2.INTER_LINEAR,
        always_apply=True,
        p=1,
    ):
        super().__init__(always_apply, p)
        self.scale_range = scale_range
        self.interpolation = interpolation

    def get_params_dependent_on_data(self, params, data):
        scale = random.uniform(*self.scale_range)
        height = int(round(params["shape"][0] * scale))
        width = int(round(params["shape"][1] * scale))
        return {"new_height": height, "new_width": width}

    def apply(
        self,
        img,
        new_height=0,
        new_width=0,
        interpolation=cv2.INTER_LINEAR,
        **params,
    ):
        resize_op = A.augmentations.geometric.resize.Resize(
            height=new_height,
            width=new_width,
            interpolation=interpolation,
        )
        return resize_op(image=img)["image"]

    def apply_to_keypoint(self, keypoint, new_height=0, new_width=0, **params):
        scale_x = new_width / params["cols"]
        scale_y = new_height / params["rows"]
        keypoint = A.augmentations.geometric.functional.keypoint_scale(
            keypoint,
            scale_x,
            scale_y,
        )
        return keypoint

    def apply_to_bbox(self, *_, **__):
        raise NotImplementedError()

    def get_transform_init_args_names(self):
        return "scale_range", "interpolation"

    @property
    def targets_as_params(self):
        return ["image"]


def train_segmentation():
    input_size = (400, 400)
    model = ISModel(pretrained=True)

    cfg = SimpleNamespace()
    exp_path = Path("./experiments")
    cfg.EXP_PATH = exp_path
    cfg.CHECKPOINTS_PATH = exp_path / "checkpoints"
    cfg.VIS_PATH = exp_path / "vis"

    cfg.EXP_PATH.mkdir(parents=True, exist_ok=True)
    cfg.CHECKPOINTS_PATH.mkdir(exist_ok=True)
    cfg.VIS_PATH.mkdir(exist_ok=True)

    cfg.device = torch.device("cuda")

    cfg.max_initial_points = 24
    cfg.batch_size = 48
    cfg.val_batch_size = cfg.batch_size

    instance_loss = MyLoss()

    # You can add more augmentations here
    h, w = input_size
    train_augmentator = Compose(
        [
            UniformRandomResize(scale_range=(0.75, 1.40)),
            PadIfNeeded(
                min_height=h,
                min_width=w,
                border_mode=cv2.BORDER_CONSTANT,
                fill=0,
            ),
            A.ShiftScaleRotate(0.05, 0.1, 15),
            RandomCrop(*input_size),
            A.HorizontalFlip(p=0.5),
            A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05, p=0.5),
            A.CoarseDropout((1, 4), (8, 32), (8, 32), p=0.2)
        ],
        p=1.0,
    )

    val_augmentator = Compose(
        [
            PadIfNeeded(
                min_height=h,
                min_width=w,
                border_mode=cv2.BORDER_CONSTANT,
                fill=0,
            ),
            RandomCrop(*input_size),
        ],
        p=1.0,
    )

    points_sampler = MultiPointSampler(
        cfg.max_initial_points,
        prob_gamma=0.80,
        merge_objects_prob=0.15,
        max_num_merged_objects=2,
    )

    trainset = CocoLvisDataset(
        "./COCO_LVIS", 
        split="train",
        augmentator=train_augmentator,
        min_object_area=1000,
        points_sampler=points_sampler,
        epoch_len=30000,
        stuff_prob=0.30,
    )

    valset = CocoLvisDataset(
        "./COCO_LVIS",
        split="val",
        augmentator=val_augmentator,
        min_object_area=1000,
        points_sampler=points_sampler,
        epoch_len=2000,
    )

    trainer = ISTrainer(
        model,
        cfg,
        instance_loss,
        trainset,
        valset,
        checkpoint_interval=5,
        image_dump_interval=1000,
        max_initial_points=cfg.max_initial_points,
        max_interactive_clicks=3,
    )

    trainer.run(num_epochs=10)


if __name__ == "__main__":
    train_segmentation()
