# C4 · Evaluation script

import torch
from tqdm import tqdm
from torchmetrics.classification import MultilabelAUROC

def macro_dice(preds, targets, threshold=0.5, epsilon=1e-8):
    preds = torch.sigmoid(preds)
    preds = (preds > threshold).float()
    targets = targets.float()

    dims = (0, 2, 3)
    intersection = torch.sum(preds * targets, dim=dims)
    sums = torch.sum(preds + targets, dim=dims)

    dice = (2 * intersection) / (sums + epsilon)
    class_mean_dice = torch.mean(dice)
    return class_mean_dice

def macro_iou(preds, targets, threshold=0.5, epsilon=1e-8):
    preds = torch.sigmoid(preds)
    preds = (preds > threshold).float()
    targets = targets.float()

    dims = (0, 2, 3)
    
    intersection = torch.sum(preds * targets, dim=dims)
    union = torch.sum(preds + targets, dim=dims) - intersection

    iou_per_class = intersection / (union + epsilon)
    return torch.mean(iou_per_class)

def balanced_pixel_accuracy(preds, targets, threshold=0.5, epsilon=1e-8):
    preds = torch.sigmoid(preds)
    preds = (preds > threshold).float()
    targets = targets.float()

    dims = (0, 2, 3)
    
    tp = torch.sum(preds * targets, dim=dims)
    actual_positives = torch.sum(targets, dim=dims)
    
    class_accuracy = tp / (actual_positives + epsilon)
    return torch.mean(class_accuracy)

def macro_precision_recall_f1(preds, targets, threshold=0.5, epsilon=1e-8):
    preds = torch.sigmoid(preds)
    preds = (preds > threshold).float()
    targets = targets.float()

    dims = (0, 2, 3)
    
    tp = torch.sum(preds * targets, dim=dims)
    fp = torch.sum(preds * (1 - targets), dim=dims)
    fn = torch.sum((1 - preds) * targets, dim=dims)

    precision_per_class = tp / (tp + fp + epsilon)
    recall_per_class = tp / (tp + fn + epsilon)
    f1_per_class = (2 * precision_per_class * recall_per_class) / (precision_per_class + recall_per_class)

    macro_precision = torch.mean(precision_per_class)
    macro_recall = torch.mean(recall_per_class)
    macro_f1 = torch.mean(f1_per_class)
    return macro_precision, macro_recall, macro_f1

def get_macro_auc(preds, targets, num_classes):
    auc_metric = MultilabelAUROC(num_labels=num_classes, average="macro")
    
    preds_flat = preds.permute(0, 2, 3, 1).reshape(-1, num_classes)
    targets_flat = targets.permute(0, 2, 3, 1).reshape(-1, num_classes)
    
    targets_flat = targets_flat.long()
    return auc_metric(preds_flat, targets_flat)

def evaluate_epoch(model, dataloader, loss_fn, epoch, device):
    with torch.no_grad():
        all_preds = []
        all_targets = []
        loop = tqdm(dataloader, desc=f"Validation Epoch: {epoch+1}", leave=False)
        for images, masks in loop:
            preds = model(images.to(device))['out']
            all_preds.append(preds.detach().cpu())
            all_targets.append(masks.cpu())

        all_preds = torch.cat(all_preds, axis=0)
        all_targets = torch.cat(all_targets, axis=0)

        return macro_dice(all_preds, all_targets), loss_fn(all_preds, all_targets)

def evaluate(model, dataloader, num_classes, device):
    with torch.no_grad():
        all_preds = []
        all_targets = []
        loop = tqdm(dataloader, desc=f"Testing: ")
        for images, masks in loop:
            preds = model(images.to(device))['out']
            all_preds.append(preds.detach().cpu())
            all_targets.append(masks.cpu())

        all_preds = torch.cat(all_preds, axis=0)
        all_targets = torch.cat(all_targets, axis=0)
        macro_precision, macro_recall, macro_f1 = macro_precision_recall_f1(all_preds, all_targets)

        return {'dice': macro_dice(all_preds, all_targets),
                'iou': macro_iou(all_preds, all_targets),
                'acc': balanced_pixel_accuracy(all_preds, all_targets),
                'precision': macro_precision, 'recall': macro_recall, 'f1': macro_f1,
                'auc': get_macro_auc(all_preds, all_targets, num_classes)}