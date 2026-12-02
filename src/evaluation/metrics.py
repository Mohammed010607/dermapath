import torch

EPS = 1e-7

def _binarise(logits, threshold=0.5):
    return (torch.sigmoid(logits) > threshold).float()

def dice_coefficient(logits, target, threshold=0.5):
    pred = _binarise(logits, threshold)
    dims = (1, 2, 3)
    intersection = (pred * target).sum(dims)
    cardinality = pred.sum(dims) + target.sum(dims)
    return (2 * intersection + EPS) / (cardinality + EPS)



def iou_score(logits, target, threshold=0.5):
    pred = _binarise(logits, threshold)
    dims = (1, 2, 3)
    intersection = (pred * target).sum(dims)
    union = pred.sum(dims) + target.sum(dims) - intersection
    return (intersection + EPS) / (union + EPS)


def pixel_accuracy(logits, target, threshold=0.5):
    pred = _binarise(logits, threshold)
    dims = (1, 2, 3)
    correct = (pred == target).float().sum(dims)
    total = target.shape[1] * target.shape[2] * target.shape[3]
    return correct / total

def sensitivity(logits, target, threshold=0.5):
    pred = _binarise(logits, threshold)
    dims = (1, 2, 3)
    tp = (pred * target).sum(dims)
    fn = ((1 - pred) * target).sum(dims)
    return (tp + EPS) / (tp + fn + EPS)



def specificity(logits, target, threshold=0.5):
    pred = _binarise(logits, threshold)
    dims = (1, 2, 3)
    tn = ((1 - pred) * (1 - target)).sum(dims)
    fp = (pred * (1 - target)).sum(dims)
    return (tn + EPS) / (tn + fp + EPS)

METRIC_FUNCTIONS = {
    "dsc": dice_coefficient,
    "iou": iou_score,
    "pixel_accuracy": pixel_accuracy,
    "sensitivity": sensitivity,
    "specificity": specificity,

    
}




def compute_metrics(logits, target, threshold=0.5):
    return {name: fn(logits, target, threshold) for name, fn in METRIC_FUNCTIONS.items()}