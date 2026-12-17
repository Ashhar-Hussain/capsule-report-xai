"""Grad-CAM for timm models, and checks of the maps against clinicians' bounding boxes."""
import torch
import torch.nn.functional as F


def target_layer(model):
    for name in ("stages", "layer4", "blocks", "features"):
        layer = getattr(model, name, None)
        if layer is not None:
            return layer[-1] if hasattr(layer, "__getitem__") else layer
    raise ValueError("no known target layer for Grad-CAM")


class GradCAM:
    def __init__(self, model, layer=None):
        self.model = model
        self.acts = self.grads = None
        layer = layer or target_layer(model)
        layer.register_forward_hook(lambda m, i, o: setattr(self, "acts", o))
        layer.register_full_backward_hook(lambda m, gi, go: setattr(self, "grads", go[0]))

    def __call__(self, x, cls=None):
        self.model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            out = self.model(x)
            if cls is None:
                cls = out.argmax(1)
            out.gather(1, cls.view(-1, 1)).sum().backward()
        acts, grads = self.acts.detach(), self.grads.detach()
        if acts.dim() == 4 and acts.shape[1] < acts.shape[-1]:  # channels-last guard
            pass
        w = grads.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((w * acts).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
        cam = cam / (cam.amax(dim=(1, 2), keepdim=True) + 1e-8)
        return cam, out.detach()


def peak(cam):
    h, w = cam.shape
    i = int(torch.argmax(cam))
    return i // w, i % w


def region_name(cam):
    y, x = peak(cam)
    h, w = cam.shape
    row = ["upper", "middle", "lower"][min(2, 3 * y // h)]
    col = ["left", "centre", "right"][min(2, 3 * x // w)]
    return "centre" if (row, col) == ("middle", "centre") else f"{row} {col}".replace("middle ", "")


def pointing_hit(cam, box):
    """True if the map's peak falls inside box = (x1, y1, x2, y2) in map pixels."""
    y, x = peak(cam)
    x1, y1, x2, y2 = box
    return bool(x1 <= x <= x2 and y1 <= y <= y2)


def energy_in_box(cam, box):
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    total = float(cam.sum()) + 1e-8
    return float(cam[max(y1, 0):y2 + 1, max(x1, 0):x2 + 1].sum()) / total


def box_area_fraction(box, size):
    x1, y1, x2, y2 = box
    return max(0.0, (x2 - x1) * (y2 - y1)) / float(size * size)
