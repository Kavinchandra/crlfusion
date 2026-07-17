import torch
import numpy as np
import cv2
# from PIL import Image

# Colors in BGR
COLOR_DET = (0, 0, 255)       # red
COLOR_SEG = (0, 255, 0)       # green
COLOR_PDET = (0, 0, 255)      # red
COLOR_PSEG = (0, 255, 0)      # green

def single_channel(mask):
    if len(mask.shape) == 3:
        # collapse 3 channels (0/1) to 1 channel
        return mask[:, :, 0]
    return mask

def mask_to_color(mask, color):
    mask = single_channel(mask)        # H×W
    mask = mask.astype(np.float32)     # convert to float (0 or 1)
    return mask_to_color_float(mask, color)

def mask_to_color_float(mask, color):
    """
    mask: H×W float32 in [0,1]
    color: (B,G,R) tuple in [0,255]
    returns: H×W×3 float32 colored heatmap
    """
    # H, W = mask.shape

    # Expand mask to 3 channels
    mask3 = np.repeat(mask[:, :, None], 3, axis=2)  # H×W×3

    # Convert color to float
    color = np.array(color, dtype=np.float32) / 255.0

    # Multiply mask intensity with the color
    colored = mask3 * color  # element-wise

    return colored.astype(np.float32)

def DisplayHMI(input_path, box_labels, labels_Seg, labels_Det, model_outputs):
    camera_image = cv2.imread(input_path[0])
    # camera_image = np.asarray(Image.open(input_path[0]))
    # camera_image = cv2.cvtColor(camera_image, cv2.COLOR_BGR2RGB)
    camera_image_normalized = camera_image.astype(np.float32) / 255.0
    camera_image_normalized = camera_image_normalized[:, :850, :]
    camera_image_normalized_ = camera_image_normalized.copy()


    for box_label in box_labels: #ground truth bbox
        x1, y1, x2, y2 = box_label[0][6], box_label[0][7], box_label[0][8], box_label[0][9]
        # Convert to integer and ensure coordinates are within image dimensions
        x1, y1, x2, y2 = int(x1 / 2), int(y1 / 2), int(x2 / 2), int(y2 / 2)
        camera_image_normalized_ = cv2.rectangle(camera_image_normalized_, (x1, y1), (x2, y2), (0, 0, 255), 2)

    # Model outputs
    pred_obj = model_outputs['Detection'].detach().cpu().numpy().copy()[0]
    pred_obj = pred_obj.squeeze(axis=0)
    pred_det = cv2.merge((pred_obj, pred_obj, pred_obj))
    pred_det = pred_det.astype(np.float32)
    pred_det = pred_det[:, :850, :]
    pred_seg = torch.sigmoid(model_outputs['Segmentation']).detach().cpu().numpy().copy()[0]
    pred_seg = pred_seg.squeeze(axis=0)
    pred_seg = cv2.merge((pred_seg, pred_seg, pred_seg))
    pred_seg = pred_seg.astype(np.float32)

    labels_Det = labels_Det.detach().cpu().numpy().copy()[0]
    labels_Det = labels_Det.squeeze(axis=0)
    labels_Det = cv2.merge((labels_Det, labels_Det, labels_Det))
    labels_Det = labels_Det.astype(np.float32)
    labels_Det = labels_Det[:, :850, :]
    labels_Seg = labels_Seg.detach().cpu().numpy().copy()[0]
    labels_Seg = labels_Seg.astype(np.float32)
    labels_Seg = cv2.merge((labels_Seg, labels_Seg, labels_Seg))
    labels_Seg = labels_Seg.astype(np.float32)

    det_color = mask_to_color(labels_Det, COLOR_DET)
    seg_color = mask_to_color(labels_Seg, COLOR_SEG)
    pred_det_color = mask_to_color(pred_det, COLOR_PDET)
    pred_seg_color = mask_to_color(pred_seg, COLOR_PSEG)

    blend_GT = cv2.addWeighted(camera_image_normalized_, 1, det_color, 0.3, 0)
    blend_GT = cv2.addWeighted(blend_GT, 1, seg_color, 0.3, 0)

    pred_GT = cv2.addWeighted(camera_image_normalized_, 1, pred_det_color, 0.3, 0)
    pred_GT = cv2.addWeighted(pred_GT, 1, pred_seg_color, 0.3, 0)

    blend_GT = np.clip(blend_GT, 0, 1)
    pred_GT = np.clip(pred_GT, 0, 1)

    return np.hstack((blend_GT, pred_GT))
