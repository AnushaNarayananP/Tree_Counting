import torch
import cv2
import numpy as np
from segment_anything import sam_model_registry, SamAutomaticMaskGenerator
import supervision as sv

# SAM setup
MODEL_TYPE = "vit_h"
CHECKPOINT_PATH = r"C:/Users/HP/vscode_satcard/SAM_refinement/sam_vit_h_4b8939.pth"
sam = sam_model_registry[MODEL_TYPE](checkpoint=CHECKPOINT_PATH)
DEVICE = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
sam.to(device=DEVICE)
mask_generator = SamAutomaticMaskGenerator(sam)

# read image
IMAGE_PATH = "C:/Users/HP/vscode_satcard/SAM_refinement/DJI_20250609161932_0454_D_2025.JPG"
image_bgr = cv2.imread(IMAGE_PATH)
image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

# read bounding boxes
label_file = "C:/Users/HP/vscode_satcard/SAM_refinement/DJI_20250609161932_0454_D_2025.txt"
bboxes = []
with open(label_file, "r") as f:
    for line in f:
        parts = line.strip().split()
        cls, x_center, y_center, w, h = map(float, parts[0:5])

        img_height, img_width = image_bgr.shape[:2]
        x_center *= img_width
        y_center *= img_height
        w *= img_width
        h *= img_height

        x_min = int(x_center - w/2)
        y_min = int(y_center - h/2)
        x_max = int(x_center + w/2)
        y_max = int(y_center + h/2)

        bboxes.append([x_min, y_min, x_max, y_max])

bboxes = np.array(bboxes)

# run SAM
masks = mask_generator.generate(image_rgb)
mask_maps = [m['segmentation'] for m in masks]

# initialize counters
bbox_with_mask = 0
bbox_without_mask = 0
mask_without_bbox = 0

# for each bbox, see if it intersects with any mask
bbox_mask_hits = np.zeros(len(bboxes), dtype=bool)
mask_bbox_hits = np.zeros(len(mask_maps), dtype=bool)

for i, bbox in enumerate(bboxes):
    x1, y1, x2, y2 = bbox
    bbox_area = (x2 - x1) * (y2 - y1)
    
    for j, mask in enumerate(mask_maps):
        # get mask bounding rectangle
        mask_indices = np.argwhere(mask)
        if mask_indices.shape[0] == 0:
            continue
        my1, mx1 = mask_indices.min(axis=0)
        my2, mx2 = mask_indices.max(axis=0)

        # calculate IoU between bbox and mask bounding rectangle
        inter_x1 = max(x1, mx1)
        inter_y1 = max(y1, my1)
        inter_x2 = min(x2, mx2)
        inter_y2 = min(y2, my2)

        inter_w = max(0, inter_x2 - inter_x1)
        inter_h = max(0, inter_y2 - inter_y1)
        inter_area = inter_w * inter_h

        union_area = bbox_area + (mx2 - mx1) * (my2 - my1) - inter_area
        iou = inter_area / union_area if union_area > 0 else 0

        if iou > 0.1:  # adjust threshold as you like
            bbox_mask_hits[i] = True
            mask_bbox_hits[j] = True

# count them
bbox_with_mask = bbox_mask_hits.sum()
bbox_without_mask = len(bboxes) - bbox_with_mask
mask_without_bbox = len(mask_maps) - bbox_with_mask

print(f"Bounding boxes with masks: {bbox_with_mask}")
print(f"Bounding boxes without masks: {bbox_without_mask}")
print(f"Masks without bounding boxes: {mask_without_bbox}")
total_masks = len(mask_maps)
sum_masks_bbox_wo_mask = bbox_without_mask + total_masks

# Calculate percentage over total bounding boxes and round
if len(bboxes) > 0:
    percent = round(sum_masks_bbox_wo_mask  * (80/100))
    print(f" sum_masks_bbox_wo_mask  * (80/100) : {percent}")
# visualization
for bbox in bboxes:
    x1, y1, x2, y2 = bbox
    cv2.rectangle(image_bgr, (x1, y1), (x2, y2), (0,255,0), 2)

mask_annotator = sv.MaskAnnotator(color_lookup=sv.ColorLookup.INDEX)
detections = sv.Detections.from_sam(masks)
annotated_image = mask_annotator.annotate(image_bgr, detections)

cv2.imwrite("DJI_20250609161932_0454_D_2025_1_1_annotated.jpg", annotated_image)

