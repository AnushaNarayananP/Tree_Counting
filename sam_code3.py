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
IMAGE_PATH = "C:/Users/HP/vscode_satcard/SAM_refinement/1000070981_crop_1.jpg"
image_bgr = cv2.imread(IMAGE_PATH)
image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

# read bounding boxes from text
# assuming text format: class_id x_min y_min x_max y_max
label_file = "C:/Users/HP/vscode_satcard/SAM_refinement/1000070981_crop_1.txt"
bboxes = []
with open(label_file, "r") as f:
    for line in f:
        parts = line.strip().split()
        cls, x_center, y_center, w, h = map(float, parts[0:5])
        
        # convert normalized to absolute pixel coordinates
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
count=0
# run sam automatic masks
masks = mask_generator.generate(image_rgb)
mask_maps = [m['segmentation'] for m in masks]

# counters
bbox_with_mask = 0
bbox_without_mask = 0
mask_without_bbox = 0

# find overlaps
bbox_mask_error_flags = np.zeros(len(bboxes))
mask_bbox_flags = np.zeros(len(mask_maps))

for i, bbox in enumerate(bboxes):
    x1, y1, x2, y2 = bbox
    box_area = (x2 - x1) * (y2 - y1)
    box_mask = np.zeros(image_rgb.shape[:2], dtype=np.uint8)
    box_mask[y1:y2, x1:x2] = 1
    
    found = False
    for j, mask in enumerate(mask_maps):
        symmetric_diff = np.logical_xor(mask, box_mask)
        box_minus_mask = np.logical_and(box_mask, np.logical_not(mask))
        intersection = np.logical_and(symmetric_diff, box_minus_mask)
        intersection_sum = intersection.sum()
        iou = intersection_sum / box_mask.sum() if intersection_sum > 0 else 0
        bbox_mask_error_flags[i] = iou 
        
        if iou==0 :  # adjust threshold if needed
            bbox_with_mask += 1
            break
        elif (iou > 0) and (iou < 1):  # adjust threshold if needed
            bbox_with_mask += 1
            
            count+=1
            break
print(f"iou>0 and iou<1 count: {count}")
print(f"iou>0 and iou<1 bbox_mask_error_flags: {bbox_mask_error_flags}")
bbox_without_mask= len(bboxes) - bbox_with_mask
mask_without_bbox = len(masks) - bbox_with_mask

print(f"Bounding boxes with masks: {bbox_with_mask}")
print(f"Bounding boxes without masks: {bbox_without_mask}")
print(f"Masks without bounding boxes: {mask_without_bbox}")
# visualize
# draw bboxes
for bbox in bboxes:
    x1, y1, x2, y2 = bbox
    cv2.rectangle(image_bgr, (x1, y1), (x2, y2), (0,255,0), 2)

mask_annotator = sv.MaskAnnotator(color_lookup=sv.ColorLookup.INDEX)
detections = sv.Detections.from_sam(masks)
annotated_image = mask_annotator.annotate(image_bgr, detections)
# Number of masks
cv2.imwrite("100007_crop_5.jpg", annotated_image)