import torch
from segment_anything import sam_model_registry
import torch
from segment_anything import sam_model_registry
MODEL_TYPE = "vit_h"

sam = sam_model_registry[MODEL_TYPE](checkpoint='C:/Users/HP/vscode_satcard/SAM_refinement/sam_vit_h_4b8939.pth')
DEVICE = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
sam.to(device=DEVICE)
import cv2
from segment_anything import SamAutomaticMaskGenerator

mask_generator = SamAutomaticMaskGenerator(sam)

image_bgr = cv2.imread("C:/Users/HP/vscode_satcard/SAM_refinement/crop_1_green_yellow_red.png")
image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
result = mask_generator.generate(image_rgb)
import supervision as sv

mask_annotator = sv.MaskAnnotator(color_lookup=sv.ColorLookup.INDEX)

detections = sv.Detections.from_sam(result)
annotated_image = mask_annotator.annotate(image_bgr, detections)
cv2.imwrite("crop1_g_y_r.jpg", annotated_image)
