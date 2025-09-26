# Tree_Counting
1. Data Acquisition and Preparation
Collected aerial imagery datasets from publicly available web sources.


Selected 20 representative images for testing, covering different field conditions.


Images captured at varying resolutions to test robustness of detection.


Preprocessed images to normalize resolution and remove noise.


Labeled/annotated tree crowns for training and evaluation.


Created ground truth masks to validate detection accuracy.


Split the dataset into training (70%), validation (20%), and test (10%).


The ensured dataset includes different canopy sizes, densities, and illumination conditions.


Uploaded the dataset into a deep learning workflow for YOLOv8 and SAM testing.


Prepared data augmentation (rotation, flipping, scaling) to improve generalization.



2. Detection with YOLOv8
Implemented YOLOv8 (You Only Look Once, version 8) for object detection.


Trained YOLOv8 on aerial imagery for tree crown detection.


Model outputs bounding boxes around detected trees.


Achieved ~70% detection accuracy on test set of 20 images.


False negatives mainly occur in overlapping canopies and shadowed regions.


False positives occasionally appear in non-tree objects with similar texture.


Lightweight inference makes YOLOv8 scalable to large datasets.


Detection step provides a base for counting individual trees.


Each bounding box represents a unique tree crown candidate.


Results exported in COCO/YOLO format for further analysis.



3. Refinement with SAM (Segment Anything Model)
YOLOv8 bounding boxes are used as prompts for SAM segmentation.


SAM refines tree crown boundaries into pixel-accurate segmentation masks.


Each mask is color-coded for easy visualization of unique tree crowns.


Segmentation accounts for canopy shape irregularities better than bounding boxes.


SAM helps separate overlapping crowns into distinct regions.


Provides a more realistic estimate of canopy area.


Enables calculation of canopy cover and vegetation indices (NDVI, GCI, etc.).


Segmented crowns stored as polygon shapefiles for GIS integration.


Improves overall precision of crown detection pipeline.


Outputs are compatible with QGIS and other spatial tools.


4. Applications and Results
Generated automatic tree counts for all aerial images.


Identified missing or weak trees by comparing detections with plantation layout.


Tree counts directly support yield estimation and plantation management.


Segmentation masks allow calculation of tree canopy size per crown.


Canopy size variation helps monitor tree health and competition.


Detection + segmentation pipeline is scalable for large orchards and forests.


Baseline accuracy of 70% provides a foundation for further model fine-tuning.


Multi-season monitoring is possible by applying the same method across time-series images.


Helps detect growth trends, gaps, and mortality in plantations.


Integration with vegetation indices enables health and productivity assessment.



5. Conclusion
YOLOv8 provides fast and efficient detection of tree crowns.


SAM improves boundary precision with segmentation masks.


Combined pipeline achieves ~70% accuracy on test images.


Method supports automatic tree counting, canopy analysis, and plantation monitoring.


Future improvements: expand dataset, fine-tune YOLOv8, add domain-specific vegetation indices.


Approach can be extended to other crops and forestry applications.


Provides a scalable digital agriculture solution for monitoring large-scale plantations.


Supports precision agriculture, yield forecasting, and sustainable management.


Enhances decision-making for plantation managers.


GitHub repository with code and workflow shared for reproducibility.


GitHub Link: https://github.com/AnushaNarayananP/Tree_Counting

