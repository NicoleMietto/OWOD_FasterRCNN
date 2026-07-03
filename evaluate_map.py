"""
This module calculates the standard Mean Average Precision (mAP) for the known classes 
of the OWOD Faster R-CNN model using the COCO standard metric (IoU=0.50:0.95).
Unknown classes are filtered out to ensure a fair standard evaluation on knowns.
"""
import torch
import torchvision
from torchvision.transforms import functional as F
from OWOD_detector import OWODFasterRCNN
import json
import os
from tqdm import tqdm
from torchmetrics.detection.mean_ap import MeanAveragePrecision
from PIL import Image

def evaluate_map(checkpoint_path, val_json_path, image_dir, device, use_spatial_cnn=False, use_explicit_unknown=False, use_size_filter=False):
    print(f"\n--- OFFICIAL mAP EVALUATION: {checkpoint_path} ---")
    
    model = OWODFasterRCNN(num_known_classes=10, use_spatial_cnn=use_spatial_cnn, use_explicit_unknown=use_explicit_unknown, use_size_filter=use_size_filter)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'], strict=False)
    else:
        model.load_state_dict(checkpoint, strict=False)
    model.to(device)
    model.eval()

    with open(val_json_path, 'r') as f:
        data = json.load(f)
        
    known_classes_list = [1, 3, 5, 17, 27, 44, 52, 62, 72, 84]
    cat_to_cont = {cat_id: i + 1 for i, cat_id in enumerate(known_classes_list)}
    
    img_to_anns = {img['id']: [] for img in data['images']}
    for ann in data['annotations']:
        img_to_anns[ann['image_id']].append(ann)

    valid_images = [img for img in data['images'] if len(img_to_anns[img['id']]) > 0]
    
    # Use all images for the final evaluation
    images_to_eval = valid_images
    
    # Initialize torchmetrics metric
    metric = MeanAveragePrecision(box_format='xyxy', iou_type='bbox', class_metrics=False)
    
    print(f"Calculating mAP on {len(images_to_eval)} validation images...")
    
    for img_info in tqdm(images_to_eval):
        img_path = os.path.join(image_dir, img_info['file_name'])
        if not os.path.exists(img_path):
            continue
            
        anns = img_to_anns[img_info['id']]
        if len(anns) == 0:
            continue
            
        image = Image.open(img_path).convert("RGB")
        image_tensor = F.to_tensor(image).to(device)

        with torch.no_grad():
            with torch.cuda.amp.autocast():
                detections = model([image_tensor])[0]
            
        pred_boxes = detections['boxes'].cpu()
        pred_labels = detections['labels'].cpu()
        pred_scores = detections['scores'].cpu()
        
        # Filter out "Unknown" predictions because mAP is computed ONLY on known classes
        mask_known = (pred_labels != 81) & (pred_labels != 11) & (pred_labels != 21)
        pred_boxes = pred_boxes[mask_known]
        pred_labels = pred_labels[mask_known]
        pred_scores = pred_scores[mask_known]
        
        # COCO top 100
        top_k = min(100, len(pred_boxes))
        pred_boxes = pred_boxes[:top_k]
        pred_labels = pred_labels[:top_k]
        pred_scores = pred_scores[:top_k]
        
        preds = [
            dict(
                boxes=pred_boxes,
                scores=pred_scores,
                labels=pred_labels,
            )
        ]
        
        # Prepare Ground Truth
        gt_boxes_list = []
        gt_labels_list = []
        for ann in anns:
            x, y, w, h = ann['bbox']
            if ann['category_id'] in cat_to_cont:
                gt_boxes_list.append([x, y, x+w, y+h])
                gt_labels_list.append(cat_to_cont[ann['category_id']])
                
        if len(gt_boxes_list) > 0:
            target = [
                dict(
                    boxes=torch.tensor(gt_boxes_list, dtype=torch.float32),
                    labels=torch.tensor(gt_labels_list, dtype=torch.int64),
                )
            ]
            
            metric.update(preds, target)

    print("\nFinal mAP computation in progress (may take a few minutes)...")
    result = metric.compute()
    
    print("="*40)
    print(" mAP RESULTS (COCO Standard) ")
    print("="*40)
    print(f"mAP (IoU=0.50:0.95): {result['map'].item() * 100:.2f}%")
    print(f"mAP@50 (IoU=0.50):   {result['map_50'].item() * 100:.2f}%")
    print(f"mAP@75 (IoU=0.75):   {result['map_75'].item() * 100:.2f}%")
    print("="*40)

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to epoch_X.pth")
    parser.add_argument("--use_spatial_cnn", action="store_true", help="Set if model was trained with CNN")
    parser.add_argument("--use_explicit_unknown", action="store_true", help="Set if model was trained with explicit unknown class")
    parser.add_argument("--use_size_filter", action="store_true", help="Set if model was trained with size filter")
    args = parser.parse_args()
    
    val_json = "/kaggle/input/datasets/awsaf49/coco-2017-dataset/coco2017/annotations/instances_val2017.json"
    img_dir = "/kaggle/input/datasets/awsaf49/coco-2017-dataset/coco2017/val2017"
    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    
    evaluate_map(args.checkpoint, val_json, img_dir, device, args.use_spatial_cnn, args.use_explicit_unknown, args.use_size_filter)
