"""
This module evaluates the performance of the trained OWOD Faster R-CNN model.
It computes the standard Unknown Recall (U-Recall) and Known Recall, as well as
the experimental GT-Recall@1 by extracting embeddings for ground truth bounding boxes.
"""
import torch
import torchvision
from torchvision.transforms import functional as F
from OWOD_detector import OWODFasterRCNN
import json
import os
import numpy as np
from PIL import Image
from tqdm import tqdm

from torchvision.ops import box_iou

def evaluate_model(checkpoint_path, val_json_path, image_dir, device, use_spatial_cnn=False, use_explicit_unknown=False, use_size_filter=False):
    print(f"\n--- OFFICIAL EVALUATION: {checkpoint_path} ---")
    
    # 1. Load Model
    model = OWODFasterRCNN(num_known_classes=10, use_spatial_cnn=use_spatial_cnn, use_explicit_unknown=use_explicit_unknown, use_size_filter=use_size_filter)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'], strict=False)
    else:
        model.load_state_dict(checkpoint, strict=False)
    model.to(device)
    model.eval()

    # 2. Load original COCO Annotations
    with open(val_json_path, 'r') as f:
        data = json.load(f)
        
    known_classes = {1, 3, 5, 17, 27, 44, 52, 62, 72, 84}
    
    img_to_anns = {img['id']: [] for img in data['images']}
    for ann in data['annotations']:
        img_to_anns[ann['image_id']].append(ann)

    # Variables for Metrics
    total_gt_known = 0
    total_gt_unknown = 0
    hits_known = 0
    hits_unknown = 0
    
    all_embeddings = []
    all_labels = []

    # Filter out completely empty images (without any ground truth)
    valid_images = [img for img in data['images'] if len(img_to_anns[img['id']]) > 0]
    
    # Use all valid images for the final evaluation
    num_eval_images = len(valid_images)
    images_to_eval = valid_images[:num_eval_images]
    
    print(f"Calculating Metrics on {num_eval_images} validation images...")
    
    for img_info in tqdm(images_to_eval):
        img_path = os.path.join(image_dir, img_info['file_name'])
        if not os.path.exists(img_path):
            continue
            
        anns = img_to_anns[img_info['id']]
        if len(anns) == 0:
            continue
            
        image = Image.open(img_path).convert("RGB")
        image_tensor = F.to_tensor(image).to(device)

        # --- PART 1: Unknown Recall and Known Recall (Standard Inference) ---
        with torch.no_grad():
            with torch.cuda.amp.autocast():
                detections = model([image_tensor])[0]
            
        pred_boxes = detections['boxes'].cpu().numpy()
        pred_labels = detections['labels'].cpu().numpy()
        pred_scores = detections['scores'].cpu().numpy()
        
        # Faster R-CNN already sorts by descending score by default.
        # Keep the top 100 absolute predictions for the image (COCO standard for Evaluation, including U-Recall)
        top_k = min(100, len(pred_boxes))
        pred_boxes = pred_boxes[:top_k]
        pred_labels = pred_labels[:top_k]
        pred_scores = pred_scores[:top_k]

        # Separate predictions
        mask_unk_pred = (pred_labels == 81) | (pred_labels == 11) | (pred_labels == 21)
        unk_pred_boxes = pred_boxes[mask_unk_pred]
        known_pred_boxes = pred_boxes[~mask_unk_pred]
        known_pred_labels = pred_labels[~mask_unk_pred]

        # --- PART 2: Recall@1 (Extracting Embeddings on Ground Truths) ---
        gt_boxes_for_emb = []
        gt_labels_for_emb = []
        
        for ann in anns:
            x, y, w, h = ann['bbox']
            if w > 10 and h > 10: # ignore too small
                gt_box = [x, y, x+w, y+h]
                gt_label = ann['category_id']
                
                gt_boxes_for_emb.append(gt_box)
                gt_labels_for_emb.append(gt_label)
                
                # Vectorized Recall calculation:
                is_known = gt_label in known_classes
                gt_tensor = torch.tensor([gt_box], dtype=torch.float32)
                
                if is_known:
                    total_gt_known += 1
                    if len(known_pred_boxes) > 0:
                        pred_tensor = torch.tensor(known_pred_boxes, dtype=torch.float32)
                        ious = box_iou(gt_tensor, pred_tensor)[0]
                        if (ious > 0.5).any():
                            hits_known += 1
                else:
                    total_gt_unknown += 1
                    if len(unk_pred_boxes) > 0:
                        pred_tensor = torch.tensor(unk_pred_boxes, dtype=torch.float32)
                        ious = box_iou(gt_tensor, pred_tensor)[0]
                        if (ious > 0.5).any():
                            hits_unknown += 1

        # Extract embeddings of GT boxes for Recall@1
        if len(gt_boxes_for_emb) > 0:
            gt_boxes_tensor = torch.tensor(gt_boxes_for_emb, dtype=torch.float32).to(device)
            with torch.no_grad():
                with torch.cuda.amp.autocast():
                    # Create a dummy target so that the Faster RCNN transform
                    # scales our bounding boxes consistently with the image resize!
                    target = [{'boxes': gt_boxes_tensor, 'labels': torch.tensor(gt_labels_for_emb, device=device)}]
                    images_list, targets_list = model.detector.transform([image_tensor], target)
                    
                    features = model.detector.backbone(images_list.tensors)
                    # Use the transformed boxes (targets_list) and the real dimensions of the scaled image
                    box_features = model.detector.roi_heads.box_roi_pool(features, [t['boxes'] for t in targets_list], images_list.image_sizes)
                    
                    embeddings = model.embedding_head(box_features)
                all_embeddings.append(embeddings.cpu().numpy())
                all_labels.extend(gt_labels_for_emb)

    # --- FINAL RECALL@1 CALCULATION ---
    X = np.concatenate(all_embeddings, axis=0)
    Y = np.array(all_labels)
    
    print("\nCalculating Recall@1 on Embeddings...")
    hits_r1 = 0
    # Normalize X
    X_norm = X / np.linalg.norm(X, axis=1, keepdims=True)
    
    # Perform vectorized similarity calculation on GPU (very fast)
    X_tensor = torch.tensor(X_norm, device=device, dtype=torch.float32)
    Y_tensor = torch.tensor(Y, device=device)
    
    # Calculate NxN matrix in one shot
    sims = torch.mm(X_tensor, X_tensor.t())
    # Ignore self by setting diagonal to -1
    sims.fill_diagonal_(-1)
    
    # Find the index of the nearest neighbor for all elements simultaneously
    closest_idx = torch.argmax(sims, dim=1)
    
    # Count how many have the same label
    hits_r1 = (Y_tensor[closest_idx] == Y_tensor).sum().item()
            
    recall_at_1 = (hits_r1 / len(Y)) * 100
    u_recall = (hits_unknown / total_gt_unknown) * 100 if total_gt_unknown > 0 else 0
    k_recall = (hits_known / total_gt_known) * 100 if total_gt_known > 0 else 0

    print("="*40)
    print(" FINAL RESULTS (PAPER METRICS) ")
    print("="*40)
    print(f"Known Recall (Proxy per mAP): {k_recall:.2f}% ({hits_known}/{total_gt_known})")
    print(f"Unknown Recall (U-Recall):    {u_recall:.2f}% ({hits_unknown}/{total_gt_unknown})")
    print(f"GT-Recall@1 (Oracle Embeddings): {recall_at_1:.2f}% ({hits_r1}/{len(Y)})")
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
    
    evaluate_model(args.checkpoint, val_json, img_dir, device, args.use_spatial_cnn, args.use_explicit_unknown, args.use_size_filter)
