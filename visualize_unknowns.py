import torch
import torchvision
from torchvision.transforms import functional as F
from OWOD_detector import OWODFasterRCNN
import json
"""
This script focuses on visualizing the model's ability to detect unknown objects.
It searches the dataset for images with high overlap between predicted unknowns 
and ground truth unknown bounding boxes, generating clear visual outputs.
"""
import os
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image
from tqdm import tqdm
from torchvision.ops import box_iou

def visualize_best_unknowns(checkpoint_path, val_json_path, image_dir, output_dir, device, num_images_to_save=10, use_spatial_cnn=False, target_image_id=None, is_baseline=False, vertical_only=False):
    print(f"Caricamento modello da {checkpoint_path}...")
    
    if is_baseline:
        from OWOD_detector import OWODFasterRCNN
        model = OWODFasterRCNN(num_known_classes=10, use_spatial_cnn=use_spatial_cnn)
    else:
        model = OWODFasterRCNN(num_known_classes=10, use_spatial_cnn=True, use_explicit_unknown=True, use_size_filter=True)
        
    checkpoint = torch.load(checkpoint_path, map_location=device)
    state_dict = checkpoint.get('model_state_dict', checkpoint)
    
    # Remove 'module.' if saved with DataParallel
    new_state_dict = {}
    for k, v in state_dict.items():
        k_new = k.replace('module.', '') if k.startswith('module.') else k
        new_state_dict[k_new] = v
        
    missing, unexpected = model.load_state_dict(new_state_dict, strict=False)
    prefix = "[DEBUG Baseline]" if is_baseline else "[DEBUG OWOD]"
    print(f"{prefix} Missing keys: {len(missing)}, Unexpected keys: {len(unexpected)}")
        
    model.to(device)
    model.eval()

    print("Caricamento annotazioni COCO...")
    with open(val_json_path, 'r') as f:
        data = json.load(f)
        
    known_classes = {1, 3, 5, 17, 27, 44, 52, 62, 72, 84}
    
    img_to_anns = {img['id']: [] for img in data['images']}
    for ann in data['annotations']:
        img_to_anns[ann['image_id']].append(ann)

    os.makedirs(output_dir, exist_ok=True)
    
    # Filter only images containing AT LEAST one Unknown Ground Truth
    valid_images = []
    for img in data['images']:
        if target_image_id is not None and img['id'] != target_image_id:
            continue
            
        if vertical_only and img['width'] >= img['height']:
            continue
            
        anns = img_to_anns[img['id']]
        has_unknown_gt = any(ann['category_id'] not in known_classes for ann in anns)
        if has_unknown_gt:
            valid_images.append((img, anns))
            
    print(f"Trovate {len(valid_images)} immagini con Ground Truth sconosciuti.")
    
    import random
    random.shuffle(valid_images)
    results = []

    print("Running inference to visualize unknown detections...")
    # Randomly shuffle valid images to get a diverse sample
    import random
    random.seed(42)
    random.shuffle(valid_images)
    
    # Process images to find good visualizations
    for img_info, anns in tqdm(valid_images[:num_images_to_save * 3]):
        img_path = os.path.join(image_dir, img_info['file_name'])
        if not os.path.exists(img_path): continue
            
        image = Image.open(img_path).convert("RGB")
        image_tensor = F.to_tensor(image).to(device)

        with torch.no_grad():
            with torch.cuda.amp.autocast():
                detections = model([image_tensor])[0]
            
        pred_boxes = detections['boxes'].cpu().numpy()
        pred_labels = detections['labels'].cpu().numpy()
        pred_scores = detections['scores'].cpu().numpy()
        
        # Filter Top 100 to start from a clean baseline
        top_k = min(100, len(pred_boxes))
        pred_boxes = pred_boxes[:top_k]
        pred_labels = pred_labels[:top_k]
        pred_scores = pred_scores[:top_k]

        # Separate Known and Unknown predictions
        mask_unk_pred = (pred_labels == 11) | (pred_labels == 81) | (pred_labels == 21)
        
        unk_pred_boxes = pred_boxes[mask_unk_pred]
        unk_pred_scores = pred_scores[mask_unk_pred]
        
        known_pred_boxes = pred_boxes[~mask_unk_pred]
        known_pred_scores = pred_scores[~mask_unk_pred]
        known_pred_labels = pred_labels[~mask_unk_pred]

        # --- NMS ON KNOWN AND UNKNOWN SEPARATELY ---
        # So we show real predictions without artificial filters linked to Ground Truth
        if len(known_pred_boxes) > 0:
            k_tensor = torch.tensor(known_pred_boxes, dtype=torch.float32)
            k_scores = torch.tensor(known_pred_scores, dtype=torch.float32)
            keep_k = torchvision.ops.nms(k_tensor, k_scores, iou_threshold=0.4)
            
            # Apply NMS and filter by minimum threshold (e.g. > 0.3)
            keep_idx = keep_k.numpy()
            high_conf_mask = known_pred_scores[keep_idx] > 0.3
            keep_idx = keep_idx[high_conf_mask]
            
            # Take top 10 KNOWN
            known_pred_boxes = known_pred_boxes[keep_idx][:10]
            known_pred_scores = known_pred_scores[keep_idx][:10]
            known_pred_labels = known_pred_labels[keep_idx][:10]

        if len(unk_pred_boxes) > 0:
            u_tensor = torch.tensor(unk_pred_boxes, dtype=torch.float32)
            u_scores = torch.tensor(unk_pred_scores, dtype=torch.float32)
            keep_u = torchvision.ops.nms(u_tensor, u_scores, iou_threshold=0.4)
            # Take top 5 UNKNOWN
            unk_pred_boxes = unk_pred_boxes[keep_u.numpy()][:5]
            unk_pred_scores = unk_pred_scores[keep_u.numpy()][:5]
            
        # Extract Unknown Ground Truths (only to order images and draw them as reference)
        gt_unk_boxes = []
        for ann in anns:
            if ann['category_id'] not in known_classes:
                x, y, w, h = ann['bbox']
                if w > 10 and h > 10:
                    gt_unk_boxes.append([x, y, x+w, y+h])

        max_iou_in_image = 0.0
        if len(gt_unk_boxes) > 0 and len(unk_pred_boxes) > 0:
            gt_tensor = torch.tensor(gt_unk_boxes, dtype=torch.float32)
            pred_tensor = torch.tensor(unk_pred_boxes, dtype=torch.float32)
            ious = box_iou(gt_tensor, pred_tensor)
            
            max_ious, _ = ious.max(dim=0)
            if len(max_ious) > 0:
                max_iou_in_image = max_ious.max().item()

        # Save results for visualization
        results.append({
            'img_info': img_info,
            'img_path': img_path,
            'image': image,
            'known_pred_boxes': known_pred_boxes,
            'unk_pred_boxes': unk_pred_boxes,
            'gt_unk_boxes': gt_unk_boxes
        })
            
        # Stop once we have enough images
        if len(results) >= num_images_to_save:
            break

    top_results = results[:num_images_to_save]
    
    print(f"\nGenerating {len(top_results)} visual examples in the folder {output_dir}...")
    
    for idx, res in enumerate(top_results):
        img_info = res['img_info']
        image = Image.open(res['img_path']).convert("RGB")
        
        img_width, img_height = image.size
        dpi = 100
        fig, ax = plt.subplots(1, figsize=(img_width/dpi, img_height/dpi), dpi=dpi)
        fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
        ax.imshow(image)
        
        # 2. Draw KNOWN boxes in GREEN
        for box in res['known_pred_boxes']:
            xmin, ymin, xmax, ymax = box
            rect = patches.Rectangle((xmin, ymin), xmax-xmin, ymax-ymin, linewidth=4, edgecolor='green', facecolor='none')
            ax.add_patch(rect)

        # 3. Draw PREDICTED UNKNOWN boxes in RED
        for box in res['unk_pred_boxes']:
            xmin, ymin, xmax, ymax = box
            rect = patches.Rectangle((xmin, ymin), xmax-xmin, ymax-ymin, linewidth=4, edgecolor='red', facecolor='none')
            ax.add_patch(rect)

        plt.axis('off')
        save_path = os.path.join(output_dir, f"success_{idx+1}_img_{img_info['id']}.png")
        plt.savefig(save_path, bbox_inches='tight', pad_inches=0, transparent=True, dpi=150)
        plt.close(fig)
        
    print(f"Finished! You can find the images in: {output_dir}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to best_model_fixed.pth")
    parser.add_argument("--use_spatial_cnn", action="store_true")
    parser.add_argument("--target_image_id", type=int, default=None, help="Esegui solo su questo specifico Image ID")
    parser.add_argument("--is_baseline", action="store_true", help="Usa il modello baseline a 11 classi (senza unknown esplicita)")
    parser.add_argument("--vertical_only", action="store_true", help="Filtra e cerca solo immagini con formato verticale (height > width)")
    args = parser.parse_args()
    
    val_json = "/kaggle/input/datasets/awsaf49/coco-2017-dataset/coco2017/annotations/instances_val2017.json"
    img_dir = "/kaggle/input/datasets/awsaf49/coco-2017-dataset/coco2017/val2017"
    output_dir = "/kaggle/working/unknown_visualizations"
    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    
    visualize_best_unknowns(args.checkpoint, val_json, img_dir, output_dir, device, num_images_to_save=10, use_spatial_cnn=args.use_spatial_cnn, target_image_id=args.target_image_id, is_baseline=args.is_baseline, vertical_only=args.vertical_only)
