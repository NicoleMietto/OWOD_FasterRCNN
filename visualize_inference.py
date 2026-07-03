"""
This script generates side-by-side visual comparisons between different trained models.
It runs inference on the validation set and plots bounding boxes for known and 
unknown predictions to qualitatively evaluate the Open World Object Detector.
"""
import torch
import torchvision
from PIL import Image
from torchvision.transforms import functional as F
from OWOD_detector import OWODFasterRCNN
import os
import json
import matplotlib.pyplot as plt

def main():
    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    print(f"Avvio test visuale comparativo su {device}...")

    # 1. Models to test
    checkpoints_to_test = {
        "Best Model (Epochs 1-7)": "/kaggle/working/best_model.pth",
        "Last Model (Epoch 12 - Open World)": "/kaggle/working/owod_model_last.pth"
    }
    
    # 2. Create an "On-the-fly" Test Split from the REAL COCO validation set (never used for train/val)
    coco_val_path = "/kaggle/input/datasets/awsaf49/coco-2017-dataset/coco2017/annotations/instances_val2017.json"
    if not os.path.exists(coco_val_path):
        print(f"❌ Error: {coco_val_path} not found!")
        return

    with open(coco_val_path, 'r') as f:
        data = json.load(f)
        
    # Our 10 known classes
    known_classes = {1, 3, 5, 17, 27, 44, 52, 62, 72, 84}
    
    # Group annotations by image
    img_to_anns = {img['id']: [] for img in data['images']}
    for ann in data['annotations']:
        img_to_anns[ann['image_id']].append(ann)

    # Find images that have AT LEAST one known class (OWOD rule)
    images_to_test = []
    for img in data['images']:
        anns = img_to_anns[img['id']]
        if any(ann['category_id'] in known_classes for ann in anns):
            images_to_test.append(img)
            if len(images_to_test) >= 10:
                break
    img_dir = "/kaggle/input/datasets/awsaf49/coco-2017-dataset/coco2017/val2017"
    
    # 3. Load both models IN MEMORY
    models = {}
    for name, path in checkpoints_to_test.items():
        if os.path.exists(path):
            print(f"Loading {name} from {path}...")
            model = OWODFasterRCNN(num_known_classes=10, use_spatial_cnn=True)
            checkpoint = torch.load(path, map_location=device)
            if 'model_state_dict' in checkpoint:
                model.load_state_dict(checkpoint['model_state_dict'], strict=False)
            else:
                model.load_state_dict(checkpoint, strict=False)
            model.to(device)
            model.eval() # INFERENCE MODE
            models[name] = model
        else:
            print(f"⚠️ WARNING: Model {path} not found! Skipping.")

    if len(models) == 0:
        print("❌ No models loaded. Aborting.")
        return

    output_dir = "/kaggle/working/visual_test_comparisons"
    os.makedirs(output_dir, exist_ok=True)

    # 4. Iterate over images
    print("\nStarting inference and graph generation...")
    for img_info in images_to_test:
        img_path = os.path.join(img_dir, img_info['file_name'])
        if not os.path.exists(img_path):
            continue
            
        image = Image.open(img_path).convert("RGB")
        image_tensor = F.to_tensor(image).to(device)
        image_to_draw = (image_tensor.cpu() * 255).to(torch.uint8)

        # Create Matplotlib figure for Side-by-Side
        fig, axes = plt.subplots(1, len(models), figsize=(12 * len(models), 12))
        if len(models) == 1:
            axes = [axes]

        for idx, (model_name, model) in enumerate(models.items()):
            with torch.no_grad():
                detections = model([image_tensor]) 
            
            pred = detections[0]
            boxes = pred['boxes'].cpu()
            labels = pred['labels'].cpu()
            scores = pred['scores'].cpu()

            colors, text_labels, keep_boxes, keep_scores_list = [], [], [], []
            
            # Base filter (50% threshold to see more items)
            for box, label, score in zip(boxes, labels, scores):
                if score > 0.5: 
                    keep_boxes.append(box)
                    keep_scores_list.append(score)
                    
                    # 81 (or 21 depending on the dataset) is the dummy label for Unknown
                    if label.item() == 81 or label.item() == 21 or label.item() == 11:
                        colors.append("red") 
                        text_labels.append(f"UNKNOWN: {score:.2f}")
                    else:
                        colors.append("green") 
                        text_labels.append(f"Known {label.item()}: {score:.2f}")
            
            if len(keep_boxes) > 0:
                keep_boxes = torch.stack(keep_boxes)
                keep_scores_tensor = torch.stack(keep_scores_list)
                
                # Visual NMS
                final_keep = torchvision.ops.nms(keep_boxes, keep_scores_tensor, iou_threshold=0.3)
                
                keep_boxes = keep_boxes[final_keep]
                colors = [colors[i] for i in final_keep]
                text_labels = [text_labels[i] for i in final_keep]
                
                drawn_image = torchvision.utils.draw_bounding_boxes(
                    image_to_draw, keep_boxes, labels=text_labels, 
                    colors=colors, width=4
                )
            else:
                drawn_image = image_to_draw

            img_pil = F.to_pil_image(drawn_image)
            axes[idx].imshow(img_pil)
            axes[idx].set_title(model_name, fontsize=20, fontweight='bold')
            axes[idx].axis('off')
            
        plt.tight_layout()
        save_path = os.path.join(output_dir, f"compare_{img_info['file_name']}")
        plt.savefig(save_path, bbox_inches='tight', dpi=150)
        plt.close(fig)
        
    print(f"\nFinished! Comparative images saved in the folder '{output_dir}'.")
    print("Go see them and look for the RED boxes in the last model!")

if __name__ == "__main__":
    main()
