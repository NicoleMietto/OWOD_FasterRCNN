"""
This script processes the original MS-COCO dataset to generate the OWOD split.
It filters images to include only those containing at least one known class,
while actively stripping annotations of future classes so they act as unknown background.
"""
import json
from tqdm import tqdm
import random

def generate_standard_owod_split(coco_path, output_path, known_classes):
    """
    Generates the dataset following the Standard OWOD Split.
    It selects ALL images containing at least one known class,
    even if there are future classes in the background.
    Annotations for future classes are removed, so the network
    will see them but treat them as "unknown background".
    """
    known_classes = set(known_classes)
    
    print(f"Loading {coco_path}...")
    with open(coco_path, 'r') as f:
        coco = json.load(f)

    img_to_anns = {img['id']: [] for img in coco['images']}
    for ann in coco['annotations']:
        img_to_anns[ann['image_id']].append(ann)

    valid_images = []
    valid_annotations = []

    print("Filtering images (Standard OWOD Rule: keeping images with future classes)...")
    for img in tqdm(coco['images']):
        img_id = img['id']
        annotations = img_to_anns[img_id]
        
        categories_in_img = set(ann['category_id'] for ann in annotations)
        
        # 1. Must contain AT LEAST one known class
        has_known = not categories_in_img.isdisjoint(known_classes)
        
        # 2. Completely ignore the presence of future classes (do not filter them out)
        
        if has_known:
            valid_images.append(img)
            # Retain ONLY the bounding boxes of known classes.
            filtered_anns = [ann for ann in annotations if ann['category_id'] in known_classes]
            valid_annotations.extend(filtered_anns)

    new_coco = {
        "info": coco.get("info", {}),
        "licenses": coco.get("licenses", []),
        "images": valid_images,
        "annotations": valid_annotations,
        "categories": [cat for cat in coco['categories'] if cat['id'] in known_classes]
    }

    print(f"\nResults for {output_path}:")
    print(f" - Original images: {len(coco['images'])}")
    print(f" - Retained images (OWOD Task 1): {len(valid_images)}")
    
    with open(output_path, 'w') as f:
        json.dump(new_coco, f)
    print("Save completed!\n")
    
    return new_coco

def split_and_save(coco_dict, output_train, output_val, split_ratio=0.9, subsample_ratio=1.0):
    images = coco_dict['images']
    random.seed(42)
    random.shuffle(images)
    
    if subsample_ratio < 1.0:
        keep_amount = int(len(images) * subsample_ratio)
        images = images[:keep_amount]
        print(f"*** SUBSAMPLING APPLIED: Reduced dataset to {keep_amount} images ({subsample_ratio*100}%) ***")
    else:
        print(f"*** NO SUBSAMPLING: Using all {len(images)} valid images ***")
        
    split_idx = int(len(images) * split_ratio)
    train_images = images[:split_idx]
    val_images = images[split_idx:]
    
    train_img_ids = set(img['id'] for img in train_images)
    train_anns = [ann for ann in coco_dict['annotations'] if ann['image_id'] in train_img_ids]
    
    val_img_ids = set(img['id'] for img in val_images)
    val_anns = [ann for ann in coco_dict['annotations'] if ann['image_id'] in val_img_ids]
    
    coco_train = coco_dict.copy()
    coco_train['images'] = train_images
    coco_train['annotations'] = train_anns
    with open(output_train, 'w') as f: json.dump(coco_train, f)
        
    coco_val = coco_dict.copy()
    coco_val['images'] = val_images
    coco_val['annotations'] = val_anns
    with open(output_val, 'w') as f: json.dump(coco_val, f)

if __name__ == "__main__":
    # TASK 1: The 10 known classes
    TASK_1_CLASSES = [1,3,5,17,27,44,52,62,72,84]

    TRAIN_ANNOTATIONS = '/kaggle/input/datasets/awsaf49/coco-2017-dataset/coco2017/annotations/instances_train2017.json'
    
    OUTPUT_FILE_TRAIN = 'task1_owod_train.json'
    OUTPUT_FILE_VAL = 'task1_owod_val.json'
    
    print("=== Generating Standard OWOD Dataset (Phase 1) ===")
    
    # 1. Create a single filtered dictionary for Task 1
    task1_coco = generate_standard_owod_split(
        coco_path=TRAIN_ANNOTATIONS,
        output_path='temp_owod_all.json',
        known_classes=TASK_1_CLASSES
    )
    
    # 2. Split into Train and Validation
    print(f"\n=== Splitting into Train and Validation ===")
    split_and_save(
        coco_dict=task1_coco, 
        output_train=OUTPUT_FILE_TRAIN, 
        output_val=OUTPUT_FILE_VAL, 
        split_ratio=0.9, 
        subsample_ratio=0.1 # Adjust this ratio to subsample the training set
    )
    
    print(f"Finished! The files {OUTPUT_FILE_TRAIN} and {OUTPUT_FILE_VAL} are ready for training.")
