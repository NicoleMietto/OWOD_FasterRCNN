"""
This module contains the core architecture of the Open World Object Detector (OWOD).
It implements a modified Faster R-CNN that integrates the Embedding Transfer Module (ETM)
and the Unknown Box Refine Module (URM) to handle unknown objects effectively.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.ops import roi_align
from torchvision.models.detection.rpn import RegionProposalNetwork

# Import external modules
from labeler import OWOD_Labeler
from urm import UnknownBoxRefineModule
from etm import EmbeddingTransferModule

class CustomRPN(RegionProposalNetwork):
    def filter_proposals(self, proposals, objectness, image_shapes, num_anchors_per_level):
        boxes, scores = super().filter_proposals(proposals, objectness, image_shapes, num_anchors_per_level)
        self.rpn_scores = scores
        return boxes, scores

class EmbeddingHead(nn.Module):
    """
    This is the core of YOUR experiment. 
    It takes the boxes extracted by RoI-Align (N, 256, 7, 7) and produces the Z_i embeddings.
    """
    def __init__(self, in_channels=256, roi_size=7, embedding_dim=256, use_spatial_cnn=True):
        super().__init__()
        self.use_spatial_cnn = use_spatial_cnn
        
        if self.use_spatial_cnn:
            # NEW EXPERIMENT: We maintain spatial info with a CNN
            self.network = nn.Sequential(
                nn.Conv2d(in_channels, 256, kernel_size=3, padding=1),
                nn.BatchNorm2d(256),
                nn.ReLU(),
                nn.Conv2d(256, 256, kernel_size=3, padding=1),
                nn.BatchNorm2d(256),
                nn.ReLU(),
                nn.AdaptiveAvgPool2d((1, 1)), # Spatially compress only at the end
                nn.Flatten(),
                nn.Linear(256, embedding_dim)
            )
        else:
            # BASELINE (Paper): Flattens everything immediately, losing topological info
            self.network = nn.Sequential(
                nn.Flatten(),
                nn.Linear(in_channels * roi_size * roi_size, 1024),
                nn.ReLU(),
                nn.Linear(1024, embedding_dim)
            )
    def forward(self, x):
        return self.network(x)

class OWODFasterRCNN(nn.Module):
    def __init__(self, num_known_classes, use_spatial_cnn=True, alpha=0.1, beta=1.0, 
                 use_explicit_unknown=False, use_size_filter=False):
        super().__init__()
        self.num_known_classes = num_known_classes
        self.alpha = alpha
        self.beta = beta
        self.use_etm = False
        self.use_urm = False
        self.use_obj_loss = False
        self.use_explicit_unknown = use_explicit_unknown
        self.use_size_filter = use_size_filter
        
        # 1. Load Faster R-CNN with ResNet50 pre-trained ONLY on ImageNet (not COCO!)
        self.detector = torchvision.models.detection.fasterrcnn_resnet50_fpn_v2(weights=None, weights_backbone='DEFAULT')
        
        # 2. FREEZING for Colab/Kaggle: Freeze the first blocks of ResNet
        for name, parameter in self.detector.backbone.body.named_parameters():
            if 'layer1' in name or 'layer2' in name:
                parameter.requires_grad = False
                
        # 3. Adapt the final classifier
        # If use_explicit_unknown, total classes = bg(1) + known(10) + unknown(1) = 12 (num_known_classes + 2)
        # Else, total classes = bg(1) + known(10) = 11 (num_known_classes + 1)
        in_features = self.detector.roi_heads.box_predictor.cls_score.in_features
        num_classes = num_known_classes + 2 if self.use_explicit_unknown else num_known_classes + 1
        self.detector.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
        
        # TECHNIQUE: Capture RPN objectness scores
        self.detector.rpn.__class__ = CustomRPN
        self.detector.rpn.rpn_scores = []
        
        # 4. Initialize Embedding module (CNN or MLP)
        self.embedding_head = EmbeddingHead(use_spatial_cnn=use_spatial_cnn)
        
        # 5. Initialize external modules
        self.labeler = OWOD_Labeler()
        
        import os
        sam_path = "mobile_sam.pt"
        if not os.path.exists(sam_path):
            import urllib.request
            print("Downloading MobileSAM weights (mobile_sam.pt)...")
            try:
                urllib.request.urlretrieve("https://raw.githubusercontent.com/ChaoningZhang/MobileSAM/master/weights/mobile_sam.pt", sam_path)
            except Exception as e:
                print(f"Error downloading MobileSAM: {e}")
                
        self.urm = UnknownBoxRefineModule(sam_checkpoint_path=sam_path, device='cuda' if torch.cuda.is_available() else 'cpu')
        self.etm = EmbeddingTransferModule()
        
    def forward(self, images, targets=None, dino_features_list=None):
        current_device = images[0].device
        
        if self.training:
            # --- PHASE 1: Feature Extraction & RPN ---
            images_list, targets_list = self.detector.transform(images, targets)
            features = self.detector.backbone(images_list.tensors)
            
            proposals, proposal_losses = self.detector.rpn(images_list, features, targets_list)
            
            # --- DINOv2 FEATURE EXTRACTION (Batched & Aligned) ---
            if self.use_etm and hasattr(self, 'dinov2'):
                with torch.no_grad():
                    augmented_images = images_list.tensors
                    pad_h = (14 - augmented_images.shape[2] % 14) % 14
                    pad_w = (14 - augmented_images.shape[3] % 14) % 14
                    img_padded = F.pad(augmented_images, (0, pad_w, 0, pad_h))
                    
                    features_dict = self.dinov2.forward_features(img_padded)
                    patch_tokens = features_dict['x_norm_patchtokens']
                    B_dino, _, C_dino = patch_tokens.shape
                    
                    H_dino = img_padded.shape[2] // 14
                    W_dino = img_padded.shape[3] // 14
                    batched_dino_features = patch_tokens.permute(0, 2, 1).reshape(B_dino, C_dino, H_dino, W_dino)
            else:
                batched_dino_features = None
            
            objectness_scores = self.detector.rpn.rpn_scores
            device = images_list.tensors.device
            
            dummy_loss = (self.embedding_head.network[-1].weight.sum() * 0.0).to(device)
            total_loss_b_unk = dummy_loss.clone()
            total_loss_et = dummy_loss.clone()
            
            augmented_targets_list = []
            all_valid_boxes = [] 
            refined_unknowns_list = []
            
            for i in range(len(images)):
                labels_dict = self.labeler.assign_labels_known_unknown_background(
                    proposals[i], 
                    objectness_scores[i], 
                    targets_list[i]['boxes'], 
                    targets_list[i]['labels']
                )
                
                pred_known_boxes = labels_dict['known_boxes'][:10]
                
                raw_unknowns = labels_dict['unknown_boxes']
                unk_scores = labels_dict['unknown_scores']
                
                # --- SIZE FILTERING ---
                if self.use_size_filter and len(raw_unknowns) > 0:
                    widths = raw_unknowns[:, 2] - raw_unknowns[:, 0]
                    heights = raw_unknowns[:, 3] - raw_unknowns[:, 1]
                    min_size_mask = (widths >= 32) & (heights >= 32)
                    raw_unknowns = raw_unknowns[min_size_mask]
                    unk_scores = unk_scores[min_size_mask]
                
                if len(raw_unknowns) > 0:
                    keep_idx = torchvision.ops.nms(raw_unknowns, unk_scores, iou_threshold=0.3)
                    filtered_unknowns = raw_unknowns[keep_idx]
                    unk_scores = unk_scores[keep_idx]
                    
                    _, sort_idx = unk_scores.sort(descending=True)
                    filtered_unknowns = filtered_unknowns[sort_idx]
                    sorted_unk_scores = unk_scores[sort_idx]
                    
                    top_unknowns = filtered_unknowns[:5]
                    top_unk_scores = sorted_unk_scores[:5]
                else:
                    top_unknowns = torch.empty((0, 4), device=raw_unknowns.device)
                    top_unk_scores = torch.empty((0,), device=raw_unknowns.device)
                
                if self.use_urm:
                    scores_for_urm = top_unk_scores if self.use_obj_loss else None
                    refined_unknowns, loss_b_unk = self.urm(top_unknowns, images_list.tensors[i], scores_for_urm)
                    total_loss_b_unk = total_loss_b_unk + loss_b_unk
                else:
                    refined_unknowns = top_unknowns
                
                refined_unknowns_list.append(refined_unknowns)
                
                valid_boxes_for_etm = torch.cat([pred_known_boxes, refined_unknowns])
                all_valid_boxes.append(valid_boxes_for_etm)
                
                # INJECTION OF UNKNOWNS
                if self.use_explicit_unknown:
                    tgt = {k: v.clone() for k, v in targets_list[i].items()}
                    if len(refined_unknowns) > 0 and (self.use_etm or self.use_urm):
                        tgt['boxes'] = torch.cat([tgt['boxes'], refined_unknowns])
                        unk_labels = torch.full((len(refined_unknowns),), self.num_known_classes + 1, dtype=tgt['labels'].dtype, device=device)
                        tgt['labels'] = torch.cat([tgt['labels'], unk_labels])
                    augmented_targets_list.append(tgt)
                
            # --- PHASE 6: ETM ---
            if self.use_etm and batched_dino_features is not None:
                total_boxes = sum(len(b) for b in all_valid_boxes)
                if total_boxes > 0:
                    feat_tensor = features['0'] if isinstance(features, dict) else features
                    roi_features = roi_align(feat_tensor, all_valid_boxes, output_size=(7, 7), spatial_scale=1/4.0)
                    all_instance_embeddings = self.embedding_head(roi_features)
                    num_boxes_per_image = [len(b) for b in all_valid_boxes]
                    split_embeddings = torch.split(all_instance_embeddings, num_boxes_per_image)
                    
                    for i in range(len(images)):
                        if num_boxes_per_image[i] > 0:
                            dino_feat_i = batched_dino_features[i:i+1]
                            loss_et = self.etm(dino_feat_i, [all_valid_boxes[i]], split_embeddings[i])
                            total_loss_et = total_loss_et + loss_et
                
            # --- PHASE 7: RoI Head ---
            total_losses = {}
            if self.use_explicit_unknown:
                _, proposal_losses_repass = self.detector.rpn(images_list, features, augmented_targets_list)
                detections, detector_losses = self.detector.roi_heads(features, proposals, images_list.image_sizes, augmented_targets_list)
                total_losses.update(proposal_losses_repass)
                total_losses.update(detector_losses)
            else:
                detections, detector_losses = self.detector.roi_heads(features, proposals, images_list.image_sizes, targets_list)
                total_losses.update(proposal_losses)
                total_losses.update(detector_losses)

            total_losses['loss_b_unk'] = (total_loss_b_unk / len(images)) * self.alpha
            total_losses['loss_et'] = (total_loss_et / len(images)) * self.beta
            
            self.detector.rpn.rpn_scores = []
            if hasattr(self.detector.roi_heads.box_roi_pool, 'cached_roi_features'):
                self.detector.roi_heads.box_roi_pool.cached_roi_features = None
            
            return total_losses
            
        else:
            # --- INFERENCE ---
            original_image_sizes = []
            for img in images:
                val = img.shape[-2:]
                original_image_sizes.append((val[0], val[1]))
                
            images_list, _ = self.detector.transform(images, None)
            features = self.detector.backbone(images_list.tensors)
            proposals, _ = self.detector.rpn(images_list, features, None)
            
            objectness_scores = self.detector.rpn.rpn_scores
            
            box_features = self.detector.roi_heads.box_roi_pool(features, proposals, images_list.image_sizes)
            box_features = self.detector.roi_heads.box_head(box_features)
            class_logits, box_regression = self.detector.roi_heads.box_predictor(box_features)
            
            boxes, scores, labels = self.detector.roi_heads.postprocess_detections(class_logits, box_regression, proposals, images_list.image_sizes)
            detections = [{"boxes": b, "scores": s, "labels": l} for b, s, l in zip(boxes, scores, labels)]
            
            if not self.use_explicit_unknown:
                num_proposals_per_img = [p.shape[0] for p in proposals]
                class_logits_per_img = class_logits.split(num_proposals_per_img, dim=0)
                
                for i in range(len(images)):
                    logits_i = class_logits_per_img[i]
                    probs_i = F.softmax(logits_i, dim=-1)
                    
                    known_scores, _ = probs_i[:, 1:self.num_known_classes+1].max(dim=1)
                    
                    obj_scores_i = objectness_scores[i]
                    is_unknown = (known_scores < 0.3) & (obj_scores_i >= 0.7)
                    
                    if is_unknown.any():
                        unk_boxes = proposals[i][is_unknown]
                        unk_scores = obj_scores_i[is_unknown]
                        
                        keep = torchvision.ops.nms(unk_boxes, unk_scores, iou_threshold=0.3)
                        unk_boxes = unk_boxes[keep]
                        unk_scores = unk_scores[keep]
                        
                        known_boxes = detections[i]['boxes']
                        if len(known_boxes) > 0 and len(unk_boxes) > 0:
                            ious = torchvision.ops.box_iou(unk_boxes, known_boxes)
                            max_ious, _ = ious.max(dim=1)
                            cross_keep = max_ious < 0.4
                            unk_boxes = unk_boxes[cross_keep]
                            unk_scores = unk_scores[cross_keep]
                        
                        top_k_infer = 100
                        unk_boxes = unk_boxes[:top_k_infer]
                        unk_scores = unk_scores[:top_k_infer]
                        
                        if len(unk_boxes) > 0:
                            unk_labels = torch.full((len(unk_boxes),), self.num_known_classes + 1, dtype=torch.int64, device=unk_boxes.device)
                            
                            detections[i]['boxes'] = torch.cat([detections[i]['boxes'], unk_boxes])
                            detections[i]['scores'] = torch.cat([detections[i]['scores'], unk_scores])
                            detections[i]['labels'] = torch.cat([detections[i]['labels'], unk_labels])
            
            detections = self.detector.transform.postprocess(detections, images_list.image_sizes, original_image_sizes)
            
            self.detector.rpn.rpn_scores = []
            
            return detections