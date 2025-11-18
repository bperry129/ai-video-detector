import torch
import torchvision.transforms as T
from PIL import Image
import cv2
import numpy as np
import sys
import config

# Global extractor instance to avoid reloading for multiple calls in same process if imported
_extractor = None

def get_extractor():
    global _extractor
    if _extractor is None:
        _extractor = VideoFeatureExtractor()
    return _extractor

class VideoFeatureExtractor:
    def __init__(self, model_name=config.DINO_MODEL_NAME):
        """
        Initialize the DINOv2 feature extractor.
        """
        # print statement only on init
        print(f"Loading {model_name} from torch.hub...")
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Load DINOv2 model
        self.model = torch.hub.load('facebookresearch/dinov2', model_name)
        self.model.to(self.device)
        self.model.eval()
        
        # Preprocessing transforms
        self.transform = T.Compose([
            T.Resize(config.RESIZE_DIM),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def get_embeddings_from_frames(self, frames):
        """
        Process a list of frame arrays (RGB) and return embeddings.
        """
        embeddings = []
        with torch.no_grad():
            for frame in frames:
                pil_img = Image.fromarray(frame)
                img_tensor = self.transform(pil_img).unsqueeze(0).to(self.device)
                
                output = self.model.forward_features(img_tensor)
                cls_token = output["x_norm_clstoken"]
                patch_tokens = output["x_norm_patchtokens"]
                flat_patches = patch_tokens.flatten(start_dim=1)
                combined = torch.cat([cls_token, flat_patches], dim=1)
                
                # Ensure float32 to avoid type issues downstream
                embeddings.append(combined.cpu().numpy().flatten().astype(np.float32))
        return embeddings

def sample_frames(video_path, max_frames=config.FRAME_SAMPLE_COUNT, strategy="uniform"):
    """
    Sample frames from a video file.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Could not open video file: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    if total_frames < 8:
        # Attempt to read whatever is there if frame count is unreliable or small
        frames = []
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        cap.release()
        if len(frames) == 0:
            raise ValueError("No frames extracted from video.")
        # If still less than 8, we might need to duplicate or just handle it downstream.
        # User requirement: "If shorter... just use what's available (minimum 8 frames)"
        # If < 8, we can't really produce a valid 21-D vector if we demand d[0:7] (7 items) which needs 8 frames.
        # We will pad or duplicate in sampling if strictly necessary, or let downstream handle it.
        return frames

    # Strategy: uniform
    if strategy == "uniform":
        indices = np.linspace(0, total_frames - 1, max_frames, dtype=int)
        # Deduplicate indices if total_frames < max_frames
        indices = np.unique(indices)
    else:
        # Fallback
        indices = range(min(max_frames, total_frames))

    selected_frames = []
    max_idx = indices[-1]
    
    current_frame_idx = 0
    for i in range(max_idx + 1):
        ret, frame = cap.read()
        if not ret:
            break
        if i in indices:
            selected_frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    
    cap.release()
    return selected_frames

def get_embeddings(video_path):
    """
    Sample frames -> DINOv2 embeddings.
    """
    frames = sample_frames(video_path)
    extractor = get_extractor()
    embeddings = extractor.get_embeddings_from_frames(frames)
    return embeddings

def compute_distances(embeddings):
    """
    For each i, Δz_i = z_{i+1} - z_i
    d_i = ||Δz_i||_2
    """
    tensor_embs = np.array(embeddings, dtype=np.float32) # (T, D)
    if len(tensor_embs) < 2:
        return np.array([], dtype=np.float32)
    
    diffs = np.diff(tensor_embs, axis=0) # (T-1, D)
    distances = np.linalg.norm(diffs, axis=1) # (T-1,)
    return distances

def compute_curvatures(embeddings):
    """
    Compute curvature angles between consecutive displacement vectors.
    """
    tensor_embs = np.array(embeddings, dtype=np.float32) # (T, D)
    if len(tensor_embs) < 3:
        return np.array([], dtype=np.float32)

    diffs = np.diff(tensor_embs, axis=0) # vectors v_i. Shape (T-1, D)
    
    curvatures = []
    for i in range(len(diffs) - 1):
        v_i = diffs[i]
        v_next = diffs[i+1]
        
        norm_v_i = np.linalg.norm(v_i)
        norm_v_next = np.linalg.norm(v_next)
        
        # Guard against zero-norm vectors (stationary or duplicate frames)
        if norm_v_i < 1e-6 or norm_v_next < 1e-6:
            curvatures.append(0.0)
            continue
            
        cos_sim = np.dot(v_i, v_next) / (norm_v_i * norm_v_next)
        # Numerical stability clip
        cos_sim = np.clip(cos_sim, -1.0, 1.0)
        theta = np.arccos(cos_sim)
        theta_deg = np.degrees(theta)
        curvatures.append(theta_deg)
        
    return np.array(curvatures, dtype=np.float32)

def extract_trajectory_features(video_path, return_detailed=False):
    """
    Returns a 21-D feature vector for this video.
    If return_detailed=True, returns (vector, debug_info_dict).
    """
    embeddings = get_embeddings(video_path) # List of (75648,)
    
    if not embeddings:
        raise ValueError("No embeddings extracted.")
        
    d = compute_distances(embeddings)
    theta = compute_curvatures(embeddings)
    
    # Prepare output vector
    # d[0:7] -> 7 numbers
    # theta[0:6] -> 6 numbers
    # Stats (mean, var, min, max) -> 4 for d, 4 for theta
    
    # Helper to pad or truncate
    def get_first_k(arr, k):
        if len(arr) >= k:
            return arr[:k]
        else:
            return np.pad(arr, (0, k - len(arr)), 'constant')

    d_part = get_first_k(d, 7)
    theta_part = get_first_k(theta, 6)
    
    # Stats
    def get_stats(arr):
        if len(arr) == 0:
            return np.zeros(4)
        return np.array([
            np.mean(arr),
            np.var(arr),
            np.min(arr),
            np.max(arr)
        ])
    
    d_stats = get_stats(d)
    theta_stats = get_stats(theta)
    
    feature_vector = np.concatenate([
        d_part,      # 7
        theta_part,  # 6
        d_stats,     # 4
        theta_stats  # 4
    ])
    
    if return_detailed:
        return feature_vector, {
            "distances": d,
            "curvatures": theta,
            "frame_count": len(embeddings)
        }
    
    return feature_vector

if __name__ == "__main__":
    if len(sys.argv) > 1:
        video_path = sys.argv[1]
        print(f"Processing {video_path}...")
        try:
            features = extract_trajectory_features(video_path)
            print("-" * 30)
            print("Extraction Complete")
            print("-" * 30)
            print(f"Feature Vector Shape: {features.shape}")
            print("Feature Vector Values:")
            print(features)
            print("-" * 30)
            
            # Debugging components
            embs = get_embeddings(video_path)
            print(f"Number of frames: {len(embs)}")
            if len(embs) > 0:
                print(f"Embedding Dim: {embs[0].shape}")
            d = compute_distances(embs)
            t = compute_curvatures(embs)
            print(f"Distances count: {len(d)}")
            print(f"Curvatures count: {len(t)}")
            
        except Exception as e:
            print(f"Error: {e}")
    else:
        print("Usage: python features.py <video_path>")
