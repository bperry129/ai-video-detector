import os
import argparse
import numpy as np
import joblib
import json
import re
from tqdm import tqdm
import warnings
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, accuracy_score

import config
import db

# Import our features module
try:
    from features import extract_trajectory_features
except ImportError:
    print("Error: features.py not found or could not be imported.")
    exit(1)

def get_next_version():
    """
    Scans models directory for version numbers and returns next version string (e.g., v001).
    """
    existing_files = os.listdir(config.MODELS_DIR)
    versions = []
    for f in existing_files:
        match = re.search(r"detector_mlp_(v\d+)\.joblib", f)
        if match:
            versions.append(match.group(1))
    
    if not versions:
        return "v001"
    
    # Sort and increment
    versions.sort()
    last_version = versions[-1] # e.g. v005
    version_num = int(last_version[1:])
    next_version_num = version_num + 1
    return f"v{next_version_num:03d}"

def update_current_config(model_filename, scaler_filename):
    """
    Updates the current.json file pointing to the live model.
    """
    config_data = {
        "model": model_filename,
        "scaler": scaler_filename,
        "updated_at": str(np.datetime64('now'))
    }
    with open(config.CURRENT_MODEL_CONFIG_FILE, 'w') as f:
        json.dump(config_data, f, indent=4)
    print(f"Updated {config.CURRENT_MODEL_CONFIG_FILE} to point to {model_filename}")

def get_current_model_paths():
    """
    Reads current.json to get paths. Returns (model_path, scaler_path, version).
    """
    if os.path.exists(config.CURRENT_MODEL_CONFIG_FILE):
        with open(config.CURRENT_MODEL_CONFIG_FILE, 'r') as f:
            data = json.load(f)
            model_path = os.path.join(config.MODELS_DIR, data["model"])
            scaler_path = os.path.join(config.MODELS_DIR, data["scaler"])
            # Extract version from filename e.g. detector_mlp_v001.joblib
            match = re.search(r"v\d+", data["model"])
            version = match.group(0) if match else "unknown"
            return model_path, scaler_path, version
    
    # Fallback
    model_path = os.path.join(config.MODELS_DIR, "detector_mlp.joblib")
    scaler_path = os.path.join(config.MODELS_DIR, "scaler.joblib")
    return model_path, scaler_path, "v000"

def build_dataset(real_dir, ai_dir, cache_path=None, include_db=True):
    """
    Scans real_dir, ai_dir AND the database for labeled videos.
    Builds X (features) and y (labels).
    """
    # We ignore cache loading here to ensure we pick up new DB labels dynamically
    # Or we could implement partial caching, but for simplicity, we rebuild if DB is involved.
    # Actually, extracting features is slow. We should cache by filename/hash.
    # But the prompt implies we just want to "force retrain".
    # I'll skip file-level caching for simplicity unless performance is bad.
    
    full_X = []
    full_y = []
    
    # 1. Load from Directories
    dirs_to_scan = [
        (real_dir, 0, "Real"),
        (ai_dir, 1, "AI")
    ]
    valid_extensions = {'.mp4', '.avi', '.mov', '.mkv', '.webm'}

    print("Building dataset...")
    
    # Pre-scan to report counts
    files_to_process = []
    for directory, label, label_name in dirs_to_scan:
        if os.path.exists(directory):
            files = [f for f in os.listdir(directory) if os.path.splitext(f)[1].lower() in valid_extensions]
            for f in files:
                files_to_process.append((os.path.join(directory, f), label, label_name))
    
    db_samples = []
    if include_db:
        try:
            db_samples = db.fetch_labeled_samples()
        except Exception as e:
            print(f"DB Error: {e}")

    print(f"Found {len(files_to_process)} videos in directories.")
    print(f"Found {len(db_samples)} labeled videos in database.")
    print("Starting feature extraction...")

    # Process Directory Files
    for fpath, label, label_name in files_to_process:
        # Quick print or tqdm? Better to group them or just iterate
        pass 

    # Re-implementation of loops with tqdm
    for directory, label, label_name in dirs_to_scan:
        if not os.path.exists(directory): continue
        files = [f for f in os.listdir(directory) if os.path.splitext(f)[1].lower() in valid_extensions]
        for fname in tqdm(files, desc=f"{label_name} Videos"):
            fpath = os.path.join(directory, fname)
            try:
                feats = extract_trajectory_features(fpath)
                if feats.shape != (21,):
                    continue
                full_X.append(feats)
                full_y.append(label)
            except Exception as e:
                print(f"Failed to process {fname}: {e}")

    # 2. Load from Database
    if include_db:
        try:
            db_samples = db.fetch_labeled_samples()
            print(f"Processing {len(db_samples)} labeled videos from Database...")
            
            for sample in tqdm(db_samples, desc="DB Videos"):
                fpath = sample['file_path']
                label_val = sample['ground_truth_label']
                
                # Logic: 0=Real, 1=AI, 2=Mixed -> 1 (Treat mixed as AI class)
                y_val = 1 if label_val >= 1 else 0
                
                if not os.path.exists(fpath):
                    # print(f"Skipping missing file from DB: {fpath}")
                    continue
                    
                try:
                    feats = extract_trajectory_features(fpath)
                    if feats.shape != (21,):
                        continue
                    full_X.append(feats)
                    full_y.append(y_val)
                except Exception as e:
                    print(f"Failed db sample {fpath}: {e}")
        except Exception as e:
            print(f"DB access failed: {e}")

    if not full_X:
        return np.array([]), np.array([])

    X = np.array(full_X)
    y = np.array(full_y)
    
    print(f"Dataset built. Total samples: {len(X)}")
    print(f"Real samples (0): {np.sum(y == 0)}")
    print(f"AI/Mixed samples (1): {np.sum(y == 1)}")
    
    # Save to cache? Just overwrite for next time maybe.
    if cache_path:
        np.savez(cache_path, X=X, y=y)
        
    return X, y

def train_model(X, y):
    """
    Trains the MLP classifier and saves a versioned model.
    """
    print("-" * 30)
    print("Starting Training Process")
    print("-" * 30)
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config.TRAIN_TEST_SPLIT, stratify=y, random_state=config.RANDOM_STATE
    )
    print(f"Train size: {len(X_train)}, Test size: {len(X_test)}")
    
    print("Fitting scaler...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    print("Training MLP...")
    clf = MLPClassifier(
        hidden_layer_sizes=(64, 32),
        activation="relu",
        max_iter=500,
        random_state=config.RANDOM_STATE
    )
    clf.fit(X_train_scaled, y_train)
    
    print("\n--- Evaluation on Test Set ---")
    y_pred = clf.predict(X_test_scaled)
    y_proba = clf.predict_proba(X_test_scaled)[:, 1]
    
    acc = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {acc:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=["Real", "AI"]))
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    try:
        auc = roc_auc_score(y_test, y_proba)
        print(f"\nROC AUC: {auc:.4f}")
    except ValueError:
        print("\nROC AUC: Undefined")
    
    # Versioning
    version = get_next_version()
    model_filename = f"detector_mlp_{version}.joblib"
    scaler_filename = f"scaler_{version}.joblib"
    
    model_path = os.path.join(config.MODELS_DIR, model_filename)
    scaler_path = os.path.join(config.MODELS_DIR, scaler_filename)
        
    print(f"\nSaving model version {version} to {model_path}")
    joblib.dump(clf, model_path)
    
    print(f"Saving scaler version {version} to {scaler_path}")
    joblib.dump(scaler, scaler_path)
    
    # Update current pointer
    update_current_config(model_filename, scaler_filename)
    
    return clf, scaler

def load_model_and_scaler():
    """
    Loads the current MLP model and scaler based on config.
    """
    model_path, scaler_path, version = get_current_model_paths()
    
    if not os.path.exists(model_path) or not os.path.exists(scaler_path):
        raise FileNotFoundError(f"Model or Scaler not found at: {model_path}, {scaler_path}")
        
    # print(f"Loading model from {model_path}...") # Reduce logs
    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    
    return model, scaler, version

def predict_video_path(video_path: str, model=None, scaler=None, version=None) -> dict:
    """
    Predicts if a video is Real or AI-generated.
    """
    if model is None or scaler is None:
        model, scaler, version = load_model_and_scaler()
        
    try:
        # Request detailed debug info (raw arrays)
        feats, debug_info = extract_trajectory_features(video_path, return_detailed=True)
    except Exception as e:
        return {"error": f"Feature extraction failed: {str(e)}"}
        
    feats_reshaped = feats.reshape(1, -1)
    feats_scaled = scaler.transform(feats_reshaped)
    
    prob_ai = model.predict_proba(feats_scaled)[0, 1]
    label = "likely_ai" if prob_ai >= 0.5 else "likely_real"
    
    mean_curvature = feats[17]
    var_curvature = feats[18]
    mean_distance = feats[13]
    
    # Detailed Segment Analysis
    curvatures = debug_info["curvatures"] # Array of angles
    # Simple heuristic: Spikes > Mean + 1 StdDev might be "anomalous" transitions
    threshold = mean_curvature + np.sqrt(var_curvature)
    anomalous_indices = np.where(curvatures > threshold)[0]
    
    # Map indices to approx time (assuming 24 frames over 2 seconds = ~12 fps or similar distribution)
    # We don't have exact fps here, but we can say "Frame Step X" or "Window X"
    segment_report = ""
    if len(anomalous_indices) > 0:
        segment_report = f"Potential unnatural transitions detected at step(s): {', '.join(map(str, anomalous_indices))}. "
    
    tech_exp = (f"Analysis of the DINOv2 feature space trajectory reveals a mean curvature of {mean_curvature:.2f} degrees "
                f"and a curvature variance of {var_curvature:.2f}. {segment_report}")
    
    if label == "likely_ai":
        tech_exp += "Overall geometry suggests generative artifacts."
        layman_exp = "The AI detector noticed that the flow of changes between frames doesn't match real-world physics (jittery or modifying textures). The flagged steps show where the motion breaks continuity most."
    else:
        tech_exp += "Trajectory consistency is within natural bounds."
        layman_exp = "The video shows a natural progression of movement and light consistent with real-world recording. No significant generative anomalies were found."

    return {
        "prob_ai": float(prob_ai),
        "label": label,
        "file": video_path,
        "model_version": version,
        "explanation_technical": tech_exp,
        "explanation_layman": layman_exp,
        "stats": {
            "mean_curvature": float(mean_curvature),
            "mean_step_distance": float(mean_distance),
            "frame_curvatures": [float(x) for x in curvatures] # Detailed array for frontend graph
        }
    }

def main():
    parser = argparse.ArgumentParser(description="Train or Run AI Video Detector (ReStraV)")
    
    parser.add_argument("--train", action="store_true", help="Build dataset and train model")
    parser.add_argument("--real_dir", type=str, default=config.DATA_REAL_DIR, help="Directory containing real videos")
    parser.add_argument("--ai_dir", type=str, default=config.DATA_AI_DIR, help="Directory containing AI videos")
    parser.add_argument("--cache", type=str, default=config.CACHE_FILENAME, help="Path to cache file")
    
    parser.add_argument("--predict", type=str, help="Path to video file to predict")
    
    args = parser.parse_args()
    
    # Adjust cache path to be absolute if it's just a filename
    cache_path = args.cache
    if not os.path.isabs(cache_path):
        cache_path = os.path.join(config.BASE_DIR, cache_path)
    
    if args.train:
        X, y = build_dataset(args.real_dir, args.ai_dir, cache_path)
        if len(X) == 0:
            print("Error: Dataset is empty. Cannot train.")
            return
        if len(np.unique(y)) < 2:
             print("Error: Need both classes (Real/AI) to train.")
             return
             
        train_model(X, y)
        
    elif args.predict:
        try:
            result = predict_video_path(args.predict)
            
            if "error" in result:
                print(f"Error: {result['error']}")
            else:
                print("-" * 30)
                print(f"Prediction for: {result['file']}")
                print(f"Probability AI: {result['prob_ai']:.4f}")
                print(f"Label         : {result['label']}")
                print(f"Technical     : {result['explanation_technical']}")
                print(f"Layman        : {result['explanation_layman']}")
                print("-" * 30)
        except Exception as e:
            print(f"Prediction failed: {e}")
            
    else:
        parser.print_help()

if __name__ == "__main__":
    main()
