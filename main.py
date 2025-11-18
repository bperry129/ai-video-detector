import os
import shutil
import subprocess
from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# Import our modules
from downloader import download_video
from train_detector import predict_video_path
import db
import config

app = FastAPI()

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class AnalyzeRequest(BaseModel):
    video_url: str

class FeedbackRequest(BaseModel):
    analysis_id: int
    ground_truth: str  # "real" or "ai"

@app.on_event("startup")
def startup_event():
    db.init_db()

@app.get("/")
def read_root():
    return FileResponse('index.html')

@app.get("/admin")
def read_admin():
    return FileResponse('admin.html')

@app.get("/admin/history")
def get_admin_history():
    """
    Fetch recent history for the admin dashboard.
    """
    # Fetch unlabeled and labeled
    unlabeled = db.fetch_unlabeled_samples(limit=50)
    labeled = db.fetch_labeled_samples()
    return {
        "unlabeled": unlabeled,
        "labeled": labeled
    }

import sys

def run_training_task():
    print(">>> BACKGROUND TRAINING STARTED <<<")
    try:
        # Use current python executable and inherit stdout/stderr explicitly
        cmd = [sys.executable, "train_detector.py", "--train"]
        
        # shell=False is safer and typically keeps the same console on Windows if no creationflags
        # Using stdout=sys.stdout ensures it goes to the uvicorn console
        subprocess.run(cmd, shell=False, stdout=sys.stdout, stderr=sys.stderr)
        
        print(">>> BACKGROUND TRAINING FINISHED <<<")
    except Exception as e:
        print(f">>> TRAINING FAILED: {e} <<<")

@app.post("/admin/retrain")
def trigger_retrain(background_tasks: BackgroundTasks):
    """
    Triggers the training script as a background task.
    """
    background_tasks.add_task(run_training_task)
    return {
        "status": "success", 
        "message": "Training process launched in background. Please check the server terminal/console for live progress bars and logs. It may take a few minutes."
    }

@app.post("/analyze")
def analyze_video(request: AnalyzeRequest):
    video_url = request.video_url
    
    # 1. Validate URL
    if not video_url or not video_url.lower().startswith("http"):
        return {
            "status": "error",
            "stage": "validation",
            "message": "Invalid URL provided."
        }
    
    # 2. Download
    print(f"Downloading {video_url}...")
    dl_result = download_video(video_url)
    
    if dl_result["status"] == "error":
        return {
            "status": "error",
            "stage": "download",
            "message": dl_result["message"],
            "platform": dl_result["platform"]
        }
    
    file_path = dl_result["file_path"]
    platform = dl_result["platform"]
    title = dl_result["title"]
    duration = dl_result["duration"]
    resolution = dl_result["resolution"]
    
    # 3. Predict (Detection)
    print(f"Analyzing {file_path}...")
    try:
        prediction = predict_video_path(file_path)
        
        # Handle prediction errors
        if "error" in prediction:
             return {
                "status": "error",
                "stage": "analysis",
                "message": prediction["error"],
                "platform": platform
             }
             
        prob_ai = prediction["prob_ai"]
        label = prediction["label"]
        model_version = prediction.get("model_version", "unknown")
        explanation_technical = prediction.get("explanation_technical", "")
        explanation_layman = prediction.get("explanation_layman", "")
        
        # 4. Log to Database
        analysis_id = db.insert_analysis(
            url=video_url,
            platform=platform,
            title=title,
            file_path=file_path,
            prob_ai=prob_ai,
            label=label,
            model_version=model_version
        )
        
        # 5. Return result
        response = {
            "status": "success",
            "analysis_id": analysis_id,
            "platform": platform,
            "title": title,
            "prob_ai": prob_ai,
            "label": label,
            "model_version": model_version,
            "explanation_technical": explanation_technical,
            "explanation_layman": explanation_layman,
            "metadata": {
                "file_path": file_path,
                "duration": duration,
                "resolution": resolution,
                "stats": prediction.get("stats", {})
            }
        }
        
        return response

    except Exception as e:
         return {
            "status": "error",
            "stage": "analysis",
            "message": f"Unexpected error during analysis: {str(e)}",
            "platform": platform
        }

@app.post("/feedback")
def submit_feedback(request: FeedbackRequest):
    """
    Submit ground truth feedback for a previous analysis.
    """
    # Validate
    label_map = {"real": 0, "ai": 1, "mixed": 2}
    ground_truth = request.ground_truth.lower()
    
    if ground_truth not in label_map:
        return {"status": "error", "message": "Invalid ground_truth. Must be 'real', 'ai', or 'mixed'."}
    
    label_int = label_map[ground_truth]
    
    # Move File Logic
    move_msg = ""
    record = db.get_analysis(request.analysis_id)
    if record and record['file_path'] and os.path.exists(record['file_path']):
        current_path = record['file_path']
        filename = os.path.basename(current_path)
        
        # Determine target folder
        # Real (0) -> DATA_REAL_DIR
        # AI (1) or Mixed (2) -> DATA_AI_DIR
        if label_int == 0:
            target_dir = config.DATA_REAL_DIR
        else:
            target_dir = config.DATA_AI_DIR
            
        target_path = os.path.join(target_dir, filename)
        
        # Move if not already there
        if os.path.abspath(current_path) != os.path.abspath(target_path):
            try:
                shutil.move(current_path, target_path)
                # Update DB with new path
                db.update_file_path(request.analysis_id, target_path)
                move_msg = f" File moved to {target_dir}."
            except Exception as e:
                move_msg = f" Failed to move file: {e}"

    # Update DB Label
    success = db.update_ground_truth(request.analysis_id, label_int)
    
    if success:
        return {
            "status": "success",
            "analysis_id": request.analysis_id,
            "ground_truth_label": label_int,
            "message": "Feedback recorded." + move_msg
        }
    else:
        return {
            "status": "error",
            "message": f"Analysis ID {request.analysis_id} not found."
        }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
