import os
import shutil
from download_video import download_video as _download_video_func, detect_platform
import config

# Wrapper to match the API requirements
def download_video(url: str) -> dict:
    """
    Downloads the video and returns a dict matching the API requirement.
    """
    output_dir = config.DOWNLOAD_DIR
    
    # Basic platform detection derived from url (or use the one inside the successful download info)
    platform = detect_platform(url)

    try:
        # Our original function: download_video(url, output_dir) -> dict
        result = _download_video_func(url, output_dir)
        
        # Mapping the result to the expected API format
        return {
            "status": "success",
            "platform": result.get("platform", platform),
            "file_path": result.get("file_path"),
            "title": result.get("title"),
            "duration": result.get("duration"),
            "resolution": result.get("resolution"),
            "message": None
        }

    except Exception as e:
        return {
            "status": "error",
            "platform": platform,
            "file_path": None,
            "title": None,
            "duration": None,
            "resolution": None,
            "message": str(e)
        }
