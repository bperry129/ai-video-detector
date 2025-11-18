import sys
import os
import argparse
import re
import yt_dlp

# Constants
MAX_DURATION_SECONDS = 600  # 10 minutes
MAX_FILE_SIZE_BYTES = 500 * 1024 * 1024  # 500 MB

def detect_platform(url):
    """
    Detects the platform from the usage of the URL.
    Returns: "youtube", "tiktok", "instagram", or "unknown"
    """
    if "youtube.com" in url or "youtu.be" in url:
        return "youtube"
    elif "tiktok.com" in url:
        return "tiktok"
    elif "instagram.com" in url:
        return "instagram"
    else:
        return "unknown"

def download_video(url, output_dir):
    """
    Downloads video using yt-dlp with specified constraints.
    Returns dict with file_path, platform, title, duration, resolution.
    """
    platform = detect_platform(url)

    # Create output directory if it doesn't exist
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # Custom match filter for duration
    def match_filter(info_dict, incomplete=False):
        duration = info_dict.get('duration')
        if duration and duration > MAX_DURATION_SECONDS:
            return f'Video duration ({duration}s) exceeds limit of {MAX_DURATION_SECONDS}s'
        return None

    ydl_opts = {
        'format': 'bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best',
        'outtmpl': os.path.join(output_dir, '%(id)s_%(title)s.%(ext)s'),
        'restrictfilenames': True,  # Safe filenames
        'noplaylist': True,
        'match_filter': match_filter,
        'max_filesize': MAX_FILE_SIZE_BYTES,
        'quiet': True,
        'no_warnings': True,
    }

    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            # distinct extraction to get metadata before/after download
            # We can just let it download and catch info from the result
            # However, return value of extract_info(download=True) is the info dict
            
            info = ydl.extract_info(url, download=True)
            
            # Filename calculation can be tricky if merged, but prepare_filename helps
            filename = ydl.prepare_filename(info)
            
            # If format was merged (video+audio), the extension might differ or it might be a temp file
            # But prepare_filename usually gives the final target name.
            # Important: 'bestvideo+bestaudio' usually results in a merge. 
            # yt-dlp automatically merges into the container specified in merge_output_format 
            # or implies it from sources. We specified [ext=mp4] so it should be mp4.

            # Duration might be None in some cases, generic handling
            duration = info.get('duration', 0)
            title = info.get('title', 'Unknown Title')
            width = info.get('width')
            height = info.get('height')
            resolution = f"{width}x{height}" if width and height else "Unknown"

            return {
                "file_path": filename,
                "platform": platform,
                "title": title,
                "duration": duration,
                "resolution": resolution
            }

    except yt_dlp.utils.DownloadError as e:
        # Clean up the error message
        msg = str(e)
        # Remove weird yt-dlp prefixes if present
        if "ERROR:" in msg:
            msg = msg.split("ERROR:")[1].strip()
        raise Exception(f"Download failed: {msg}")
    except Exception as e:
        raise Exception(f"An error occurred: {str(e)}")

def main():
    parser = argparse.ArgumentParser(description="Download video using yt-dlp")
    parser.add_argument("url", help="URL of the video to download")
    args = parser.parse_args()

    output_folder = "downloads"

    try:
        print(f"Processing: {args.url}")
        result = download_video(args.url, output_folder)
        
        print("-" * 30)
        print("DOWNLOAD SUCCESSFUL")
        print("-" * 30)
        print(f"File Path : {result['file_path']}")
        print(f"Platform  : {result['platform']}")
        print(f"Title     : {result['title']}")
        print(f"Duration  : {result['duration']} seconds")
        print(f"Resolution: {result['resolution']}")
        print("-" * 30)

    except Exception as e:
        print(f"Error: {str(e)}")
        sys.exit(1)

if __name__ == "__main__":
    main()
