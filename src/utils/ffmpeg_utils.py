def run_ffmpeg_command(command):
    import subprocess

    try:
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        stdout, stderr = process.communicate()
        if process.returncode != 0:
            raise Exception(f"FFmpeg error: {stderr.decode('utf-8')}")
        return stdout.decode('utf-8')
    except Exception as e:
        print(f"An error occurred while running FFmpeg: {e}")
        return None

def extract_frames(video_path, output_dir, fps=1):
    command = [
        'ffmpeg',
        '-i', video_path,
        '-vf', f'fps={fps}',
        f'{output_dir}/frame_%04d.png'
    ]
    return run_ffmpeg_command(command)

def concatenate_videos(video_list, output_path):
    with open('temp_file.txt', 'w') as f:
        for video in video_list:
            f.write(f"file '{video}'\n")

    command = [
        'ffmpeg',
        '-f', 'concat',
        '-safe', '0',
        '-i', 'temp_file.txt',
        '-c', 'copy',
        output_path
    ]
    return run_ffmpeg_command(command)