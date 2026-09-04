import os
import cv2
import torch
import audio
import argparse
import numpy as np
import subprocess
from tqdm import tqdm
from torch import nn
from models.syncnet import SyncNet_color

FPS = 25
MEL_STEP_SIZE = 16
CHUNK_SIZE = 75 # 3 seconds per chunk
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def get_args():
    parser = argparse.ArgumentParser(description="Cinematic evaluation (Debug Mode).")
    parser.add_argument("--video", type=str, required=True, help="Path to input .mp4")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/lipsync_expert.pth")
    return parser.parse_args()

def extract_audio(video_path):
    temp_audio = "temp_audio.wav"
    subprocess.call(["ffmpeg", "-y", "-i", video_path, "-vn", "-ar", "16000", "-ac", "1", temp_audio, "-loglevel", "error"])
    return temp_audio

def load_model(checkpoint_path):
    model = SyncNet_color().to(DEVICE)
    # Fixed the PyTorch warning by adding weights_only=True
    checkpoint = torch.load(checkpoint_path, map_location=DEVICE, weights_only=True)
    s = checkpoint["state_dict"] if "state_dict" in checkpoint else checkpoint
    model.load_state_dict({k.replace("module.", ""): v for k, v in s.items()})
    model.eval()
    return model

def eval_chunk(frames, chunk_idx, mel, model):
    if len(frames) < 15:
        return None, None

    v_inputs, a_inputs = [], []
    
    for i in range(2, len(frames) - 2):
        window = frames[i-2 : i+3]
        v_input = np.concatenate(window, axis=2).transpose(2, 0, 1) 
        v_input = v_input[:, 48:, :] 
        v_inputs.append(v_input)
        
        global_i = (chunk_idx * CHUNK_SIZE) + i
        start_idx = int(80. * (global_i / float(FPS)))
        window_mel = mel[start_idx : start_idx + MEL_STEP_SIZE, :]
        if window_mel.shape[0] < MEL_STEP_SIZE:
            window_mel = np.pad(window_mel, ((0, MEL_STEP_SIZE - window_mel.shape[0]), (0, 0)), mode='constant')
        a_inputs.append(window_mel.T)

    v_inputs = torch.FloatTensor(np.array(v_inputs)) / 255.0
    a_inputs = torch.FloatTensor(np.array(a_inputs)).unsqueeze(1)

    v_embeds, a_embeds = [], []
    
    with torch.no_grad():
        for i in range(0, len(v_inputs), 128):
            batch = v_inputs[i:i+128].to(DEVICE)
            v_out = model.face_encoder(batch)
            v_embeds.append(nn.functional.normalize(v_out.view(v_out.size(0), -1), p=2, dim=1).cpu())
        
        for i in range(0, len(a_inputs), 128):
            batch = a_inputs[i:i+128].to(DEVICE)
            a_out = model.audio_encoder(batch)
            a_embeds.append(nn.functional.normalize(a_out.view(a_out.size(0), -1), p=2, dim=1).cpu())

    v_embeds = torch.cat(v_embeds, dim=0)
    a_embeds = torch.cat(a_embeds, dim=0)

    dists = []
    for shift in range(-15, 16):
        v_start = max(0, -shift)
        a_start = max(0, shift)
        length = min(len(v_embeds) - v_start, len(a_embeds) - a_start)
        
        if length > 5:
            d = nn.functional.pairwise_distance(v_embeds[v_start:v_start+length], a_embeds[a_start:a_start+length])
            dists.append(torch.mean(d).item())
        else:
            dists.append(float('inf'))

    valid_dists = [d for d in dists if d != float('inf')]
    if not valid_dists:
        return None, None
        
    lse_d = min(valid_dists)
    lse_c = np.median(valid_dists) - lse_d
    return lse_d, lse_c

def evaluate():
    args = get_args()
    model = load_model(args.checkpoint)

    audio_path = extract_audio(args.video)
    wav = audio.load_wav(audio_path, 16000)
    mel = audio.melspectrogram(wav).T 

    video_stream = cv2.VideoCapture(args.video)
    total_frames = int(video_stream.get(cv2.CAP_PROP_FRAME_COUNT))
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

    print(f"\nAnalyzing Cinematic Video (DEBUG MODE): {os.path.basename(args.video)}")
    
    frames = []
    chunk_index = 0
    last_face = None
    all_lse_c_scores = []

    pbar = tqdm(total=total_frames)

    while True:
        ret, frame = video_stream.read()
        if not ret: break
        pbar.update(1)

        if len(frames) % 5 == 0 or last_face is None:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(50, 50))
            if len(faces) > 0:
                faces = sorted(faces, key=lambda f: f[2]*f[3], reverse=True)
                last_face = faces[0]

        if last_face is not None:
            x, y, w, h = last_face
            center_x, center_y = x + w // 2, y + h // 2
            size = int(max(w, h) * 1.2)
            
            x1, y1 = max(0, center_x - size // 2), max(0, center_y - size // 2)
            x2, y2 = min(frame.shape[1], center_x + size // 2), min(frame.shape[0], center_y + size // 2)
            face_crop = frame[y1:y2, x1:x2]
            
            if face_crop.size > 0:
                frames.append(cv2.resize(face_crop, (96, 96)))
        else:
            frames.append(np.zeros((96, 96, 3), dtype=np.uint8))

        if len(frames) == CHUNK_SIZE:
            lse_d, lse_c = eval_chunk(frames, chunk_index, mel, model)
            
            if lse_c is not None:
                all_lse_c_scores.append(lse_c)
                # PRINT EVERY CHUNK SO WE CAN SEE WHAT'S HAPPENING
                tqdm.write(f"Chunk {chunk_index} (Sec {chunk_index*3}-{(chunk_index+1)*3}): LSE-C = {lse_c:.4f} | LSE-D = {lse_d:.4f}")

            frames = []
            chunk_index += 1

    pbar.close()
    video_stream.release()
    if os.path.exists(audio_path): os.remove(audio_path)

    print("\n" + "="*50)
    if len(all_lse_c_scores) > 0:
        max_c = max(all_lse_c_scores)
        print(f"Max Confidence Found: {max_c:.4f}")
        print("If the max confidence is below 0.5, the model sees ZERO synchronization across the entire video.")
    print("="*50)

if __name__ == "__main__":
    evaluate()