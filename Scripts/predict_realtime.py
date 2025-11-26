import os
import time
import serial
import torch
import numpy as np
import pickle
import re
import collections
import torch.nn.functional as F

# Import your model structure
from train_base_model import EMGGestureNet, GESTURES, SAMPLING_RATE, DEVICE, MODEL_DIR, SAMPLES_PER_REP

# ==========================================
# CONFIGURATION
# ==========================================
USER_ID = "01"  # Must match what you typed in calibration
PORT = "COM5"   # Check your port
BAUD = 115200
CONFIDENCE_THRESHOLD = 0.7  # Only predict if 70% sure
SMOOTHING_WINDOW = 5        # Smooth over 5 frames (removes jitter)
# ==========================================

class RealTimePredictor:
    def __init__(self):
        self.model = None
        self.norm_stats = None
        self.buffer = collections.deque(maxlen=SAMPLES_PER_REP) # Rolling buffer (600 samples)
        self.prediction_history = collections.deque(maxlen=SMOOTHING_WINDOW)
        
        self.load_resources()
        
    def load_resources(self):
        # 1. Load Model
        model_path = os.path.join(MODEL_DIR, "adapted_models", f"user_{USER_ID}_model.pth")
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"❌ Model not found: {model_path}. Run calibration first!")
        
        # Load config to check feature settings
        config_path = os.path.join(MODEL_DIR, "model_config.pkl")
        use_features = False
        if os.path.exists(config_path):
            with open(config_path, "rb") as f: use_features = pickle.load(f).get("use_features", False)

        self.model = EMGGestureNet(num_gestures=len(GESTURES), use_features=use_features).to(DEVICE)
        self.model.load_state_dict(torch.load(model_path, map_location=DEVICE))
        self.model.eval()
        print(f"✅ Model loaded: {model_path}")

        # 2. Load Normalization Stats
        stats_path = os.path.join(MODEL_DIR, "adapted_models", f"user_{USER_ID}_normalization.pkl")
        if not os.path.exists(stats_path):
            raise FileNotFoundError(f"❌ Stats not found: {stats_path}")
        
        with open(stats_path, "rb") as f:
            self.norm_stats = pickle.load(f)
        print(f"✅ Normalization stats loaded: CH1_Mean={self.norm_stats['mean_ch1']:.1f}")

    def normalize(self, ch1, ch2):
        # Z-Score normalization using YOUR calibration stats
        n1 = (ch1 - self.norm_stats['mean_ch1']) / (self.norm_stats['std_ch1'] + 1e-8)
        n2 = (ch2 - self.norm_stats['mean_ch2']) / (self.norm_stats['std_ch2'] + 1e-8)
        return n1, n2

    def predict(self):
        if len(self.buffer) < SAMPLES_PER_REP:
            return "Buffering...", 0.0

        # Convert buffer to numpy
        data_arr = np.array(self.buffer) # Shape (600, 2)
        
        # Normalize
        ch1 = data_arr[:, 0]
        ch2 = data_arr[:, 1]
        n1, n2 = self.normalize(ch1, ch2)
        
        # Prepare tensor (1, 2, 600)
        input_tensor = torch.tensor(np.vstack([n1, n2]), dtype=torch.float32).unsqueeze(0).to(DEVICE)
        
        # Inference
        with torch.no_grad():
            output = self.model(input_tensor)
            probs = F.softmax(output, dim=1)
            conf, predicted = torch.max(probs, 1)
            
        idx = predicted.item()
        confidence = conf.item()
        
        # Smoothing
        self.prediction_history.append(idx)
        
        # Get most common prediction in recent history
        if confidence > CONFIDENCE_THRESHOLD:
            most_common = collections.Counter(self.prediction_history).most_common(1)[0][0]
            return GESTURES[most_common], confidence
        else:
            return "Unsure", confidence

def main():
    print("\n🔮 STARTING REAL-TIME PREDICTION")
    print("   Press Ctrl+C to stop.")
    
    predictor = RealTimePredictor()
    
    try:
        ser = serial.Serial(PORT, BAUD, timeout=0.1)
        time.sleep(2)
        ser.reset_input_buffer()
        print("✅ Serial Connected. Perform gestures now!\n")
        
        buffer_str = ""
        pattern = re.compile(r"(\d+)\D+(\d+)")
        
        while True:
            if ser.in_waiting:
                try:
                    chunk = ser.read(ser.in_waiting).decode('utf-8', errors='ignore')
                    buffer_str += chunk
                    
                    if '\n' in buffer_str:
                        lines = buffer_str.split('\n')
                        
                        # Process complete lines
                        for line in lines[:-1]:
                            line = line.strip()
                            if not line: continue
                            
                            match = pattern.search(line)
                            if match:
                                c1 = int(match.group(1))
                                c2 = int(match.group(2))
                                predictor.buffer.append([c1, c2])
                                
                        buffer_str = lines[-1]
                        
                        # Predict every ~50ms (not every single sample)
                        if len(predictor.buffer) == SAMPLES_PER_REP:
                            gesture, conf = predictor.predict()
                            
                            # Pretty Print
                            color = "\033[92m" if conf > 0.8 else "\033[93m"
                            reset = "\033[0m"
                            bar = "█" * int(conf * 10)
                            
                            print(f"\r{color}Gesture: {gesture.upper():<15} [{bar:<10}] {conf:.2f}{reset}", end="")
                            
                except Exception:
                    pass
            
            time.sleep(0.001)

    except KeyboardInterrupt:
        print("\n\n👋 Stopped.")
        ser.close()

if __name__ == "__main__":
    main()