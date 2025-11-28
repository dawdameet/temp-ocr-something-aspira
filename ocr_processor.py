import cv2
import numpy as np
import os
import logging
import re
from paddleocr import PaddleOCR
from transformers import TrOCRProcessor, VisionEncoderDecoderModel
from PIL import Image
from thefuzz import fuzz

# --- CONFIGURATION ---
# Replace with your image path
TEST_IMAGE_PATH = r"C:\Users\nisar\OneDrive\Desktop\sqlite\dataset_jpg\sample_3199171762223636.jpg"

# Disable Paddle logs
logging.getLogger("ppocr").setLevel(logging.ERROR)

class SmartFormVerifier:
    def __init__(self):
        print("Loading OCR models...")
        
        # 1. Initialize PaddleOCR (Robust Init)
        # We try modern arguments first, then fallback for older versions
        try:
            self.printed_ocr = PaddleOCR(
                lang='en', 
                use_angle_cls=True,
                show_log=False
            )
        except:
            # Fallback for very new/old versions that dislike specific args
            print("Warning: Standard init failed, using minimal init.")
            self.printed_ocr = PaddleOCR(lang='en', use_angle_cls=True)

        # 2. Initialize TrOCR (Handwriting Specialist)
        try:
            self.processor = TrOCRProcessor.from_pretrained('microsoft/trocr-small-handwritten')
            self.model = VisionEncoderDecoderModel.from_pretrained('microsoft/trocr-small-handwritten')
            self.use_trocr = True
        except Exception as e:
            print(f"Warning: TrOCR failed to load ({e}). Handwriting recognition will be limited.")
            self.use_trocr = False
            
        print("Models loaded ✓")
    
    def assess_image_quality(self, image_path):
        """Technical image quality assessment"""
        img = cv2.imread(image_path)
        if img is None:
            return {"error": "Cannot read image", "quality_score": 0}
        
        scores = {}
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # 1. Sharpness
        laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
        scores['sharpness'] = min(100, (laplacian_var / 300) * 100) # Adjusted scale
        
        # 2. Brightness
        mean_brightness = np.mean(gray)
        if 80 <= mean_brightness <= 180:
            scores['brightness'] = 100
        else:
            scores['brightness'] = max(0, 100 - abs(mean_brightness - 130))
        
        # 3. Overall
        scores['overall_quality'] = (scores['sharpness'] * 0.7) + (scores['brightness'] * 0.3)
        return scores

    def _read_handwriting_crop(self, crop):
        """Helper to read handwriting from a specific crop using TrOCR"""
        if not self.use_trocr or crop.size == 0: return ""
        
        try:
            # Preprocess for TrOCR (Grayscale -> Threshold -> RGB)
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            binary = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                          cv2.THRESH_BINARY, 11, 2)
            pil_img = Image.fromarray(binary).convert("RGB")
            
            pixel_values = self.processor(images=pil_img, return_tensors="pt").pixel_values
            generated_ids = self.model.generate(pixel_values)
            text = self.processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
            return text.strip()
        except:
            return ""

    def extract_all_text_regions(self, image_path):
        """Extract text using PaddleOCR + Grid Fallback"""
        img = cv2.imread(image_path)
        if img is None: return None, None
        
        regions = []
        
        # --- STRATEGY 1: Standard OCR (Printed Text) ---
        try:
            # Pass args here instead of init for safety
            result = self.printed_ocr.ocr(img, cls=True)
        except:
            result = None

        if result and result[0]:
            for line in result[0]:
                box = line[0]
                text = line[1][0]
                conf = line[1][1]
                regions.append({'type': 'printed', 'text': text, 'conf': conf, 'box': box})
        
        # --- STRATEGY 2: Grid Fallback (If printed text is scarce) ---
        # If we found fewer than 5 text blocks, the form might be purely handwritten or undetected
        if len(regions) < 5:
            print("  Low detection count. Attempting grid scan for handwriting...")
            h, w = img.shape[:2]
            # Divide image into 8 vertical strips to catch fields
            strip_h = h // 8
            for i in range(8):
                y1 = i * strip_h
                y2 = (i+1) * strip_h
                # Define a center crop for this strip (where data usually is)
                crop = img[y1:y2, int(w*0.2):int(w*0.9)] 
                
                # Try to read this strip with TrOCR
                hw_text = self._read_handwriting_crop(crop)
                if len(hw_text) > 2:
                    regions.append({'type': 'handwritten_scan', 'text': hw_text, 'conf': 0.5})

        return regions, img

    def verify_fields(self, regions, agent_data):
        """Compare extracted text vs Agent Data"""
        # Create one big text blob for fuzzy searching
        full_text_blob = " ".join([r['text'].lower() for r in regions])
        # print(f"DEBUG: Full Text Blob: {full_text_blob[:200]}...") # Uncomment to debug

        report = {}
        
        for field, expected in agent_data.items():
            if not expected: continue
            
            expected_clean = str(expected).lower().strip()
            
            # 1. Direct Fuzzy Match (Best for Names/Text)
            score = fuzz.partial_ratio(expected_clean, full_text_blob)
            
            # 2. Special handling for Numbers (Age, Phone)
            # Token Set Ratio works better for "Age: 48" matching "48"
            if field in ['age', 'mobile', 'test'] or expected_clean.isdigit():
                score_token = fuzz.token_set_ratio(expected_clean, full_text_blob)
                score = max(score, score_token)

            # 3. Decision
            status = "FOUND" if score > 80 else "MISSING"
            if score < 50: status = "NOT_FOUND"
            
            report[field] = {
                "expected": expected,
                "score": score,
                "status": status
            }
            
        return report

    def generate_report(self, image_path, agent_data):
        print(f"\nAnalyzing: {os.path.basename(image_path)}")
        
        # 1. Quality
        quality = self.assess_image_quality(image_path)
        if "error" in quality: return {"status": "ERROR", "msg": quality["error"]}
        
        print(f"  Image Quality: {quality['overall_quality']:.1f}/100")
        
        # 2. Extract
        regions, _ = self.extract_all_text_regions(image_path)
        if not regions:
            return {
                "status": "REJECTED", 
                "msg": "No text found. Image might be blank or too blurry.",
                "quality": quality
            }
            
        # 3. Verify
        verification = self.verify_fields(regions, agent_data)
        
        # 4. Final Score
        scores = [v['score'] for v in verification.values()]
        avg_verification = np.mean(scores) if scores else 0
        
        final_confidence = (quality['overall_quality'] * 0.4) + (avg_verification * 0.6)
        
        status = "APPROVED"
        if final_confidence < 70: status = "REVIEW"
        if final_confidence < 40: status = "REJECTED"
        
        return {
            "status": status,
            "confidence": round(final_confidence, 2),
            "verification": verification
        }

# --- RUN IT ---
if __name__ == "__main__":
    verifier = SmartFormVerifier()
    
    # Test Data
    agent_data = {
        "patient_name": "Bhot Vallerie Pinto",
        "age": "048",
        "gender": "Male",
        "test": "ST-911"
    }
    
    result = verifier.generate_report(TEST_IMAGE_PATH, agent_data)
    
    print("\n" + "="*40)
    print(f"FINAL STATUS: {result['status']} ({result['confidence']}%)")
    print("-" * 40)
    if 'verification' in result:
        for k, v in result['verification'].items():
            icon = "" if v['score'] > 80 else ""
            print(f"{icon} {k}: {v['expected']} (Match: {v['score']}%)")
    print("="*40)