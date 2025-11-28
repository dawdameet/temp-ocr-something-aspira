import cv2
import numpy as np
from paddleocr import PaddleOCR
from transformers import TrOCRProcessor, VisionEncoderDecoderModel
from PIL import Image
from thefuzz import fuzz
import logging
import re

logging.getLogger("ppocr").setLevel(logging.ERROR)

class SmartFormVerifier:
    def __init__(self):
        print("Loading OCR models...")
        self.printed_ocr = PaddleOCR(lang='en', use_textline_orientation=True)
        self.processor = TrOCRProcessor.from_pretrained('microsoft/trocr-small-handwritten')
        self.model = VisionEncoderDecoderModel.from_pretrained('microsoft/trocr-small-handwritten')
        print("Models loaded ✓")
    
    def assess_image_quality(self, image_path):
        """Technical image quality assessment"""
        img = cv2.imread(image_path)
        if img is None:
            return {"error": "Cannot read image", "quality_score": 0}
        
        scores = {}
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # 1. Sharpness (Laplacian variance)
        laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
        scores['sharpness'] = min(100, (laplacian_var / 100) * 100)
        
        # 2. Brightness
        mean_brightness = np.mean(gray)
        if 80 <= mean_brightness <= 180:
            scores['brightness'] = 100
        else:
            scores['brightness'] = max(0, 100 - abs(mean_brightness - 130) / 2)
        
        # 3. Contrast
        contrast = gray.std()
        scores['contrast'] = min(100, (contrast / 50) * 100)
        
        # 4. Resolution
        height, width = img.shape[:2]
        min_dimension = min(height, width)
        scores['resolution'] = min(100, (min_dimension / 800) * 100)
        
        scores['overall_quality'] = np.mean(list(scores.values()))
        
        return scores
    
    def extract_all_text_regions(self, image_path):
        """
        Extract BOTH printed and handwritten text from the form
        Returns organized regions with their text content
        """
        img = cv2.imread(image_path)
        if img is None:
            return None, None
        
        regions = []
        
        # Step 1: Get printed text layout (labels/anchors)
        try:
            printed_result = self.printed_ocr.predict(img)
        except Exception as e:
            print(f"Warning: PaddleOCR failed ({e}), using fallback mode")
            printed_result = None
        
        if printed_result and printed_result[0]:
            for idx, line in enumerate(printed_result[0]):
                try:
                    box = line[0]
                    text_info = line[1]
                    
                    # Handle different text_info formats
                    if isinstance(text_info, (list, tuple)):
                        text = str(text_info[0]).strip()
                        confidence = float(text_info[1]) if len(text_info) > 1 else 0.0
                    else:
                        text = str(text_info).strip()
                        confidence = 0.0
                    
                    # Skip empty text
                    if not text:
                        continue
                    
                    # Parse box coordinates safely
                    if not isinstance(box, (list, tuple)) or len(box) < 4:
                        continue
                    
                    # Handle different box formats
                    x_coords = []
                    y_coords = []
                    for point in box:
                        if isinstance(point, (list, tuple)) and len(point) >= 2:
                            x_coords.append(float(point[0]))
                            y_coords.append(float(point[1]))
                    
                    if len(x_coords) < 4 or len(y_coords) < 4:
                        continue
                    
                    x_min, x_max = int(min(x_coords)), int(max(x_coords))
                    y_min, y_max = int(min(y_coords)), int(max(y_coords))
                except (IndexError, ValueError, TypeError) as e:
                    # Skip malformed entries
                    continue
                
                regions.append({
                    'type': 'printed',
                    'text': text,
                    'confidence': confidence,
                    'bbox': (x_min, y_min, x_max, y_max),
                    'center_x': (x_min + x_max) / 2,
                    'center_y': (y_min + y_max) / 2
                })
        
        # Step 2: Find handwritten regions (areas to the right of labels or in boxes)
        # Look for common field patterns
        field_keywords = ['name', 'age', 'sex', 'gender', 'male', 'female', 
                         'mobile', 'phone', 'test', 'date', 'patient']
        
        handwritten_regions = []
        img_height, img_width = img.shape[:2]
        
        # If we have no regions detected, try a simpler grid-based approach
        if len(regions) == 0:
            print("   No printed text detected, using grid scan...")
            # Divide image into horizontal bands and try to read handwriting
            num_bands = 10
            band_height = img_height // num_bands
            
            for i in range(num_bands):
                y_start = i * band_height
                y_end = (i + 1) * band_height
                crop = img[y_start:y_end, :]
                
                if crop.size > 0:
                    text = self._read_handwriting_from_crop(crop)
                    if text and len(text.strip()) > 1:
                        handwritten_regions.append({
                            'type': 'handwritten_grid',
                            'text': text,
                            'related_label': 'unknown',
                            'bbox': (0, y_start, img_width, y_end)
                        })
        
        # Normal processing if we have regions
        for region in regions:
            text_lower = region['text'].lower()
            
            # Check if this is a field label
            is_label = any(keyword in text_lower for keyword in field_keywords)
            
            if is_label:
                # Try to find handwritten content to the right
                x_min, y_min, x_max, y_max = region['bbox']
                
                # Define search area to the right of label
                search_x_start = x_max + 5
                search_x_end = min(x_max + 400, img_width)
                search_y_start = max(0, y_min - 10)
                search_y_end = min(y_max + 10, img_height)
                
                if search_x_start < search_x_end and search_y_start < search_y_end:
                    crop = img[search_y_start:search_y_end, search_x_start:search_x_end]
                    
                    if crop.size > 0:
                        # Try to read handwriting
                        handwritten_text = self._read_handwriting_from_crop(crop)
                        
                        if handwritten_text and len(handwritten_text.strip()) > 0:
                            handwritten_regions.append({
                                'type': 'handwritten',
                                'text': handwritten_text,
                                'related_label': region['text'],
                                'bbox': (search_x_start, search_y_start, search_x_end, search_y_end)
                            })
        
        # Combine all regions
        all_regions = regions + handwritten_regions
        
        return all_regions, img
    
    def _read_handwriting_from_crop(self, crop):
        """Helper to read handwriting from a cropped region"""
        try:
            # Preprocess
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            binary = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                          cv2.THRESH_BINARY, 11, 2)
            pil_img = Image.fromarray(binary).convert("RGB")
            
            # Run TrOCR
            pixel_values = self.processor(images=pil_img, return_tensors="pt").pixel_values
            generated_ids = self.model.generate(pixel_values)
            text = self.processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
            
            return text.strip()
        except:
            return ""
    
    def smart_field_matching(self, all_regions, agent_data):
        """
        Intelligently match agent data against all detected text
        Uses multiple matching strategies
        """
        # Combine all detected text for broad matching
        all_text = " ".join([r['text'].lower() for r in all_regions if r['text']])
        
        results = {}
        
        for field_name, expected_value in agent_data.items():
            if not expected_value or str(expected_value).strip() == "":
                results[field_name] = {
                    'expected': expected_value,
                    'found': False,
                    'confidence': 0,
                    'method': 'skipped_empty'
                }
                continue
            
            expected_clean = str(expected_value).lower().strip()
            best_score = 0
            best_method = 'none'
            matched_text = ""
            
            # Strategy 1: Direct fuzzy match in all text
            direct_score = fuzz.partial_ratio(expected_clean, all_text)
            if direct_score > best_score:
                best_score = direct_score
                best_method = 'direct_fuzzy'
            
            # Strategy 2: Token-based matching (for names split across words)
            expected_tokens = expected_clean.split()
            if len(expected_tokens) > 1:
                token_scores = []
                for token in expected_tokens:
                    if len(token) > 2:  # Skip very short tokens
                        token_score = fuzz.partial_ratio(token, all_text)
                        token_scores.append(token_score)
                
                if token_scores:
                    token_avg = np.mean(token_scores)
                    if token_avg > best_score:
                        best_score = token_avg
                        best_method = 'token_based'
            
            # Strategy 3: Number/pattern extraction (for age, phone, etc)
            if field_name in ['age', 'mobile', 'phone']:
                # Extract all numbers from detected text
                numbers_in_text = re.findall(r'\d+', all_text)
                expected_numbers = re.findall(r'\d+', expected_clean)
                
                for exp_num in expected_numbers:
                    for detected_num in numbers_in_text:
                        num_score = fuzz.ratio(exp_num, detected_num)
                        if num_score > best_score:
                            best_score = num_score
                            best_method = 'number_extraction'
                            matched_text = detected_num
            
            # Strategy 4: Check specific related regions (handwritten near labels)
            for region in all_regions:
                if region['type'] == 'handwritten' and 'related_label' in region:
                    label = region['related_label'].lower()
                    
                    # Check if this label matches the field we're looking for
                    field_keywords = {
                        'patient_name': ['patient', 'name'],
                        'age': ['age'],
                        'gender': ['sex', 'gender', 'male', 'female'],
                        'mobile': ['mobile', 'phone'],
                        'test': ['test', 'description']
                    }
                    
                    if field_name in field_keywords:
                        if any(kw in label for kw in field_keywords[field_name]):
                            region_score = fuzz.partial_ratio(expected_clean, region['text'].lower())
                            if region_score > best_score:
                                best_score = region_score
                                best_method = 'handwritten_region'
                                matched_text = region['text']
            
            results[field_name] = {
                'expected': expected_value,
                'found': best_score > 60,  # Lowered threshold
                'confidence': best_score,
                'method': best_method,
                'matched_text': matched_text
            }
        
        return results
    
    def generate_confidence_report(self, image_path, agent_data, verbose=False):
        """
        Complete verification with debugging info
        """
        # Step 1: Image quality
        quality = self.assess_image_quality(image_path)
        
        if "error" in quality:
            return {
                "final_confidence": 0,
                "status": "ERROR",
                "message": quality["error"],
                "quality_metrics": quality
            }
        
        # Step 2: Extract all text regions
        all_regions, img = self.extract_all_text_regions(image_path)
        
        if all_regions is None:
            return {
                "final_confidence": 0,
                "status": "ERROR",
                "message": "Failed to process image",
                "quality_metrics": quality
            }
        
        # Step 3: Smart field matching
        verification_results = self.smart_field_matching(all_regions, agent_data)
        
        # Calculate verification score
        valid_fields = [v for v in verification_results.values() if v['confidence'] > 0]
        if valid_fields:
            verification_score = np.mean([v['confidence'] for v in valid_fields])
            fields_found = sum([1 for v in valid_fields if v['found']])
        else:
            verification_score = 0
            fields_found = 0
        
        # Combined confidence (60% quality, 40% verification)
        final_confidence = (
            quality['overall_quality'] * 0.6 +
            verification_score * 0.4
        )
        
        # Status determination
        if final_confidence >= 75:
            status = "APPROVED"
            message = "Image quality is excellent and data matches."
        elif final_confidence >= 55:
            status = "REVIEW"
            message = "Moderate confidence. Manual review recommended."
        else:
            status = "REJECTED"
            message = "Low confidence. Please retake photo with better clarity."
        
        report = {
            "final_confidence": round(final_confidence, 2),
            "status": status,
            "message": message,
            "quality_metrics": {k: round(v, 2) for k, v in quality.items()},
            "verification_metrics": {
                "verification_score": round(verification_score, 2),
                "fields_found": fields_found,
                "total_fields": len([v for v in agent_data.values() if v]),
                "field_details": verification_results
            }
        }
        
        # Add debug info if verbose
        if verbose:
            report['debug'] = {
                'total_regions_detected': len(all_regions),
                'printed_regions': len([r for r in all_regions if r['type'] == 'printed']),
                'handwritten_regions': len([r for r in all_regions if r['type'] == 'handwritten']),
                'all_detected_text': [{'type': r['type'], 'text': r['text']} for r in all_regions]
            }
        
        return report


# ============= USAGE EXAMPLE =============

if __name__ == "__main__":
    verifier = SmartFormVerifier()
    
    # Data that agent manually entered
    agent_entered_data = {
        "patient_name": "Bhot Vallerie Pinto",
        "age": "048",
        "gender": "Male",
        "mobile": "",  # Empty in sample
        "test": "ST-911"
    }
    
    image_path = r"C:\Users\nisar\OneDrive\Desktop\sqlite\dataset_jpg\sample_3199171762223636.jpg"
    
    print("=" * 70)
    print("🏥 SMART MEDICAL FORM VERIFICATION SYSTEM")
    print("=" * 70)
    
    # Run with verbose debugging
    report = verifier.generate_confidence_report(image_path, agent_entered_data, verbose=True)
    
    print(f"\n FINAL CONFIDENCE: {report['final_confidence']}%")
    print(f"STATUS: {report['status']}")
    print(f" {report['message']}")
    
    print(f"\n📷 IMAGE QUALITY:")
    for metric, value in report['quality_metrics'].items():
        print(f"   • {metric}: {value}")
    
    print(f"\n🔍 VERIFICATION RESULTS:")
    print(f"   • Overall Score: {report['verification_metrics']['verification_score']}%")
    print(f"   • Fields Found: {report['verification_metrics']['fields_found']}/{report['verification_metrics']['total_fields']}")
    
    print(f"\n FIELD-BY-FIELD ANALYSIS:")
    for field, details in report['verification_metrics']['field_details'].items():
        icon = "" if details['found'] else "❌"
        method = details.get('method', 'unknown')
        matched = details.get('matched_text', '')
        
        print(f"   {icon} {field}:")
        print(f"      Expected: '{details['expected']}'")
        print(f"      Confidence: {details['confidence']}%")
        print(f"      Method: {method}")
        if matched:
            print(f"      Matched: '{matched}'")
    
    # Debug info
    if 'debug' in report:
        print(f"\n DEBUG INFO:")
        print(f"   • Total regions: {report['debug']['total_regions_detected']}")
        print(f"   • Printed: {report['debug']['printed_regions']}")
        print(f"   • Handwritten: {report['debug']['handwritten_regions']}")
        
        print(f"\n    All Detected Text:")
        for item in report['debug']['all_detected_text'][:20]:  # Show first 20
            print(f"      [{item['type']}] {item['text']}")
    
    print("\n" + "=" * 70)