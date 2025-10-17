#!/usr/bin/env python3
"""
Interactive PDF/Image Component Detection Web App
A Flask-based web application for detecting and cropping components from images/PDFs
"""

import os
import json
import csv
import io
import base64
from pathlib import Path
from datetime import datetime
import traceback

import numpy as np
import cv2
from PIL import Image
from flask import Flask, render_template, request, jsonify, send_file, session
import secrets

# Optional OCR
try:
    import pytesseract
    HAVE_TESSERACT = True
except ImportError:
    HAVE_TESSERACT = False

# PDF processing
try:
    import fitz  # PyMuPDF
    HAVE_PYMUPDF = True
except ImportError:
    HAVE_PYMUPDF = False

app = Flask(__name__)
app.secret_key = secrets.token_hex(16)
app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024  # 50MB max file size

# Global settings
UPLOAD_FOLDER = Path('uploads')
OUTPUT_FOLDER = Path('outputs')
UPLOAD_FOLDER.mkdir(exist_ok=True)
OUTPUT_FOLDER.mkdir(exist_ok=True)

class ImageProcessor:
    """Handles all image processing operations"""
    
    @staticmethod
    def slugify(s, maxlen=40):
        """Convert string to filesystem-safe slug"""
        import re
        s = s.lower()
        s = re.sub(r'[^a-z0-9]+', '_', s)
        s = s.strip('_')
        return s[:maxlen]
    
    @staticmethod
    def detect_components(img_bgr, threshold='otsu', fixed_thresh=240, 
                         morph=(50, 12), min_area=50000, min_w=200, min_h=60):
        """
        Detect components in BGR image using OpenCV
        Returns: (components_list, debug_images_dict)
        """
        try:
            gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
            gray = cv2.GaussianBlur(gray, (3, 3), 0)

            # Thresholding
            if threshold == 'otsu':
                _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
            elif threshold == 'adaptive':
                bw = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, 
                                         cv2.THRESH_BINARY_INV, 51, 10)
            else:
                _, bw = cv2.threshold(gray, int(fixed_thresh), 255, cv2.THRESH_BINARY_INV)

            # Morphological operations
            kx, ky = max(1, int(morph[0])), max(1, int(morph[1]))
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kx, ky))
            closed = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, kernel)
            cleaned = cv2.morphologyEx(closed, cv2.MORPH_OPEN, 
                                     cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))

            # Connected components
            num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(cleaned, connectivity=8)

            components = []
            for lab in range(1, num_labels):
                x, y, w, h, area = stats[lab]
                if area < min_area or w < min_w or h < min_h:
                    continue
                components.append({
                    'id': len(components),
                    'x': int(x), 'y': int(y), 'w': int(w), 'h': int(h), 
                    'area': int(area)
                })

            # Return debug images as base64 for visualization
            # For large images, scale down debug images significantly to prevent header size issues
            h, w = img_bgr.shape[:2]
            debug_scale = 1.0
            if w * h > 4000000:  # > 4MP
                debug_scale = 0.3  # Scale down to 30%
            elif w * h > 2000000:  # > 2MP  
                debug_scale = 0.5  # Scale down to 50%
            elif w * h > 1000000:  # > 1MP
                debug_scale = 0.7  # Scale down to 70%
            
            # Scale debug images if needed
            if debug_scale < 1.0:
                debug_w, debug_h = int(w * debug_scale), int(h * debug_scale)
                debug_original = cv2.resize(img_bgr, (debug_w, debug_h))
                debug_gray = cv2.resize(gray, (debug_w, debug_h))
                debug_bw = cv2.resize(bw, (debug_w, debug_h))
                debug_cleaned = cv2.resize(cleaned, (debug_w, debug_h))
            else:
                debug_original = img_bgr
                debug_gray = gray
                debug_bw = bw
                debug_cleaned = cleaned
            
            debug_images = {
                'original': ImageProcessor.cv2_to_base64(debug_original, max_dimension=600, quality=70),
                'gray': ImageProcessor.cv2_to_base64(cv2.cvtColor(debug_gray, cv2.COLOR_GRAY2BGR), max_dimension=600, quality=70),
                'binary': ImageProcessor.cv2_to_base64(cv2.cvtColor(debug_bw, cv2.COLOR_GRAY2BGR), max_dimension=600, quality=70),
                'morphed': ImageProcessor.cv2_to_base64(cv2.cvtColor(debug_cleaned, cv2.COLOR_GRAY2BGR), max_dimension=600, quality=70)
            }

            return components, debug_images

        except Exception as e:
            print(f"Detection error: {e}")
            traceback.print_exc()
            return [], {}

    @staticmethod
    def cv2_to_base64(img_bgr, format='PNG', max_dimension=2000, quality=95):
        """Convert OpenCV image to base64 string with high quality preservation"""
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        h, w = img_rgb.shape[:2]
        
        # Only scale down extremely large images (>16MP) to prevent memory issues
        if w * h > 16000000:  # > 16MP 
            max_dimension = 1800
            quality = 90
        elif w * h > 8000000:  # > 8MP
            max_dimension = 2000
            quality = 95
        
        # Scale down only if really necessary
        if max(w, h) > max_dimension:
            scale = max_dimension / max(w, h)
            new_w, new_h = int(w * scale), int(h * scale)
            img_rgb = cv2.resize(img_rgb, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)  # Better interpolation
        
        pil_img = Image.fromarray(img_rgb)
        buffer = io.BytesIO()
        
        # Use PNG for better quality, JPEG only for very large images
        if (w * h) > 8000000:  # > 8MP (much higher threshold)
            pil_img.save(buffer, format='JPEG', quality=quality, optimize=True)
            img_str = base64.b64encode(buffer.getvalue()).decode()
            return f"data:image/jpeg;base64,{img_str}"
        else:
            pil_img.save(buffer, format=format, optimize=True)
            img_str = base64.b64encode(buffer.getvalue()).decode()
            return f"data:image/{format.lower()};base64,{img_str}"

    @staticmethod
    def cv2_to_base64_hd(img_bgr, format='PNG', max_dimension=4000, quality=98):
        """Convert OpenCV image to base64 string with maximum quality preservation"""
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        h, w = img_rgb.shape[:2]
        
        # Only scale down absolutely massive images (>32MP) to prevent browser crashes
        if w * h > 32000000:  # > 32MP 
            max_dimension = 3000
            quality = 95
        elif w * h > 16000000:  # > 16MP
            max_dimension = 4000
            quality = 98
        
        # Scale down only if absolutely necessary
        if max(w, h) > max_dimension:
            scale = max_dimension / max(w, h)
            new_w, new_h = int(w * scale), int(h * scale)
            img_rgb = cv2.resize(img_rgb, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)
        
        pil_img = Image.fromarray(img_rgb)
        buffer = io.BytesIO()
        
        # Prefer PNG for maximum quality, use high-quality JPEG only for massive images
        if format.upper() == 'JPEG' or (w * h) > 16000000:
            pil_img.save(buffer, format='JPEG', quality=quality, optimize=True)
            img_str = base64.b64encode(buffer.getvalue()).decode()
            return f"data:image/jpeg;base64,{img_str}"
        else:
            # Use PNG for maximum quality
            pil_img.save(buffer, format='PNG', optimize=True)
            img_str = base64.b64encode(buffer.getvalue()).decode()
            return f"data:image/png;base64,{img_str}"

    @staticmethod
    def try_ocr_region(crop_bgr, region_pct=0.12, location='top'):
        """Try to extract text from specified region of crop"""
        if not HAVE_TESSERACT:
            return ""
        
        try:
            h, w = crop_bgr.shape[:2]
            
            # Calculate region coordinates based on location
            if location == 'top':
                region_h = max(24, min(180, int(h * region_pct)))
                region = crop_bgr[0:region_h, :, :]
            elif location == 'bottom':
                region_h = max(24, min(180, int(h * region_pct)))
                region = crop_bgr[h-region_h:h, :, :]
            elif location == 'left':
                region_w = max(24, min(180, int(w * region_pct)))
                region = crop_bgr[:, 0:region_w, :]
            elif location == 'right':
                region_w = max(24, min(180, int(w * region_pct)))
                region = crop_bgr[:, w-region_w:w, :]
            elif location == 'bottom-left':
                region_h = max(24, min(180, int(h * region_pct)))
                region_w = max(24, min(180, int(w * region_pct)))
                region = crop_bgr[h-region_h:h, 0:region_w, :]
            elif location == 'bottom-right':
                region_h = max(24, min(180, int(h * region_pct)))
                region_w = max(24, min(180, int(w * region_pct)))
                region = crop_bgr[h-region_h:h, w-region_w:w, :]
            elif location == 'top-left':
                region_h = max(24, min(180, int(h * region_pct)))
                region_w = max(24, min(180, int(w * region_pct)))
                region = crop_bgr[0:region_h, 0:region_w, :]
            elif location == 'top-right':
                region_h = max(24, min(180, int(h * region_pct)))
                region_w = max(24, min(180, int(w * region_pct)))
                region = crop_bgr[0:region_h, w-region_w:w, :]
            else:
                # Default to top
                region_h = max(24, min(180, int(h * region_pct)))
                region = crop_bgr[0:region_h, :, :]
            
            # Convert to RGB for pytesseract
            region_rgb = cv2.cvtColor(region, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(region_rgb)
            
            text = pytesseract.image_to_string(pil_img, lang='eng', config='--psm 6')
            
            # Clean up text
            for line in text.splitlines():
                line = line.strip()
                if len(line) >= 3:
                    import re
                    line = re.sub(r'[^0-9A-Za-z \-_\.:,()/]+', '', line)
                    return line[:80]
            return ""
            
        except Exception as e:
            print(f"OCR error: {e}")
            return ""

    @staticmethod
    def merge_boxes(boxes, indices_to_merge):
        """Merge selected boxes into one"""
        if not indices_to_merge:
            return boxes
            
        # Find bounding box of all selected boxes
        selected_boxes = [boxes[i] for i in indices_to_merge]
        xs = [b['x'] for b in selected_boxes]
        ys = [b['y'] for b in selected_boxes] 
        xe = [b['x'] + b['w'] for b in selected_boxes]
        ye = [b['y'] + b['h'] for b in selected_boxes]
        
        merged_box = {
            'id': max(b['id'] for b in boxes) + 1,
            'x': min(xs),
            'y': min(ys),
            'w': max(xe) - min(xs),
            'h': max(ye) - min(ys)
        }
        merged_box['area'] = merged_box['w'] * merged_box['h']
        
        # Remove merged boxes and add new one
        new_boxes = [b for i, b in enumerate(boxes) if i not in indices_to_merge]
        new_boxes.append(merged_box)
        
        # Reassign IDs
        for i, box in enumerate(new_boxes):
            box['id'] = i
            
        return new_boxes

    @staticmethod
    @staticmethod
    def expand_boxes(img_bgr, components, selected_indices, expansion_pixels=20, edge_threshold=100):
        """Expand selected bounding boxes to include nearby image features"""
        if not selected_indices or img_bgr is None:
            return components
            
        # Convert to grayscale for edge detection
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        
        # Apply edge detection
        edges = cv2.Canny(gray, edge_threshold//2, edge_threshold)
        
        # Create a copy of components to modify
        expanded_components = components.copy()
        
        for idx in selected_indices:
            if idx >= len(components):
                continue
                
            comp = components[idx].copy()
            original_x, original_y = comp['x'], comp['y']
            original_w, original_h = comp['w'], comp['h']
            
            # Start with current box
            new_x = original_x
            new_y = original_y
            new_w = original_w
            new_h = original_h
            
            # Expand in each direction looking for edges or content
            img_height, img_width = gray.shape
            
            # Expand left
            for expand in range(1, expansion_pixels + 1):
                test_x = max(0, original_x - expand)
                if test_x < original_x:
                    # Check if this column has significant edge content
                    column = edges[original_y:original_y + original_h, test_x:test_x + 1]
                    if column.size > 0 and np.sum(column) > column.size * 0.1:  # 10% edge pixels
                        new_x = test_x
                        new_w = original_w + (original_x - test_x)
                    else:
                        break
                        
            # Expand right
            for expand in range(1, expansion_pixels + 1):
                test_right = min(img_width, original_x + original_w + expand)
                if test_right > original_x + original_w:
                    # Check if this column has significant edge content
                    column = edges[original_y:original_y + original_h, test_right-1:test_right]
                    if column.size > 0 and np.sum(column) > column.size * 0.1:  # 10% edge pixels
                        new_w = test_right - new_x
                    else:
                        break
                        
            # Expand up
            for expand in range(1, expansion_pixels + 1):
                test_y = max(0, original_y - expand)
                if test_y < original_y:
                    # Check if this row has significant edge content
                    row = edges[test_y:test_y + 1, new_x:new_x + new_w]
                    if row.size > 0 and np.sum(row) > row.size * 0.1:  # 10% edge pixels
                        new_y = test_y
                        new_h = original_h + (original_y - test_y)
                    else:
                        break
                        
            # Expand down
            for expand in range(1, expansion_pixels + 1):
                test_bottom = min(img_height, original_y + original_h + expand)
                if test_bottom > original_y + original_h:
                    # Check if this row has significant edge content
                    row = edges[test_bottom-1:test_bottom, new_x:new_x + new_w]
                    if row.size > 0 and np.sum(row) > row.size * 0.1:  # 10% edge pixels
                        new_h = test_bottom - new_y
                    else:
                        break
            
            # Update component with expanded bounds
            comp['x'] = new_x
            comp['y'] = new_y
            comp['w'] = new_w
            comp['h'] = new_h
            comp['area'] = new_w * new_h
            
            expanded_components[idx] = comp
            
        return expanded_components

    @staticmethod
    def expand_selection(components, selected_indices, proximity_threshold=50, size_similarity=0.5):
        """Find nearby components similar to selected ones and return indices to merge"""
        if not selected_indices:
            return selected_indices
            
        # Get selected components
        selected_components = [components[i] for i in selected_indices]
        
        # Calculate average properties of selected components
        avg_width = sum(comp['w'] for comp in selected_components) / len(selected_components)
        avg_height = sum(comp['h'] for comp in selected_components) / len(selected_components)
        avg_area = sum(comp['area'] for comp in selected_components) / len(selected_components)
        
        # Find nearby similar components
        candidates = set(selected_indices)
        
        for i, comp in enumerate(components):
            if i in selected_indices:
                continue
                
            # Check size similarity
            width_ratio = min(comp['w'], avg_width) / max(comp['w'], avg_width)
            height_ratio = min(comp['h'], avg_height) / max(comp['h'], avg_height)
            area_ratio = min(comp['area'], avg_area) / max(comp['area'], avg_area)
            
            if (width_ratio < size_similarity or 
                height_ratio < size_similarity or 
                area_ratio < size_similarity):
                continue
                
            # Check proximity to any selected component
            for selected_comp in selected_components:
                # Calculate distance between component centers
                comp_center_x = comp['x'] + comp['w'] // 2
                comp_center_y = comp['y'] + comp['h'] // 2
                selected_center_x = selected_comp['x'] + selected_comp['w'] // 2
                selected_center_y = selected_comp['y'] + selected_comp['h'] // 2
                
                distance = ((comp_center_x - selected_center_x) ** 2 + 
                           (comp_center_y - selected_center_y) ** 2) ** 0.5
                           
                if distance <= proximity_threshold:
                    candidates.add(i)
                    break
                    
        return list(candidates)

class PDFProcessor:
    """Handles PDF to image conversion operations"""
    
    @staticmethod
    def convert_pdf_to_images(pdf_path, dpi=300, format='jpg', output_dir=None):
        """
        Convert PDF pages to images using PyMuPDF
        
        Args:
            pdf_path: Path to PDF file
            dpi: Output image resolution (default: 300)
            format: Image format 'jpg' or 'png' (default: 'jpg')
            output_dir: Output directory (default: same as PDF location)
            
        Returns:
            dict with success status, image paths, and metadata
        """
        if not HAVE_PYMUPDF:
            return {
                'success': False,
                'error': 'PyMuPDF not available',
                'images': []
            }
        
        try:
            # Open PDF document
            doc = fitz.open(pdf_path)
            
            # Setup output directory
            if output_dir is None:
                output_dir = Path(pdf_path).parent / f"{Path(pdf_path).stem}_images"
            else:
                output_dir = Path(output_dir)
            
            output_dir.mkdir(exist_ok=True)
            
            # Convert each page to image
            image_paths = []
            pdf_name = Path(pdf_path).stem
            
            for page_num in range(len(doc)):
                try:
                    # Load page
                    page = doc.load_page(page_num)
                    
                    # Create pixmap with specified DPI
                    mat = fitz.Matrix(dpi/72.0, dpi/72.0)  # 72 DPI is default
                    pix = page.get_pixmap(matrix=mat)
                    
                    # Generate output filename
                    page_filename = f"{pdf_name}_page_{page_num + 1:04d}.{format}"
                    output_path = output_dir / page_filename
                    
                    # Save image
                    if format.lower() == 'png':
                        pix.save(str(output_path))
                    else:
                        # For JPG, convert to PIL for better quality control
                        img_data = pix.tobytes("ppm")
                        img = Image.open(io.BytesIO(img_data))
                        img.save(str(output_path), "JPEG", quality=95, optimize=True)
                    
                    image_paths.append(str(output_path))
                    
                except Exception as e:
                    print(f"Error processing page {page_num + 1}: {e}")
                    continue
            
            doc.close()
            
            return {
                'success': True,
                'images': image_paths,
                'total_pages': len(doc),
                'output_dir': str(output_dir),
                'pdf_name': pdf_name,
                'format': format,
                'dpi': dpi
            }
            
        except Exception as e:
            return {
                'success': False,
                'error': str(e),
                'images': []
            }
    
    @staticmethod
    def get_pdf_info(pdf_path):
        """Get basic information about a PDF file"""
        if not HAVE_PYMUPDF:
            return {'success': False, 'error': 'PyMuPDF not available'}
        
        try:
            doc = fitz.open(pdf_path)
            info = {
                'success': True,
                'page_count': len(doc),
                'metadata': doc.metadata,
                'filename': Path(pdf_path).name
            }
            doc.close()
            return info
        except Exception as e:
            return {'success': False, 'error': str(e)}

# Flask Routes

@app.route('/')
def index():
    """Main application page"""
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_file():
    """Handle file upload and initial processing"""
    try:
        if 'file' not in request.files:
            return jsonify({'error': 'No file uploaded'}), 400
            
        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400

        # Save uploaded file
        filename = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{file.filename}"
        filepath = UPLOAD_FOLDER / filename
        file.save(filepath)
        
        # Detect original image format
        original_format = 'PNG'  # Default
        file_extension = file.filename.lower().split('.')[-1] if '.' in file.filename else ''
        if file_extension in ['jpg', 'jpeg']:
            original_format = 'JPEG'
        elif file_extension in ['png']:
            original_format = 'PNG'
        elif file_extension in ['bmp']:
            original_format = 'BMP'
        elif file_extension in ['tiff', 'tif']:
            original_format = 'TIFF'
        
        # Load and process image
        img_bgr = cv2.imread(str(filepath), cv2.IMREAD_COLOR)
        if img_bgr is None:
            return jsonify({'error': 'Could not read image file'}), 400

        # Store in session
        session['current_image'] = str(filepath)
        session['image_shape'] = img_bgr.shape
        session['original_format'] = original_format
        
        # Convert to base64 for web display (standard quality initially)
        img_base64 = ImageProcessor.cv2_to_base64(img_bgr, format=original_format)
        
        h, w = img_bgr.shape[:2]
        return jsonify({
            'success': True,
            'filename': filename,
            'image': img_base64,
            'width': w,
            'height': h,
            'original_format': original_format,
            'large_image': False  # Always false now since we send the image directly
        })
        
    except Exception as e:
        print(f"Upload error: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/detect', methods=['POST'])
def detect_components():
    """Run component detection with given parameters"""
    try:
        if 'current_image' not in session:
            return jsonify({'error': 'No image loaded'}), 400
            
        # Get parameters
        params = request.json
        threshold = params.get('threshold', 'otsu')
        fixed_thresh = params.get('fixed_thresh', 240)
        morph_w = params.get('morph_w', 50)
        morph_h = params.get('morph_h', 12)
        min_area = params.get('min_area', 50000)
        min_w = params.get('min_w', 200)
        min_h = params.get('min_h', 60)
        
        # Load image
        img_bgr = cv2.imread(session['current_image'], cv2.IMREAD_COLOR)
        if img_bgr is None:
            return jsonify({'error': 'Could not load image'}), 400
        
        # Run detection
        components, debug_images = ImageProcessor.detect_components(
            img_bgr, threshold, fixed_thresh, (morph_w, morph_h),
            min_area, min_w, min_h
        )
        
        # Store results in session (but NOT debug images - they're too large for cookies)
        # Also limit component data in session to prevent cookie overflow
        if len(components) > 100:
            # Store only essential component data in session for large detection results
            session_components = []
            for i, comp in enumerate(components):
                session_components.append({
                    'id': i,
                    'x': comp['x'],
                    'y': comp['y'], 
                    'w': comp['w'],
                    'h': comp['h'],
                    'area': comp.get('area', comp['w'] * comp['h'])
                })
            session['components'] = session_components
        else:
            session['components'] = components
            
        # Debug: Check session size
        import pickle
        session_size = len(pickle.dumps(dict(session)))
        print(f"Session size after detection: {session_size} bytes ({session_size/1024:.1f} KB)")
        if session_size > 4000:  # Cookie limit is usually 4KB
            print(f"WARNING: Session size ({session_size/1024:.1f} KB) may be too large for cookies!")
            
        # session['debug_images'] = debug_images  # DON'T store in session - too large for cookies!
        
        # Check if we have many components for debug image filtering
        h, w = img_bgr.shape[:2]
        has_many_components = len(components) > 50
        
        # Send full component data but limit debug images for performance
        response_debug_images = debug_images if len(components) < 20 else {}
        
        return jsonify({
            'success': True,
            'components': components,
            'count': len(components),
            'debug_images': response_debug_images,
            'large_image': False,  # Always false now for simpler logic
            'truncated': False
        })
        
    except Exception as e:
        print(f"Detection error: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/image')
@app.route('/image/<scale>')
def get_image(scale='1.0'):
    """Get current image with optional scaling"""
    try:
        if not session.get('current_image'):
            return jsonify({'error': 'No image loaded'}), 400
            
        img_bgr = cv2.imread(session['current_image'], cv2.IMREAD_COLOR)
        
        # Apply scaling
        scale_factor = float(scale)
        if scale_factor != 1.0:
            new_width = int(img_bgr.shape[1] * scale_factor)
            new_height = int(img_bgr.shape[0] * scale_factor)
            img_bgr = cv2.resize(img_bgr, (new_width, new_height))
        
        # If components exist, draw them scaled appropriately
        if session.get('components'):
            # Scale component coordinates if needed and draw them
            for i, comp in enumerate(session['components']):
                if scale_factor != 1.0:
                    x = int(comp['x'] * scale_factor)
                    y = int(comp['y'] * scale_factor)
                    w = int(comp['w'] * scale_factor)
                    h = int(comp['h'] * scale_factor)
                else:
                    x, y, w, h = comp['x'], comp['y'], comp['w'], comp['h']
                
                # Draw the component box
                cv2.rectangle(img_bgr, (x, y), (x+w, y+h), (0, 255, 0), 2)
                cv2.putText(img_bgr, str(i), (x, y-5), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        img_base64 = ImageProcessor.cv2_to_base64(img_bgr)
        
        return jsonify({
            'success': True,
            'image': img_base64,
            'width': img_bgr.shape[1],
            'height': img_bgr.shape[0]
        })
        
    except Exception as e:
        print(f"Get image error: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/image_hd')
@app.route('/image_hd/<scale>')
def get_image_hd(scale='1.0'):
    """Get current image in HD quality with optional scaling"""
    try:
        if not session.get('current_image'):
            return jsonify({'error': 'No image loaded'}), 400
            
        img_bgr = cv2.imread(session['current_image'], cv2.IMREAD_COLOR)
        
        # Apply scaling
        scale_factor = float(scale)
        if scale_factor != 1.0:
            new_width = int(img_bgr.shape[1] * scale_factor)
            new_height = int(img_bgr.shape[0] * scale_factor)
            img_bgr = cv2.resize(img_bgr, (new_width, new_height), interpolation=cv2.INTER_LANCZOS4)
        
        # Get original format from session
        original_format = session.get('original_format', 'PNG')
        
        # Use HD conversion
        img_base64 = ImageProcessor.cv2_to_base64_hd(img_bgr, format=original_format)
        
        return jsonify({
            'success': True,
            'image': img_base64,
            'width': img_bgr.shape[1],
            'height': img_bgr.shape[0],
            'format': original_format
        })
        
    except Exception as e:
        print(f"Get HD image error: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/merge', methods=['POST'])
def merge_components():
    """Merge selected components"""
    try:
        if 'components' not in session:
            return jsonify({'error': 'No components available'}), 400
            
        indices = request.json.get('indices', [])
        if len(indices) < 2:
            return jsonify({'error': 'Select at least 2 components to merge'}), 400
            
        # Merge components
        merged_components = ImageProcessor.merge_boxes(session['components'], indices)
        session['components'] = merged_components
        
        return jsonify({
            'success': True,
            'components': merged_components,
            'count': len(merged_components),
            'large_image': False
        })
        
    except Exception as e:
        print(f"Merge error: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/expand', methods=['POST'])
def expand_selection():
    """Expand selected bounding boxes to include nearby image features"""
    try:
        if 'components' not in session:
            return jsonify({'error': 'No components available'}), 400
            
        data = request.json
        indices = data.get('indices', [])
        expansion_pixels = int(data.get('proximity', 20))  # Use proximity as expansion distance
        edge_threshold = int(data.get('similarity', 0.5) * 200)  # Convert similarity to edge threshold
        
        if not indices:
            return jsonify({'error': 'No components selected'}), 400
            
        # Load image for analysis
        img_bgr = cv2.imread(session['current_image'], cv2.IMREAD_COLOR)
        if img_bgr is None:
            return jsonify({'error': 'Could not load image'}), 400
            
        # Expand the selected boxes
        expanded_components = ImageProcessor.expand_boxes(
            img_bgr, session['components'], indices, expansion_pixels, edge_threshold
        )
        
        # Update session with expanded components
        session['components'] = expanded_components
        
        return jsonify({
            'success': True,
            'components': expanded_components,
            'expanded_indices': indices,
            'expansion_pixels': expansion_pixels,
            'large_image': False
        })
        
    except Exception as e:
        print(f"Expand error: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/add_component', methods=['POST'])
def add_component():
    """Add a new manually created component"""
    try:
        if 'components' not in session:
            return jsonify({'error': 'No components available'}), 400
            
        data = request.json
        x = int(data.get('x', 0))
        y = int(data.get('y', 0))
        w = int(data.get('w', 100))
        h = int(data.get('h', 100))
        
        # Create new component
        new_component = {
            'id': len(session['components']),
            'x': x,
            'y': y,
            'w': w,
            'h': h,
            'area': w * h,
            'manual': True  # Mark as manually created
        }
        
        session['components'].append(new_component)
        
        return jsonify({
            'success': True,
            'component': new_component,
            'count': len(session['components']),
            'large_image': False
        })
        
    except Exception as e:
        print(f"Add component error: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/update_component', methods=['POST'])
def update_component():
    """Update an existing component's position/size"""
    try:
        if 'components' not in session:
            return jsonify({'error': 'No components available'}), 400
            
        data = request.json
        component_id = data.get('id')
        x = int(data.get('x', 0))
        y = int(data.get('y', 0))
        w = int(data.get('w', 100))
        h = int(data.get('h', 100))
        
        print(f"Updating component {component_id}: x={x}, y={y}, w={w}, h={h}")
        
        if component_id >= len(session['components']):
            return jsonify({'error': 'Component not found'}), 404
            
        # Update component
        session['components'][component_id].update({
            'x': x,
            'y': y,
            'w': w,
            'h': h,
            'area': w * h
        })
        
        # Ensure session is marked as modified
        session.modified = True
        
        print(f"Updated component {component_id}: {session['components'][component_id]}")
        
        return jsonify({
            'success': True,
            'component': session['components'][component_id],
            'large_image': False
        })
        
    except Exception as e:
        print(f"Update component error: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/delete', methods=['POST'])
def delete_components():
    """Delete selected components"""
    try:
        if 'components' not in session:
            return jsonify({'error': 'No components available'}), 400
            
        indices = request.json.get('indices', [])
        if not indices:
            return jsonify({'error': 'No components selected'}), 400
            
        # Remove components (in reverse order to maintain indices)
        components = session['components']
        for i in sorted(indices, reverse=True):
            if 0 <= i < len(components):
                del components[i]
                
        # Reassign IDs
        for i, box in enumerate(components):
            box['id'] = i
            
        session['components'] = components
        
        return jsonify({
            'success': True,
            'components': components,
            'count': len(components),
            'large_image': False
        })
        
    except Exception as e:
        print(f"Delete error: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/save', methods=['POST'])
def save_crops():
    """Save cropped components"""
    try:
        if 'current_image' not in session or 'components' not in session:
            return jsonify({'error': 'No image or components available'}), 400
            
        params = request.json
        output_folder = params.get('output_folder', 'crops')
        top_pct = params.get('top_pct', 0.12)
        ocr_location = params.get('ocr_location', 'bottom-left')
        
        print(f"Save crops: folder={output_folder}, region_pct={top_pct}, ocr_location={ocr_location}")
        
        # Create output directory
        output_dir = OUTPUT_FOLDER / output_folder
        output_dir.mkdir(exist_ok=True)
        
        # Load image
        img_bgr = cv2.imread(session['current_image'], cv2.IMREAD_COLOR)
        if img_bgr is None:
            return jsonify({'error': 'Could not load image'}), 400
            
        components = session['components']
        saved_files = []
        csv_rows = []
        
        for i, comp in enumerate(components, 1):
            x, y, w, h = comp['x'], comp['y'], comp['w'], comp['h']
            
            # Extract crop
            crop = img_bgr[y:y+h, x:x+w].copy()
            
            # Try OCR for title with specified location
            title = ImageProcessor.try_ocr_region(crop, top_pct, ocr_location)
            
            # Generate filename
            base_name = f"component_{i}_x{x}_y{y}_w{w}_h{h}.png"
            if title:
                slug = ImageProcessor.slugify(title)
                base_name = f"component_{i}_{slug}_x{x}_y{y}_w{w}_h{h}.png"
                
            # Save crop
            crop_path = output_dir / base_name
            crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            Image.fromarray(crop_rgb).save(crop_path, 'PNG', optimize=True)
            
            saved_files.append({
                'filename': base_name,
                'title': title,
                'x': x, 'y': y, 'w': w, 'h': h,
                'area': comp.get('area', w * h)
            })
            
            csv_rows.append([base_name, title, x, y, w, h, comp.get('area', w * h)])
        
        # Save CSV
        csv_path = output_dir / "coordinates.csv"
        with open(csv_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['filename', 'title', 'x', 'y', 'width', 'height', 'area'])
            writer.writerows(csv_rows)
        
        return jsonify({
            'success': True,
            'files_saved': len(saved_files),
            'output_folder': str(output_dir),
            'files': saved_files
        })
        
    except Exception as e:
        print(f"Save error: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/preview/<int:component_id>')
def preview_component(component_id):
    """Get preview of a specific component"""
    try:
        print(f"Preview request for component {component_id}")
        print(f"Session keys: {list(session.keys())}")
        
        if 'current_image' not in session or 'components' not in session:
            print(f"Missing session data - current_image: {'current_image' in session}, components: {'components' in session}")
            return jsonify({'error': 'No image or components available'}), 400
            
        components = session['components']
        print(f"Found {len(components)} components")
        
        if component_id >= len(components):
            return jsonify({'error': f'Component {component_id} not found (max: {len(components)-1})'}), 404
            
        comp = components[component_id]
        print(f"Component {component_id}: {comp}")
        
        # Load image and extract crop
        img_bgr = cv2.imread(session['current_image'], cv2.IMREAD_COLOR)
        if img_bgr is None:
            return jsonify({'error': 'Could not load image file'}), 500
            
        # Get component coordinates
        if isinstance(comp, dict):
            x, y, w, h = comp['x'], comp['y'], comp['w'], comp['h']
        else:
            # Handle different component structure if needed
            x, y, w, h = comp.get('box', [0, 0, 100, 100])
            
        # Ensure coordinates are within image bounds
        img_h, img_w = img_bgr.shape[:2]
        x = max(0, min(x, img_w))
        y = max(0, min(y, img_h))
        w = max(1, min(w, img_w - x))
        h = max(1, min(h, img_h - y))
        
        crop = img_bgr[y:y+h, x:x+w].copy()
        
        # Convert to base64
        crop_base64 = ImageProcessor.cv2_to_base64(crop)
        
        return jsonify({
            'success': True,
            'image': crop_base64,
            'component': {
                'id': component_id,
                'x': x, 'y': y, 'w': w, 'h': h,
                'area': w * h
            }
        })
        
    except Exception as e:
        print(f"Preview error: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

# PDF Processing Routes

@app.route('/pdf_upload', methods=['POST'])
def upload_pdf():
    """Handle PDF upload and get basic info"""
    try:
        if 'file' not in request.files:
            return jsonify({'error': 'No file provided'}), 400
            
        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400

        # Check if it's a PDF file
        if not file.filename.lower().endswith('.pdf'):
            return jsonify({'error': 'Only PDF files are supported'}), 400

        # Save uploaded file
        filename = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{file.filename}"
        filepath = UPLOAD_FOLDER / filename
        file.save(filepath)
        
        # Get PDF info
        pdf_info = PDFProcessor.get_pdf_info(str(filepath))
        if not pdf_info['success']:
            return jsonify({'error': f'Failed to read PDF: {pdf_info["error"]}'}), 400

        # Store in session
        session['current_pdf'] = str(filepath)
        session['pdf_info'] = pdf_info
        session.modified = True
        
        return jsonify({
            'success': True,
            'filename': filename,
            'page_count': pdf_info['page_count'],
            'metadata': pdf_info['metadata']
        })
        
    except Exception as e:
        print(f"PDF upload error: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/pdf_convert', methods=['POST'])
def convert_pdf():
    """Convert PDF to images"""
    try:
        if 'current_pdf' not in session:
            return jsonify({'error': 'No PDF uploaded'}), 400
            
        # Get parameters
        params = request.json or {}
        dpi = int(params.get('dpi', 300))
        format = params.get('format', 'jpg').lower()
        
        if format not in ['jpg', 'png']:
            return jsonify({'error': 'Format must be jpg or png'}), 400
            
        if dpi < 72 or dpi > 600:
            return jsonify({'error': 'DPI must be between 72 and 600'}), 400
        
        # Convert PDF
        pdf_path = session['current_pdf']
        result = PDFProcessor.convert_pdf_to_images(
            pdf_path, 
            dpi=dpi, 
            format=format,
            output_dir=OUTPUT_FOLDER / 'pdf_images'
        )
        
        if not result['success']:
            return jsonify({'error': f'Conversion failed: {result["error"]}'}), 500
        
        # Store results in session
        session['pdf_conversion_result'] = result
        session.modified = True
        
        return jsonify({
            'success': True,
            'total_pages': result['total_pages'],
            'images_created': len(result['images']),
            'output_dir': result['output_dir'],
            'format': result['format'],
            'dpi': result['dpi']
        })
        
    except Exception as e:
        print(f"PDF conversion error: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/pdf_download')
def download_pdf_images():
    """Download all converted images as a ZIP file"""
    try:
        if 'pdf_conversion_result' not in session:
            return jsonify({'error': 'No conversion results available'}), 400
        
        result = session['pdf_conversion_result']
        
        # Create a temporary ZIP file
        import tempfile
        import zipfile
        
        with tempfile.NamedTemporaryFile(delete=False, suffix='.zip') as tmp_file:
            with zipfile.ZipFile(tmp_file.name, 'w', zipfile.ZIP_DEFLATED) as zip_file:
                for image_path in result['images']:
                    if os.path.exists(image_path):
                        # Add file to ZIP with just the filename (no path)
                        zip_file.write(image_path, os.path.basename(image_path))
            
            # Generate download filename
            pdf_name = result.get('pdf_name', 'converted')
            download_name = f"{pdf_name}_images_{result['dpi']}dpi.zip"
            
            return send_file(
                tmp_file.name,
                as_attachment=True,
                download_name=download_name,
                mimetype='application/zip'
            )
    
    except Exception as e:
        print(f"PDF download error: {e}")
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    print("🚀 Starting Interactive Component Detection Web App")
    print("📁 Upload folder:", UPLOAD_FOLDER.absolute())
    print("📁 Output folder:", OUTPUT_FOLDER.absolute())
    print("🔍 OCR available:", HAVE_TESSERACT)
    print("📄 PDF processing available:", HAVE_PYMUPDF)
    app.run(debug=True, host='0.0.0.0', port=5000)