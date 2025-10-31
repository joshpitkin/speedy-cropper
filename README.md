# Speedy Cropper - Interactive Component Detection Tool

A Flask-based web application for detecting and cropping components from images and PDFs. 

## ✨ Features

### 🔍 **Advanced Detection**
- **Multiple thresholding methods**: OTSU, Adaptive, Fixed
- **Morphological operations** for noise removal
- **Configurable filtering** by area, width, height
- **Real-time parameter adjustment**

### 🖱️ **Interactive Interface**
- **Click-to-select** components on the image
- **Multi-selection** with Ctrl/Cmd+click
- **Visual feedback** with colored bounding boxes
- **Drag & drop** file upload

### 🛠️ **Component Management**
- **Merge components** into larger regions
- **Delete unwanted** components
- **Preview individual** components
- **Real-time statistics**

### 💾 **Export & OCR**
- **Batch save** all components as PNG files
- **OCR text extraction** from component headers
- **CSV metadata** export with coordinates
- **Automatic filename generation**

### 🎨 **Modern UI**
- **Responsive design** that works on all screen sizes
- **Real-time canvas rendering** using HTML5
- **Debug visualization** showing processing steps
- **Status updates** and error handling

## 🚀 Quick Start

### 1. Install Dependencies
```bash
cd webapp
pip install -r requirements.txt
```

### 2. Run the Application
```bash
python app.py
```

### 3. Open in Browser
Navigate to: `http://localhost:5000`

## 📖 How to Use

### **Step 1: Upload Image**
- Click the upload area or drag & drop an image file
- Supports PNG, JPG, JPEG, PDF (max 50MB)
- Image will display in the main canvas

### **Step 2: Configure Detection**
- Adjust parameters in the left sidebar:
  - **Threshold Method**: OTSU (recommended), Adaptive, or Fixed
  - **Morphology**: Control noise removal (width/height)
  - **Filtering**: Set minimum area, width, height
- Click **"Run Detection"** to analyze the image

### **Step 3: Select Components**
- **Click** on components in the image to select them
- **Ctrl+Click** to select multiple components
- Use the **component list** for precise selection
- **Preview** appears for single selections

### **Step 4: Refine Results**
- **Merge** multiple components into one
- **Delete** unwanted components
- Adjust parameters and re-run detection if needed

### **Step 5: Export**
- Set output folder name
- Adjust OCR extraction percentage
- Click **"Save All Crops"** to export
- Downloads individual PNG files + CSV metadata

## 🔧 Configuration

### **Detection Parameters**

| Parameter | Description | Default | Range |
|-----------|-------------|---------|-------|
| Threshold Method | Binarization approach | OTSU | OTSU/Adaptive/Fixed |
| Fixed Threshold | Threshold value for Fixed mode | 240 | 100-255 |
| Morphology Width | Horizontal kernel size | 50 | 1-300 |
| Morphology Height | Vertical kernel size | 12 | 1-200 |
| Min Area | Minimum component area (px) | 50000 | 1000+ |
| Min Width | Minimum component width | 200 | 10+ |
| Min Height | Minimum component height | 60 | 10+ |

### **OCR Settings**
- **Top %**: Percentage of component height to use for OCR text extraction
- Requires `tesseract` installed on system for OCR functionality

## 📁 Output Structure

```
outputs/
└── your_folder_name/
    ├── coordinates.csv              # Metadata with positions, sizes
    ├── component_1_title_x_y_w_h.png
    ├── component_2_title_x_y_w_h.png
    └── ...
```

### **CSV Format**
- `filename`: Generated PNG filename
- `title`: OCR extracted text (if available)
- `x, y`: Top-left corner coordinates
- `width, height`: Component dimensions
- `area`: Total pixel area

## 🐛 Troubleshooting

### **Image Not Displaying**
- Check file format (PNG/JPG/JPEG supported)
- Verify file size < 50MB
- Try a different browser

### **No Components Detected**
- Lower the minimum area threshold
- Adjust morphology parameters
- Try different threshold methods
- Check if image has sufficient contrast

### **OCR Not Working**
- Install tesseract: `sudo apt-get install tesseract-ocr` (Linux)
- Or download from: https://github.com/tesseract-ocr/tesseract
- Verify installation: `tesseract --version`

### **Performance Issues**
- Large images are automatically scaled for display
- Consider resizing very large images before upload
- Detection may take longer for high-resolution images

## 🛡️ Security Notes

- Files are temporarily stored in `uploads/` folder
- Session-based state management
- Automatic cleanup recommended for production
- Intended for local host (internal use) only

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.