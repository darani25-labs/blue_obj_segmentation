# Segment Blue Objects in Sky Image

This project detects and segments **blue-colored objects** (such as sky regions, water bodies, or objects with blue color) in an image using basic image processing techniques.  
It leverages **color space conversion (BGR → HSV)** and **thresholding** to isolate blue regions, followed by contour detection or masking to visualize results.

---

## 📸 Project Overview

The main objective of this project is to:
- Identify blue regions in an image.
- Create a binary mask highlighting only blue objects.
- Display the original image, mask, and segmented output side by side.

This technique is useful for:
- Sky segmentation.
- Water body detection in satellite imagery.
- Object detection based on color filtering.

---

## 🧠 Methodology

1. **Read Input Image** using OpenCV.  
2. **Convert BGR to HSV** color space (Hue–Saturation–Value).  
3. **Define HSV range** for blue color.  
4. **Apply mask** to extract blue areas.  
5. **Use bitwise operations** to segment blue regions.  
6. **Display results** using `cv2.imshow()` or matplotlib.

---

## 🧰 Technologies Used

- Python 3.x  
- OpenCV (cv2)  
- NumPy  
- Matplotlib (optional, for visualization)

---

## 📂 File Structure

