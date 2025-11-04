import cv2
import numpy as np
import matplotlib.pyplot as plt

def segment_blue_objects(image_path, output_mask_path='output/blue_mask.jpg',
                         output_overlay_path='output/blue_overlay.jpg'):
    """
    Segment blue objects in a sky image using HSV thresholding.
    
    Parameters:
    - image_path: Path to the sky image
    - output_mask_path: Path to save the binary blue objects mask
    - output_overlay_path: Path to save the overlay visualization
    
    Returns:
    - mask: Binary mask where white pixels indicate blue objects
    """
    
    # Load the image
    img = cv2.imread(image_path)
    
    if img is None:
        print(f"Error: Could not load image from {image_path}")
        return None
    
    # Convert to RGB and HSV color spaces
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    
    # Define HSV range for blue objects
    # Blue hue range in HSV: approximately 100-130 degrees
    # Range 1: Main blue range
    lower_blue1 = np.array([100, 50, 50])    # H: 100, S: 50, V: 50
    upper_blue1 = np.array([130, 255, 255])  # H: 130, S: 255, V: 255
    
    # Range 2: Extended blue range for lighter blues
    lower_blue2 = np.array([90, 40, 40])
    upper_blue2 = np.array([140, 255, 255])
    
    # Create masks for both ranges
    mask_blue1 = cv2.inRange(img_hsv, lower_blue1, upper_blue1)
    mask_blue2 = cv2.inRange(img_hsv, lower_blue2, upper_blue2)
    
    # Combine masks
    mask_combined = cv2.bitwise_or(mask_blue1, mask_blue2)
    
    # Apply morphological operations to clean up the mask
    kernel_small = np.ones((3, 3), np.uint8)
    kernel_large = np.ones((5, 5), np.uint8)
    
    # Remove small noise
    mask_cleaned = cv2.morphologyEx(mask_combined, cv2.MORPH_OPEN, kernel_small, iterations=2)
    
    # Fill small holes
    mask_cleaned = cv2.morphologyEx(mask_cleaned, cv2.MORPH_CLOSE, kernel_large, iterations=2)
    
    # Apply Gaussian blur to smooth edges
    mask_final = cv2.GaussianBlur(mask_cleaned, (5, 5), 0)
    _, mask_final = cv2.threshold(mask_final, 127, 255, cv2.THRESH_BINARY)
    
    # Save the mask
    cv2.imwrite(output_mask_path, mask_final)
    print(f"Blue objects mask saved to: {output_mask_path}")
    
    # Create colored overlay visualization
    blue_overlay = img_rgb.copy()
    # Highlight blue regions in yellow (for contrast)
    blue_overlay[mask_final == 255] = [255, 255, 0]
    
    # Create blended overlay
    blended = cv2.addWeighted(img_rgb, 0.6, blue_overlay, 0.4, 0)
    blended_bgr = cv2.cvtColor(blended, cv2.COLOR_RGB2BGR)
    cv2.imwrite(output_overlay_path, blended_bgr)
    print(f"Blue objects overlay saved to: {output_overlay_path}")
    
    # Calculate blue object coverage statistics
    total_pixels = img.shape[0] * img.shape[1]
    blue_pixels = np.sum(mask_final == 255)
    blue_percentage = (blue_pixels / total_pixels) * 100
    
    print(f"\nBlue Object Analysis:")
    print(f"  Total pixels: {total_pixels:,}")
    print(f"  Blue pixels: {blue_pixels:,}")
    print(f"  Blue coverage: {blue_percentage:.2f}%")
    
    # Find contours to count separate blue objects
    contours, _ = cv2.findContours(mask_final, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Filter out very small contours (noise)
    min_contour_area = 100
    significant_contours = [cnt for cnt in contours if cv2.contourArea(cnt) > min_contour_area]
    
    print(f"  Blue objects detected: {len(significant_contours)}")
    
    # Visualization
    plt.figure(figsize=(18, 12))
    
    # Original image
    plt.subplot(3, 3, 1)
    plt.imshow(img_rgb)
    plt.title('Original Sky Image')
    plt.axis('off')
    
    # HSV image
    plt.subplot(3, 3, 2)
    plt.imshow(cv2.cvtColor(img_hsv, cv2.COLOR_HSV2RGB))
    plt.title('HSV Color Space')
    plt.axis('off')
    
    # Hue channel
    plt.subplot(3, 3, 3)
    h_channel = img_hsv[:, :, 0]
    plt.imshow(h_channel, cmap='hsv')
    plt.title('Hue Channel')
    plt.colorbar(fraction=0.046, pad=0.04)
    plt.axis('off')
    
    # Saturation channel
    plt.subplot(3, 3, 4)
    s_channel = img_hsv[:, :, 1]
    plt.imshow(s_channel, cmap='gray')
    plt.title('Saturation Channel')
    plt.axis('off')
    
    # Value channel
    plt.subplot(3, 3, 5)
    v_channel = img_hsv[:, :, 2]
    plt.imshow(v_channel, cmap='gray')
    plt.title('Value Channel')
    plt.axis('off')
    
    # Blue mask 1
    plt.subplot(3, 3, 6)
    plt.imshow(mask_blue1, cmap='gray')
    plt.title('Blue Mask (Strict)')
    plt.axis('off')
    
    # Final cleaned mask
    plt.subplot(3, 3, 7)
    plt.imshow(mask_final, cmap='gray')
    plt.title('Final Blue Objects Mask')
    plt.axis('off')
    
    # Overlay visualization
    plt.subplot(3, 3, 8)
    plt.imshow(blended)
    plt.title('Blue Objects Highlighted (Yellow)')
    plt.axis('off')
    
    # Segmented blue objects only
    plt.subplot(3, 3, 9)
    blue_only = cv2.bitwise_and(img_rgb, img_rgb, mask=mask_final)
    plt.imshow(blue_only)
    plt.title('Segmented Blue Objects Only')
    plt.axis('off')
    
    plt.tight_layout()
    plt.show()
    
    # Display HSV analysis
    plt.figure(figsize=(15, 10))
    
    # HSV histograms for the entire image
    plt.subplot(2, 3, 1)
    hue_hist = cv2.calcHist([img_hsv], [0], None, [180], [0, 180])
    plt.plot(hue_hist, color='red')
    plt.axvspan(100, 130, alpha=0.3, color='blue', label='Blue Range')
    plt.title('Hue Histogram (Full Image)')
    plt.xlabel('Hue Value (0-180)')
    plt.ylabel('Frequency')
    plt.legend()
    plt.grid(alpha=0.3)
    
    plt.subplot(2, 3, 2)
    sat_hist = cv2.calcHist([img_hsv], [1], None, [256], [0, 256])
    plt.plot(sat_hist, color='green')
    plt.title('Saturation Histogram (Full Image)')
    plt.xlabel('Saturation Value (0-255)')
    plt.ylabel('Frequency')
    plt.grid(alpha=0.3)
    
    plt.subplot(2, 3, 3)
    val_hist = cv2.calcHist([img_hsv], [2], None, [256], [0, 256])
    plt.plot(val_hist, color='blue')
    plt.title('Value Histogram (Full Image)')
    plt.xlabel('Value (0-255)')
    plt.ylabel('Frequency')
    plt.grid(alpha=0.3)
    
    # HSV histograms for blue objects only
    plt.subplot(2, 3, 4)
    hue_hist_blue = cv2.calcHist([img_hsv], [0], mask_final, [180], [0, 180])
    plt.plot(hue_hist_blue, color='red')
    plt.title('Hue Histogram (Blue Objects Only)')
    plt.xlabel('Hue Value (0-180)')
    plt.ylabel('Frequency')
    plt.grid(alpha=0.3)
    
    plt.subplot(2, 3, 5)
    sat_hist_blue = cv2.calcHist([img_hsv], [1], mask_final, [256], [0, 256])
    plt.plot(sat_hist_blue, color='green')
    plt.title('Saturation Histogram (Blue Objects Only)')
    plt.xlabel('Saturation Value (0-255)')
    plt.ylabel('Frequency')
    plt.grid(alpha=0.3)
    
    plt.subplot(2, 3, 6)
    val_hist_blue = cv2.calcHist([img_hsv], [2], mask_final, [256], [0, 256])
    plt.plot(val_hist_blue, color='blue')
    plt.title('Value Histogram (Blue Objects Only)')
    plt.xlabel('Value (0-255)')
    plt.ylabel('Frequency')
    plt.grid(alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    # Display contour analysis
    if len(significant_contours) > 0:
        plt.figure(figsize=(12, 6))
        
        # Draw contours on original image
        img_contours = img_rgb.copy()
        cv2.drawContours(img_contours, significant_contours, -1, (255, 0, 0), 2)
        
        plt.subplot(1, 2, 1)
        plt.imshow(img_contours)
        plt.title(f'Detected Blue Objects: {len(significant_contours)}')
        plt.axis('off')
        
        # Object size distribution
        plt.subplot(1, 2, 2)
        areas = [cv2.contourArea(cnt) for cnt in significant_contours]
        plt.bar(range(len(areas)), sorted(areas, reverse=True), color='blue', alpha=0.7)
        plt.title('Blue Objects Size Distribution')
        plt.xlabel('Object Index')
        plt.ylabel('Area (pixels)')
        plt.grid(alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    return mask_final


def custom_hsv_segmentation(image_path, h_min, h_max, s_min, s_max, v_min, v_max,
                            output_mask_path='output/blue_custom_mask.jpg'):
    """
    Segment blue objects with custom HSV thresholds.
    
    Parameters:
    - image_path: Path to the sky image
    - h_min, h_max: Hue range (0-180)
    - s_min, s_max: Saturation range (0-255)
    - v_min, v_max: Value range (0-255)
    - output_mask_path: Path to save the mask
    """
    
    img = cv2.imread(image_path)
    
    if img is None:
        print(f"Error: Could not load image from {image_path}")
        return None
    
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    
    # Apply custom HSV thresholds
    lower_bound = np.array([h_min, s_min, v_min])
    upper_bound = np.array([h_max, s_max, v_max])
    mask = cv2.inRange(img_hsv, lower_bound, upper_bound)
    
    # Clean up
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    
    # Save
    cv2.imwrite(output_mask_path, mask)
    print(f"Custom blue objects mask saved to: {output_mask_path}")
    print(f"HSV range used: H({h_min}-{h_max}), S({s_min}-{s_max}), V({v_min}-{v_max})")
    
    # Display
    plt.figure(figsize=(12, 6))
    
    plt.subplot(1, 2, 1)
    plt.imshow(img_rgb)
    plt.title('Original')
    plt.axis('off')
    
    plt.subplot(1, 2, 2)
    plt.imshow(mask, cmap='gray')
    plt.title('Custom HSV Mask')
    plt.axis('off')
    
    plt.tight_layout()
    plt.show()
    
    return mask


# Example usage
if __name__ == "__main__":
    # Replace with your sky image path
    image_path = "images/sky.jpg"
    
    print("Segmenting blue objects in sky image using HSV thresholding...")
    print("=" * 60)
    
    # Automatic blue object segmentation
    blue_mask = segment_blue_objects(
        image_path,
        output_mask_path='output/blue_mask.jpg',
        output_overlay_path='output/blue_overlay.jpg'
    )
    
    # Custom HSV segmentation with adjustable thresholds (uncomment to use)
    # custom_hsv_segmentation(
    #     image_path,
    #     h_min=100, h_max=130,    # Hue: blue range
    #     s_min=50, s_max=255,     # Saturation: moderate to high
    #     v_min=50, v_max=255,     # Value: moderate to high
    #     output_mask_path='output/blue_custom_mask.jpg'
    # )
    
    print("\n" + "=" * 60)
    print("Blue object segmentation completed successfully!")
    print("\nHSV Thresholding Parameters:")
    print("  Hue (H): 100-130 degrees (blue color range)")
    print("  Saturation (S): 50-255 (moderate to vivid)")
    print("  Value (V): 50-255 (moderate to bright)")
    print("\nOutput files:")
    print("  - blue_mask.jpg: Binary mask of blue objects")
    print("  - blue_overlay.jpg: Visual overlay on original image")