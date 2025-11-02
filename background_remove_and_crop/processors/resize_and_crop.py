from PIL import Image,UnidentifiedImageError
import numpy as np
import cv2
from ..helpers.segmentation import Imagesegmentaion
# from ...logging import logger
import os

class CropFace:
    # def __init__(self,imagePath):
    #     self.mask_array = None
    #     self.cropedAndResized = None  # ✅ initialize early
    #     # logger.info("start cropping and center face")
    #     try:
    #         if not isinstance(imagePath, str):
    #             raise TypeError("imagePath must be a string path")
    #         self.mask_array = Imagesegmentaion.segment_image(imagePath)
    #         if self.mask_array is None or not isinstance(self.mask_array, np.ndarray):
    #             raise ValueError("Segmentation mask is invalid or empty")
    #         self.image=Image.open(imagePath)
    #         self.cropedAndResized=self.crop_face_to_output( self.image, self.mask_array)
    #         # logger.info("end of cropping and center face")

    #     except FileNotFoundError:
    #         # logger.error(f"Image not found: {imagePath}")
    #         self.mask_array = None
    #     # except PIL.UnidentifiedImageError:
    #     #     # logger.error(f"Cannot open image file: {imagePath}")
    #     #     self.mask_array = None
    #     except RuntimeError as e:
    #         # logger.error(f"Mediapipe model runtime error: {e}")
    #         self.mask_array = None
    #     except Exception as e:
    #         # logger.error(f"Unexpected error during background removal: {e}")
    #         self.mask_array = None
    def __init__(self, imagePath):
        self.mask_array = None
        self.cropedAndResized = None

        try:
            if not isinstance(imagePath, str):
                raise TypeError("imagePath must be a string path")

           
            original_image = np.array(Image.open(imagePath))
            self.cropedAndResized = original_image

            mask = Imagesegmentaion.segment_image(imagePath)
            if mask is not None:
                self.mask_array = mask
                self.cropedAndResized = self.crop_face_to_output(original_image, mask)
            else:
                print("Segmentation failed — using original image as fallback.")

        except FileNotFoundError:
            print(f"File not found: {imagePath}")
            self.cropedAndResized = None
        except UnidentifiedImageError:
            print(f"Cannot open image: {imagePath}")
            self.cropedAndResized = None
        except Exception as e:
            print(f"Unexpected error: {e}")
            self.cropedAndResized = original_image
            
    def get_results(self):
        return self.cropedAndResized

    def crop_face_to_output(self,image_bgr, mask_array, FACE_PERCENT=0.30, face_class=3,dpi=300):
        min_width_mm = 25
        max_width_mm = 40
        min_height_mm = 10
        max_height_mm = 200

        min_width_pixel = int((min_width_mm*dpi)/25.4)
        max_width_pixel = int((max_width_mm*dpi)/25.4)
        min_height_pixel = int((min_height_mm*dpi)/25.4)
        max_height_pixel = int((max_height_mm*dpi)/25.4)

        shape=image_bgr.shape

        if shape[1]<min_width_pixel:
          OUTPUT_W=min_width_pixel
        elif shape[1]>max_width_pixel:
          OUTPUT_W=max_width_pixel
        else:
          OUTPUT_W=shape[1]
        if shape[0]<min_height_pixel:
           OUTPUT_H=min_height_pixel
        elif shape[0]>max_height_pixel:
          OUTPUT_H=max_height_pixel
        else:
          OUTPUT_H=shape[0]
        
        
        face_mask = (mask_array == face_class).astype(np.uint8)
        ys, xs = np.where(face_mask == 1)
        if ys.size == 0 or xs.size == 0:
            print("No face detected — returning resized-centered crop of original.")
            # fallback: center-crop/rescale original to OUTPUT
            H, W = image_bgr.shape[:2]
            # center crop then resize
            cx, cy = W // 2, H // 2
            x1 = max(0, cx - OUTPUT_W//2); y1 = max(0, cy - OUTPUT_H//2)
            x2 = min(W, x1 + OUTPUT_W); y2 = min(H, y1 + OUTPUT_H)
            crop = image_bgr[y1:y2, x1:x2]
            inter = cv2.INTER_AREA if crop.shape[0] > OUTPUT_H or crop.shape[1] > OUTPUT_W else cv2.INTER_CUBIC
            resized = cv2.resize(crop, (OUTPUT_W, OUTPUT_H), interpolation=inter)
            return cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)

        # face bounding box in original coordinates
        y_min, y_max = int(ys.min()), int(ys.max())
        x_min, x_max = int(xs.min()), int(xs.max())
        face_w = x_max - x_min + 1
        face_h = y_max - y_min + 1
        face_area_orig = float(face_w * face_h)
        OUTPUT_AREA = OUTPUT_W * OUTPUT_H
        s = np.sqrt((FACE_PERCENT * OUTPUT_AREA) / (face_area_orig + 1e-12))  #take sqr as it sacled area is WxH s**2

        if s <= 0:
            s = 1.0

        # choose interpolation to reduce aliasing
        inter = cv2.INTER_AREA if s < 1.0 else cv2.INTER_CUBIC

        H_orig, W_orig = image_bgr.shape[:2]
        new_W = max(1, int(round(W_orig * s)))
        new_H = max(1, int(round(H_orig * s)))

        resized_img = cv2.resize(image_bgr, (new_W, new_H), interpolation=inter)

        # scaled face bbox & center
        x_min_s = int(round(x_min * s))
        x_max_s = int(round(x_max * s))
        y_min_s = int(round(y_min * s))
        y_max_s = int(round(y_max * s))
        cx = (x_min_s + x_max_s) // 2
        cy = (y_min_s + y_max_s) // 2

        # desired crop window (in resized-image coordinates)
        x1 = cx - OUTPUT_W // 2
        y1 = cy - OUTPUT_H // 2
        x2 = x1 + OUTPUT_W
        y2 = y1 + OUTPUT_H

        # If crop window goes outside resized image, we'll paste resized image on a canvas big enough
        pad_left = max(0, -x1)
        pad_top  = max(0, -y1)
        pad_right = max(0, x2 - new_W)
        pad_bottom = max(0, y2 - new_H)

        if pad_left or pad_top or pad_right or pad_bottom:
            canvas_W = new_W + pad_left + pad_right
            canvas_H = new_H + pad_top + pad_bottom
            canvas =  np.full((canvas_H, canvas_W, 3), 255, dtype=resized_img.dtype)
            # paste resized image onto canvas
            canvas[pad_top:pad_top+new_H, pad_left:pad_left+new_W] = resized_img
            # update crop coords to canvas coords
            x1_c = x1 + pad_left
            y1_c = y1 + pad_top
            x2_c = x1_c + OUTPUT_W
            y2_c = y1_c + OUTPUT_H
            final_crop = canvas[y1_c:y2_c, x1_c:x2_c]
        else:
        # straightforward crop is inside the resized image
            x1_clamped = max(0, x1); y1_clamped = max(0, y1)
            final_crop = resized_img[y1_clamped:y1_clamped+OUTPUT_H, x1_clamped:x1_clamped+OUTPUT_W]

        # final safety: if final_crop shape isn't exact, resize to exact OUTPUT
        if final_crop.shape[0] != OUTPUT_H or final_crop.shape[1] != OUTPUT_W:
            inter2 = cv2.INTER_AREA if final_crop.shape[0] > OUTPUT_H or final_crop.shape[1] > OUTPUT_W else cv2.INTER_CUBIC
            final_crop = cv2.resize(final_crop, (OUTPUT_W, OUTPUT_H), interpolation=inter2)


        return final_crop
