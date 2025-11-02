from PIL import Image,UnidentifiedImageError
import numpy as np
import cv2
from ..helpers.segmentation import Imagesegmentaion
# from ...logging import logger
import os

class BackgroundRemove:
    def __init__(self,imagePath):
        # logger.info("start removing background")
        try:
            if not isinstance(imagePath, str):
                raise TypeError("imagePath must be a string path")
            
            self.mask_array = Imagesegmentaion.segment_image(imagePath)

            if self.mask_array is None or not isinstance(self.mask_array, np.ndarray):
                raise ValueError("Segmentation mask is invalid or empty")
            
            self.image=self.remove_image_background(imagePath,self.mask_array)
            self.final_blended_image=self.blend_person_with_soft_edges(self.image,self.mask_array)
            # logger.info("background removed")

        except FileNotFoundError:
            # logger.error(f"Image not found: {imagePath}")
            self.mask_array = None
            
        except PIL.UnidentifiedImageError:
            # logger.error(f"Cannot open image file: {imagePath}")
            self.mask_array = None
        except RuntimeError as e:
            # logger.error(f"Mediapipe model runtime error: {e}")
            self.mask_array = None
        except Exception as e:
            # logger.error(f"Unexpected error during background removal: {e}")
            self.mask_array = None
        
      
    def get_results(self):
        return self.final_blended_image, self.mask_array
      
    def remove_image_background(self,image,mask_array):
  
        image=Image.open(image)
        image = np.array(image)
    
        white_bg = np.ones_like(image, dtype=np.uint8) * 255

        mask=(mask_array == 0).astype(np.uint8)
        mask=np.stack((mask,)*3,axis=-1) 

        output_image = np.where(mask,  white_bg,image)
  
        return output_image


    def blend_person_with_soft_edges(self,person_img, mask_array, edge_blur=2, edge_width=2,dilation=1):
        """
        Makes soft, wide blurred edges on the person image.
        """
        mask = (mask_array == 0).astype(np.uint8) * 255

        if mask.dtype != np.uint8:
            mask = (mask * 255).astype(np.uint8)
        _, mask_bin = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)#mask 255 > 127 else 0

        edges = cv2.Canny(mask_bin, 50, 150)  # edge detection if edge between 50 and 150

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (edge_width, edge_width))
        edges_wide = cv2.dilate(edges, kernel, iterations=dilation) #dilate edge to make blur take more area

        soft_edge = cv2.GaussianBlur(edges_wide.astype(np.float32),
                                 (0, 0), sigmaX=edge_blur, sigmaY=edge_blur)#kernrl zero to make cv2 calc optimized kernel
        soft_edge = cv2.normalize(soft_edge, None, 0.0, 1.0, cv2.NORM_MINMAX)

        person_blurred = cv2.GaussianBlur(person_img, (0, 0),
                                      sigmaX=edge_blur/2, sigmaY=edge_blur/2)

        soft_edge_3ch = np.repeat(soft_edge[..., None], 3, axis=2)
        blended = (person_img * (1 - soft_edge_3ch) + person_blurred * soft_edge_3ch).astype(np.uint8)

        return blended

