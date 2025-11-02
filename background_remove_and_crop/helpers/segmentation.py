import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
import os
from PIL import Image


# from ...logging import logger

class Segmentation():

    def __init__(self,modelPath="Model\model_weights\selfie_multiclass_256x256.tflite"):
       try:
            if not os.path.exists(modelPath):
                raise FileNotFoundError(f"Model file not found at path: {modelPath}")

            # logger.info("Loading segmentation model...")
            self.base_options = python.BaseOptions(model_asset_path=modelPath)
            self.options = vision.ImageSegmenterOptions(
                base_options=self.base_options,
                output_category_mask=True
            )
            # logger.info("Segmentation model loaded successfully.")

       except FileNotFoundError as e:
            # logger.error(f"Segmentation model not found: {e}")
            raise
       except Exception as e:
            # logger.error(f"Failed to initialize segmentation model: {e}")
            raise RuntimeError("Segmentation initialization failed.") from e

       
    
    def segment_image(self,file_path):
        try:
            if not os.path.exists(file_path):
                raise FileNotFoundError(f"Image file not found: {file_path}")
            
            with vision.ImageSegmenter.create_from_options(self.options) as segmenter:
                    image = mp.Image.create_from_file(file_path)
                    segmentation_result = segmenter.segment(image)
                    category_mask = segmentation_result.category_mask
                    if segmentation_result is None or segmentation_result.category_mask is None:
                        raise ValueError("Segmentation result is empty or invalid.")
                    
                    mask_array = category_mask.numpy_view()
                    return mask_array
            
        except FileNotFoundError as e:
            # logger.error(f"Image file not found: {e}")
            raise
        except ValueError as e:
            # logger.error(f"Invalid image or segmentation output: {e}")
            raise
        except RuntimeError as e:
            logger.error(f"Mediapipe segmentation failed: {e}")
            # raise RuntimeError("Segmentation failed due to internal Mediapipe error.") from e
        except Exception as e:
            # logger.error(f"Unexpected error during segmentation: {e}")
            raise

Imagesegmentaion=Segmentation()