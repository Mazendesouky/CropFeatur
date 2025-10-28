import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np

base_options = python.BaseOptions(
      model_asset_path="Model\model_weights\selfie_multiclass_256x256.tflite"
  )
options = vision.ImageSegmenterOptions(
      base_options=base_options,
      output_category_mask=True
  )

def segment_image(file_path):

  BG_COLOR = (192, 192, 192)  # gray
  MASK_COLOR = (255, 255, 255)  # white

  with vision.ImageSegmenter.create_from_options(options) as segmenter:
          image = mp.Image.create_from_file(file_path)

          segmentation_result = segmenter.segment(image)
          category_mask = segmentation_result.category_mask

          image_data = image.numpy_view()
          fg_image = np.zeros(image_data.shape, dtype=np.uint8)
          fg_image[:] = MASK_COLOR
          bg_image = np.zeros(image_data.shape, dtype=np.uint8)
          bg_image[:] = BG_COLOR

          condition = np.stack((category_mask.numpy_view(),) * 3, axis=-1) > 0.2
          output_image = np.where(condition, fg_image, bg_image)
          mask_array = category_mask.numpy_view()
          unique_classes = np.unique(mask_array)
          class_mask = (mask_array == 0).astype(np.uint8) * 255 #class zero fro full body
          condition = np.stack((class_mask,) * 3, axis=-1) < 0.1
          white_bg = np.ones_like(image_data, dtype=np.uint8) * 255
          output_image = np.where(condition, image_data, white_bg)

          return mask_array, unique_classes, output_image

