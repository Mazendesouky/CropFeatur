from Model.Model import segment_image
from Feature.CropAndResize import blend_person_with_soft_edges, crop_face_to_output
from PIL import Image
import json

def boot_strap_with_out_threshold(Image_path):
  mask_array, unique_classes, output_image =segment_image(Image_path)
  blended_img = blend_person_with_soft_edges(output_image, mask_array,
                                                          edge_blur=2, edge_width=1)


  return blended_img


   

if __name__ == "__main__":
    # Example usage or test code
    # Image_path=["pin_607493437264593115.jpg","139_D.jpeg","140_D.jpeg","141_D.jpeg","146_D.jpeg","150_D.jpeg"]
    # for img in Image_path:
    #     bath=f"images\{img}"
    #     image=boot_strap_with_out_threshold(bath)
    #     img=img.split("_")
    #     Image.fromarray(image).save(f"images\{img[0]}Cropped.jpg")
    # print("Running Crop Feature pipeline...")
    mock_respons = {
    "status": "fail",
    "results": {
        "clear_background": {
            "status": "fail",
            "confidence": 88.30606650458958
        },
        "face_centered": {
            "status": "pass",
            "distance_x_relative": 0.005319148936170213,
            "distance_y_relative": 0.047872340425531915
        },
        "face_percentage": {
            "status": "pass",
            "percentage": 57.446808510638306,
            "too_close": False,
            "too_far": False
        },
        "face_state": {
            "status": "pass",
            "eyes_open": True
        },
        "glasses": {
            "status": "pass"
        },
        "image_size": {
            "status": "fail",
            "width_mm": 47.751999999999995,
            "height_mm": 47.751999999999995,
            "width_px": 564,
            "height_px": 564
        },
        "image_sharpness": {
            "status": "pass",
            "percentage": 32.781667727562066
        },
        "one_person": {
            "status": "pass",
            "persons_count": 1
        },
        "image_exposure": {
            "status": "pass",
            "exposure_status": "ok",
            "darkness_score": 0.6416174450813809,
            "brightness_score": 0.6416174450813809,
            "washout_score": 0.004149624696010241
        },
        "image_dpi": {
            "status": "pass",
            "current_dpi_width": 300,
            "current_dpi_height": 300
        },
        "cap_check": {
            "status": "pass"
        },
        "pixelated_image": {
            "status": "pass",
            "confidence": 4645.3173828125
        },
        "noise_level_estimation": {
            "status": "pass",
            "noise_level": 0.671961878671516
        },
        "red_eyes": {
            "status": "pass",
            "left_eye_red": False,
            "right_eye_red": False,
            "confidence_score": 99.75033569335938
        },
        "look_away": {
            "status": "pass",
            "left_eye_percentage": 48.484848484848506,
            "right_eye_percentage": 47.75725593667542
        },
        "hair_across_eyes": {
            "status": "pass",
            "left_eye_covered": False,
            "right_eye_covered": False
        },
        "mouth_open": {
            "status": "pass",
            "open_mouth": False
        },
        "face_cover": {
            "status": "pass",
            "clear_left_eye": True,
            "clear_right_eye": True,
            "clear_mouth": True
        },
        "body_orientation": {
            "status": "pass"
        },
        "face_orientation_angle": {
            "status": "pass",
            "face_tilted": False,
            "angle": 1.3471477697180347
        },
        "face_orientation_left_right": {
            "status": "pass",
            "face_turned": True,
            "right_to_left_ratio": 95.19533640272141,
            "left_to_right_ratio": 105.04716279057263
        },
        "face_orientation_up_down": {
            "status": "pass",
            "head_tilt_direction": "facing_straight",
            "tilt_ratio": 133.34207358651443
        },
        "shadow_on_left_right": {
            "status": "pass",
            "shadow_detected": False,
            "similarity_score": 0.9822319581355726
        }
    }
}
    newjson={}
    for key in mock_respons["results"]:
       print(key)
       if key in ["image_size","face_percentage","face_centered","clear_background"]:
            newjson[key]=mock_respons["results"][key]["status"]
       continue     
    print(newjson)
    Image_path="images\pin_607493437264593115.jpg"
    image=[]
    if(newjson["clear_background"]!="pass"):
       mask_array, unique_classes, output_image =segment_image(Image_path)
       image = blend_person_with_soft_edges(output_image, mask_array,
                                                          edge_blur=2, edge_width=1)
    if(newjson["image_size"]!="pass" or newjson["face_percentage"]!="pass" or  newjson["face_centered"]!="pass"):
       mask_array, unique_classes, output_image =segment_image(Image_path)
       image = blend_person_with_soft_edges(output_image, mask_array,
                                                          edge_blur=2, edge_width=1)
       image=crop_face_to_output(image,mask_array)
    
    Image.fromarray(image).save("images/test.jpg")

