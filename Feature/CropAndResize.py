import cv2
import numpy as np
# class_mask = (mask_array == 0).astype(np.uint8) * 255

def blur_mask_edges(mask_array, edge_blur=3, erode_size=1):
    """
    Blurs the edges of a binary mask for soft transitions.
    Input:  
        mask_array: np.ndarray (H, W), values in [0,1] or [0,255]
    Output:
        blurred_mask: float mask in [0,1] with soft edges
    """
    mask_array=(mask_array == 0).astype(np.uint8) * 255
    if mask_array.dtype != np.uint8:
        mask = (mask_array * 255).astype(np.uint8)
    else:
        mask = mask_array.copy()

    _, mask_bin = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)

    if erode_size > 0:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (erode_size, erode_size))
        mask_bin = cv2.erode(mask_bin, kernel, iterations=1)

    blurred = cv2.GaussianBlur(mask_bin.astype(np.float32), (0, 0),
                               sigmaX=edge_blur, sigmaY=edge_blur)

    blurred_mask = cv2.normalize(blurred, None, 0.0, 1.0, cv2.NORM_MINMAX)
    return blurred_mask


#cut with soft maskk
def image_edgecut_with_threshold(image_array, softmask, threshold=0.25):
    with python.vision.ImageSegmenter.create_from_options(options) as segmenter:
        condition = np.stack((softmask,) * 3, axis=-1) < threshold
        white_bg = np.ones_like(image_array, dtype=np.uint8) * 255
        output_th_image = np.where(condition, image_array, white_bg)

        # resize_and_show(output_th_image)
        return output_th_image



def blend_person_with_soft_edges(person_img, mask_array, edge_blur=2, edge_width=2):
    """
    Makes soft, wide blurred edges on the person image.
    """
    mask = (mask_array == 0).astype(np.uint8) * 255

    if mask.dtype != np.uint8:
        mask = (mask * 255).astype(np.uint8)
    _, mask_bin = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)

    edges = cv2.Canny(mask_bin, 50, 150)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (edge_width, edge_width))
    edges_wide = cv2.dilate(edges, kernel, iterations=4)

    soft_edge = cv2.GaussianBlur(edges_wide.astype(np.float32),
                                 (0, 0), sigmaX=edge_blur, sigmaY=edge_blur)
    soft_edge = cv2.normalize(soft_edge, None, 0.0, 1.0, cv2.NORM_MINMAX)

    person_blurred = cv2.GaussianBlur(person_img, (5, 5),
                                      sigmaX=edge_blur/2, sigmaY=edge_blur/2)

    soft_edge_3ch = np.repeat(soft_edge[..., None], 3, axis=2)
    blended = (person_img * (1 - soft_edge_3ch) + person_blurred * soft_edge_3ch).astype(np.uint8)

    return blended


# def crop_face_to_output(image_bgr, mask_array, OUTPUT_W_MM, OUTPUT_H_MM, FACE_PERCENT=0.30, face_class=3,dpi=300):
    OUTPUT_W=int((OUTPUT_W_MM*dpi)/25.4)
    OUTPUT_H=int((OUTPUT_H_MM*dpi)/25.4)
    # find face pixels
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


    final_face_w = int(round(face_w * s))
    final_face_h = int(round(face_h * s))
    actual_face_area = final_face_w * final_face_h
    actual_percent = actual_face_area / float(OUTPUT_AREA)

    cv2_imshow(cv2.cvtColor(final_crop, cv2.COLOR_BGR2RGB))
    return final_crop
def crop_face_to_output(image_bgr, mask_array, FACE_PERCENT=0.30, face_class=3,dpi=300):
    min_width_mm = 25
    max_width_mm = 40
    min_height_mm = 10
    max_height_mm = 200

    min_width_pixel = int((min_width_mm*dpi)/25.4)
    max_width_pixel = int((max_width_mm*dpi)/25.4)
    min_height_pixel = int((min_height_mm*dpi)/25.4)
    max_height_pixel = int((max_height_mm*dpi)/25.4)
    print(min_width_pixel,max_width_pixel,min_height_pixel,max_height_pixel)
    shape=image_bgr.shape
    print(shape)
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
    print(OUTPUT_W,OUTPUT_H)
    # OUTPUT_W=int((OUTPUT_W_MM*dpi)/25.4)
    # OUTPUT_H=int((OUTPUT_H_MM*dpi)/25.4)
    # find face pixels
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


    final_face_w = int(round(face_w * s))
    final_face_h = int(round(face_h * s))
    actual_face_area = final_face_w * final_face_h
    actual_percent = actual_face_area / float(OUTPUT_AREA)

    # cv2_imshow(cv2.cvtColor(final_crop, cv2.COLOR_BGR2RGB))
    return final_crop
