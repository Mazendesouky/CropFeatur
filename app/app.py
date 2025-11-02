from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse
from PIL import Image
import os
from background_remove_and_crop.processors.background_remove import BackgroundRemove
from background_remove_and_crop.processors.resize_and_crop import CropFace

app = FastAPI()


@app.get("/")
def heloo():
    return{
        "hi":"hi"
    }


@app.post("/remove-background")
async def removeBg(file: UploadFile = File(...)):
    os.makedirs("./uploads", exist_ok=True)
    
    input_path = f"./uploads/{file.filename}"
    content = await file.read()
    with open(input_path, "wb") as f:
        f.write(content)

    image = BackgroundRemove("uploads\pin_607493437264593115.jpg")
    blended_image, mask = image.get_results()
    
    output_path = f"./uploads/processed_{file.filename}"
    image = Image.fromarray(blended_image)
    image.save(output_path)  


    return JSONResponse({
        "status": "done",
        "input_file": input_path,
        "output_file": output_path
    })
   
@app.post("/resize")
async def removeBg(file: UploadFile = File(...)):
    os.makedirs("./uploads", exist_ok=True)
    
    input_path = f"./uploads/{file.filename}"
    content = await file.read()
    with open(input_path, "wb") as f:
        f.write(content)

    imagex = CropFace("uploads\pin_607493437264593115.jpg")
    cropped_image = imagex.get_results()

    
    output_path = f"./uploads/cropedImage_{file.filename}"
    cropedImage = Image.fromarray(cropped_image)
    cropedImage.save(output_path)  


    return JSONResponse({
        "status": "done",
        "input_file": input_path,
        "output_file": output_path
    })
   