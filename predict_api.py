# predict_api.py
from fastapi import FastAPI, UploadFile, File, Form
import shutil
import os
from predict_csv import predict_from_csv
import uvicorn

app = FastAPI()

UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

@app.post("/predict/upload-csv/")
async def upload_csv(file: UploadFile = File(...), save_to_db: bool = Form(False)):
    filename = os.path.join(UPLOAD_DIR, file.filename)
    with open(filename, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
    out = predict_from_csv(filename, output_csv=f"pred_out_{file.filename}", save_to_db=save_to_db)
    return {"status":"success", "output_csv": f"pred_out_{file.filename}", "rows": len(out)}

if __name__ == "__main__":
    uvicorn.run("predict_api:app", host="0.0.0.0", port=8000, reload=True)
