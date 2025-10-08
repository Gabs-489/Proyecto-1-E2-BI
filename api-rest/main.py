from fastapi import FastAPI
app = FastAPI()

#Install: pip install fastapi[all] uvicorn
#TO run app:  uvicorn main:app --reload


@app.get("/")
def read_root():
    return {"Hello": "World"}