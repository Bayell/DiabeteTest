import joblib
from fastapi import APIRouter
from mysite.database.schema import DiabeteSchema


model = joblib.load('mysite/ml_models/model.pkl')
scaled = joblib.load('mysite/ml_models/scaled.pkl')

predict_router = APIRouter(prefix='/predict', tags = ['Diabetes'])

@predict_router.post('/')
async def predict_diabete(diabete: DiabeteSchema):
    diabete_dict = diabete.dict()

    diabete_data = list(diabete_dict.values())
    scaled_data=scaled.transform([diabete_data])
    pred = model.predict(scaled_data)[0]
    return {"Diabete": int(pred)}
