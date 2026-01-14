import pickle
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from flask import Flask , jsonify , render_template , request
application = Flask(__name__)
app=application


#interact with ridge and scaler
#import both
ridge_model = pickle.load(open("Models/Ridge_Regression.pkl" , 'rb'))
ss = pickle.load(open("Models/Scaler.pkl" , 'rb'))

@app.route("/")
def index():
    return render_template('index.html')

@app.route("/predictdata",methods=['GET','POST'])
def predict_datapoint():
    if request.method=="POST":
        Temperature = float(request.form.get('Temperature'))
        RH = float(request.form.get('RH'))
        Ws = float(request.form.get('Ws'))
        Rain = float(request.form.get('Rain'))
        FFMC= float(request.form.get('FFMC'))
        DMC= float(request.form.get('DMC'))
        ISI = float(request.form.get('ISI'))
        Classes= float(request.form.get('Classes'))
        Region = float(request.form.get('Region'))
        
        new_scaled=ss.transform([[Temperature,RH,Ws,Rain,FFMC,DMC,ISI,Classes,Region]])
        result = ridge_model.predict(new_scaled)

        return render_template('home.html',results=result[0])
    else:
        return render_template('home.html')


if __name__=="__main__":
    app.run(host="0.0.0.0")