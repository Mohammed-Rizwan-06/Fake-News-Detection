from flask import Flask, request, jsonify
from flask_cors import CORS
import pickle
import re
import string
import numpy as np

app = Flask(__name__)
CORS(app)

# -------------------------
# Load models & vectorizer
# -------------------------
LR = pickle.load(open("LR.pkl", "rb"))
DT = pickle.load(open("DT.pkl", "rb"))
GB = pickle.load(open("GB.pkl", "rb"))
RF = pickle.load(open("RF.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

# -------------------------
# Same preprocessing function
# -------------------------
def wordopt(text):
    text = text.lower()
    text = re.sub(r'\[.*?\]', '', text)
    text = re.sub(r"\W", " ", text)
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    text = re.sub(r'<.*?>+', '', text)
    text = re.sub(r'[%s]' % re.escape(string.punctuation), '', text)
    text = re.sub(r'\n', '', text)
    text = re.sub(r'\w*\d\w*', '', text)
    return text

def predict_single(text):
    cleaned = wordopt(text)
    vect = vectorizer.transform([cleaned])

    preds = {
        "LR": int(LR.predict(vect)[0]),
        "DT": int(DT.predict(vect)[0]),
        "GB": int(GB.predict(vect)[0]),
        "RF": int(RF.predict(vect)[0])
    }
    return preds

# -------------------------
# API ROUTE
# -------------------------
@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    text = data.get("text", "")

    preds = predict_single(text)

    # Convert model outputs
    final_votes = list(preds.values())
    fake_votes = final_votes.count(0)
    real_votes = final_votes.count(1)

    verdict = "Fake News" if fake_votes >= 2 else "Real News"

    return jsonify({
        "verdict": verdict,
        "LR": preds["LR"],
        "DT": preds["DT"],
        "GB": preds["GB"],
        "RF": preds["RF"]
    })

if __name__ == "__main__":
    app.run(debug=True)
