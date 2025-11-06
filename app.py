from flask import Flask,request,jsonify
import joblib
app = Flask(__name__)
model= joblib.load("sentiment.pkl"
                   )
vectorizer = joblib.load("vectorizer.pkl")

@app.route("/", methods = ["GET"])
def home():
    return{"message": "Sentiment API is working "}

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    if "text" not in data :
        return jsonify({"error": "No text field found"}), 400
    
    text = data["text"]
    X = vectorizer.transform([text])
    pred  = model.predict(X)[0]

    sentiment = "Positive" if pred == 1  else "negative"

    return jsonify({"sentiment": sentiment})

if __name__  == "__main__":
 app.run(debug=True)
