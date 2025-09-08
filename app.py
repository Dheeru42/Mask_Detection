from flask import Flask,render_template,request, jsonify
import base64
from opencv import *
app = Flask(__name__)

@app.route("/",methods=['POST','GET'])
def start():
    return render_template('index.html')

@app.route("/detect")
def welcome():
    return render_template("detect.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.json["frame"]
        img_data = base64.b64decode(data.split(",")[1])
        np_arr = np.frombuffer(img_data, np.uint8)
        frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        results = prediction(frame)
        return jsonify({"results": results})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__=='__main__':
    app.run(host="0.0.0.0",port=5000,debug=True)