from flask import Flask, render_template, jsonify
import json

app = Flask(__name__)

# Sample data for visualization
pantograph_data = {
    "contact_points": [
        {"frame": 1, "x": 100, "y": 200, "z": 50},
        {"frame": 2, "x": 110, "y": 210, "z": 55},
        {"frame": 3, "x": 120, "y": 220, "z": 60}
    ],
    "trajectory": [
        {"frame": 1, "x": 100, "y": 200},
        {"frame": 2, "x": 110, "y": 210},
        {"frame": 3, "x": 120, "y": 220}
    ]
}

@app.route('/')
def index():
    return render_template('dashboard.html')

@app.route('/api/data')
def get_data():
    return jsonify(pantograph_data)

if __name__ == '__main__':
    app.run(debug=True)