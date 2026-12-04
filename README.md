# 🌾 Crop Price Prediction and Agricultural Decision Support System

An AI-powered web application designed to support farmers and agricultural stakeholders through crop price forecasting, market insights, weather information, and crop quality analysis.

The application integrates machine learning, deep learning, explainable AI, and real-time data sources through a Flask-based web interface.

## 🚀 Project Overview

Agricultural market prices are influenced by several factors, including seasonal variations, weather conditions, market trends, crop quality, and demand and supply.

This project aims to address these challenges by providing data-driven crop price predictions and supporting information through an interactive web application.

The system combines time-series forecasting, machine-learning techniques, explainable AI, and external data sources to generate useful agricultural insights.

## ✨ Key Features

### 1. Crop Price Prediction
- Predicts crop prices using machine-learning and deep-learning models.
- Uses historical agricultural and market-related features.
- Considers factors such as year, month, city, crop, temperature, humidity, rainfall, market, trend, and quality.

### 2. Seven-Day Price Forecasting
- Generates a seven-day crop price forecast using an LSTM-based model.
- Supports analysis of expected price movements.
- Helps users explore potential short-term market trends.

### 3. Weather-Based Insights
- Integrates weather information through the OpenWeatherMap API.
- Retrieves relevant weather parameters such as temperature, humidity, and rainfall.
- Uses weather-related information as part of the agricultural prediction workflow.

### 4. Market Price Information
- Integrates agricultural market information through the data.gov.in API.
- Supports market-price lookup and comparison.
- Provides additional context for understanding market trends.

### 5. Crop Quality Classification
- Uses an image-based deep-learning model to classify crop quality.
- Supports three classes:
  - Rotten
  - Ripe
  - Unripe

### 6. Explainable AI
- Uses SHAP (SHapley Additive exPlanations) to interpret model predictions.
- Helps identify influential input features.
- Improves the interpretability of prediction results.

### 7. Concept Drift Monitoring
- Integrates the ADWIN drift-detection algorithm from the River library.
- Supports monitoring changes in incoming data patterns.
- Provides a foundation for identifying potential changes in prediction behaviour.

### 8. Additional Decision-Support Features
- Seasonal price insights.
- Demand and supply analysis.
- Farmer-oriented strategy suggestions.
- Historical prediction records.
- PDF report generation.
- Market comparison and agricultural news information.

## 🧠 Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Backend | Flask |
| Machine Learning | Scikit-learn |
| Deep Learning | TensorFlow / Keras |
| Time-Series Forecasting | LSTM |
| Explainable AI | SHAP |
| Concept Drift Detection | River (ADWIN) |
| Numerical Processing | NumPy, Pandas |
| External Data | OpenWeatherMap API, data.gov.in API |
| PDF Generation | ReportLab |
| Image Processing | Pillow |
| Frontend | HTML, CSS, JavaScript |

## 📂 Project Structure

```text
Crop-Price-Prediction/
│
├── app.py
├── train_model.py
├── requirements.txt
├── README.md
│
├── crop_dataset.csv
│
├── crop_lstm_model.h5
├── ripeness_model.h5
├── scaler.pkl
├── city_encoder.pkl
├── crop_encoder.pkl
│
├── templates/
│   └── index.html
│
├── static/
│   ├── css/
│   ├── js/
│   └── images/
│
└── .gitignore
```

*The structure above is illustrative. Include only the files and folders that are actually present in your project.*

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR-USERNAME/YOUR-REPOSITORY.git
```

### 2. Navigate to the Project Folder

```bash
cd YOUR-REPOSITORY
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Configure API Keys

The application uses external APIs for weather and agricultural market information.

Configure your API credentials securely using environment variables. Do not hardcode API keys in the source code or upload them to GitHub.

For example, use environment variables such as:

```text
OPENWEATHER_API_KEY=your_api_key
DATA_GOV_API_KEY=your_api_key
```

Make sure `app.py` is configured to read the corresponding environment variables.

### 6. Run the Application

```bash
python app.py
```

Open your browser and visit:

```text
http://127.0.0.1:5000/
```

## 📊 Model and Prediction Workflow

The application follows a workflow that combines historical agricultural data, environmental information, and trained prediction models.

1. Collect relevant crop and market information.
2. Preprocess input features using the saved preprocessing objects.
3. Generate crop price predictions using the trained forecasting model.
4. Produce short-term forecasts using the LSTM model.
5. Interpret prediction factors using SHAP.
6. Monitor potential data distribution changes using ADWIN.
7. Present prediction results and supporting insights through the Flask interface.

## 🔐 Security Considerations

- Keep API keys and credentials private.
- Store sensitive configuration in environment variables.
- Add `.env` and virtual-environment folders to `.gitignore`.
- Do not upload private credentials, personal information, or unnecessary large datasets.

## ⚠️ Limitations

- Prediction quality depends on the quality, completeness, and representativeness of the available data.
- Forecasts are estimates and do not guarantee future market prices.
- External API availability and data coverage may affect some application
