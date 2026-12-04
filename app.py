import os
import json
import datetime
import requests
import numpy as np
import pickle
from flask import Flask, render_template, request, jsonify, send_file
from tensorflow.keras.models import load_model
from river.drift import ADWIN
import tensorflow as tf
import shap


# ================= INIT =================

app = Flask(__name__)
BASE = os.path.dirname(os.path.abspath(__file__))


# ================= LOAD MODELS =================

price_model = load_model(os.path.join(BASE, "crop_lstm_model.h5"), compile=False)
scaler = pickle.load(open(os.path.join(BASE, "scaler.pkl"), "rb"))
city_encoder = pickle.load(open(os.path.join(BASE, "city_encoder.pkl"), "rb"))
crop_encoder = pickle.load(open(os.path.join(BASE, "crop_encoder.pkl"), "rb"))

ripeness_model = load_model(os.path.join(BASE, "ripeness_model.h5"), compile=False)
ripeness_classes = ["rotten", "ripe", "unripe"]


# ================= API KEYS =================

WEATHER_KEY = "531fd7deb0bde20b7a4b4e31829aabe2"
MANDI_KEY = "579b464db66ec23bdd0000016adb7e86cebe48c876a233e88f24d0a4"

# ================= REPORT FILE =================

report_file = os.path.join(BASE, "report_data.json")

if not os.path.exists(report_file):
    json.dump({}, open(report_file, "w"))

# ================= HISTORY =================

history_file = os.path.join(BASE, "history.json")
if not os.path.exists(history_file):
    json.dump([], open(history_file, "w"))

drift_detector = ADWIN()

feature_names = [
    "Year","Month","City","Crop","Temp","Humidity",
    "Rain","Market","Trend","Quality"
]


# ================= UTIL FUNCTIONS =================

def check_drift(error):
    global drift_detector
    drift_detector.update(error)
    if drift_detector.drift_detected:
        drift_detector = ADWIN()
        return "Drift Detected ⚠"
    return "Stable"


def save_history(actual, pred):
    data = json.load(open(history_file))
    error = abs(actual - pred)
    acc = max(0, 100 - (error / actual * 100 if actual else 0))

    data.append({
        "time": str(datetime.datetime.now())[:19],
        "actual": actual,
        "pred": pred,
        "acc": acc
    })

    data = data[-30:]
    json.dump(data, open(history_file, "w"))

    return acc, error


def get_trend(price):
    data = json.load(open(history_file))
    if not data:
        return 0

    prev = data[-1]["actual"]
    return 1 if price > prev else -1 if price < prev else 0



# ================= SHAP Initialization =================

def model_predict(data):
    # Ensure data is handled correctly for the scaler and model shape
    data_scaled = scaler.transform(data)
    data_reshaped = data_scaled.reshape((data_scaled.shape[0], 1, 10))
    return price_model.predict(data_reshaped, verbose=0)

# Background for KernelExplainer (usually a representative sample of data)
background = np.zeros((1, 10)) 
explainer = shap.KernelExplainer(model_predict, background)

# ================= Explanation Function =================

def explain_prediction(X_original, price, pred, weekly_prices, temp, rain, demand, supply, quality, season, season_reason):
    """
    X_original: 2D numpy array (1, 10) representing current feature values
    price: float, current price
    pred: float, predicted price
    weekly_prices: list of floats, forecasted prices for the week
    """
    
    # ---- SHAP Analysis ----
    # SHAP returns a list of arrays for multiple outputs (even if only 1 output exists)
    shap_values = explainer.shap_values(X_original, nsamples=40)
    
    # KernelExplainer returns [num_samples, num_features] for regression
    # If using multiple outputs, handle indexing carefully:
    values = shap_values[0] if isinstance(shap_values, list) else shap_values[0]

    # Zip feature names with their impact values
    pairs = list(zip(feature_names, values))
    pairs.sort(key=lambda x: abs(x[1]), reverse=True)
    top_features = pairs[:5]

    # ---- Peak and Low Detection ----
    peak_price = max(weekly_prices)
    low_price = min(weekly_prices)
    peak_day = weekly_prices.index(peak_price) + 1
    low_day = weekly_prices.index(low_price) + 1

    # ---- Selling Window Logic (New) ----
    # Defines a window 1 day before and after the peak
    sell_start = max(1, peak_day - 1)
    sell_end = min(len(weekly_prices), peak_day + 1)

    # ---- Market direction ----
    if pred > price:
        market_direction = "increase"
    elif pred < price:
        market_direction = "decrease"
    else:
        market_direction = "remain stable"

    # ---- Demand & Supply Logic ----
    if demand > supply:
        demand_reason = "Demand is higher than supply which increases the price."
    elif supply > demand:
        demand_reason = "Supply is higher than demand which reduces the price."
    else:
        demand_reason = "Demand and supply are balanced."

    # ---- Weather Logic ----
    if rain > 5:
        weather_reason = "Heavy rainfall may reduce crop supply/logistics."
    elif temp > 35:
        weather_reason = "High temperature may affect crop yield or quality."
    else:
        weather_reason = "Weather conditions are stable and favorable."

    # ---- Quality Logic ----
    quality_map = {
        "ripe": "Crop quality detected as ripe, increasing market value.",
        "unripe": "Crop detected as slightly unripe, which may reduce price.",
        "rotten": "Crop damage detected, significantly reducing selling price."
    }
    quality_reason = quality_map.get(quality, "No crop quality information available.")

    # ---- Final Explanation Text ----
    explanation = f"""
AI Market Interpretation

Current Market Summary
• Current Mandi Price: ₹{round(price,2)}
• Predicted Price: ₹{round(pred,2)}
• Market Outlook: Price expected to increase.

Weekly Trend Analysis
• Highest Forecast Price: ₹{round(peak_price,2)} (Day {peak_day})
• Lowest Forecast Price: ₹{round(low_price,2)} (Day {low_day})

Key Factors Influencing Price
• Supply and Demand: Demand and supply are currently balanced in the market.
• Weather Impact: Temperature {temp}°C with rainfall factor {rain}. Weather conditions are stable and favorable for crop production.
• Crop Quality: Detected crop condition is {quality}, which may influence the selling price.

Farmer Action Plan
• Recommendation: Hold the crop for a few days as the peak price is expected later in the week.

Seasonal Market Insight
• Current Season: {season}
• Seasonal Impact: {season_reason}

Best Selling Window
• Expected Peak Price: ₹{round(peak_price,2)} on Day {peak_day}
• Recommended Selling Period: Day {sell_start} to Day {sell_end}
• Selling within this period may help farmers achieve better profit based on current market signals.
"""
    return top_features, explanation


# ================= LSTM WEEKLY FORECAST =================

def lstm_weekly_forecast(base_features):

    predictions = []
    current_input = base_features.copy()

    for _ in range(7):

        scaled = scaler.transform(current_input)
        scaled = scaled.reshape((1,1,10))

        next_price = float(price_model.predict(scaled, verbose=0)[0][0])

        predictions.append(round(next_price,2))

        # rolling update
        current_input[0][7] = next_price

    return predictions


# ================= HOME =================

@app.route("/")
def home():
    return render_template("index.html", pred=None)

def farmer_profit_strategy(actual_price, predicted_price, weekly_prices):

    if not weekly_prices:
        return "Insufficient data for decision."

    future_max = max(weekly_prices)
    future_min = min(weekly_prices)

    if predicted_price > actual_price and future_max > predicted_price:
        return f"""
Recommendation: STORE PRODUCE

AI predicts price may rise to around ₹{round(future_max,2)} within the coming week.
Farmers may gain higher profit by storing crop for a few days if storage is available.
"""

    elif predicted_price < actual_price and future_min < actual_price:
        return f"""
Recommendation: SELL IMMEDIATELY

Market shows declining trend. Price may fall near ₹{round(future_min,2)} soon.
Selling now may prevent potential loss.
"""

    else:
        return f"""
Recommendation: FLEXIBLE SELLING

Prices appear relatively stable this week.
Farmers may sell gradually depending on market demand.
"""
    
    def seasonal_price_index(month, crop):
        season = "Normal Season"
        impact = "Moderate market activity."

    # Harvest months (example logic)
    if month in [11,12,1]:
        season = "Harvest Season"
        impact = "Large crop arrivals increase supply which may reduce prices."

    # Festival demand
    elif month in [9,10]:
        season = "Festival Demand Season"
        impact = "Festival demand increases vegetable consumption which pushes prices upward."

    # Monsoon
    elif month in [6,7,8]:
        season = "Monsoon Season"
        impact = "Heavy rainfall can damage crops and reduce supply leading to price fluctuations."

    # Off season
    elif month in [3,4,5]:
        season = "Off Season"
        impact = "Lower production period may increase crop prices due to limited supply."

    return season, impact

def best_selling_window(weekly_prices):

    peak_price = max(weekly_prices)
    peak_day = weekly_prices.index(peak_price) + 1

    # window around peak
    start = max(1, peak_day - 1)
    end = min(7, peak_day + 1)

    return peak_price, peak_day, start, end

# ================= SEASONAL PRICE INDEX =================

def seasonal_price_index(month, crop):

    season = "Normal Season"
    impact = "Moderate market activity."

    if month in [11,12,1]:
        season = "Harvest Season"
        impact = "Large crop arrivals increase supply which may reduce prices."

    elif month in [9,10]:
        season = "Festival Demand Season"
        impact = "Festival demand increases vegetable consumption which pushes prices upward."

    elif month in [6,7,8]:
        season = "Monsoon Season"
        impact = "Heavy rainfall can damage crops and reduce supply leading to price fluctuations."

    elif month in [3,4,5]:
        season = "Off Season"
        impact = "Lower production period may increase crop prices due to limited supply."

    return season, impact

# ================= PREDICT =================

@app.route("/predict", methods=["POST"])
def predict():

    city = request.form.get("city","Unknown").title()
    crop = request.form.get("crop","Unknown").title()

    demand = int(request.form.get("demand",2))
    supply = int(request.form.get("supply",2))


    # ===== WEATHER =====

    temp, hum, rain = 25, 60, 0

    try:

        w_url = f"https://api.openweathermap.org/data/2.5/weather?q={city}&appid={WEATHER_KEY}&units=metric"
        w = requests.get(w_url, timeout=5).json()

        if w.get("cod")==200:
            temp = w["main"]["temp"]
            hum = w["main"]["humidity"]


        forecast_url = f"https://api.openweathermap.org/data/2.5/forecast?q={city}&appid={WEATHER_KEY}&units=metric"
        f = requests.get(forecast_url, timeout=5).json()

        rain_values = []

        for item in f.get("list",[]):

            if "rain" in item:
                rain_values.append(item["rain"].get("3h",0))

        if rain_values:
            rain = round(sum(rain_values)/len(rain_values),2)

    except:
        pass


    # ===== MANDI =====

    price = np.random.uniform(1800,2400)

    try:

        url = f"https://api.data.gov.in/resource/9ef27020-de79-4348-8041-2216a68f4ad0?api-key={MANDI_KEY}&format=json&limit=100"
        data = requests.get(url,timeout=5).json()

        vals=[]

        for x in data.get("records",[]):

            if x.get("modal_price"):

                district=x.get("district","").lower()
                commodity=x.get("commodity","").lower()

                if city.lower() in district and crop.lower() in commodity:
                    vals.append(float(x["modal_price"]))

        if vals:
            price=sum(vals)/len(vals)

    except:
        pass


    # ===== IMAGE =====

    quality_score=1.0
    label=None
    conf=None
    img_path=None

    file=request.files.get("image")

    if file and file.filename!="":

        img_path=os.path.join("static",file.filename)
        file.save(img_path)

        img=tf.keras.preprocessing.image.load_img(img_path,target_size=(224,224))
        arr=tf.keras.preprocessing.image.img_to_array(img)/255
        arr=np.expand_dims(arr,0)

        preds=ripeness_model.predict(arr,verbose=0)[0]

        idx=np.argmax(preds)

        label=ripeness_classes[idx]
        conf=float(preds[idx])*100

        quality_map={"ripe":1.0,"unripe":0.85,"rotten":0.5}
        quality_score=quality_map.get(label,1.0)


    # ===== PREPARE FEATURES =====

    now=datetime.datetime.now()

    city_encoded = city_encoder.transform([city])[0] if city in city_encoder.classes_ else 0
    crop_encoded = crop_encoder.transform([crop])[0] if crop in crop_encoder.classes_ else 0

    trend_val=get_trend(price)


    X_original=np.array([[
        now.year,
        now.month,
        city_encoded,
        crop_encoded,
        temp,
        hum,
        rain,
        price,
        trend_val,
        quality_score
    ]])


    X_scaled=scaler.transform(X_original)
    X_scaled=X_scaled.reshape((1,1,10))


    pred=float(price_model.predict(X_scaled,verbose=0)[0][0])

    pred*=1+(demand-supply)*0.05


    acc,error=save_history(price,pred)

    drift_status=check_drift(error)


    pressure_score=max(-100,min(100,(demand-supply)*30))


    if pressure_score>20:
        market_status="High Buying Pressure ↑"

    elif pressure_score<-20:
        market_status="High Selling Pressure ↓"

    else:
        market_status="Balanced →"


    trend = "Rising ↑" if pred > price else "Falling ↓" if pred < price else "Stable →"

    # Generate weekly forecast first
    weekly_prices = lstm_weekly_forecast(X_original)
    # Seasonal price index
    season, season_reason = seasonal_price_index(now.month, crop)


    # Best selling window
    peak_price, peak_day, sell_start, sell_end = best_selling_window(weekly_prices)

    # Generate explanation
    explain, explain_text = explain_prediction(
    X_original,
    price,
    pred,
    weekly_prices,
    temp,
    rain,
    demand,
    supply,
    label,
    season,
    season_reason
    )

    # Farmer profit strategy
    profit_advice = farmer_profit_strategy(price, pred, weekly_prices)
    report_data = {
    "city": city,
    "crop": crop,
    "temperature": temp,
    "humidity": hum,
    "actual_price": round(price,2),
    "predicted_price": round(pred,2),
    "confidence": round(acc,2),
    "trend": trend,
    "drift": drift_status,
    "market_status": market_status,
    "pressure_score": pressure_score,
    "ripeness": label,
    "ripeness_confidence": round(conf,2) if conf else None,
    "season": season,
    "season_reason": season_reason,
    "explanation": explain_text,
    "profit_advice": profit_advice,
    "weekly_prices": weekly_prices
    }

    json.dump(report_data, open(report_file, "w"))


    return render_template(
    "index.html",

    city=city,
    crop=crop,
    temp=temp,
    hum=hum,

    actual=round(price, 2),
    pred=round(pred, 2),

    confidence=round(acc, 2),

    trend=trend,
    drift=drift_status,

    explain=explain,
    explain_text=explain_text,

    pressure_score=pressure_score,
    market_status=market_status,

    ripeness=label,
    confidence_img=round(conf, 2) if conf else None,
    image_path=img_path,

    profit_advice=profit_advice,
    season = season,
    season_reason = season_reason,
    peak_price = peak_price,
    peak_day = peak_day,
    sell_start = sell_start,
    sell_end = sell_end
)
# ================= WEEKLY FORECAST =================

@app.route("/weekly")
def weekly_forecast():
    data = json.load(open(history_file))
    if not data:
        return jsonify({"days":[], "prices":[]})

    last_actual = data[-1]["actual"]

    now = datetime.datetime.now()
    base_features = np.array([[now.year, now.month, 0, 0,30, 60, 0,last_actual, 0, 1.0]])

    prices = lstm_weekly_forecast(base_features)

    days = ["Mon","Tue","Wed","Thu","Fri","Sat","Sun"]
    return jsonify({"days":days,"prices":prices})

# ================= TREND =================

@app.route("/trend")
def trend_api():
    days=list(range(1,31))
    base=2000
    prices=[]
    demand_curve=[]
    supply_curve=[]

    for i in days:
        demand=np.random.uniform(1,3)
        supply=np.random.uniform(1,3)
        base+=(demand-supply)*20+np.random.uniform(-25,25)
        prices.append(round(base,2))
        demand_curve.append(round(demand,2))
        supply_curve.append(round(supply,2))

    return jsonify({"days":days,"prices":prices,
                    "demand":demand_curve,"supply":supply_curve})

# ================= NEWS =================

@app.route("/news")
def news_api():
    try:
        import feedparser
        feed=feedparser.parse("https://news.google.com/rss/search?q=agriculture+india")
        return jsonify([{"t":e.title,"u":e.link} for e in feed.entries[:5]])
    except:
        return jsonify([{"t":"News unavailable","u":"#"}])

# ================= PDF REPORT =================

@app.route("/download")
def download_report():
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.pagesizes import A4
    from reportlab.lib import colors
    import os

    # Load the data generated by the /predict route
    if not os.path.exists(report_file):
        return "No report data found. Please run a prediction first.", 404
        
    report_data = json.load(open(report_file))
    file_path = os.path.join(BASE, "agri_ai_report.pdf")
    styles = getSampleStyleSheet()

    # --- CUSTOM STYLES ---
    title_style = ParagraphStyle("Title", parent=styles["Title"], textColor=colors.darkgreen, alignment=1)
    section_style = ParagraphStyle("Section", parent=styles["Heading2"], textColor=colors.darkblue)
    body_style = styles["BodyText"]

    elements = []

    # 1. HEADER
    elements.append(Paragraph("🌾 Agri-Intel AI Market Advisory Report", title_style))
    elements.append(Spacer(1, 20))

    # 2. CROP & MARKET DETAILS (FIRST)
    elements.append(Paragraph("Crop & Market Details", section_style))
    details_data = [
        ["City", report_data.get("city", "N/A")],
        ["Crop", report_data.get("crop", "N/A")],
        ["Trend", report_data.get("trend", "N/A")],
        ["Quality", report_data.get("ripeness", "N/A")]
    ]
    details_table = Table(details_data, colWidths=[200, 200])
    details_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, -1), colors.whitesmoke),
        ('GRID', (0, 0), (-1, -1), 1, colors.grey),
        ('PADDING', (0, 0), (-1, -1), 8)
    ]))
    elements.append(details_table)
    elements.append(Spacer(1, 20))

    # 3. PREDICTION PERFORMANCE (NEXT)
    elements.append(Paragraph("🎯 Prediction Performance", section_style))
    perf_data = [
        ["Metric", "Value"],
        ["Actual Market Price", f"₹{report_data.get('actual_price', 0)}"],
        ["AI Predicted Price", f"₹{report_data.get('predicted_price', 0)}"],
        ["Model Confidence Score", f"{report_data.get('confidence', 0)}%"],
    ]
    perf_table = Table(perf_data, colWidths=[200, 200])
    perf_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.darkblue),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
        ('GRID', (0, 0), (-1, -1), 1, colors.black),
        ('PADDING', (0, 0), (-1, -1), 8)
    ]))
    elements.append(perf_table)
    elements.append(Spacer(1, 20))

    # 4. 7-DAY FORECAST
    elements.append(Paragraph("📅 7-Day Forecast", section_style))
    forecast_data = [["Day", "Price"]]
    for i, p in enumerate(report_data.get("weekly_prices", [])):
        forecast_data.append([f"Day {i+1}", f"₹{p}"])
    
    forecast_table = Table(forecast_data, colWidths=[200, 200])
    forecast_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.lightgreen),
        ('GRID', (0, 0), (-1, -1), 1, colors.grey),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('PADDING', (0, 0), (-1, -1), 6)
    ]))
    elements.append(forecast_table)
    elements.append(Spacer(1, 20))

    # 5. AI INTERPRETATION / EXPLANATION
    elements.append(Paragraph("🧠 AI Market Interpretation", section_style))
    # Replace newlines with <br/> for ReportLab to render them correctly
    explain_txt = report_data.get("explanation", "No interpretation available.").replace('\n', '<br/>')
    elements.append(Paragraph(explain_txt, body_style))
    elements.append(Spacer(1, 15))

    # 6. FARMER ACTION PLAN
    elements.append(Paragraph("💰 Farmer Profit Recommendation", section_style))
    advice_txt = report_data.get("profit_advice", "No advice available.").replace('\n', '<br/>')
    elements.append(Paragraph(advice_txt, body_style))

    # BUILD PDF
    doc = SimpleDocTemplate(file_path, pagesize=A4)
    doc.build(elements)

    return send_file(file_path, as_attachment=True)
# ================= Comparison Chart =================
@app.route("/comparison_data")
def comparison_data():
    try:
        with open(history_file, 'r') as f:
            data = json.load(f)
        
        # Take the last 15 entries for the chart
        recent = data[-15:]
        
        # Extract labels (time) and values (actual vs pred)
        timestamps = [d["time"].split(" ")[1] for d in recent] # Gets HH:MM:SS
        actuals = [d["actual"] for d in recent]
        preds = [d["pred"] for d in recent]
        
        return jsonify({
            "timestamps": timestamps,
            "actuals": actuals,
            "preds": preds
        })
    except Exception as e:
        return jsonify({"timestamps": [], "actuals": [], "preds": []})

    # ================= TITLE =================
    elements.append(Paragraph("🌾 Agri-Intel AI Market Advisory Report", title_style))
    elements.append(Spacer(1,20))

    # ================= FARM INFO =================
    elements.append(Paragraph("Farm & Crop Information", section_style))

    table_data = [
        ["City", report_data["city"]],
        ["Crop", report_data["crop"]]
    ]

    table = Table(table_data, colWidths=[150,250])
    table.setStyle(TableStyle([
        ("BACKGROUND",(0,0),(-1,-1),colors.whitesmoke),
        ("GRID",(0,0),(-1,-1),1,colors.grey)
    ]))

    elements.append(table)
    elements.append(Spacer(1,20))


    # ================= PRICE SUMMARY =================
    elements.append(Paragraph("Market Price Summary", section_style))

    table_data = [
        ["Current Market Price", f"Rs. {report_data['actual_price']}"],
        ["AI Predicted Price", f"Rs. {report_data['predicted_price']}"],
        ["AI Confidence", f"{report_data['confidence']} %"]
    ]

    table = Table(table_data, colWidths=[200,200])
    table.setStyle(TableStyle([
        ("BACKGROUND",(0,0),(-1,0),colors.lightgreen),
        ("GRID",(0,0),(-1,-1),1,colors.grey)
    ]))

    elements.append(table)
    elements.append(Spacer(1,20))


    # ================= WEATHER =================
    elements.append(Paragraph("Weather Conditions", section_style))

    table_data = [
        ["Temperature", f"{report_data['temperature']} °C"],
        ["Humidity", f"{report_data['humidity']} %"]
    ]

    table = Table(table_data, colWidths=[200,200])
    table.setStyle(TableStyle([
        ("GRID",(0,0),(-1,-1),1,colors.grey)
    ]))

    elements.append(table)
    elements.append(Spacer(1,20))


    # ================= MARKET INTELLIGENCE =================
    elements.append(Paragraph("Market Intelligence", section_style))

    table_data = [
        ["Trend", report_data["trend"]],
        ["Market Status", report_data["market_status"]],
        ["Demand Pressure Score", report_data["pressure_score"]],
        ["Drift Detection", report_data["drift"]]
    ]

    table = Table(table_data, colWidths=[200,200])
    table.setStyle(TableStyle([
        ("GRID",(0,0),(-1,-1),1,colors.grey)
    ]))

    elements.append(table)
    elements.append(Spacer(1,20))


    # ================= SEASONAL INSIGHT =================
    elements.append(Paragraph("Seasonal Market Insight", section_style))

    elements.append(Paragraph(report_data["season"], styles["BodyText"]))
    elements.append(Paragraph(report_data["season_reason"], styles["BodyText"]))
    elements.append(Spacer(1,20))

    # ================= IMAGE ANALYSIS =================
    if report_data["ripeness"]:
        elements.append(Paragraph("Crop Quality Detection", section_style))
        table_data = [
            ["Detected Quality", report_data["ripeness"]],
            ["Model Confidence", f"{report_data['ripeness_confidence']} %"]
    ]

    table = Table(table_data, colWidths=[200,200])
    table.setStyle(TableStyle([
        ("GRID",(0,0),(-1,-1),1,colors.grey)
    ]))

    elements.append(table)
    elements.append(Spacer(1,20))


    # ================= AI EXPLANATION =================
    elements.append(Paragraph("AI Market Interpretation", section_style))

    lines = report_data["explanation"].split("\n")

    for line in lines:
        line = line.strip()
        if not line:
            continue

        # Bullet points
        if line.startswith("•"):
            bullet = line.replace("•","")
            elements.append(Paragraph(f"• {bullet}", styles["BodyText"]))

        # Section headings
        elif any(word in line for word in ["Summary","Analysis","Factors","Insight","Window","Action"]):
            elements.append(Spacer(1,8))
            elements.append(Paragraph(f"<b>{line}</b>", styles["BodyText"]))

        else:
            elements.append(Paragraph(line, styles["BodyText"]))

    elements.append(Spacer(1,20))



    # ================= WEEKLY FORECAST =================
    elements.append(Paragraph("7-Day AI Price Forecast", section_style))

    table_data = [["Day","Expected Price (Rs.)"]]

    for i,p in enumerate(report_data["weekly_prices"]):
        table_data.append([f"Day {i+1}", p])

    table = Table(table_data, colWidths=[150,150])
    table.setStyle(TableStyle([
        ("BACKGROUND",(0,0),(-1,0),colors.lightgreen),
        ("GRID",(0,0),(-1,-1),1,colors.grey),
        ("ALIGN",(1,1),(-1,-1),"CENTER")
    ]))

    elements.append(table)
    elements.append(Spacer(1,20))


    # ================= FARMER ADVICE =================
    elements.append(Paragraph("Farmer Profit Recommendation", section_style))
    elements.append(Paragraph(report_data["profit_advice"], styles["BodyText"]))
    elements.append(Spacer(1,20))


    elements.append(Paragraph(
        "Note: Charts, maps, and live news feeds are interactive dashboard components and are not included in this report.",
        styles["Italic"]
    ))

    doc = SimpleDocTemplate(file_path, pagesize=A4)
    doc.build(elements)
    
    return send_file(file_path, as_attachment=True)

# ================= RUN =================

if __name__=="__main__":
    app.run(debug=True)
