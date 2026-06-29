import os
import json
from flask import Flask, render_template, request, jsonify
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

app = Flask(__name__, template_folder='../templates')

groq_api_key = os.environ.get("GROQ_API_KEY")
client = Groq(api_key=groq_api_key) if groq_api_key else None

@app.route('/')
def home():
    """Serves the earthy global sustainability dashboard interface."""
    return render_template('index.html')

@app.route('/api/timelapse', methods=['POST'])
def handle_timelapse():
    """Evaluates context compatibility and yields AI baseline forecasts."""
    if not client:
        return jsonify({"output": "Configuration Error: GROQ_API_KEY missing from server environment."}), 500

    data = request.get_json() or {}
    location = data.get('location', 'Global Core')
    feature = data.get('feature', 'glaciers')
    target_year = data.get('year', '2040')
    pathway = data.get('pathway', 'business_as_usual')

    # Validation Guard
    validation_system_prompt = (
        "You are a strict biophysical geography validation matrix. "
        "Analyze if a requested environmental indicator makes geographic sense for the location. "
        "Respond strictly in valid JSON format matching this schema:\n"
        "{\n"
        "  \"context_mismatch\": true or false,\n"
        "  \"mismatch_message\": \"Explanation if true, otherwise empty.\",\n"
        "  \"resolved_feature\": \"The selected feature string, OR an alternative out of: ['glaciers', 'forests', 'ocean_levels', 'wildfires', 'desertification']\"\n"
        "}"
    )
    
    try:
        val_completion = client.chat.completions.create(
            messages=[
                {"role": "system", "content": validation_system_prompt},
                {"role": "user", "content": f"Evaluate location: '{location}' against indicator: '{feature}'."}
            ],
            model="llama-3.3-70b-versatile",
            response_format={"type": "json_object"}
        )
        parsed_val = json.loads(val_completion.choices[0].message.content)
        context_mismatch = parsed_val.get("context_mismatch", False)
        mismatch_message = parsed_val.get("mismatch_message", "")
        resolved_feature = parsed_val.get("resolved_feature", feature)
    except Exception:
        context_mismatch = False
        mismatch_message = ""
        resolved_feature = feature

    # Timeline Generation
    system_prompt = (
        "You are an environmental risk simulator engine tracking climate trends. "
        "Provide professional, data-driven ecosystem tracking text limited to exactly 3 concise sentences."
    )
    user_prompt = (
        f"Generate a long-range summary for '{location}'. "
        f"Track indicator: {resolved_feature.upper()} by the year {target_year} "
        f"under the policy pathway: {pathway.replace('_', ' ').upper()}."
    )

    try:
        completion = client.chat.completions.create(
            messages=[{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}],
            model="llama-3.3-70b-versatile"
        )
        return jsonify({
            "context_mismatch": context_mismatch,
            "mismatch_message": mismatch_message,
            "resolved_feature": resolved_feature,
            "output": completion.choices[0].message.content
        })
    except Exception as e:
        return jsonify({"output": f"Simulation Pipeline Error: {str(e)}"}), 500

@app.route('/api/personalized_report', methods=['POST'])
def handle_personalized_report():
    """Generates localized personalized climate risk paragraph for a city/zip code."""
    if not client:
        return jsonify({"output": "Configuration Error: GROQ_API_KEY missing from server environment."}), 500

    data = request.get_json() or {}
    region = data.get('region', '')
    location = data.get('location', 'Global Core')
    feature = data.get('feature', 'glaciers')
    target_year = data.get('year', '2040')
    pathway = data.get('pathway', 'business_as_usual')

    if not region:
        return jsonify({"output": "Error: City or zip code is required."}), 400

    system_prompt = (
        "You are a localized climate impact specialist. "
        "Generate a highly tailored, engaging personal impact statement for a user living in the specified city or zip code, "
        "connecting the macro simulation results to their specific local region. "
        "Provide exactly one punchy, impactful paragraph. "
        "Include concrete simulated numbers (e.g., 'your region could see X°F warmer summers and Y% less forest cover by 2050') matching the climate scenario context."
    )
    
    user_prompt = (
        f"The user resides in: '{region}'.\n"
        f"Macro Simulation Results Context:\n"
        f"- Location Analyzed: {location}\n"
        f"- Environmental Indicator: {feature.upper()}\n"
        f"- Target Milestone Year: {target_year}\n"
        f"- Pathway Selected: {pathway.replace('_', ' ').upper()}\n\n"
        f"Synthesize an insightful personalized paragraph explaining how these trends affect their local area by 2050 or the milestone year."
    )

    try:
        completion = client.chat.completions.create(
            messages=[{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}],
            model="llama-3.3-70b-versatile"
        )
        return jsonify({"output": completion.choices[0].message.content})
    except Exception as e:
        return jsonify({"output": f"Personalized Report Generation Error: {str(e)}"}), 500

@app.route('/api/whatif', methods=['POST'])
def handle_whatif():
    """Simulates radical biosphere shock adjustments using the slider metrics."""
    if not client:
        return jsonify({"output": "Configuration Error: GROQ_API_KEY missing from server environment."}), 500

    data = request.get_json() or {}
    location = data.get('location', 'Global Core')
    feature = data.get('feature', 'forests')
    anomaly_value = int(data.get('anomaly_value', 0))

    # Convert numeric slider variance into concrete environmental context for the AI model
    direction = "hyper-accelerated increase/surge" if anomaly_value >= 0 else "catastrophic decline/reduction"
    magnitude = abs(anomaly_value)

    system_prompt = (
        "You are an expert climate anomaly simulator tracking critical tipping points. "
        "Analyze the magnitude of this ecological shock variation and predict local environmental impacts. "
        "Keep your output intensely precise, scientific, and limited to exactly 3 concise sentences."
    )
    
    user_prompt = (
        f"Calculate alternative simulation timeline for region: '{location}'.\n"
        f"Target Vector: {feature.upper()}\n"
        f"Hypothetical Shock Parameters: A sudden {magnitude}% {direction} forcing event."
    )

    try:
        completion = client.chat.completions.create(
            messages=[{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}],
            model="llama-3.3-70b-versatile"
        )
        return jsonify({"output": completion.choices[0].message.content})
    except Exception as e:
        return jsonify({"output": f"Alternative Timeline Error: {str(e)}"}), 500

@app.route('/api/advisor', methods=['POST'])
def handle_advisor():
    """Outputs targeted ecological recovery roadmaps."""
    if not client:
        return jsonify({"output": "Configuration Error: GROQ_API_KEY missing from server environment."}), 500

    crisis = (request.get_json() or {}).get('crisis', 'deforestation')
    
    system_prompt = "You are a master ecosystem strategy director. Formulate architectural mitigation metrics in 3 bullet points or fewer."
    try:
        completion = client.chat.completions.create(
            messages=[{"role": "system", "content": system_prompt}, {"role": "user", "content": f"Provide target goals for {crisis}."}],
            model="llama-3.3-70b-versatile"
        )
        return jsonify({"output": completion.choices[0].message.content})
    except Exception as e:
        return jsonify({"output": f"Advisor Pipeline Error: {str(e)}"}), 500

if __name__ == '__main__':
    app.run(debug=True, port=8080)