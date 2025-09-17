# app/streamlit_app.py
import os, sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st
from model.predict import predict_food_probabilities, build_daily_plan
from data.food_db import FOOD_DB

st.set_page_config(page_title="Ayurvedic Diet Planner", layout="centered")

st.title("🌿 Personalized Ayurvedic Diet Generator")
st.markdown(
    "Enter patient details (age, BMI or height+weight, prakriti/vikriti) — "
    "the model will predict food suitability and assemble a daily diet plan."
)

with st.form("patient_form"):
    # Age & Gender
    age = st.number_input("Age", min_value=5, max_value=100, value=30)
    gender = st.selectbox("Gender", ["Female", "Male"])
    gender_code = 0 if gender == "Female" else 1

    # Weight and Height (optional)
    col1, col2 = st.columns(2)
    with col1:
        weight = st.number_input(
            "Weight (kg) — optional",
            min_value=0.0,  # allow 0 for optional
            max_value=250.0,
            step=0.1,
            value=0.0
        )
    with col2:
        height = st.number_input(
            "Height (cm) — optional",
            min_value=0.0,  # allow 0 for optional
            max_value=220.0,
            step=0.1,
            value=0.0
        )

    # BMI (optional if weight+height not provided)
    bmi_input = st.number_input(
        "BMI (if you don't provide weight+height)",
        min_value=0.0,
        max_value=50.0,
        step=0.1,
        value=0.0
    )

    # Vegetarian and Activity
    vegetarian = st.checkbox("Vegetarian", value=True)
    activity = st.selectbox("Activity Level", ["Low", "Moderate", "High"])
    act_code = {"Low": 1, "Moderate": 2, "High": 3}[activity]

    # Prakriti sliders
    st.markdown("### Prakriti (constitution) — set 0..10 for each")
    pr_v = st.slider("Prakriti: Vata", 0, 10, 3)
    pr_p = st.slider("Prakriti: Pitta", 0, 10, 3)
    pr_k = st.slider("Prakriti: Kapha", 0, 10, 3)

    # Vikriti sliders
    st.markdown("### Vikriti (current imbalance) — set 0..10 for each")
    vik_v = st.slider("Vikriti: Vata", 0, 10, 2)
    vik_p = st.slider("Vikriti: Pitta", 0, 10, 2)
    vik_k = st.slider("Vikriti: Kapha", 0, 10, 2)

    # Target calories (optional)
    cal_target = st.number_input(
        "Target daily calories (optional, leave 0 to auto-estimate)",
        min_value=0,
        max_value=8000,
        value=0
    )

    submitted = st.form_submit_button("Generate Diet Plan")

if submitted:
    # Build patient dict
    patient = {
        "age": int(age),
        "gender": int(gender_code),
        "vegetarian": 1 if vegetarian else 0,
        "activity_level": act_code,
        "pr_vata": int(pr_v), "pr_pitta": int(pr_p), "pr_kapha": int(pr_k),
        "vik_vata": int(vik_v), "vik_pitta": int(vik_p), "vik_kapha": int(vik_k),
    }

    # Compute BMI if weight+height provided
    if weight > 0 and height > 0:
        patient["weight_kg"] = float(weight)
        patient["height_cm"] = float(height)
        if bmi_input <= 0:
            patient["bmi"] = round(weight / ((height / 100.0) ** 2), 1)
    elif bmi_input > 0:
        patient["bmi"] = float(bmi_input)

    # Add target calories if provided
    if cal_target > 0:
        patient["calorie_target"] = int(cal_target)

    st.info("Running model and planner... (all calculations happen locally)")

    # 1) Show top recommended foods
    preds = predict_food_probabilities(patient, top_k=30)
    st.subheader("Top recommended foods (probability they suit you)")
    for food, p in preds[:10]:
        st.write(
            f"- **{food['name']}** — {p:.2f}  •  "
            f"ayurvedic effects: {food.get('ayurvedic', {}).get('effects', {})}"
        )

    # 2) Build daily plan
    plan_bundle = build_daily_plan(patient, top_k_candidates=30, calorie_tolerance=0.10)
    st.subheader("Suggested Daily Diet Plan")
    st.write(f"Estimated daily target calories: **{plan_bundle['patient_calorie_target']} kcal**")
    st.write("Totals (sum of chosen servings):")
    st.write(plan_bundle["totals"])

    for slot, item in plan_bundle["plan"].items():
        st.markdown(f"**{slot.replace('_',' ').title()}**")
        st.write(f"- {item['name']} — {item['calories']} kcal (serving {item['serving_g']} g)")

    st.subheader("Why these foods?")
    for r in plan_bundle["reasons"]:
        st.write("-", r)

    st.success(
        "Plan generated — this suggests foods and portions; "
        "clinician judgement + patient preference must be applied."
    )
