# model/predict.py
import os, sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pickle
import numpy as np
from data.food_db import FOOD_DB
from model.train_model import encode_features  # reuse encoding logic

MODEL_PATH = "model/model.pkl"

with open(MODEL_PATH, "rb") as f:
    bundle = pickle.load(f)
model = bundle["model"]
scaler = bundle["scaler"]

def predict_food_probabilities(patient, top_k=None):
    """
    patient: dict with fields:
      age, gender(0/1), bmi (or weight/height), vegetarian(0/1), activity_level (1-3),
      pr_vata/pr_pitta/pr_kapha, vik_vata/vik_pitta/vik_kapha
    returns: list of (food_dict, prob) sorted by prob desc
    """
    rows = []
    for food in FOOD_DB:
        fv = encode_features(patient, food)
        fv_s = scaler.transform(fv.reshape(1,-1))
        prob = model.predict_proba(fv_s)[0][1]
        rows.append((food, float(prob)))
    rows = sorted(rows, key=lambda x: x[1], reverse=True)
    if top_k:
        return rows[:top_k]
    return rows

def estimate_calorie_target(patient):
    """Estimate daily calorie target if not provided"""
    if "calorie_target" in patient and patient["calorie_target"]:
        return patient["calorie_target"]
    w = patient.get("weight_kg")
    h = patient.get("height_cm")
    sex = patient.get("gender", 0)
    age = patient.get("age", 30)
    if w and h:
        if sex == 1:
            bmr = 10*w + 6.25*h - 5*age + 5
        else:
            bmr = 10*w + 6.25*h - 5*age - 161
    else:
        bmi = patient.get("bmi", 23.0)
        if not h:
            h = 165 if sex==0 else 170
        w = bmi * (h/100.0)**2
        if sex == 1:
            bmr = 10*w + 6.25*h - 5*age + 5
        else:
            bmr = 10*w + 6.25*h - 5*age - 161
    act = patient.get("activity_level", 2)
    mul = {1:1.2, 2:1.4, 3:1.6}.get(act, 1.4)
    return int(bmr * mul)

def build_daily_plan(patient, top_k_candidates=30, calorie_tolerance=0.10):
    """Build a daily Ayurvedic diet plan"""
    preds = predict_food_probabilities(patient, top_k=top_k_candidates)
    candidates = [food for food, p in preds]

    slots = ["breakfast", "mid_morning_snack", "lunch", "evening_snack", "dinner"]

    # Slot calorie allocation
    calorie_target = estimate_calorie_target(patient)
    slot_calories = {
        "breakfast": int(calorie_target * 0.2),
        "mid_morning_snack": int(calorie_target * 0.1),
        "lunch": int(calorie_target * 0.3),
        "evening_snack": int(calorie_target * 0.1),
        "dinner": int(calorie_target * 0.3),
    }

    plan = {}
    totals = {"calories": 0}
    reasons = []
    selected_foods = set()

    # Filter candidates per slot (if meal_type info exists in FOOD_DB)
    candidates_per_slot = {
        s: [f for f in candidates if s in f.get("meal_type", [s])] or candidates[:10]
        for s in slots
    }

    # Try using ILP if pulp is installed
    try:
        import pulp
        prob = pulp.LpProblem('diet_plan', pulp.LpMaximize)
        x = {}
        for s in slots:
            lst = candidates_per_slot[s]
            for j, food in enumerate(lst):
                x[(s,j)] = pulp.LpVariable(f"x_{s}_{j}", cat='Binary')
            prob += pulp.lpSum([x[(s,j)] for j in range(len(lst))]) == 1

        # Calorie constraints
        lower_total = (1.0 - calorie_tolerance) * calorie_target
        upper_total = (1.0 + calorie_tolerance) * calorie_target
        prob += pulp.lpSum([x[(s,j)] * candidates_per_slot[s][j]["calories"]
                            for s in slots for j in range(len(candidates_per_slot[s]))]) >= lower_total
        prob += pulp.lpSum([x[(s,j)] * candidates_per_slot[s][j]["calories"]
                            for s in slots for j in range(len(candidates_per_slot[s]))]) <= upper_total

        # Objective: maximize sum of probabilities
        prob += pulp.lpSum([
            x[(s,j)] * next(p for f,p in preds if f==candidates_per_slot[s][j])
            for s in slots for j in range(len(candidates_per_slot[s]))
        ])

        prob.solve()

        for s in slots:
            lst = candidates_per_slot[s]
            for j, food in enumerate(lst):
                if x[(s,j)].varValue == 1 and food["name"] not in selected_foods:
                    plan[s] = food
                    totals["calories"] += food["calories"]
                    reasons.append(f"{food['name']} chosen for {s}")
                    selected_foods.add(food["name"])
                    break

    except ImportError:
        # Fallback: pick foods closest to slot calorie target
        for s in slots:
            slot_target = slot_calories[s]
            unused_candidates = [f for f in candidates_per_slot[s] if f["name"] not in selected_foods]
            if not unused_candidates:
                continue
            best_food = min(unused_candidates, key=lambda f: abs(f["calories"] - slot_target))
            plan[s] = best_food
            totals["calories"] += best_food["calories"]
            reasons.append(f"{best_food['name']} chosen for {s}")
            selected_foods.add(best_food["name"])

    return {
        "patient_calorie_target": calorie_target,
        "plan": plan,
        "totals": totals,
        "reasons": reasons
    }
