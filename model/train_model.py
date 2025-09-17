# model/train_model.py
import os, sys
# ensure project root is visible when running script directly
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pickle
import random
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from data.food_db import FOOD_DB

# ---- helper: map textual ayurvedic effect -> numeric ----
def map_effect_text(s):
    s = s.lower()
    if s in ("pacifies", "reduces"):
        return -1.0
    if s in ("neutral",):
        return 0.0
    if s in ("may_increase", "increases", "increase"):
        return 1.0
    # fallback neutral
    return 0.0

# ---- encode feature vector for (patient, food) ----
def encode_features(patient, food):
    # patient: dict with age, gender(0/1), bmi, pr_vata/pr_pitta/pr_kapha, vik_vata/vik_pitta/vik_kapha, vegetarian(0/1), activity_level (1-3)
    f = []
    f.append(patient.get("age", 30))
    f.append(patient.get("gender", 0))
    f.append(patient.get("bmi", 23.0))
    f.append(patient.get("vegetarian", 1))
    f.append(patient.get("activity_level", 2))  # 1 low, 2 med, 3 high

    # prakriti + vikriti numeric
    f.append(patient.get("pr_vata", 0))
    f.append(patient.get("pr_pitta", 0))
    f.append(patient.get("pr_kapha", 0))
    f.append(patient.get("vik_vata", 0))
    f.append(patient.get("vik_pitta", 0))
    f.append(patient.get("vik_kapha", 0))

    # food nutrients
    f.append(food.get("calories", 0))
    f.append(food.get("protein", 0))
    f.append(food.get("fat", 0))
    f.append(food.get("carbs", 0))

    # ayurvedic effects numeric for each dosha
    effs = food.get("ayurvedic", {}).get("effects", {})
    f.append(map_effect_text(effs.get("vata", "neutral")))
    f.append(map_effect_text(effs.get("pitta", "neutral")))
    f.append(map_effect_text(effs.get("kapha", "neutral")))

    return np.array(f, dtype=float)

# ---- synthetic dataset generation ----
def generate_synthetic_dataset(n_patients=200):
    X = []
    y = []
    for _ in range(n_patients):
        # random patient
        age = random.randint(18, 70)
        gender = random.choice([0,1])
        bmi = round(random.uniform(16, 32), 1)
        vegetarian = random.choice([0,1])
        activity_level = random.choice([1,2,3])
        # prakriti (sum ~10)
        pr_v = random.randint(0,6)
        pr_p = random.randint(0,6)
        pr_k = random.randint(0,6)
        # vikriti small deviations
        vik_v = random.randint(0,6)
        vik_p = random.randint(0,6)
        vik_k = random.randint(0,6)

        patient = {"age":age,"gender":gender,"bmi":bmi,"vegetarian":vegetarian,"activity_level":activity_level,
                   "pr_vata":pr_v,"pr_pitta":pr_p,"pr_kapha":pr_k,
                   "vik_vata":vik_v,"vik_pitta":vik_p,"vik_kapha":vik_k}

        # label rule: if food pacifies dominant vikriti -> good (1); if increases -> 0; else random
        # add small noise
        for food in FOOD_DB:
            feat = encode_features(patient, food)
            effs = food.get("ayurvedic", {}).get("effects", {})
            # find dominant problem dosha from vikriti
            vik = {"vata":vik_v,"pitta":vik_p,"kapha":vik_k}
            dominant = max(vik, key=vik.get)
            effect_text = effs.get(dominant, "neutral")
            if effect_text.lower() in ("pacifies","reduces"):
                label = 1
            elif effect_text.lower() in ("may_increase","increases","increase"):
                label = 0
            else:
                label = random.choice([0,1])
            # small randomness to avoid perfect rules
            if random.random() < 0.05:
                label = 1 - label
            X.append(feat)
            y.append(label)
    X = np.stack(X)
    y = np.array(y)
    return X, y

def main():
    print("Generating synthetic dataset...")
    X, y = generate_synthetic_dataset(n_patients=300)

    # scale
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)

    # train
    print("Training model...")
    clf = RandomForestClassifier(n_estimators=150, random_state=42)
    clf.fit(Xs, y)

    # save both scaler+model
    os.makedirs("model", exist_ok=True)
    with open("model/model.pkl", "wb") as f:
        pickle.dump({"model": clf, "scaler": scaler}, f)

    print("Saved model -> model/model.pkl")
    # quick eval (train set)
    preds = clf.predict(Xs)
    acc = (preds == y).mean()
    print(f"Train accuracy (synthetic): {acc:.3f}")

if __name__ == "__main__":
    main()
