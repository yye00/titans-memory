#!/usr/bin/env python3
"""Update feature list with completed features."""

import json
from datetime import datetime

# Features to mark as completed
completed_features = ["F001", "F002", "F003", "F004", "F005", "F006", "F007"]

# Load feature list
with open("feature_list.json", "r") as f:
    features = json.load(f)

# Update completed features
now = datetime.now().isoformat()
for feature in features:
    if feature["id"] in completed_features and not feature["passes"]:
        feature["passes"] = True
        feature["passed_at"] = now
        feature["changelog"].append({
            "version": 1,
            "timestamp": now,
            "action": "completed",
            "description": f"Feature implemented and verified"
        })
        print(f"✓ {feature['id']}: {feature['description'][:60]}...")

# Save updated list
with open("feature_list.json", "w") as f:
    json.dump(features, f, indent=2)

print(f"\nUpdated {len(completed_features)} features")
