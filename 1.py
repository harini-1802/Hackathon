import json

class ToxRulesEngine:
    def __init__(self, knowledge_base_path):
        # Load the JSON data provided
        with open(knowledge_base_path, 'r') as f:
            self.kb = json.load(f)
        
    def analyze_report(self, user_inputs):
        """
        user_inputs: List of dicts like [{"name": "Lead", "value": 30}, {"name": "Ethanol (Alcohol)", "value": 0.1}]
        """
        final_report = {
            "substance_analyses": [],
            "overall_risk_level": "Low",
            "detected_count": 0
        }
        
        # Iterate through what the user/lab provided
        for entry in user_inputs:
            sub_name = entry.get('name')
            user_val = entry.get('value')
            
            # Match input name to JSON key
            if sub_name in self.kb:
                data = self.kb[sub_name]
                final_report["detected_count"] += 1
                
                # Comparison Logic against your JSON thresholds
                if user_val >= data['lethal']:
                    status = "LETHAL"
                    color_code = "#FF0000" # Red
                elif user_val >= data['toxic']:
                    status = "TOXIC"
                    color_code = "#FFA500" # Orange
                elif user_val >= data['safe']:
                    status = "ELEVATED"
                    color_code = "#FFFF00" # Yellow
                else:
                    status = "SAFE"
                    color_code = "#008000" # Green

                # Build the individual result object
                analysis = {
                    "name": sub_name,
                    "measured_value": user_val,
                    "unit": data['unit'],
                    "category": data['category'],
                    "clinical_status": status,
                    "color_hex": color_code,
                    "type": data['type']
                }
                final_report["substance_analyses"].append(analysis)
                
                # Update overall risk if critical levels are found
                if status in ["TOXIC", "LETHAL"] and final_report["overall_risk_level"] != "Critical":
                    final_report["overall_risk_level"] = "Critical"
                elif status == "ELEVATED" and final_report["overall_risk_level"] == "Low":
                    final_report["overall_risk_level"] = "Moderate"

        return final_report

# --- Example Usage for Hackathon Demo ---
if __name__ == "__main__":
    # Simulate data coming from a frontend form or mock report
    mock_lab_results = [
        {"name": "Lead", "value": 30},            # This is > 25 (Toxic)
        {"name": "Ethanol (Alcohol)", "value": 0.04}, # This is < 0.05 (Safe)
        {"name": "Caffeine", "value": 500}        # This is > 400 (Elevated)
    ]
    
    # Initialize and Run
    # (Ensure your JSON file is saved as 'toxins.json')
    engine = ToxRulesEngine('toxins.json')
    results = engine.analyze_report(mock_lab_results)
    
    # Print the final JSON to be sent to your Frontend/Dashboard
    print(json.dumps(results, indent=4))