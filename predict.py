import pandas as pd
import pickle

# Load saved model and feature columns
with open("best_model.pkl", "rb") as f:
    loaded_model = pickle.load(f)

with open("feature_columns.pkl", "rb") as f:
    feature_cols = pickle.load(f)

severity_map_reverse = {0: 'Minor', 1: 'Serious', 2: 'Fatal'}

print("      TRAFFIC ACCIDENT SEVERITY PREDICTOR")
print("Enter all inputs as a comma-separated list in this order:")
print("""
  1.  Speed (km/h)
  2.  Driver Age
  3.  Vehicle Age (years)
  4.  Traffic Density (0-100)
  5.  Visibility Distance (m)
  6.  Reaction Time (sec)
  7.  Braking Distance (m)
  8.  Road Width (m)
  9.  Weather Condition  - Clear / Rain / Fog / Snow
  10. Road Condition     - Dry / Wet / Damaged / Icy
  11. Light Condition    - Daylight / Low Light / Dark
  12. Time of Day        - Morning / Afternoon / Evening / Night
  13. Vehicle Type       - Car / Truck / Motorcycle / Bus
  14. Driver Gender      - Male / Female
  15. Area Type          - Urban / Rural / Highway
""")
raw = input("Enter values (comma-separated): ").strip().split(",")
raw = [v.strip() for v in raw]
if len(raw) != 15:
    print(f"ERROR: Expected 15 values, got {len(raw)}. Please re-run and enter all 15.")
else:
    speed               = float(raw[0])
    driver_age          = float(raw[1])
    vehicle_age         = float(raw[2])
    traffic_density     = float(raw[3])
    visibility_distance = float(raw[4])
    reaction_time       = float(raw[5])
    braking_distance    = float(raw[6])
    road_width          = float(raw[7])
    weather_input       = raw[8].title()
    road_input          = raw[9].title()
    light_input         = raw[10].title()
    time_input          = raw[11].title()
    vehicle_input       = raw[12].title()
    gender_input        = raw[13].title()
    area_input          = raw[14].title()

    weather_map = {'Clear': 0, 'Rain': 1, 'Fog': 2, 'Snow': 3}
    road_map    = {'Dry': 0, 'Wet': 1, 'Damaged': 2, 'Icy': 3}
    light_map   = {'Daylight': 0, 'Low Light': 1, 'Dark': 2}
    time_map    = {'Morning': 0, 'Afternoon': 1, 'Evening': 2, 'Night': 3}
    user_data = {col: 0 for col in feature_cols}
    user_data['speed']               = speed
    user_data['driver_age']          = driver_age
    user_data['vehicle_age']         = vehicle_age
    user_data['traffic_density']     = traffic_density
    user_data['visibility_distance'] = visibility_distance
    user_data['reaction_time']       = reaction_time
    user_data['road_width']          = road_width
    user_data['braking_distance']    = braking_distance

    user_data['weather_encoded'] = weather_map.get(weather_input, 0)
    user_data['road_encoded']    = road_map.get(road_input, 0)
    user_data['light_encoded']   = light_map.get(light_input, 0)
    user_data['time_encoded']    = time_map.get(time_input, 0)

    for col in feature_cols:
        if col == f'vehicle_type_{vehicle_input}':
            user_data[col] = 1
        if col == f'driver_gender_{gender_input}':
            user_data[col] = 1
        if col == f'area_type_{area_input}':
            user_data[col] = 1

    input_df   = pd.DataFrame([user_data])
    prediction = loaded_model.predict(input_df)[0]


    print(f"  Predicted Accident Severity : {severity_map_reverse[prediction]}")