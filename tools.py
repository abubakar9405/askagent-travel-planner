import requests

COORDS = {
    "skardu": (35.2971, 75.6333), "hunza": (36.3167, 74.6500),
    "murree": (33.9070, 73.3943), "naran": (34.9065, 73.6500),
    "swat": (34.7717, 72.3600), "gilgit": (35.9208, 74.3080),
    "chitral": (35.8518, 71.7864), "lahore": (31.5497, 74.3436),
    "islamabad": (33.6844, 73.0479), "gwadar": (25.1216, 62.3254),
    "fairy meadows": (35.3869, 74.5908), "ziarat": (30.3828, 67.7261),
    "taxila": (33.7463, 72.8397), "neelum": (34.5800, 73.8900),
}

def budget_calculator(days: int, people: int, hotel_per_night: float,
                      food_per_person_day: float, transport_per_person_day: float) -> dict:
    """total = days * (hotel + people * (food + transport))"""
    total = days * (hotel_per_night + people * (food_per_person_day + transport_per_person_day))
    return {"total_pkr": total, "days": days, "people": people,
            "hotel_total": days * hotel_per_night,
            "food_total": days * people * food_per_person_day,
            "transport_total": days * people * transport_per_person_day}

def get_weather(city: str) -> dict:
    key = city.strip().lower()
    if key not in COORDS:
        return {"error": f"No coordinates for '{city}'. Known: {', '.join(COORDS)}"}
    lat, lon = COORDS[key]
    r = requests.get("https://api.open-meteo.com/v1/forecast", params={
        "latitude": lat, "longitude": lon, "timezone": "auto", "forecast_days": 7,
        "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum"}, timeout=20)
    r.raise_for_status()
    d = r.json()["daily"]
    days = [{"date": d["time"][i], "max_c": d["temperature_2m_max"][i],
             "min_c": d["temperature_2m_min"][i], "rain_mm": d["precipitation_sum"][i]}
            for i in range(len(d["time"]))]
    return {"city": city, "forecast": days}

if __name__ == "__main__":
    print(budget_calculator(5, 2, 8000, 2500, 3000))   # expect 95000
    print(budget_calculator(3, 4, 12000, 2000, 2500))  # expect 90000
    print(budget_calculator(7, 1, 5000, 1500, 1000))   # expect 52500
    print(budget_calculator(4, 3, 10000, 3000, 2000))  # expect 100000
    w = get_weather("Skardu")
    print(w["city"], w["forecast"][:2])
