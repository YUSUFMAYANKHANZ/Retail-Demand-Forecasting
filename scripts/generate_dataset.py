"""
generate_dataset.py
-------------------
Generates a realistic synthetic monthly retail sales dataset for:
"SeasonWise Retail Demand & Inventory Assistant"

Categories:
  1. Food & Beverages (Ice cream, cold drinks, fruit juices in Summer; hot beverages in Winter)
  2. Clothing (Sweaters, jackets, thermals in Winter; light cotton in Summer; rainwear in Monsoon)
  3. Electronics (Air conditioners, coolers in Summer; heaters in Winter; gadgets year-round)
  4. Sports & Outdoor (Umbrellas, raincoats in Monsoon; camping/sports in Summer)
  5. Home & Kitchen (General home goods, festive cooking appliances)

Seasons:
  - Summer (March, April, May, June)
  - Monsoon (July, August, September)
  - Winter (November, December, January, February)
  - Festive / Autumn (October)
"""

import os
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def generate_retail_dataset(output_path=os.path.join(BASE_DIR, "data", "synthetic_retail_demand.csv"), seed=42):
    np.random.seed(seed)
    
    # 48 months: 2021-01 to 2024-12 (4 full years of monthly retail history)
    dates = pd.date_range(start="2021-01-01", end="2024-12-01", freq="MS")
    
    # Season mapping aligned with practical retail seasonality
    month_to_season = {
        1: "Winter",
        2: "Winter",
        3: "Summer",
        4: "Summer",
        5: "Summer",
        6: "Summer",
        7: "Monsoon",
        8: "Monsoon",
        9: "Monsoon",
        10: "Festive",
        11: "Winter",
        12: "Winter"
    }
    
    categories = {
        "Food & Beverages": {
            "base_demand": 320,
            "unit_price": 25.0,
            "unit_cost": 15.0,
            "holding_cost_per_unit": 1.50,
            "growth_rate": 0.005,
            # Major peak in Summer (cold drinks, ice cream, juices)
            "season_multipliers": {
                "Summer": 1.65,     # Peak demand ~500-550
                "Monsoon": 1.05,    # Moderate ~320-350
                "Winter": 0.78,     # Low cold drink demand ~240-270
                "Festive": 1.30     # Festive snack surge
            },
            "products_high": "Ice creams, cold drinks, bottled juices, iced tea",
            "products_low": "Instant soups, hot cocoa, packaged teas",
        },
        "Clothing": {
            "base_demand": 260,
            "unit_price": 55.0,
            "unit_cost": 32.0,
            "holding_cost_per_unit": 2.20,
            "growth_rate": 0.006,
            # Major peak in Winter (sweaters, jackets, thermals)
            "season_multipliers": {
                "Summer": 0.95,     # Light cotton wear ~240-260
                "Monsoon": 0.88,    # Rainwear & quick-dry ~220-240
                "Winter": 1.70,     # Woolens, jackets, thermals ~420-480
                "Festive": 1.45     # Ethnic & festive wear ~380
            },
            "products_high": "Woolen sweaters, winter jackets, thermal wear, shawls",
            "products_low": "Sleeveless tees, linen shirts, light shorts",
        },
        "Electronics": {
            "base_demand": 160,
            "unit_price": 180.0,
            "unit_cost": 120.0,
            "holding_cost_per_unit": 4.50,
            "growth_rate": 0.007,
            # Balanced with peaks in Summer (cooling) and Festive (gifting)
            "season_multipliers": {
                "Summer": 1.25,     # ACs, air coolers, mini fridges ~200
                "Monsoon": 0.90,    # General appliances ~140-150
                "Winter": 1.10,     # Geysers, room heaters ~170-180
                "Festive": 1.55     # TVs, smartphones, gifting gadgets ~240
            },
            "products_high": "Air conditioners, refrigerators, personal coolers",
            "products_low": "Heavy outdoor electricals, uncovered sound systems",
        },
        "Sports & Outdoor": {
            "base_demand": 120,
            "unit_price": 45.0,
            "unit_cost": 26.0,
            "holding_cost_per_unit": 1.80,
            "growth_rate": 0.004,
            # Peak in Monsoon (umbrellas, raincoats, waterproof gear) & Summer (sports)
            "season_multipliers": {
                "Summer": 1.40,     # Swimming, outdoor sports, camping ~170
                "Monsoon": 1.55,    # Umbrellas, raincoats, waterproof covers ~180-200
                "Winter": 0.70,     # Reduced outdoor activity ~80-90
                "Festive": 0.95     # General fitness gear ~110
            },
            "products_high": "Umbrellas, waterproof raincoats, dry bags, hiking boots",
            "products_low": "Open outdoor sports kits, uncovered cricket sets",
        },
        "Home & Kitchen": {
            "base_demand": 190,
            "unit_price": 40.0,
            "unit_cost": 24.0,
            "holding_cost_per_unit": 1.60,
            "growth_rate": 0.005,
            # High in Festive and Summer
            "season_multipliers": {
                "Summer": 1.05,
                "Monsoon": 0.92,
                "Winter": 1.08,
                "Festive": 1.48
            },
            "products_high": "Storage containers, insulated water flasks, kitchen appliances",
            "products_low": "Heavy humidifiers, damp-prone wooden utensils",
        }
    }
    
    rows = []
    
    for t_idx, dt in enumerate(dates):
        month = dt.month
        year = dt.year
        month_name = dt.strftime("%B")
        season = month_to_season[month]
        
        for cat_name, info in categories.items():
            base = info["base_demand"]
            trend = 1.0 + (info["growth_rate"] * t_idx)
            seasonal_factor = info["season_multipliers"][season]
            
            # Subtle realistic noise (approx +- 3-4%)
            noise = np.random.normal(loc=1.0, scale=0.035)
            
            demand = int(round(base * trend * seasonal_factor * noise))
            demand = max(20, demand)
            
            unit_price = info["unit_price"]
            unit_cost = info["unit_cost"]
            holding_cost = info["holding_cost_per_unit"]
            revenue = round(demand * unit_price, 2)
            cogs = round(demand * unit_cost, 2)
            profit = round(revenue - cogs, 2)
            
            # Simulated current inventory level (approx 75% to 110% of demand)
            inventory_stock = int(round(demand * np.random.uniform(0.65, 1.15)))
            
            rows.append({
                "Date": dt.strftime("%Y-%m-%d"),
                "Year": year,
                "Month": month,
                "Month_Name": month_name,
                "Season": season,
                "Category": cat_name,
                "Units_Sold": demand,
                "Current_Stock": inventory_stock,
                "Unit_Price": unit_price,
                "Unit_Cost": unit_cost,
                "Holding_Cost_Per_Unit": holding_cost,
                "Revenue": revenue,
                "Gross_Profit": profit
            })
            
    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Dataset successfully created at: {output_path}")
    print(f"Total records: {len(df)} across {df['Category'].nunique()} categories and {df['Date'].nunique()} months.")
    return df

if __name__ == "__main__":
    generate_retail_dataset("season_project/synthetic_retail_demand.csv")
