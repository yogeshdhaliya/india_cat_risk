"""
Generates a minimal India-states GeoJSON with simplified bounding polygons.
Good enough for choropleth colouring; not for precise boundary display.
"""
import json, math

# Approximate state centroids + rough bounding boxes
# (name, centroid_lon, centroid_lat, width, height)
STATES = [
    ("Assam",            92.9, 26.2, 3.0, 2.5),
    ("Bihar",            85.9, 25.7, 4.0, 2.8),
    ("Uttar Pradesh",    80.9, 27.0, 9.0, 4.0),
    ("West Bengal",      87.8, 23.5, 3.0, 5.0),
    ("Odisha",           84.8, 20.5, 4.5, 4.0),
    ("Kerala",           76.5, 10.5, 2.0, 5.5),
    ("Uttarakhand",      79.5, 30.2, 3.5, 2.0),
    ("Andhra Pradesh",   79.7, 15.9, 6.0, 5.0),
    ("Tamil Nadu",       78.6, 11.1, 5.0, 4.5),
    ("Gujarat",          71.5, 22.3, 5.5, 5.0),
    ("Maharashtra",      75.7, 19.7, 8.0, 5.5),
    ("Himachal Pradesh", 77.2, 31.9, 3.0, 2.5),
    ("Jammu & Kashmir",  76.0, 33.7, 5.0, 3.0),
    ("Sikkim",           88.5, 27.5, 1.0, 1.0),
    ("Rajasthan",        74.2, 27.0, 8.0, 7.0),
    ("Madhya Pradesh",   78.6, 23.5, 9.0, 5.0),
    ("Karnataka",        75.7, 15.3, 5.5, 5.0),
    ("Telangana",        79.5, 17.9, 4.5, 3.5),
    ("Punjab",           75.5, 31.1, 3.0, 2.5),
    ("Haryana",          76.1, 29.1, 3.5, 2.5),
]

def make_polygon(lon, lat, w, h):
    hw, hh = w/2, h/2
    coords = [
        [lon-hw, lat-hh],
        [lon+hw, lat-hh],
        [lon+hw, lat+hh],
        [lon-hw, lat+hh],
        [lon-hw, lat-hh],
    ]
    return {"type": "Polygon", "coordinates": [coords]}

features = []
for name, lon, lat, w, h in STATES:
    features.append({
        "type": "Feature",
        "properties": {"state": name},
        "geometry": make_polygon(lon, lat, w, h),
    })

geojson = {"type": "FeatureCollection", "features": features}

with open("/home/claude/india_cat_risk/assets/india_states.geojson", "w") as f:
    json.dump(geojson, f)

print(f"Written {len(features)} state polygons")
