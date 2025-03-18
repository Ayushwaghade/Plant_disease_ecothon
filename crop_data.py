import csv

def load_crop_data(filename="crop_data.csv"):
    crop_data = {}
    with open(filename, mode="r", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        for row in reader:
            crop_name = row["Crop Name"].strip()
            crop_data[crop_name] = row  # Store full row as a dictionary
    return crop_data

def get_crop_info(crop_name):
    crop_data = load_crop_data()
    return crop_data.get(crop_name.strip(), None)
