from datasets import load_dataset, Image

# Streaming reads the dataset progressively instead of downloading it all.
dataset = load_dataset(
    "josefbednar/world-streetview-500k",
    split="train",
    streaming=True,
)

# Inspect the labels without converting image bytes into pictures yet.
dataset = dataset.cast_column("image", Image(decode=False))

seen_locations = set()

for example in dataset:
    location = example["panoid"]

    # Skip additional views from a location we've already displayed.
    if location in seen_locations:
        continue

    seen_locations.add(location)

    print(
        "Country:", example["country_code"],
        "| Latitude:", example["latitude"],
        "| Longitude:", example["longitude"],
    )

    if len(seen_locations) == 5:
        break
