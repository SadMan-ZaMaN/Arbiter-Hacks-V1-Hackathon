"""The fixed vocabulary shared by the whole project.

CLASSES is the list of things the detector looks for. The position of each name
is its YOLO class id (plastic_film = 0, bagged_material = 1, ...). Once labeling
starts, NEVER reorder or rename these: every label file stores the numbers, not
the names, so reordering would silently swap labels. Add new classes only at the end.
"""

CLASSES: tuple[str, ...] = (
    "plastic_film",     # 0  plastic bags, wrap, film
    "bagged_material",  # 1  recyclables tied up inside a bag
    "food_waste",       # 2  food scraps
    "foam",             # 3  styrofoam / polystyrene
    "tangler",          # 4  hoses, cords, string lights, rope
    "hazardous",        # 5  batteries, vapes, electronics
    "textile",          # 6  clothing, fabric, shoes
    "soiled_paper",     # 7  greasy pizza boxes, used napkins
    "glass",            # 8  glass bottles and jars
)

BIN_TYPES: tuple[str, ...] = ("recycling", "organics", "trash")
