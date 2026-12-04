"""Text queries for the open-vocabulary waste detector.

Every query maps to a WasteWise category and (when there is one) a knowledge-base item.
Queries whose category is ``None`` are *negatives*: things that often appear in photos of waste
but are not waste (furniture, plants, people, background). Boxes that best match a negative
query are dropped.

The detector only localises objects; the label of each box comes from fusing these
query scores with the WasteWise classifier run on the crop (see backend/app/ml/detector.py).
"""
from __future__ import annotations

# (prompt, category, item)
QUERIES: list[tuple[str, str | None, str | None]] = [
    # plastic
    ("a plastic bottle", "plastic", "plastic_bottle"),
    ("an empty plastic water bottle", "plastic", "plastic_bottle"),
    ("a plastic food container", "plastic", "plastic_food_container"),
    ("a plastic tub with a lid", "plastic", "plastic_food_container"),
    ("a plastic bag", "plastic", "plastic_bag"),
    ("a plastic carry bag", "plastic", "plastic_bag"),
    ("a plastic straw", "plastic", "plastic_cutlery_straw"),
    ("a plastic spoon or fork", "plastic", "plastic_cutlery_straw"),
    ("a plastic cup", "plastic", "plastic_cup_lid"),
    ("a styrofoam box", "plastic", "styrofoam"),
    ("a chips packet", "plastic", None),
    ("a candy wrapper", "plastic", None),
    # paper & cardboard
    ("crumpled paper", "paper_cardboard", "office_paper"),
    ("a crumpled paper ball", "paper_cardboard", "office_paper"),
    ("a sheet of paper", "paper_cardboard", "office_paper"),
    ("a newspaper", "paper_cardboard", "newspaper_magazine"),
    ("a magazine", "paper_cardboard", "newspaper_magazine"),
    ("a cardboard box", "paper_cardboard", "cardboard"),
    ("a flattened cardboard sheet", "paper_cardboard", "cardboard"),
    ("a paper cup", "paper_cardboard", None),
    ("a paper bag", "paper_cardboard", None),
    # metal
    ("an aluminium soda can", "metal", "aluminium_can"),
    ("a crushed drink can", "metal", "aluminium_can"),
    ("a tin food can", "metal", "steel_food_can"),
    ("a metal lid", "metal", None),
    # glass
    ("a glass bottle", "glass", "glass_bottle"),
    ("a beer bottle", "glass", "glass_bottle"),
    ("a glass jar", "glass", "glass_jar_container"),
    ("broken glass", "glass", None),
    # organic
    ("food waste", "organic", "food_waste"),
    ("a banana peel", "organic", "food_waste"),
    ("a fruit peel", "organic", "food_waste"),
    ("vegetable scraps", "organic", "food_waste"),
    ("an apple core", "organic", "food_waste"),
    ("eggshells", "organic", "eggshells"),
    ("coffee grounds", "organic", "coffee_grounds"),
    ("a used tea bag", "organic", "tea_bags"),
    ("dry leaves", "organic", None),
    # e-waste
    ("a battery", "e_waste", "battery"),
    ("an AA battery", "e_waste", "battery"),
    ("a mobile phone", "e_waste", "mobile_phone"),
    ("a laptop", "e_waste", "laptop"),
    ("a computer keyboard", "e_waste", "keyboard"),
    ("a computer mouse", "e_waste", "computer_mouse"),
    ("a television", "e_waste", "television"),
    ("a camera", "e_waste", "camera"),
    ("a microwave oven", "e_waste", "microwave"),
    ("a smartwatch", "e_waste", "smartwatch"),
    ("a phone charger with cable", "e_waste", None),
    ("an electric cable", "e_waste", None),
    ("a circuit board", "e_waste", None),
    ("earphones", "e_waste", None),
    # hazardous
    ("a spray can", "hazardous", "aerosol_can"),
    ("an aerosol can", "hazardous", "aerosol_can"),
    ("a light bulb", "hazardous", None),
    ("a CFL bulb", "hazardous", None),
    ("a medicine strip", "hazardous", None),
    ("a paint can", "hazardous", None),
    # negatives (not waste)
    ("a potted plant", None, None),
    ("a houseplant", None, None),
    ("a table", None, None),
    ("a wooden floor", None, None),
    ("a wall", None, None),
    ("a person", None, None),
    ("a human hand", None, None),
    ("a chair", None, None),
    ("a window", None, None),
    ("a shelf", None, None),
    ("a dustbin", None, None),
    ("grass", None, None),
    ("a road", None, None),
    ("a shadow", None, None),
]
