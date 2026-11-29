RULES = ["no_text", "no_hands", "matches_name", "real_photo", "whole_centered"]

RULE_TEXT = {
    "no_text": "no text, logos or watermarks overlaid on the photo",
    "no_hands": "no human body parts anywhere in the photo: no hands, fingers, arms, faces or people, including partial ones at the edges or in the background",
    "matches_name": "the photo shows the dish named by the item name",
    "real_photo": "a real photograph, not an illustration, drawing or stylized image",
    "whole_centered": "answer false only if a large part of the dish is cut off by the image border or the dish sits in a corner of the frame; tight close-ups that fill the frame, and dishes slightly off-center, are fine",
}

# key = Food-101 label, value = menu item name
CATEGORIES = {
    "pizza": "Pizza",
    "hamburger": "Hambúrguer",
    "sushi": "Sushi",
    "chocolate_cake": "Bolo de chocolate",
    "french_fries": "Batata frita",
}
