RULES = ["no_text", "no_hands", "matches_name", "real_photo", "whole_centered"]

RULE_TEXT = {
    "no_text": "no text, logos or watermarks overlaid on the photo",
    "no_hands": "no hands, faces or people visible",
    "matches_name": "the photo shows the dish named by the item name",
    "real_photo": "a real photograph, not an illustration, drawing or stylized image",
    "whole_centered": "the dish is whole (not cut off by the frame) and reasonably centered",
}

# key = Food-101 label, value = menu item name
CATEGORIES = {
    "pizza": "Pizza",
    "hamburger": "Hambúrguer",
    "sushi": "Sushi",
    "chocolate_cake": "Bolo de chocolate",
    "french_fries": "Batata frita",
}
