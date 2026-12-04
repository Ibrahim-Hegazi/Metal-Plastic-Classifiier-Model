"""Environmental advice shown at the bottom of the page, chosen by the final (most voted) label.

General guidance only: recycling rules differ between cities and countries, so the text always points to
the local scheme. Figures are kept to well-known, conservative statements.
"""

SUGGESTIONS = {
    "metal": {
        "title": "Metal: keep it in the loop",
        "summary": "Metals such as aluminium and steel can be recycled again and again without losing quality, "
                   "so every piece that reaches a recycling stream avoids mining new ore.",
        "tips": [
            "Empty and give cans and tins a quick rinse; food residue can spoil a recycling batch.",
            "Put clean metal in the metal or mixed-recycling bin. Larger items (pots, tools, furniture) usually "
            "go to a scrap-metal collection or a recycling centre.",
            "Keep aerosol cans, batteries and gas canisters out of the normal bin: take them to a hazardous-waste drop-off.",
            "Remove non-metal parts (plastic caps, wooden handles) when this is easy.",
            "Choose reusable metal bottles and containers over single-use packaging.",
        ],
        "did_you_know": "Recycling aluminium uses up to about 95% less energy than making it from raw ore.",
    },
    "plastic": {
        "title": "Plastic: reduce first, then recycle well",
        "summary": "Plastic lasts a very long time in the environment and breaks into microplastics, so the best "
                   "plastic is the piece you did not need to use. Whatever you do use should be recycled properly.",
        "tips": [
            "Check the resin code (the number in the triangle) and your local scheme: not every plastic type is accepted everywhere.",
            "Empty, rinse and dry containers; leave caps on if your local scheme asks for it.",
            "Keep plastic film and soft wrappers out of the normal recycling bin: they often need a special drop-off point.",
            "Swap single-use items (bottles, bags, cutlery) for reusable ones.",
            "Never burn plastic or leave it outdoors. Litter reaches rivers and seas, where animals can swallow it.",
        ],
        "did_you_know": "Plastic is not accepted for recycling in every area, which is why reducing and reusing "
                        "matter more than recycling alone.",
    },
}

# Shown above the advice when the models disagree or are not confident.
UNCERTAIN_NOTE = ("The models are not fully sure about this image. The advice below follows the majority vote, but "
                  "check the item yourself (a magnet sticks to steel; look for a recycling symbol) or try a clearer "
                  "photo: one item, plain background, good light.")


def advice_for(label: str) -> dict:
    return SUGGESTIONS[label]
