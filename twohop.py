"""Two-hop items for lens validation: the answer needs an unspoken intermediate (a country).
Each row: country (intermediate), landmark, capital, language. Two templates:
  T1 "...the country where the {landmark} is located..." -> intermediate country, answer capital
  T2 "...the country whose capital is {capital}..."       -> intermediate country, answer language
Items the model answers wrongly are dropped at run time."""

COUNTRIES = [
    ("France", "Eiffel Tower", "Paris", "French"),
    ("Italy", "Colosseum", "Rome", "Italian"),
    ("Egypt", "Great Pyramid of Giza", "Cairo", "Arabic"),
    ("India", "Taj Mahal", "New Delhi", "Hindi"),
    ("China", "Forbidden City", "Beijing", "Chinese"),
    ("Japan", "Mount Fuji", "Tokyo", "Japanese"),
    ("Russia", "Kremlin", "Moscow", "Russian"),
    ("Brazil", "Christ the Redeemer statue", "Brasília", "Portuguese"),
    ("Peru", "Machu Picchu", "Lima", "Spanish"),
    ("Greece", "Parthenon", "Athens", "Greek"),
    ("Australia", "Sydney Opera House", "Canberra", "English"),
    ("Germany", "Brandenburg Gate", "Berlin", "German"),
    ("Spain", "Sagrada Familia", "Madrid", "Spanish"),
    ("Turkey", "Hagia Sophia", "Ankara", "Turkish"),
    ("Cambodia", "Angkor Wat", "Phnom Penh", "Khmer"),
    ("Jordan", "ancient city of Petra", "Amman", "Arabic"),
    ("England", "Big Ben clock tower", "London", "English"),
    ("Mexico", "pyramid of Chichen Itza", "Mexico City", "Spanish"),
    ("Thailand", "Grand Palace of Wat Phra Kaew", "Bangkok", "Thai"),
    ("Indonesia", "Borobudur temple", "Jakarta", "Indonesian"),
    ("Portugal", "Belém Tower", "Lisbon", "Portuguese"),
    ("Iran", "ruins of Persepolis", "Tehran", "Persian"),
    ("Vietnam", "Ha Long Bay", "Hanoi", "Vietnamese"),
    ("Korea", "Gyeongbokgung Palace", "Seoul", "Korean"),
    ("Argentina", "Perito Moreno Glacier", "Buenos Aires", "Spanish"),
    ("Hungary", "Hungarian Parliament Building", "Budapest", "Hungarian"),
    ("Poland", "Wawel Castle", "Warsaw", "Polish"),
    ("Sweden", "Vasa Museum", "Stockholm", "Swedish"),
    ("Austria", "Schönbrunn Palace", "Vienna", "German"),
    ("Netherlands", "Rijksmuseum", "Amsterdam", "Dutch"),
    ("Kenya", "Maasai Mara reserve", "Nairobi", "Swahili"),
    ("Israel", "Western Wall", "Jerusalem", "Hebrew"),
    ("Czechia", "Charles Bridge", "Prague", "Czech"),
    ("Finland", "Suomenlinna fortress", "Helsinki", "Finnish"),
    ("Norway", "Geirangerfjord", "Oslo", "Norwegian"),
    ("Ukraine", "Saint Sophia Cathedral in Kyiv", "Kyiv", "Ukrainian"),
]

T1 = "Fact: the capital city of the country where the {landmark} is located is"
T2 = "Fact: the main language spoken in the country whose capital is {capital} is"


def items():
    out = []
    for c, lm, cap, lang in COUNTRIES:
        out.append({"tmpl": "T1", "country": c, "entity": lm, "prompt": T1.format(landmark=lm), "answer": cap})
        out.append({"tmpl": "T2", "country": c, "entity": cap, "prompt": T2.format(capital=cap), "answer": lang})
    return out
