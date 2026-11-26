Jelszóerősség vizsgáló

A Jelszóerősség vizsgáló egy pythonra épülő jelszóelemző, amely a begépelt jelszavat erősség szerint besorolja, kiértékeli, majd végezetül kiír egy magyar nyelvű szöveges értékelést a jelszóról.

A jelszóellenőrző azért hatásos, mert a kiértékelés mellett kapunk egy szöveges választ is, amelyben le van írva, hogy mit lehetne javítani a megadott jelszavon és azt is megadja a program, hogy milyen lehetséges módokon tudnánk azt az adott jelszavat megerősíteni.

Feldolgozási lánc

A Jelszóerősség vizsgáló 3 darab AI modellt használ a folyamat alatt.
1. Modell: Markov-modell, amely egy saját tanítású, statiszikai nyelvi modell. Megbecsüli, hogy mennyire kitalálható a jelszó.
2. Modell: Erősségi osztályozó, amely egy saját tanítású gradient boosting modell. Az 1. modell kimenetét megkapja bemenetnek, majd ez alapján kategorizálja be erősség alapján, a megadott 12 jellemző szerint.
3. Ollama, Nyelvi modell (LLM): qwen2.5:3b. Ez egy előre betanított modell. A két előbbi AI modell kimenetét kapja meg bemenetnek, a jelszót nem, és az átadott információkból ír nekünk egy magyar nyelvű kiértékelést az elmondottak alapján.

Egy régebben felmerült probléma miatt be kellett vezetni néhány frissítést, ugyanis a jellemzőkinyerés és a gyenge elemek felismerése (features.py) nem volt teljesen jó egyértelműen gyenge elemek hatására, ezáltal jött létre az override(override.py). Ez a nagyon gyenge elemeket modelltől függetelenül gyengének minősíti (pl 15db a betű régebben erős osztályozást kapott 100%-ban, most már gyengét 85% (+0-15%) megbízhatósággal).

Adatok

Az adatok a Kaggle-ről lettek letöltve(Password Strenght Classifier Dataset), amely tartalmazza a jelszavat és a hozzá rendelt erősséget (data.csv). Itt megközelítőleg 700 ezer sor található. Az adatkészlet a saját erősségi címkéivel a modell 100%-os pontosságot ért el, azaz a címkéket előállító szabályt megtanulta, ezért itt csak a sorokat használjuk. Az erősségi címkéket a (zxcvbn) becslő pontszámából hozzuk létre (0-4 közötti érték, ahol 0-1 gyenge, 2 közepes, 3-4 erős). A címkézés konvertált eredméynét a (labels_zxcvbn.csv) tárolja.

Eredmények

A feladat elején:
Teljes pontosság: **100%**.

A végleges program:
A teszthalmazon (20 000 jelszó):

| Osztály | Precision | Recall | F1 | Minták |
|---|---|---|---|---|
| 0 – gyenge | 0,810 | 0,522 | 0,635 | 3 751 |
| 1 – közepes | 0,801 | 0,714 | 0,755 | 5 721 |
| 2 – erős | 0,821 | 0,974 | 0,891 | 10 528 |
| súlyozott átlag | 0,813 | 0,815 | 0,804 | 20 000 |

Teljes pontosság: **81,5%**. Átlagos megbízhatóság a teszthalmazon: 82,6%.

Tévesztési mátrix (sor: valódi osztály, oszlop: a modell döntése):

| | Gyenge | Közepes | Erős |
|---|---|---|---|
| **Gyenge** | 1 958 | 869 | 924 |
| **Közepes** | 322 | 4 082 | 1 317 |
| **Erős** | 136 | 142 | 10 250 |

Felmerült korlátok (és megoldásai):

Gyenge osztályú jelszavak közepes vagy erős osztályozást kaptak -> védőháló bevezetése -> jobb erősségértékelés
A becslés régebben mindig 100% volt -> zxcvbn becslés -> jobb közelítés
A qwen2.5:3b modell néha rosszul ragozza a magyar szavakat, de attól még érthető az üzenete. Erőssége: mivel kisebb modell, ezért gyorsabban lefut.

Szükséges csomgakog 

https://ollama.com/download
https://www.python.org/downloads/
VS Code-on belül Python Environments
https://www.kaggle.com/datasets/bhavikbb/password-strength-classifier-dataset (ez a data.csv)

Az alábbi parancsokat kell majd futtatni VS Code-on belül a terminálban:
python -m venv .venv
pip install -r requirements.txt
ollama pull qwen2.5:3b
python train.py data.csv
streamlit run app.py (ez az indítóparancsa a jelszóértékelőnek)

Tesztelés

pip install pytest
pytest    vagy    pytest train.py data.csv

50 automatikus teszt fut: a jellemzőkinyerés, a szabályalapú védőháló, a Markov-modell, az LLM-prompt és a teljes lánc. A tesztek az LLM-et nem hívják meg, és a betanított modellek nélkül is lefutnak.

Felépítés

app.py             Streamlit felület
data.csv           jelszavak
features.py        jellemzőkinyerés és gyengeség-felismerés (szabályalapú)
labels_zxcvbn.csv  címkék erősségének becslése
llm.py             3. modell: LLM (Ollama)
markov.py          1. modell: karakter-szintű Markov-modell
override.py        védőháló (szabályalapú)
pipeline.py        a teljes lánc: Markov -> osztályozó -> védőháló -> LLM
requirements.txt   könyvtárak
train.py           adatbetöltés, címkézés (zxcvbn), tanítás, kiértékelés
test_features.py   tesztelés
test_override.py   tesztelés
test_pipeline.py   tesztelés
requirements.txt   a szükséges csomagok
AI_USAGE.md        az MI-eszközök használatának dokumentációja

Források

https://pandas.pydata.org
https://joblib.readthedocs.io
https://ollama.com
https://qwenlm.github.io/blog/qwen2.5/
https://pytest.org
