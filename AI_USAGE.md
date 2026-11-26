Leginkább a Claude-ot és a Gemini-t használtuk.

A Clauddal generáltattunk egy kiinduló kódott, amelyet tovább fejlesztettünk az észre vett hibák alapján. Leginkább a jelszóerősség osztályozásával volt probléma. Ennek eredményeként Claude és Gemini segítségével kiegészítettük a kódunkat a labels_zxcvbn.csv-vel, override.py-vel és a test_pipeline.py-vel (védőháló).

1. lényeges prompt:
Legalább három AI-modellből álló feldolgozási lánc
Készítsetek olyan rendszert, amely legalább három AI-modellt kapcsol össze egy összetett feladat megoldására!
A modellek működése kapcsolódjon egymáshoz: az egyes feldolgozási lépések eredménye épüljön be a további lépésekbe. Nem elegendő három, egymástól független modell különálló bemutatása.
Egy lehetséges projektötlet: dokumentumok feldolgozása, amelyben külön modell végzi a dokumentum típusának felismerését, a szöveg kinyerését és a kinyert tartalom értelmezését.
A mi témakörünk egy jelszóerősség vizsgáló.

2. lényeges prompt:
Erősség: közepes (100%)
hogyan tudom megoldani, hogy ne mindig 100% legyen a megbízhatósági szintje az erősségosztályozónak?

1. prompt eredménye:
Megkaptuk a projekt vázát, amely tartalmazta: app.py, features.py, llm.py, markov.py, pipeline.py, train.py
Ezek egy részét a későbbiekben fejlesztések miatt módosítottuk

2. prompt eredménye:
Kaptunk egy félig jó megoldást, létre jött: override.py és test_pipeline.py
További interakció után sikeresen létrehotuk a védőhálót (így keletkezett a labels_zxcvbn.csv)

Ellenőrzések:
Erősségosztályozó rendszer nem megfelelően működött. Többszöri nekifutással lett csak "tökéletes" az erősségosztályozó rendszer
Módosítottuk az entrópiát, ugyanis ha csak 1 adott karaktert adtunk meg jelszónak akkor -0.00 -> mostmár 0.00


