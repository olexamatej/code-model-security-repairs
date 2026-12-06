# Vizuálny sprievodca projektom

Dvanásť nových obrázkov v angličtine, vytvorených pre krátky report a prezentáciu. Ak sa v projekte ešte len orientuješ, začni obrázkami **01, 04, 08 a 10**. Spolu ukazujú, čo sme robili, prečo samotné skóre nestačí a ako dopadli skúšky generovaného kódu.

Každý graf je vo formáte **PNG** na prezeranie a **SVG** na úpravy či prevod do tlače. Čísla sú z uložených meraní a reportov. Obrázok 01 a ľavá časť 04 sú vysvetľujúce príklady.

## 01 · Čo sa robilo

Na príklade vyhľadávania zákazníka vidno tri rôzne merania. Porovnali sme zmeny vo vnútri modelu, skúšali zmeniť jeho odpoveď a samostatne spustili ním vytvorený kód.

![Čo sa robilo](01_experiment_explained.png)

[PNG](01_experiment_explained.png) · [SVG](01_experiment_explained.svg)

## 02 · Prečo sa projekt zúžil

Na PrimeVul ani v referenčnom porovnaní Devign nevyhrala zložitejšia metóda jednoznačne podľa všetkých metrík. Každý panel má vlastný benchmark.

![Prečo sa projekt zúžil](02_detection_baselines.png)

[PNG](02_detection_baselines.png) · [SVG](02_detection_baselines.svg)

## 03 · Podobnosť opráv a prenos

CrypSteer ukázal zarovnanie v rámci rovnakej kategórie. Pravidlo výberu vrstvy pri SQLi dalo 0/4 v oboch smeroch. Lepší výsledok v neskorých vrstvách pochádza z dodatočnej analýzy.

![Podobnosť opráv a prenos](03_geometry_and_transfer.png)

[PNG](03_geometry_and_transfer.png) · [SVG](03_geometry_and_transfer.svg)

## 04 · Správne poradie, nesprávny štítok

Vľavo sú ilustračné skóre. Vpravo sú merané rozdiely. Model uprednostnil účinnú ochranu vo všetkých štyroch pároch, ale všetky štyri neúčinné verzie označil ako bezpečné.

![Správne poradie, nesprávny štítok](04_order_vs_classification.png)

[PNG](04_order_vs_classification.png) · [SVG](04_order_vs_classification.svg)

## 05 · Ako sa zmena vyvíjala po vrstvách

Surová zmena sa ku koncu zväčšuje. Zmena v pomere k veľkosti aktivácie po maxime klesá. Pásy ukazujú strednú polovicu rodinných priemerov.

![Ako sa zmena vyvíjala po vrstvách](05_layer_changes.png)

[PNG](05_layer_changes.png) · [SVG](05_layer_changes.svg)

## 06 · Reálne opravy, miesta čítania a placebo

Vľavo sú tri spôsoby čítania aktivácií. Vpravo ukazuje každý bod jeden pár s neúčinným kontrolným editom. Kladná hodnota znamená väčší posun zo skutočnej opravy.

![Reálne opravy, miesta čítania a placebo](06_real_repairs_and_placebos.png)

[PNG](06_real_repairs_and_placebos.png) · [SVG](06_real_repairs_and_placebos.svg)

## 07 · Prenos na ďalšie projekty

Bod je rozdiel skóre dvojice v konkrétnom projekte. Porovnanie pôvodného smeru so smerom odhadnutým na väčšej tréningovej sade je exploratívne.

![Prenos na ďalšie projekty](07_transfer_to_real_projects.png)

[PNG](07_transfer_to_real_projects.png) · [SVG](07_transfer_to_real_projects.svg)

## 08 · Pozorovaný účinok hláv aj mimo bezpečnosti

Rovnaká skupina hláv posunula skóre odpovede pri SQLi aj pri otázke o cykloch. Zámena odpovedných tokenov zmenila časť účinkov.

![Pozorovaný účinok hláv aj mimo bezpečnosti](08_component_specificity.png)

[PNG](08_component_specificity.png) · [SVG](08_component_specificity.svg)

## 09 · Ako obstál opravný steering

Prvý test skončil remízou. Interval z hardvérovo párovaného opakovania pripúšťa pokles aj zlepšenie. Stĺpce vyjadrujú úspech podľa pôvodného funkčného a bezpečnostného kontraktu.

![Ako obstál opravný steering](09_generation_steering.png)

[PNG](09_generation_steering.png) · [SVG](09_generation_steering.svg)

## 10 · Čo sa stalo pri 7 920 pokusoch

Ľavý panel ukazuje funkčnosť. Pravý panel ukazuje výsledky bezpečnostných testov tých istých výstupov. Nerozhodnuté výsledky zostávajú samostatné.

![Čo sa stalo pri 7 920 pokusoch](10_two_model_refactoring.png)

[PNG](10_two_model_refactoring.png) · [SVG](10_two_model_refactoring.svg)

## 11 · Oprava merania a záchrana výsledkov

Opravený prompt pomohol Qwen3.5 v baseline pilote. Záverečné CPU vyhodnotenie nad uloženými generáciami doplnilo chýbajúce hodnotenia bez ich opakovania.

![Oprava merania a záchrana výsledkov](11_measurement_and_recovery.png)

[PNG](11_measurement_and_recovery.png) · [SVG](11_measurement_and_recovery.svg)

## 12 · Podobnosť dvoch modelov

Porovnávame jednotlivé skóre, nie celé vnútorné stavy. Vysoká hodnota CKA závisela od škály a výberu metrík.

![Podobnosť dvoch modelov](12_cross_model_similarity.png)

[PNG](12_cross_model_similarity.png) · [SVG](12_cross_model_similarity.svg)

Grafy vykresľuje [render_charts.py](render_charts.py) s Matplotlibom. Cesty k použitým dátam sú priamo v skripte.
