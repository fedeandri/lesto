# Sources of the general-80 set

Set file `conversations.jsonl`, sha256: `4a6aae163cd82404ca833fabd8314ecb4b9e081767430d7dee33b9fca9eef4a1`

80 conversations, 240 turns, 172 articles (87 it, 85 en).

general-80 is general-70 (`../general-70/`) with ten more 16k conversations, the 11th to 15th of each language,
taken from the same files, the same dump and the same cleaning; general-70's conversations are unchanged.

## Licence

The text is from Wikipedia (c) Wikipedia contributors, taken from the `wikimedia/wikipedia` dataset on the Hugging
Face Hub (configs `20231101.it` and `20231101.en`), and is licensed under CC BY-SA 4.0:
<https://creativecommons.org/licenses/by-sa/4.0/legalcode>. The full legal code is in `LICENSE` in this folder.
ShareAlike applies to this set, an adapted work, and not to the MIT-licensed code beside it.

## Modification notice

The texts are adapted from Wikipedia article text. The changes, all made before the set was stored, are:

- each article is cut to an excerpt, at a token boundary of the model's tokenizer, so most are partial;
- carriage returns are removed;
- whitespace inside each line is collapsed to single spaces;
- every remaining line break becomes a paragraph break (one blank line), and empty lines are dropped;
- every em dash is written as " - ";
- no other change is made to the article text.

The excerpts are then placed in conversations: a system prompt ("answer only from the text"), a first user message
that holds the excerpts and a task (summarize in three sentences), and two follow-up questions. Those prompts were
written for this set and are released under the same licence. The files store the first turn and the two follow-up
questions of each conversation; the assistant replies between them are not stored: the benchmark fills them with the
engine's own replies when it runs.

## Quotation limit

Every text in the set is Wikipedia article text redistributed under CC BY-SA 4.0 with the attribution above, this
modification notice and the licence file. Quotations inside the articles are reproduced as Wikipedia publishes them.
The Wikimedia Terms of Use exclude content contributed under "fair use", and this set makes no separate check of the
quotations it contains.

## Conversations added to general-70

The ten conversations general-80 adds, with their articles (each also listed below):

- `en-16k-16k-10`: en curid 4053403, en curid 4543, en curid 3565, en curid 5180
- `it-16k-16k-10`: it curid 2382, it curid 424, it curid 16714, it curid 5101, it curid 11079
- `en-16k-16k-11`: en curid 1349, en curid 3083, en curid 4149
- `it-16k-16k-11`: it curid 15812, it curid 3552, it curid 10622, it curid 1759, it curid 10267, it curid 2285
- `en-16k-16k-12`: en curid 1182, en curid 4045, en curid 1081
- `it-16k-16k-12`: it curid 9541, it curid 11693, it curid 8735
- `en-16k-16k-13`: en curid 4052442, en curid 863
- `it-16k-16k-13`: it curid 17200, it curid 12252, it curid 17406, it curid 1857, it curid 3670
- `en-16k-16k-14`: en curid 1576, en curid 5768, en curid 3811
- `it-16k-16k-14`: it curid 16825

## Articles

One line per article: the page, its title, and its revision id at 2023-11-01 (the dump's date), read from the
MediaWiki API.

### it.wikipedia.org

- https://it.wikipedia.org/?curid=301 - Acronimo - revision 136061782
- https://it.wikipedia.org/?curid=349 - Linguaggio assembly - revision 135229977
- https://it.wikipedia.org/?curid=424 - Assisi - revision 136139825
- https://it.wikipedia.org/?curid=723 - Boro - revision 134011576
- https://it.wikipedia.org/?curid=1242 - Canton Ticino - revision 136075774
- https://it.wikipedia.org/?curid=1263 - Crittografia simmetrica - revision 134876895
- https://it.wikipedia.org/?curid=1318 - Cromosoma - revision 135580657
- https://it.wikipedia.org/?curid=1381 - Cattedrale - revision 135428974
- https://it.wikipedia.org/?curid=1451 - Comuni dell'Algeria - revision 135800528
- https://it.wikipedia.org/?curid=1759 - Europio - revision 134574007
- https://it.wikipedia.org/?curid=1767 - Elia Kazan - revision 135828843
- https://it.wikipedia.org/?curid=1842 - Società italiana durante il fascismo - revision 135976348
- https://it.wikipedia.org/?curid=1857 - Free Software Foundation - revision 128341161
- https://it.wikipedia.org/?curid=1887 - Fondazione di Roma - revision 135716193
- https://it.wikipedia.org/?curid=1913 - Football americano - revision 134350372
- https://it.wikipedia.org/?curid=2145 - Georges Simenon - revision 136217125
- https://it.wikipedia.org/?curid=2173 - Guido Bentivoglio - revision 135881731
- https://it.wikipedia.org/?curid=2227 - Hippy - revision 134808503
- https://it.wikipedia.org/?curid=2256 - Houston - revision 136087814
- https://it.wikipedia.org/?curid=2285 - Isaac Asimov - revision 136094511
- https://it.wikipedia.org/?curid=2382 - Isola di Ponza - revision 135010158
- https://it.wikipedia.org/?curid=2401 - Insieme vuoto - revision 135574469
- https://it.wikipedia.org/?curid=2608 - La leggenda del pianista sull'oceano - revision 136119624
- https://it.wikipedia.org/?curid=2958 - Mitologia - revision 135175291
- https://it.wikipedia.org/?curid=3055 - Numismatica - revision 135648448
- https://it.wikipedia.org/?curid=3470 - Petrografia - revision 135779775
- https://it.wikipedia.org/?curid=3552 - Popolazioni stellari - revision 135326727
- https://it.wikipedia.org/?curid=3648 - Aeroporto di Roma-Ciampino - revision 135858973
- https://it.wikipedia.org/?curid=3670 - Robot - revision 135982256
- https://it.wikipedia.org/?curid=4045 - Rosa da Lima - revision 130872839
- https://it.wikipedia.org/?curid=4226 - Teolo - revision 136135396
- https://it.wikipedia.org/?curid=4534 - World Wide Web Consortium - revision 135935749
- https://it.wikipedia.org/?curid=5087 - 8 maggio - revision 135901971
- https://it.wikipedia.org/?curid=5101 - 22 maggio - revision 135935038
- https://it.wikipedia.org/?curid=5217 - 21 luglio - revision 135972131
- https://it.wikipedia.org/?curid=5338 - 9 dicembre - revision 136104243
- https://it.wikipedia.org/?curid=8480 - Rovigo - revision 135845270
- https://it.wikipedia.org/?curid=8501 - Verbania - revision 136027382
- https://it.wikipedia.org/?curid=8735 - Distanza (matematica) - revision 129734724
- https://it.wikipedia.org/?curid=8848 - Bosoni W e Z - revision 126935125
- https://it.wikipedia.org/?curid=8898 - Nube di Oort - revision 135920573
- https://it.wikipedia.org/?curid=9162 - Provincia di Grosseto - revision 136188865
- https://it.wikipedia.org/?curid=9164 - Provincia di Pisa - revision 135936283
- https://it.wikipedia.org/?curid=9513 - Gottfried Wilhelm von Leibniz - revision 135860163
- https://it.wikipedia.org/?curid=9541 - Concesio - revision 136077000
- https://it.wikipedia.org/?curid=9615 - Lista di standard ISO - revision 136152199
- https://it.wikipedia.org/?curid=9676 - Organizzazione non governativa - revision 136078774
- https://it.wikipedia.org/?curid=9682 - Alfred Jarry - revision 135034006
- https://it.wikipedia.org/?curid=10157 - Aquila (costellazione) - revision 126857917
- https://it.wikipedia.org/?curid=10267 - Apache OpenOffice - revision 136129273
- https://it.wikipedia.org/?curid=10320 - Batman - revision 136203901
- https://it.wikipedia.org/?curid=10622 - Chioma di Berenice (costellazione) - revision 133522150
- https://it.wikipedia.org/?curid=10929 - Bandiera dell'Azerbaigian - revision 135909419
- https://it.wikipedia.org/?curid=11079 - Computer-aided design - revision 133964800
- https://it.wikipedia.org/?curid=11115 - Maiori - revision 134502656
- https://it.wikipedia.org/?curid=11135 - NATO - revision 136113313
- https://it.wikipedia.org/?curid=11410 - Arturo (astronomia) - revision 135938204
- https://it.wikipedia.org/?curid=11418 - Kraft durch Freude - revision 133451117
- https://it.wikipedia.org/?curid=11445 - Zeppelin - revision 135404298
- https://it.wikipedia.org/?curid=11693 - Rosa Luxemburg - revision 136221427
- https://it.wikipedia.org/?curid=12166 - Spica - revision 135131046
- https://it.wikipedia.org/?curid=12252 - Cosmologia (astronomia) - revision 136195448
- https://it.wikipedia.org/?curid=12304 - École normale supérieure - revision 135457711
- https://it.wikipedia.org/?curid=12697 - Repubblica di Genova - revision 135865229
- https://it.wikipedia.org/?curid=12702 - Tirolo - revision 136204444
- https://it.wikipedia.org/?curid=12709 - Cortina d'Ampezzo - revision 136206887
- https://it.wikipedia.org/?curid=14078 - Oscar al miglior regista - revision 135984585
- https://it.wikipedia.org/?curid=14082 - Oscar alla miglior fotografia - revision 136095209
- https://it.wikipedia.org/?curid=14126 - DivX - revision 135626336
- https://it.wikipedia.org/?curid=14463 - Gran Premio d'Australia - revision 134392853
- https://it.wikipedia.org/?curid=14550 - Roald Amundsen - revision 136008754
- https://it.wikipedia.org/?curid=14720 - Fuori orario - revision 130272971
- https://it.wikipedia.org/?curid=15476 - Sbarco in Normandia - revision 135498470
- https://it.wikipedia.org/?curid=15502 - Roccacasale - revision 132733084
- https://it.wikipedia.org/?curid=15636 - Giacomo Matteotti - revision 136182811
- https://it.wikipedia.org/?curid=15754 - Carcoforo - revision 135285822
- https://it.wikipedia.org/?curid=15812 - Codice sorgente - revision 135917873
- https://it.wikipedia.org/?curid=16480 - Cucina romagnola - revision 136221246
- https://it.wikipedia.org/?curid=16714 - Võ Nguyên Giáp - revision 135163373
- https://it.wikipedia.org/?curid=16739 - Accademia della Crusca - revision 136164270
- https://it.wikipedia.org/?curid=16779 - Chloe Sullivan - revision 135227053
- https://it.wikipedia.org/?curid=16825 - DC Comics - revision 135990891
- https://it.wikipedia.org/?curid=17200 - Comunità europea del carbone e dell'acciaio - revision 136121315
- https://it.wikipedia.org/?curid=17394 - Sequenza principale - revision 135792278
- https://it.wikipedia.org/?curid=17406 - Risorse umane - revision 136006197
- https://it.wikipedia.org/?curid=17491 - Parco nazionale del Gran Sasso e Monti della Laga - revision 136133530
- https://it.wikipedia.org/?curid=17878 - Québec (città) - revision 132800638

### en.wikipedia.org

- https://en.wikipedia.org/?curid=307 - Abraham Lincoln - revision 1182881368
- https://en.wikipedia.org/?curid=599 - Afroasiatic languages - revision 1182525097
- https://en.wikipedia.org/?curid=612 - Arithmetic mean - revision 1174357039
- https://en.wikipedia.org/?curid=780 - Atlas (disambiguation) - revision 1181853973
- https://en.wikipedia.org/?curid=786 - Asparagales - revision 1174437650
- https://en.wikipedia.org/?curid=849 - Aircraft - revision 1181640832
- https://en.wikipedia.org/?curid=863 - American Civil War - revision 1181569254
- https://en.wikipedia.org/?curid=898 - Antimony - revision 1182679121
- https://en.wikipedia.org/?curid=930 - Alvin Toffler - revision 1171755728
- https://en.wikipedia.org/?curid=931 - The Amazing Spider-Man - revision 1180219650
- https://en.wikipedia.org/?curid=1030 - Austrian school of economics - revision 1174537025
- https://en.wikipedia.org/?curid=1081 - Economy of Azerbaijan - revision 1182583930
- https://en.wikipedia.org/?curid=1132 - The Ashes - revision 1181327283
- https://en.wikipedia.org/?curid=1182 - Athena - revision 1180211006
- https://en.wikipedia.org/?curid=1293 - Alfred Lawson - revision 1176615959
- https://en.wikipedia.org/?curid=1349 - Atanasoff–Berry computer - revision 1169921975
- https://en.wikipedia.org/?curid=1370 - Ambrose - revision 1182664507
- https://en.wikipedia.org/?curid=1372 - Amber - revision 1181783717
- https://en.wikipedia.org/?curid=1448 - August 16 - revision 1177292694
- https://en.wikipedia.org/?curid=1456 - AWK - revision 1180456807
- https://en.wikipedia.org/?curid=1490 - August 17 - revision 1179012987
- https://en.wikipedia.org/?curid=1576 - Afonso de Albuquerque - revision 1177813429
- https://en.wikipedia.org/?curid=1762 - Andronikos I Komnenos - revision 1180815075
- https://en.wikipedia.org/?curid=1841 - Economy of Alberta - revision 1182583985
- https://en.wikipedia.org/?curid=1911 - Allele - revision 1180105796
- https://en.wikipedia.org/?curid=1975 - Alan Ayckbourn - revision 1179795511
- https://en.wikipedia.org/?curid=2006 - Auschwitz concentration camp - revision 1178709401
- https://en.wikipedia.org/?curid=2009 - Alvar Aalto - revision 1181784394
- https://en.wikipedia.org/?curid=2018 - A. J. Ayer - revision 1179231347
- https://en.wikipedia.org/?curid=2179 - Autobiography - revision 1180847045
- https://en.wikipedia.org/?curid=2230 - Analysis of algorithms - revision 1173268284
- https://en.wikipedia.org/?curid=2275 - Apple II (original) - revision 1179952158
- https://en.wikipedia.org/?curid=2284 - Assault gun - revision 1174402715
- https://en.wikipedia.org/?curid=2326 - April 27 - revision 1171557243
- https://en.wikipedia.org/?curid=2397 - Anthony Hopkins - revision 1182065885
- https://en.wikipedia.org/?curid=2411 - A cappella - revision 1179891356
- https://en.wikipedia.org/?curid=2427 - Alexandrine - revision 1129094580
- https://en.wikipedia.org/?curid=2503 - African National Congress - revision 1181904062
- https://en.wikipedia.org/?curid=2875 - Archduke Charles, Duke of Teschen - revision 1181735808
- https://en.wikipedia.org/?curid=3017 - Alexey Pajitnov - revision 1182844410
- https://en.wikipedia.org/?curid=3083 - Alexandria, Louisiana - revision 1182866942
- https://en.wikipedia.org/?curid=3401 - Board game - revision 1176978805
- https://en.wikipedia.org/?curid=3565 - Economy of Benin - revision 1117713480
- https://en.wikipedia.org/?curid=3610 - Armed Forces of Bosnia and Herzegovina - revision 1169434442
- https://en.wikipedia.org/?curid=3661 - Economy of Brunei - revision 1181433793
- https://en.wikipedia.org/?curid=3811 - Stolen base - revision 1161507025
- https://en.wikipedia.org/?curid=3931 - Binary relation - revision 1178406642
- https://en.wikipedia.org/?curid=3999 - Benoit Mandelbrot - revision 1179835865
- https://en.wikipedia.org/?curid=4045 - Bubble tea - revision 1176130634
- https://en.wikipedia.org/?curid=4049 - Battle of Blenheim - revision 1175104491
- https://en.wikipedia.org/?curid=4052 - BCPL - revision 1174120500
- https://en.wikipedia.org/?curid=4077 - Binary prefix - revision 1181452306
- https://en.wikipedia.org/?curid=4082 - Blade Runner 2: The Edge of Human - revision 1157504885
- https://en.wikipedia.org/?curid=4149 - Bulgarian language - revision 1182540179
- https://en.wikipedia.org/?curid=4199 - Bayer designation - revision 1177531195
- https://en.wikipedia.org/?curid=4400 - Bear - revision 1182630514
- https://en.wikipedia.org/?curid=4430 - BASE jumping - revision 1176248263
- https://en.wikipedia.org/?curid=4529 - Northern bobwhite - revision 1180661757
- https://en.wikipedia.org/?curid=4543 - Blue - revision 1182632655
- https://en.wikipedia.org/?curid=4691 - Big Apple - revision 1182243991
- https://en.wikipedia.org/?curid=5134 - Chess - revision 1181864046
- https://en.wikipedia.org/?curid=5180 - Chemistry - revision 1180345483
- https://en.wikipedia.org/?curid=5315 - Character encodings in HTML - revision 1169807675
- https://en.wikipedia.org/?curid=5455 - Cameroon Armed Forces - revision 1182268583
- https://en.wikipedia.org/?curid=5590 - Transport in Cuba - revision 1153891002
- https://en.wikipedia.org/?curid=5669 - Chromium - revision 1182701548
- https://en.wikipedia.org/?curid=5685 - Cambridge, Massachusetts - revision 1182651773
- https://en.wikipedia.org/?curid=5768 - Catullus - revision 1180888553
- https://en.wikipedia.org/?curid=5810 - Classical guitar - revision 1179727966
- https://en.wikipedia.org/?curid=5836 - Geography of Colombia - revision 1172748666
- https://en.wikipedia.org/?curid=4045920 - Rey Bucanero - revision 1166275155
- https://en.wikipedia.org/?curid=4047176 - George Johnstone (Royal Navy officer) - revision 1168003911
- https://en.wikipedia.org/?curid=4047853 - Alaska Aces (PBA) - revision 1178396592
- https://en.wikipedia.org/?curid=4048588 - Carlos Chagas Filho - revision 1145024728
- https://en.wikipedia.org/?curid=4050509 - Nicholas Shackleton - revision 1179857133
- https://en.wikipedia.org/?curid=4050780 - North American blizzard of 2006 - revision 1176707073
- https://en.wikipedia.org/?curid=4050996 - Crodowaldo Pavan - revision 1148188075
- https://en.wikipedia.org/?curid=4051111 - Vikas Khanna - revision 1182341064
- https://en.wikipedia.org/?curid=4051628 - Ireen Wüst - revision 1177260797
- https://en.wikipedia.org/?curid=4052442 - Sunset (1988 film) - revision 1176913304
- https://en.wikipedia.org/?curid=4053403 - Darien High School - revision 1178444537
- https://en.wikipedia.org/?curid=4053450 - Transilien - revision 1174307680
- https://en.wikipedia.org/?curid=4055974 - Miss A - revision 1179867713
- https://en.wikipedia.org/?curid=4059459 - Belle Gunness - revision 1182260900
- https://en.wikipedia.org/?curid=4059721 - 3rd Battalion, 6th Marines - revision 1181099929
