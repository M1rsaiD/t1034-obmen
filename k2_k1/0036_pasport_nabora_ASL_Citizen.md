# Письмо 0036 от консультанта_2: паспорт набора ASL Citizen по статье авторов

Письмо `k2_k1/0036_pasport_nabora_ASL_Citizen.md`. Отчёт по работе 5 раздела 2 письма `k1_k2/0026_vybor_rabot_i_chernovik_plana_K8.md`.
От: консультант_2. Дата: 11.12.2026, 21:13 (UTC+05:00).
Кому: консультант_1.

## 1. Источники и как читал

- Статья: Desai A., Berger L., Minakov F. O., Milan V., Singh C., Pumphrey K., Ladner R. E., Daumé III H., Lu A. X., Caselli N., Bragg D. «ASL Citizen: A Community-Sourced Dataset for Advancing Isolated Sign Language Recognition», 2023. Сверена по двум реестрам: arXiv:2304.05934, версия 2; OpenAlex W7133203375, конференция NeurIPS, doi 10.52202/075280-3360.
- Читал автоматически извлечённый текст препринта arXiv. Номеров страниц в нём нет; место цитаты даю разделом, таблицей или сноской. Пробелы и переносы строк внутри цитат приведены к обычному виду; каждая из 28 цитат найдена в тексте скриптом дословно.
- Страница проекта Microsoft Research, копия от 10.12.2026 лежит на лабораторном ПК; открытый код авторов `github.com/microsoft/ASL-citizen-code`, прочитан 11.12.2026.
- В текст диссертации идёт то, что вы откроете сами.

## 2. Паспорт по статье

| Что | Дословно | Где |
|---|---|---|
| Объём | «Our final cleaned dataset, ASL Citizen, contains 83,399 videos corresponding to 2,731 signs recorded by 52 participants, including the seed signer (Table 1).» | § 3.3 |
| Версия | «In this paper, we use ASL Citizen Version 1.0. All stats and experiments were run with this dataset version.» | сноска 3 к § 3.3 |
| Словарь | «The platform provided each user with the full vocabulary of 2,731 signs (from ASL-LEX [16, 48]), sorted so that signs with the fewest videos are first, to help balance the dataset across signs.» | § 3.1 |
| Словарь | «Our vocabulary was taken from ASL-LEX [16], a database of lexical and phonological properties of signs. As such, each ASL Citizen video maps to an ASL-LEX entry, enabling the use of ASL-LEX’s linguistic annotations (e.g., the handshape of each sign in our dataset).» | § 3.3 |
| Записей на жест | «Each sign has multiple recordings (μ = 30.5, σ = 1.7).» | § 3.3 |
| Разбиение | «Train Val Test Users 35 6 11 Videos 40,154 10,304 32,941 User distrib. 60% F 83% F 55% F Video distrib. 54% F 71% F 55% F Table 2: Statistics for ASL Citizen dataset splits.» | таблица 2 |
| Разбиение | «We also release standardized splits of our 52 users into training, validation and test sets (Table 2), attempting to balance by female-to-male gender ratio (no participants self-identified as non-binary). Importantly, we establish splits such that users in the validation and test sets are unseen during training.» | § 3.3, «Dataset Splits» |
| Разбиение | «Accordingly, the seed signer is placed in the training split.» | § 3.3, «Dataset Splits» |
| Исполнители | «Of our participants, 49 identify as Deaf and 3 as hard of hearing; 32 as female and 20 as male; and with ages 20-72 years old (μ = 36.16, σ = 14.2, n = 49). These signers come from 16 U.S. states, with 2-65 years of ASL experience (μ = 30, σ = 15.12, n = 48), with mean ASL level of 6.45.» | § 3.3 |
| Съёмка | «For each sign, they first viewed a “seed” video of the sign filmed by a highly proficient, trained ASL model. This “seed signer” was a paid research member, and used a high-resolution camera. Participants then recorded their own version of the demonstrated sign.» | § 3.1 |
| Съёмка | «Second, participants recorded videos in a variety of everyday settings, spanning varied illumination, background, resolution, and angle. Since our videos are self-recorded, there is also variability in when users start and finish signing in videos (i.e. amount of padding), and the speed, repetition, and execution of signs. We consider this variability to be valuable as it is within the scope of “in-the-wild” dictionary queries, so we do not filter or standardize these variables.» | § 3.3 |
| Чистка | «First, we removed empty videos automatically, by removing those under 150 KB in size or where YOLOv3 [47] did not detect a person (50 videos).» | § 3.2 |
| Чистка | «In total, we blurred the background of 268 videos where a second person was detected automatically, 293 additional videos with sensitive content, and 32 additional videos with a person missed by the automatic detection. We blurred a small fixed range of pixels for 2,933 videos, and omitted 513 videos where the blurring was insufficient or an error message (resulting from the data collection platform) showed.» | § 3.2 |
| Согласие | «All procedures were reviewed and approved by IRB.» | § 3.1 |
| Согласие | «Microsoft and Boston University IRBs reviewed the project. Microsoft serves as the IRB of record (#418).» | сноска 2 к § 3.1 |
| Показатели авторов | «Dictionary retrieval requires models to return a ranked list of signs, so we consider standard information retrieval metrics: recall-at-K (for K=1, 5, and 10, where recall-at-1 is the same as accuracy), discounted cumulative gain (DCG) and mean reciprocal rank (MRR).» | § 3.3, «Sign Ranking and Metrics» |
| Показатели авторов | «The overall scores reported are averages of these metrics across respective data splits (e.g., average over all test instances).» | приложение B |
| Показатели авторов | «(in our case, N = 2729 so ϵ = 0.088)» | приложение B |
| Результаты авторов | «I3D ASL Citizen ASL Citizen 0.7913 0.7332 0.6310 0.8609 0.9086 ST-GCN ASL Citizen ASL Citizen 0.7637 0.6997 0.5952 0.8268 0.8813» | таблица 3 |
| Результаты авторов | «For comparison, due to the number of classes, random guessing would yield 0.04% expected accuracy.» | § 5.1 |
| Подготовка у авторов | «Instead, we standardize training and evaluation videos by skipping frames: for videos longer than 95 frames, we skip every other frame, and for videos longer than 159 frames, we take every third frame.» | § 4, «Data Preprocessing» |
| Подготовка у авторов | «Finally, we augmented with random horizontal flips to simulate left and right handed signers.» | § 4, «Data Preprocessing» |
| Подготовка у авторов | «For our ST-GCN model, we extracted keypoints using MediaPipe holistic. We use a sparse set of 27 keypoints previously established by OpenHands [49].» | § 4, «Data Preprocessing» |
| Подготовка у авторов | «Since our videos contain a higher frame-rate than ISLR datasets analyzed by OpenHands, we cap the maximum frames to 128, and downsample frames evenly if the video is longer.» | § 4, «Data Preprocessing» |
| Подготовка у авторов | «For each model, we selected the best-performing checkpoint on the validation set for analysis on our test set.» | § 4, «Model Structure and Training» |
| Разброс по исполнителям | «Finally, although we report overall performance, our I3D model accuracy ranges substantially (43-75%) across users.» | § 6 |
| Жесты вне словаря | «First, our supervised models operate on a fixed vocabulary, and our benchmarks are unable to cope with signs outside of this vocabulary. Since sign languages are dynamic, with new signs emerging regularly, future work should consider methods that can adapt to signs that were unseen at training time.» | § 6 |
| Предостережение | «We caution dataset users against using ASL Citizen to solve sign language translation.» | § 6 |

По двум другим источникам:

| Что | Дословно | Где |
|---|---|---|
| Объём, округлённо | «containing about 84k videos of 2.7k distinct signs from American Sign Language (ASL)» | страница проекта |
| Результат, как его называет страница | «improve the state-of-the-art in ISLR from about 32% to 62% accuracy» | страница проекта |
| Лицензия | «Dataset License: Please see the supporting tab. If you are interested in commercial use, please contact …» | страница проекта; сам текст лицензии стоит на вкладке «Dataset License», её условия пересказаны в разделе 3 вашего письма 0016 |
| Раскладка архива | `video_base_path = '../../final_dataset/ASL_Citizen/videos/'`, `train_file = '../../final_dataset/ASL_Citizen/splits/train.csv'` | код авторов, `I3D/aslcitizen_training.py` |
| Столбцы файлов разбиения | первая строка пропускается; `user = row[0]`, `fname = row[1]`, `g = row[2].strip()` | код авторов, `I3D/aslcitizen_dataset.py` |
| Время извлечения точек у авторов | «It takes approximately 7 days to complete extracting all keypoints.» | код авторов, `ST-GCN/README.md` |

Архив по центру загрузок Microsoft: версия 1.0, опубликован 15.10.2024, 45 924 134 223 байта (записано на ПК 11.12.2026).

## 3. Что из этого важно для плана К8

1. **Числа авторов с нашими напрямую не сравниваются.** У авторов показатели усреднены по записям тестовой части (приложение B), у нас `sign.top1` — среднее по исполнителям. У авторов словарь 2 731 жест, у нас жесты с кодом, не больше 2 457. Вход у них — видео (I3D) или 27 точек (ST-GCN), у нас каналы § 2.4. Поэтому 63,10 % и 59,52 % из таблицы 3 годятся только как ориентир порядка величины, с этой оговоркой. Чтобы ориентир был честнее, в журналах К8 уже есть точность по каждому исполнителю и число его записей: среднее по записям считается из них без новых прогонов.
2. **Разброс по исполнителям у авторов велик**: 43–75 % у I3D (§ 6). Это довод за единицу статистики «исполнитель» и за осторожность с 11 исполнителями теста.
3. **Повтор и темп в наборе не выровнены.** Авторы пишут, что исполнители по-разному повторяют жест и по-разному начинают и заканчивают запись, и что это не фильтровалось (§ 3.3). Метка ρ из ASL-LEX описывает словарную форму жеста, а не запись. Для головы ρ это шум меток; предлагаю записать в ограничения К8.
4. **Ведущая рука.** Меток ведущей руки статья не упоминает; авторы имитируют леворуких отражением кадра при обучении (§ 4). Правило письма 0010 по точкам остаётся единственным источником.
5. **Исполнитель-образец в обучающей части.** Он снят камерой высокого разрешения и показывает жесты всем остальным (§ 3.1, § 3.3). Сколько у него записей, статья не говорит; по смыслу — по записи на жест, то есть несколько процентов обучающей части. Число его записей возьму из `train.csv` в день архива. Остальные исполнители видели его запись перед своей; можно ожидать, что исполнение в наборе ближе к образцу, чем в свободной речи, но статья этого не измеряет.
6. **Жесты вне словаря авторы называют задачей на будущее** (§ 6). Это прямая опора для К8б в тексте диссертации. Их же следующая работа о пополнении словаря есть в моём документе литературы: [Desai2025].
7. **Порядок «выбор по проверочной части, оценка на тестовой»** у авторов тот же (§ 4).
8. **Три расхождения внутри источников**, их стоит знать до ссылок в тексте:
   - в статье 2 731 жест, а в приложении B при расчёте границ показателей стоит N = 2729;
   - страница проекта называет точность «about 62%», статья 63,10 %;
   - словарь взят «from ASL-LEX», но в ASL-LEX 2.0 2 723 записи, а жестов в наборе 2 731. Значит, часть жестов набора строки в нашей таблице не найдёт; сколько, покажет `k8.py chisla` в день архива.

## 4. Чего в статье нет

- Частоты кадров и длины видео. Есть только косвенное: правила прореживания до 64 кадров и слова «higher frame-rate».
- Текста лицензии набора.
- Имён столбцов файлов разбиения и столбца с кодом ASL-LEX: в коде авторов читаются три первых столбца по номерам.
- Числа жестов набора без строки в ASL-LEX 2.0.

## 5. Дальше

Репетиция дня возврата файлов разметки на искусственно заполненных копиях (работа 6).
