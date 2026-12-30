#!/usr/bin/env python3
"""Collect expert counts from independent training prompts. No request or response text from clients."""
import argparse, concurrent.futures, json, time, threading, shutil
import bench
from pathlib import Path
prompts = [
"Напиши функцию на Python, которая разбирает арифметические выражения. Добавь тесты и пояснения.",
"Разбери пример сложного запроса SQL с группировкой продаж по месяцам и вычислением среднего.",
"Какие ошибки встречаются при разработке интерфейса для смартфонов? Приведи три примера.",
"Придумай рассказ о музыканте, который однажды утром оказался в совершенно пустом городе.",
"Сравни железнодорожные и морские перевозки зерна в зависимости от расстояния и объёма.",
"Как вести домашнюю бухгалтерию? Покажи пример учёта за четыре недели для семьи из трёх человек.",
"Draw up a business plan for a bookstore that also lends board games, with several revenue streams.",
"Explain recursion to a teenager using a maze. Finish with pseudocode and a worked example.",
"Write a Rust function for merging sorted lists and cover edge cases in unit tests.",
"Explain the difference between condition variables and atomic counters, with a C++ example.",
"How is a typical novel structured? Write three short plot outlines with different pacing.",
"Explain the changes of the seasons on Earth and compare them to the seasons on Mars.",
"Составь 12 задач по геометрии для седьмого класса с подробными решениями.",
"Напиши класс на C# с асинхронной очередью задач и корректным завершением всех потоков.",
"Придумай диалог двух пассажиров в аэропорту, у которых перепутались чемоданы.",
"Предложи план рефакторинга большого веб-приложения на TypeScript с учётом обратной совместимости.",
"Составь подробное описание маршрута по старому городу для пешего путешествия втроём.",
"Compare four ways to represent a sparse graph in memory and give examples in Python.",
"Explain how ships navigate using landmarks and the stars. Include a glossary of common terms.",
"Составь пошаговый план ремонта маленькой кухни с таблицей материалов и графиком работ.",
"Design a simple inventory management API with example JSON requests, validation and error messages.",
"Explain the history of language families with three different examples for a linguistics class.",
"Write a tutorial about sorting objects by two different keys in JavaScript, with sample data.",
"Вычисли площадь треугольника несколькими способами на примере сторон 13, 14 и 15. Объясни каждый.",
"Подготовь развёрнутое сравнение текущей и прошлой версии вымышленного сервиса доставки.",
"Напиши скрипт на bash для сбора статистики размеров файлов с указанием расширения.",
"Объясни основы оптимизации запросов к базам данных через индексы с конкретными примерами.",
"How would you organize a small museum exhibition on the history of photography? List exhibits.",
"Создай структуру JSON с данными пяти вымышленных компаний, сотрудниками и отделами.",
"Составь письмо на английском с предложением провести совместный творческий конкурс.",
"Explain how to solve systems of linear equations using elimination. Include three worked examples.",
"Напиши четыре абзаца научно-популярного текста о взаимоотношениях растений в хвойном лесу."]
bench.cfg=json.loads((Path.home()/"strata-data/config/dsv41.json").read_text())
bench.args=argparse.Namespace(port=8095)
def ask(i):
    body=dict(model=bench.cfg['model_name'],messages=[dict(role='user',content=prompts[i])],
              max_tokens=256,temperature=0.45,seed=812+i,stream=False,reasoning_effort='none')
    start.wait(timeout=10)
    with bench.call("chat/completions",body) as res:
        j=json.load(res)
        assert j['choices'][0]['message']['content']
        return j['usage']['completion_tokens']
profile=Path.home()/"strata-data/packs/dsv41-1214-uncensored-iq2_xs/expert-profile.bin"
assert profile.read_bytes()==Path("profile-beforetrain.bin").read_bytes()
for group in range(4):
    with bench.call("status") as res:
        if json.load(res)["activity"]["in_flight"]:raise RuntimeError('busy')
    start=threading.Barrier(8)
    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        counts=list(pool.map(ask,range(group*8,group*8+8)))
    shutil.copyfile(profile,'profile-train%d.bin'%group)
    print(group, counts, flush=True)
