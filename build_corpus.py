import csv, datetime, re
import wikipediaapi

wiki = wikipediaapi.Wikipedia(user_agent="AskAgentStudentProject/1.0 (FAST-NUCES)", language="en")

titles = [
 "Tourism in Pakistan","Hunza Valley","Skardu","Fairy Meadows","Naran","Kaghan Valley",
 "Swat Valley","Murree","Lahore Fort","Badshahi Mosque","Shalimar Gardens, Lahore",
 "Mohenjo-daro","Makli Necropolis","Deosai National Park","Attabad Lake","Passu, Gilgit-Baltistan",
 "Rakaposhi","K2","Nanga Parbat","Neelum Valley","Lake Saif-ul-Malook","Chitral",
 "Kalash people","Rohtas Fort","Taxila","Faisal Mosque","Karakoram Highway","Gwadar",
 "Hingol National Park","Ziarat","Khunjerab Pass","Gilgit"
]

today = datetime.date.today().isoformat()
rows = []
for t in titles:
    page = wiki.page(t)
    if not page.exists():
        print("MISSING:", t); continue
    fname = re.sub(r"[^a-z0-9]+", "_", t.lower()).strip("_") + ".txt"
    with open(f"data/docs/{fname}", "w", encoding="utf-8") as f:
        f.write(page.text)
    rows.append([fname, page.title, page.fullurl, today, len(page.text)])
    print("saved", fname)

with open("data/metadata.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["file","title","source_url","date_retrieved","chars"])
    w.writerows(rows)
print(len(rows), "documents saved")
