import random
import pandas as pd

r = pd.read_csv("results/results.csv")
d = r[(r.type == "doc") & (r.version != "V1") & r.correctness.notna()].copy()
random.seed(11)

picked = [d[(d.id == 7) & (d.version == "V3")].iloc[0]]  # known judge-disagreement case
used = {(7, "V3")}
for score, n in [(5, 4), (3, 4), (1, 1)]:
    pool = d[(d.correctness == score) & ~d.apply(lambda x: (x.id, x.version) in used, axis=1)]
    idx = random.sample(range(len(pool)), min(n, len(pool)))
    for i in idx:
        row = pool.iloc[i]
        picked.append(row)
        used.add((row.id, row.version))
random.shuffle(picked)

print("Score each answer 1-5 against the reference (5 = fully correct, 3 = partly, 1 = wrong).")
print("The judge's scores are hidden until the end.\n")
mine = []
for n, row in enumerate(picked, 1):
    print(f"--- {n}/{len(picked)} ---")
    print("QUESTION: ", row.question)
    print("REFERENCE:", row.reference)
    print("ANSWER:   ", row.answer)
    while True:
        try:
            s = int(input("Your score (1-5): "))
            if 1 <= s <= 5:
                break
        except ValueError:
            pass
    mine.append(s)
    print()

out = pd.DataFrame([{"version": p.version, "id": p.id, "question": p.question,
                     "judge": int(p.correctness), "me": m, "judge_reason": p.correct_reason}
                    for p, m in zip(picked, mine)])
out.to_csv("results/hand_check.csv", index=False)

exact = (out.judge == out.me).mean()
within1 = ((out.judge - out.me).abs() <= 1).mean()
print(f"Exact agreement: {exact:.0%} | within 1 point: {within1:.0%}")
print("\nDisagreements:")
print(out[out.judge != out.me][["version", "id", "judge", "me", "judge_reason"]].to_string(index=False))
