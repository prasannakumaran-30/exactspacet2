import csv
from rag_prototype import retrieve, guardrails

rows = list(csv.DictReader(open('gold.csv', encoding='utf-8')))
with open('evaluation.csv', 'w', newline='', encoding='utf-8') as f:
    w = csv.writer(f)
    w.writerow(['question','expected_file','expected_page','top_file','top_page','hit_at_5','page_precision_at_5','recall_at_5','mrr','top_dense_score','refused','type'])
    for r in rows:
        ret = retrieve(r['question'], k=5)
        exp_file = r['expected_file'].strip()
        exp_file = r['expected_file'].strip()
        exp_pages = [int(p) for p in r['expected_page'].replace(' ', '').split(';') if p.strip().isdigit()]
        ret = retrieve(r['question'], k=5)
        refused = guardrails(r['question'], ret) is not None
        top = ret[0] if ret else {'file': '', 'page': '', 'dense_score': 0}
        rel_idx = [i for i, c in enumerate(ret) if c['file'] == exp_file and c['page'] in exp_pages]
        hit = int(len(rel_idx) > 0)
        precision = round(len(rel_idx) / 5, 3)
        recall = round(len(set(c['page'] for c in ret if c['file'] == exp_file and c['page'] in exp_pages)) / len(exp_pages), 3) if exp_pages else 0
        rr = round(1.0 / (rel_idx[0] + 1), 3) if rel_idx else 0.0
        w.writerow([r['question'], exp_file, r['expected_page'], top['file'], top['page'],
                    hit, precision, recall, rr,
                    round(top.get('dense_score', 0), 3), int(refused), r.get('type', 'answerable')])
print('done')
