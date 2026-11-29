import csv
from rag_prototype import retrieve, guardrails

rows = list(csv.DictReader(open('gold.csv', encoding='utf-8')))
with open('evaluation.csv', 'w', newline='', encoding='utf-8') as f:
    w = csv.writer(f)
    w.writerow(['question','expected_file','expected_page','top_file','top_page','hit_at_5','page_precision_at_5','recall_at_5','mrr','top_dense_score','refused','type'])
    for r in rows:
        ret = retrieve(r['question'], k=5)
        rel = [c for c in ret if c['file']==r['expected_file'] and c['page']==int(r['expected_page'])]
        top = ret[0] if ret else {'file':'','page':'','dense_score':0}
        refused = guardrails(r['question'], ret) is not None
        # MRR
        rr=0.0
        for rank,c in enumerate(ret,1):
            if c['file']==r['expected_file'] and c['page']==int(r['expected_page']):
                rr=1.0/rank; break
        w.writerow([r['question'], r['expected_file'], r['expected_page'], top['file'], top['page'],
                    int(len(rel)>0), round(len(rel)/5,2), round(len(rel)/1,2), round(rr,3), round(top.get('dense_score',0),3), int(refused), r.get('type','answerable')])
print('done')