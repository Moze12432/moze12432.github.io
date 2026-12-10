import json,sys,datetime
from wc import prose_words
rec=json.loads(sys.stdin.read())
rec["asked_utc"]=datetime.datetime.now(datetime.UTC).strftime("%FT%TZ")
rec["words"]=prose_words(rec["text"].replace("$",""))
open("test_answers.jsonl","a").write(json.dumps(rec,ensure_ascii=False)+"\n")
print(rec["qid"],rec["condition"],"words",rec["words"])
