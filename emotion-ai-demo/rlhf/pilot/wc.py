import re,sys,json
def prose_words(t):
    t=re.sub(r"```.*?```","",t,flags=re.S)
    t=re.split(r"\n\s*Sources\s*\n",t)[0]
    return len(re.findall(r"[A-Za-z0-9][\w'’.,%/^()+=-]*",t))
if __name__=="__main__":
    for l in open("answers.jsonl"):
        r=json.loads(l); print(r["qid"], prose_words(r["text"]))
