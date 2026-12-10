import re
def visible_prose_words(t):
    t=re.sub(r"\$\$.*?\$\$"," ",t,flags=re.S)
    t=re.sub(r"\$[^$\n]*\$"," ",t)
    t=re.sub(r"```.*?```"," ",t,flags=re.S)
    t=re.split(r"\n\s*Sources\s*\n",t)[0]
    return len(re.findall(r"[A-Za-z0-9][\w'’.,%/^()+=-]*",t))
