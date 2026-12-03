def parse_inventory(s):
    records = s.split(";")
    d = {}
    for i,record in enumerate(records):
        if record == "":
            continue

        if ":" not in record:
            continue
        
        name, num = record.strip().lower().split(":")
        if name is None or num is "":
            continue

        if name not in d:
            d[name] = int(num)
        else:
            d[name] += int(num)
    
    ans = []
    for k, v in d.items():
        ans.append(k+"="+str(v))

    return sorted(list(ans))